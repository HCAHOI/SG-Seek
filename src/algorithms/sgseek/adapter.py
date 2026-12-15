from __future__ import annotations

import json
import shlex
import sys
from collections.abc import Mapping
from pathlib import Path

from ..base import Adapter, PairCase, SearchBatch
from ..foldseek.adapter import FoldseekAdapter
from .run import (ENTRANCE_SOURCES, NOMINATE_LEVEL, NOMINATE_TM,
                  SCOP140_STRETCH, STRETCH, WALK_SCORED, WALK_SCORED_OFF, WALK_STREAM, auto_scan_tracks,
                  nominate_default, sub_level_tau)

DRIVER_OPTIONS = ("--ranking", "--entrance-size", "--foldseek-args",
                  "--letter-scan-tracks", "--rep-letters",
                  "--rank-key-c", "--graph-walk", "--graph-walk-late-nomination",
                  "--graph-walk-inproc", "--graph-walk-scored", "--segment-index", "--segment-weights",
                  "--segment-search-top", "--graph-walk-stream",
                  "--nominate-level",
                  "--sequence-bypass-target",
                  "--sequence-bypass-geometry-target", "--qtm-ranked-alignments",
                  "--sequence-bypass-overlap", "--entrance-source",
                  "--learned-letters", "--coarse-letters", "--sequence-bypass-prefilter", "--devices")


class SGSeekAdapter(Adapter):
    """SG-Seek's prefilter and polish: the entrance set per query, then sgseek's structure alignment in one
    process."""

    def __init__(self, name: str, config: Mapping, root: Path):
        super().__init__(name, config, root)
        arguments = config["args"]["search"] if isinstance(config.get("args"), Mapping) else config.get("args", [])
        options: dict[str, str] = {}
        self.sgseek_args: list[str] = []
        for argument in arguments:
            key, _, value = argument.partition("=")
            if key in DRIVER_OPTIONS:
                options[key] = value  # the later copy wins, which is what an --arg override intends
            else:
                self.sgseek_args.append(argument)
        if "--entrance-size" not in options:
            raise ValueError(f"{name}: the search arguments must set --entrance-size")
        self.sequence_bypass_target = options.get("--sequence-bypass-target")
        self.sequence_geometry_target = options.get("--sequence-bypass-geometry-target")
        if bool(self.sequence_bypass_target) != bool(self.sequence_geometry_target):
            raise ValueError("--sequence-bypass-target and --sequence-bypass-geometry-target go together")
        # sequence bypass prefilter: auto picks our scan; the scan reads the token directory <target>-aa-tok (a named
        # <db>-aa-gpu maps to it)
        self.sequence_bypass_prefilter = options.get("--sequence-bypass-prefilter") or "auto"
        if self.sequence_bypass_prefilter not in ("auto", "marv", "scan"):
            raise ValueError(f"{name}: --sequence-bypass-prefilter takes auto, marv or scan")
        if self.sequence_bypass_prefilter == "auto":
            self.sequence_bypass_prefilter = "scan" if self.sequence_geometry_target else "marv"
        if self.sequence_bypass_prefilter == "scan" and self.sequence_bypass_target and self.sequence_geometry_target \
                and not self.sequence_bypass_target.endswith("-aa-tok"):
            self.sequence_bypass_target = self.sequence_geometry_target + "-aa-tok"
        # the sequence bypass before the search (run.py's default: beside it, the same outputs); named -serial
        self.sequence_bypass_overlap = options.get("--sequence-bypass-overlap")
        # the alignment task's head (run.py --qtm-ranked-alignments): every row its own alignment, scored and ranked
        # by its qTM, alignments.tsv beside the hits table; named -qtm-ranked-alignments
        self.qtm_ranked_alignments = "--qtm-ranked-alignments" in options
        # the homology list's ranking (run.py --ranking): default, or key (the rank key alone); named -keyrank
        self.ranking = options.get("--ranking", "default")
        self.entrance_size = int(options["--entrance-size"])
        if self.entrance_size <= 0:
            raise ValueError(f"{name}: --entrance-size must be positive")
        self.name = f"{name}-n{self.entrance_size}-compose"
        if self.sequence_bypass_target:
            self.name += "-sequence-bypass-geometry"
            self.name += "-aascan" if self.sequence_bypass_prefilter == "scan" else ""
            self.name += "-serial" if self.sequence_bypass_overlap == "0" else ""
        # The letter scan in place of Foldseek's prefilter: --letter-scan-tracks=3di:1,contact5d@m.npy:1 names the
        # tracks, --rep-letters the representatives' packed letters (build_index.py).
        self.letter_scan_tracks = options.get("--letter-scan-tracks")
        self.rep_letters = options.get("--rep-letters")
        # auto: the tracks the index's packed letters hold
        if self.letter_scan_tracks == "auto":
            self.letter_scan_tracks = auto_scan_tracks(self.rep_letters)
        # model that letters the queries for learned tracks
        self.learned_letters = options.get("--learned-letters")
        # coarse alignment letters: the index's by default; a choice that differs from its targets' is refused
        from .coarse_letters import LETTERS, resolve
        self.coarse_letters = resolve(options.get("--coarse-letters"), self.rep_letters)
        # the free start in one sgseek process, named as the recorded rows are
        self.name += "-start-free-oneprocess"
        # the default nomination budget named (an explicit --nominate-tm is named as the harness names every other
        # override)
        self.name += f"-tm{NOMINATE_TM}" if nominate_default(self.sgseek_args) else ""
        # the rank key's coefficient when given (run.py --rank-key-c; its default follows --ranking), named
        self.stretch = float(options["--rank-key-c"]) if "--rank-key-c" in options else None
        self.name += f"-c{self.stretch!r}" if self.stretch is not None else ""
        if bool(self.letter_scan_tracks) != bool(self.rep_letters):
            raise ValueError(f"{name}: --letter-scan-tracks and --rep-letters go together")
        if self.letter_scan_tracks:
            # the letter scan inside sgseek's process, named -inproc as the recorded rows are
            self.name += "-scan-" + self.letter_scan_tracks.replace("@", "-").replace("/", "-").replace(":", "").replace(",", "+")
            self.name += "-inproc"
            self.name += "-learned-" + Path(self.learned_letters).stem if self.learned_letters else ""
        self.name += f"-coarse-{LETTERS}" if self.coarse_letters == "learned" else ""
        self.name += "-coarse-tracks" if self.coarse_letters == "tracks" else ""
        # the segment search's list joined to the letter scan's (run.py --segment-index: sgseek's, each run); the
        # weights are Progres's unless the index carries its own vector head
        self.segment = (options.get("--segment-index"), options.get("--segment-weights"))
        self.segment_search_top = int(options["--segment-search-top"]) if "--segment-search-top" in options else None
        # entrance from one list only: --segment-search-top is not passed, nor the segment index for letter-scan
        self.entrance_source = options.get("--entrance-source", ENTRANCE_SOURCES[0])
        if self.entrance_source not in ENTRANCE_SOURCES:
            raise ValueError(f"{name}: --entrance-source takes {', '.join(ENTRANCE_SOURCES)}")
        if self.entrance_source != ENTRANCE_SOURCES[0]:
            self.segment_search_top = None
        if self.entrance_source == "letter-scan":
            self.segment = (None, None)
        if self.entrance_source == "segment-search" and not self.segment[0]:
            raise ValueError(f"{name}: --entrance-source=segment-search takes --segment-index")
        if self.segment[0] and not (self.letter_scan_tracks and
                                    (self.segment_search_top or self.entrance_source == "segment-search")):
            raise ValueError(f"{name}: --segment-index with --segment-search-top joins the letter scan's list "
                             "(--letter-scan-tracks)")
        # the queries' segments embedded in fp32, named as the recorded rows are
        self.name += f"-segment-{Path(self.segment[0]).name}-fp32" if self.segment[0] else ""
        self.name += f"-share{self.segment_search_top}" if self.segment_search_top else ""
        self.name += f"-entrance-{self.entrance_source}" if self.entrance_source != ENTRANCE_SOURCES[0] else ""
        # the graph walk (run.py --graph-walk=GRAPH:BUDGET:WIDTH); the name carries budget and width, not the path
        self.walk = options.get("--graph-walk")
        self.name += f"-graph-walk{self.walk.split(':')[1]}x{self.walk.split(':')[2]}" if self.walk else ""
        # a graph other than the standard build's is named too, so two graphs in one run-id are two rows
        stem = Path(self.walk.split(":")[0]).stem if self.walk else "graph-k8-build"
        self.name += f"-{stem}" if stem != "graph-k8-build" else ""
        self.walk_late = "--graph-walk-late-nomination" in options
        if self.walk_late and not self.walk:
            raise ValueError(f"{name}: --graph-walk-late-nomination is --graph-walk's")
        self.name += "-late" if self.walk_late else ""
        # the graph walk in the sgseek process (run.py --graph-walk-inproc, sgseek --graph-walk), late nomination
        # only
        self.walk_inproc = "--graph-walk-inproc" in options
        if bool(self.walk) != self.walk_inproc or (self.walk_inproc and not self.walk_late):
            raise ValueError(f"{name}: --graph-walk-inproc takes --graph-walk and --graph-walk-late-nomination")
        self.name += "-inproc" if self.walk_inproc else ""
        # the walk's pool ranked by the graph key (run.py --graph-walk-scored, sgseek's), named after it
        scored = options.get("--graph-walk-scored", WALK_SCORED if self.walk_inproc else None)
        self.walk_scored_off = scored == WALK_SCORED_OFF
        self.walk_scored = None if self.walk_scored_off else scored
        if scored is not None and (scored not in (WALK_SCORED, WALK_SCORED_OFF) or not self.walk_inproc):
            raise ValueError(f"{name}: --graph-walk-scored takes {WALK_SCORED} or {WALK_SCORED_OFF}, with --graph-walk-inproc")
        self.name += f"-scored-{self.walk_scored}" if self.walk_scored else ""
        # the walk's rounds per query (run.py --graph-walk-stream, sgseek's): on by default for the walk in sgseek
        # (run.WALK_STREAM), the scored one too, named -stream; =0 is the rounds together, named as before it
        self.walk_stream = options.get("--graph-walk-stream", WALK_STREAM if self.walk_inproc else None)
        if self.walk_stream is not None and (self.walk_stream not in ("0", "1") or not self.walk_inproc):
            raise ValueError(f"{name}: --graph-walk-stream takes 0 or 1, with --graph-walk-inproc")
        self.name += "-stream" if self.walk_stream == "1" else ""
        # the nominations' level (run.py --nominate-level, sgseek's)
        self.nominate_level = options.get("--nominate-level", NOMINATE_LEVEL if self.walk_inproc else None)
        tau = sub_level_tau(self.nominate_level) if self.nominate_level is not None else None
        if tau is not None and not self.walk_inproc:
            raise ValueError(f"{name}: --nominate-level=sub:<tau> is the search's nomination's, with --graph-walk-inproc")
        self.name += f"-sub{tau}" if tau else ""
        self.name += "-qtm-ranked-alignments" if self.qtm_ranked_alignments else ""
        self.name += "-keyrank" if self.ranking == "key" else ""
        # the query set split across these GPUs (NVML indices), one run per device, its outputs merged (split.py);
        # named -split<N>. One device is the run as it is, on the benchmark's --gpus
        from .split import parse_devices
        try:
            self.devices = parse_devices(options["--devices"]) if "--devices" in options else []
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from None
        self.name += f"-split{len(self.devices)}" if len(self.devices) > 1 else ""
        # every other override, --foldseek-args and sgseek's own options, as the harness names it
        self.name += self.override_suffix(tuple(option for option in DRIVER_OPTIONS if option != "--foldseek-args"))
        # Foldseek's options come from the [sgseek] section; a run overrides the whole line with --arg
        # foldseek-args="-s 7.5 ..." for a sensitivity or mode sweep, and the argv records it.
        self.foldseek_args = (shlex.split(options["--foldseek-args"]) if "--foldseek-args" in options
                              else [str(argument) for argument in config.get("foldseek_args", [])])
        # The Foldseek adapter itself: its createdb preparation and its search line.
        self.foldseek = FoldseekAdapter(f"{name}-foldseek", {
            **config, "executable": config["foldseek"], "variant": str(config.get("foldseek_variant", "cpu")),
            "workloads": ["search"], "args": {"search": self.foldseek_args}}, root)

    def prepare(self, workload: str) -> None:
        super().prepare(workload)
        self.foldseek.prepare(workload)

    def prepare_search(self, item: SearchBatch, directory: Path) -> None:
        if self.coarse_letters != "tracks":
            self.foldseek.prepare_search(item, directory)
            return
        # the coarse alignment's tracks read no 3Di: the query database written without it (engine.structure_db), in
        # E2E as Foldseek's createdb was
        from . import engine
        directory.mkdir(parents=True, exist_ok=True)
        self.foldseek.query_db = str(directory / "foldseek.tsv.query")
        made = engine.structure_db(self.executable, [str(item.query_dir)], self.foldseek.query_db,
                                   int(self.config["cpu_threads"]))
        counts = {"query_count": made["entries"], "target_count": self.foldseek.target_count,
                  "structure_db": made}
        (directory / "foldseek.tsv.complete.json").write_text(json.dumps(counts))

    # The target as Foldseek's adapter prepares it (a prebuilt cluster-search database is found, its padded copy
    # beside it)
    def build_index(self, item: SearchBatch, directory: Path) -> bool:
        scan = self.sequence_bypass_prefilter == "scan"
        if scan and not self.sequence_geometry_target:
            raise ValueError("--sequence-bypass-prefilter=scan takes the sequence bypass (--sequence-bypass-target, "
                             "--sequence-bypass-geometry-target)")
        if self.sequence_bypass_target and not scan:
            from .sequence_bypass import validate_target
            validate_target(self.sequence_bypass_target)
        if self.sequence_geometry_target and not Path(self.sequence_geometry_target + "_ca.dbtype").is_file():
            raise ValueError("sequence geometry requires the original full structure database")
        if scan:
            # the target's tokens, made once beside it, outside the timed search
            from .sequence_bypass import make_tokens, validate_tokens
            if not Path(self.sequence_bypass_target).exists():
                make_tokens(self.executable, self.sequence_geometry_target, self.sequence_bypass_target)
            validate_tokens(self.sequence_bypass_target, self.sequence_geometry_target)
        elif self.sequence_geometry_target:
            # the AA database's keys to the structure database's, made once beside the AA padding (outside E2E)
            from .sequence_correspondence import keymap
            keymap(self.sequence_bypass_target, self.sequence_geometry_target)
        self.foldseek.config["timeout_seconds"] = self.config.get("timeout_seconds", 3600)
        self.foldseek.config["environment"] = self.config.get("environment")
        return self.foldseek.build_index(item, directory)

    def command(self, item: PairCase | SearchBatch, artifact_dir: Path) -> list[str]:
        assert isinstance(item, SearchBatch)
        # several devices: the same command, its queries split across them by split.py
        split = [sys.executable, "-m", "algorithms.sgseek.split", "--devices", ",".join(map(str, self.devices)),
                 "--"] if len(self.devices) > 1 else []
        return [*split, sys.executable, "-m", "algorithms.sgseek.run",
                "--foldseek", self.foldseek.executable, "--library", self.executable,
                "--query-db", self.foldseek.query_db, "--target-db", self.foldseek.target_db,
                "--output", str(artifact_dir),
                *(["--sequence-bypass-target", self.sequence_bypass_target] if self.sequence_bypass_target else []),
                *(["--sequence-bypass-geometry-target", self.sequence_geometry_target] if self.sequence_geometry_target else []),
                *(["--sequence-bypass-prefilter", "scan"] if self.sequence_bypass_prefilter == "scan" else []),
                *(["--sequence-bypass-overlap", self.sequence_bypass_overlap] if self.sequence_bypass_overlap else []),
                *(["--qtm-ranked-alignments"] if self.qtm_ranked_alignments else []),
                *(["--ranking", self.ranking] if self.ranking != "default" else []),
                "--threads", str(self.config["cpu_threads"]),
                "--foldseek-args", shlex.join(self.foldseek_args),
                "--entrance-size", str(self.entrance_size),
                *(["--letter-scan-tracks", self.letter_scan_tracks, "--rep-letters", self.rep_letters] if self.letter_scan_tracks else []),
                *(["--learned-letters", self.learned_letters] if self.learned_letters else []),
                "--coarse-letters", self.coarse_letters,
                *(["--rank-key-c", repr(self.stretch)] if self.stretch is not None else []),
                *(["--segment-index", self.segment[0], *(["--segment-weights", self.segment[1]] if self.segment[1] else [])]
                  if self.segment[0] else []),
                *(["--segment-search-top", str(self.segment_search_top)] if self.segment_search_top else []),
                *(["--entrance-source", self.entrance_source] if self.entrance_source != ENTRANCE_SOURCES[0] else []),
                *(["--graph-walk", self.walk] if self.walk else []),
                *(["--graph-walk-late-nomination"] if self.walk_late else []),
                *(["--graph-walk-inproc"] if self.walk_inproc else []),
                *(["--graph-walk-scored", self.walk_scored] if self.walk_scored else []),
                *(["--graph-walk-scored", WALK_SCORED_OFF] if self.walk_scored_off else []),
                *(["--graph-walk-stream", self.walk_stream] if self.walk_stream is not None else []),
                # the level, or its off switch (run.py nominates at run.NOMINATE_LEVEL unless told otherwise)
                *(["--nominate-level", self.nominate_level] if self.nominate_level is not None else []),
                "--", *self.sgseek_args]

    # The hits table sgseek wrote (--hits-table
    def parse(self, item: PairCase | SearchBatch, artifact_dir: Path) -> dict:
        assert isinstance(item, SearchBatch)
        record = json.loads((artifact_dir / "twostage.json").read_text())
        if not (artifact_dir / "normalized_hits.tsv").exists():
            raise ValueError("sgseek wrote no hits table (normalized_hits.tsv)")
        for field in ("pairs_requested", "pairs_dispatched"):
            if record.get(field) is not None and record.get("pairs_reported") != record[field]:
                # Output thresholds/caps may intentionally omit dispatched pairs.
                print(f"warning: {self.name}: {field}={record[field]}, reported={record.get('pairs_reported')}",
                      file=sys.stderr)
        parsed = {"normalized_hits": str(artifact_dir / "normalized_hits.tsv"), "query_outputs": record["queries"]}
        if self.qtm_ranked_alignments:
            # one alignment per hits-table row, in the table's order
            if not (artifact_dir / "alignments.tsv").exists():
                raise ValueError("sgseek wrote no alignments table (alignments.tsv)")
            parsed["alignments"] = str(artifact_dir / "alignments.tsv")
        return parsed
