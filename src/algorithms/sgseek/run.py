"""Run native structural search with configured entrances, graph traversal and sequence bypass."""
from __future__ import annotations

import argparse
import json
import shlex
import threading
import time
from pathlib import Path

import numpy as np

from algorithms.foldseek.run import search_arguments
from algorithms.sgseek import engine

try:
    from numpy._core.multiarray import _set_madvise_hugepage
except ImportError:  # numpy < 2
    from numpy.core.multiarray import _set_madvise_hugepage
# Disable huge-page advice to avoid transparent-huge-page compaction stalls.
_set_madvise_hugepage(False)

# --graph-walk-scored: the walk's pool ranked by the edge's kind and the parent's TM_avg (graph).
WALK_SCORED = "graph"
WALK_SCORED_OFF = "none"

# Open the search arena before overlapping the sequence bypass so its size cannot change search results. The scan gate
# prevents contention with the letter scan.
BYPASS_OVERLAP = "1"
# The bypass's device budget (MB; sgseek --device-spare beside the search): the larger of its two calls', which run
# one after the other.
BYPASS_PREFILTER_BUFFERS_MB = 512
BYPASS_ALIGN_BUDGET_MB = 1024
# The scan bypass is pipelined only if the spare less the scan's need leaves this much for the correspondence (MB)
BYPASS_PIPELINE_MIN_ALIGN_MB = 256
# The least room the scan bypass's spare keeps for the correspondence beside the tokens (MB)
BYPASS_SCAN_ALIGN_MIN_MB = 512


# --entrance-source: both lists joined, or the whole entrance from one of them
ENTRANCE_SOURCES = ("union", "letter-scan", "segment-search")


def scan_device_need(aa_target: str) -> int:
    """The scan prefilter's device memory (MB): tokens, 40 bytes per entry, the kernel's border scratch and 64 MB."""
    lengths = np.load(Path(aa_target) / "aa_len.npy", mmap_mode="r")
    need = int(lengths.sum()) + 40 * len(lengths) + 864 * 32 * 2 * 2 * int(lengths.max()) + (64 << 20)
    return (need >> 20) + 1


def bypass_device_spare(aa_target: str, prefilter: str = "marv") -> int:
    """--device-spare for the sequence bypass beside the search (MB): the prefilter's need or the correspondence's
    budget, whichever is larger."""
    if prefilter == "scan":
        need = scan_device_need(aa_target)
        return need + max(BYPASS_ALIGN_BUDGET_MB - need, BYPASS_SCAN_ALIGN_MIN_MB)
    from .sequence_correspondence import data_parts
    stored = sum(part.stat().st_size for part in data_parts(Path(aa_target))) + Path(aa_target + ".index").stat().st_size
    return max((stored >> 20) + 1 + BYPASS_PREFILTER_BUFFERS_MB, BYPASS_ALIGN_BUDGET_MB)


STRETCH = 0.205
SCOP140_STRETCH = 2.90 / 23.17


# Foldseek's option line: the thread count unless the configured line sets its own (Foldseek rejects a repeated
# option), so a run can give it fewer threads than the search.
def foldseek_line(threads: list[str], foldseek_args: list[str]) -> list[str]:
    return search_arguments(foldseek_args, int(threads[1]))


# the nomination budget when sgseek is given no --nominate-tm: the edge table's threshold; every representative at
# round-1 TM >= t is nominated whole, no member count
NOMINATE_TM = 0.3


def nominate_default(sgseek_args) -> bool:
    """The search nominates at NOMINATE_TM: sgseek's argv sets no budget of its own."""
    return not any(o.startswith("--nominate-tm=") for o in sgseek_args)


WALK_STREAM = "1"


NOMINATE_LEVEL = "sub:0.8"
NOMINATE_LEVEL_OFF = "members"


def auto_scan_tracks(rep_letters: str | None) -> str:
    """--letter-scan-tracks=auto: the tracks the representatives' letters are scanned by (the learned letters'
    factors, learned_a, learned_b, ..., whose matrices the index holds, or 3Di and contact5d)."""
    learned = sorted(p.name[:-len("_matrix.npy")] for p in Path(rep_letters).glob("learned_?_matrix.npy")) if rep_letters else []
    return ",".join(f"{t}:1" for t in learned) if learned else "3di:1,contact5d:1"


def sub_level_tau(level: str) -> str | None:
    """--nominate-level's tau as the index's file names carry it (None for members); ValueError for another value."""
    if level == NOMINATE_LEVEL_OFF:
        return None
    kind, colon, tau = level.partition(":")
    try:
        ok = kind == "sub" and colon and 0.0 < float(tau) <= 1.0
    except ValueError:
        ok = False
    if not ok:
        raise ValueError(f"--nominate-level takes {NOMINATE_LEVEL_OFF} or sub:<tau>, tau in (0, 1]: {level}")
    return repr(float(tau))


def sub_level_names(clu: Path, tau: str) -> Path:
    """The second level's file sgseek reads: <index>/clu/sub<tau>-names.tsv (python -m
    algorithms.sgseek.index.sub_cluster writes it)."""
    return clu / f"sub{tau}-names.tsv"


# the round-1 host ledger's groups the record keeps (stage1_<name>_seconds), null where the call had none
STAGE1_GROUPS = ("prefilter", "align", "score", "score-pipeline", "scan", "scan-load", "scan-kernel")


def record_of(report: dict) -> dict:
    """The run record's figures from the call's report, under the keys twostage.json has always used"""
    round1 = next(entry["seconds"] for entry in report["ledgers"] if entry["name"] == "host ledger")
    walk, nominated = report["walk"], report["nominated"]
    return {
        "stage_timing_scope": "overlapping_host_scopes",
        **{f"stage1_{name.replace('-', '_')}_seconds": round1.get(f"stage1-{name}") for name in STAGE1_GROUPS},
        "queries_delivered": report["queries_delivered"],
        # pass 1's pairs: the line the log has always had names its queries, not its pairs, and no record had a count
        "compose_pass1": {"pairs_requested": None, "pairs_dispatched": report["round1_pairs_dispatched"] or None},
        "compose_members": nominated["pairs"], "compose_queries": nominated["queries"], "compose_most": nominated["most"],
        "pairs_requested": nominated["pairs"], "pairs_dispatched": report["round2_pairs_dispatched"] or None,
        "beam_rounds": walk["rounds"], "beam_picks": walk["picks"], "beam_keyless": walk["keyless"],
        "beam_nominated_pairs": walk["nominated_pairs"], "beam_rows": walk["rows"],
        "beam_phase_seconds": walk["phase_seconds"],
        # --graph-walk-scored's (sgseek's walk report; none before it): the mode, the pool's leftovers
        **{f"beam_{key}": walk[key] for key in ("scored", "pool_left") if key in walk},
        # --nominate-level=sub's counts (sgseek's report; none without it)
        **({"sub_level": report["sub_level"]} if "sub_level" in report else {}),
        # the alignment task's member pass over the inherited members (sgseek's report; none without it)
        **({"alignments": report["alignments"]} if "alignments" in report else {}),
        "pairs_reported": report["hits_rows"],
        "entry_union_added": report["union_added"],
        **({"shared_scan_seconds": round1["main-shared-scan"]} if "main-shared-scan" in round1 else {}),
    }


def native_weights(weights: str) -> Path:
    """Where segment_index.export_native writes Progres's weights for sgseek's segment search: beside the
    weights."""
    return Path(str(weights) + ".native")


def segment_head(index) -> bool:
    """Whether a segment index carries its own vector head (segment_index.has_vector_head; no torch imported):
    sgseek's segment search embeds the queries by it, and no Progres weights are given or read."""
    return bool(index) and (Path(index) / "vector_head.bin").is_file()


def cache(path: Path, what: str, maker: str = "python -m algorithms.sgseek.index.index_caches") -> Path:
    """A file of the index the search reads (maker makes it with the index; the search makes none)."""
    if not path.exists():
        raise SystemExit(f"the index lacks {what}: {path} ({maker} makes it)")
    return path


def main(leave: bool = False) -> None:
    """leave: the session is left open at the end, for a process that exits next without its teardown."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--foldseek", required=True)
    parser.add_argument("--library", required=True, help="the engine: its build's libsgseek.so")
    parser.add_argument("--query-db", required=True)
    parser.add_argument("--target-db", required=True)
    parser.add_argument("--output", required=True, help="the artifact directory")
    parser.add_argument("--sequence-bypass-target", help="the sequence bypass: the separately padded amino-acid target "
                        "database (Marv), or the scan's token directory (--sequence-bypass-prefilter=scan)")
    parser.add_argument("--sequence-bypass-geometry-target", help="the sequence bypass: the original structure target "
                        "database its pairs are aligned and superposed on (required with --sequence-bypass-target)")
    parser.add_argument("--sequence-bypass-prefilter", choices=("marv", "scan"), default="marv",
                        help="the sequence bypass's prefilter: MMseqs2's Marv (marv) or the token scan (scan)")
    parser.add_argument("--sequence-bypass-overlap", choices=("0", "1"), default=BYPASS_OVERLAP,
                        help="run the sequence bypass beside the structure search (1) or before it (0); "
                             f"default {BYPASS_OVERLAP}")
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--foldseek-args", default="", help="Foldseek search options, one string")
    parser.add_argument("--entrance-size", type=int, required=True)
    parser.add_argument("--letter-scan-tracks", help="the letter scan: its tracks")
    parser.add_argument("--rep-letters", help="the representatives' packed letters for --letter-scan-tracks")
    parser.add_argument("--learned-letters", help="a learned_letters.py model: the queries' letters for learned_a / "
                        "learned_b tracks, computed here (phase new-representation)")
    parser.add_argument("--coarse-letters", default="auto",
                        help="the coarse alignment's structure letters: auto (from the index), 3di, learned or tracks")
    parser.add_argument("--segment-index", help="the segment index for the segment search")
    parser.add_argument("--segment-weights", help="--segment-index without its vector head: Progres's trained_model.pt, whose "
                        "export segment_index.export_native wrote beside it (<weights>.native)")
    parser.add_argument("--entrance-source", choices=ENTRANCE_SOURCES, default=ENTRANCE_SOURCES[0],
                        help="the entrance list's source: union (default), letter-scan or segment-search")
    parser.add_argument("--segment-search-top", type=int, help="--segment-index: the segment search gives this many of the "
                        "--entrance-size, the letter scan's first the rest (sgseek --entrance-union)")
    parser.add_argument("--ranking", choices=("default", "key"), default="default",
                        help="the hit ranking: default (region TM, graded edges, evidence) or key "
                             "(the rank key TM_avg - c columns / length)")
    parser.add_argument("--rank-key-c", type=float, default=None,
                        help="the rank key's c; default 0 with --ranking=default, STRETCH with --ranking=key")
    parser.add_argument("--graph-walk", metavar="GRAPH:BUDGET:WIDTH",
                        help="the best-first graph walk: the graph, alignments per query and nodes expanded per round")
    parser.add_argument("--graph-walk-late-nomination", action="store_true",
                        help="nominate members once, after the graph walk's last round")
    parser.add_argument("--graph-walk-inproc", action="store_true",
                        help="run the graph walk inside the first pass's sgseek process")
    parser.add_argument("--graph-walk-scored", choices=(WALK_SCORED, WALK_SCORED_OFF), default=WALK_SCORED,
                        help="the graph walk's choice of neighbours: scored by edge kind and parent TM "
                             f"({WALK_SCORED}, default) or {WALK_SCORED_OFF}")
    parser.add_argument("--graph-walk-stream", choices=("0", "1"),
                        help="run each query's walk rounds on their own (1) or all queries' together (0); "
                             f"default {WALK_STREAM}")
    parser.add_argument("--nominate-level", default=NOMINATE_LEVEL, metavar="LEVEL",
                        help="the level nominated members are aligned at: sub:<tau> "
                             f"(default {NOMINATE_LEVEL}) or {NOMINATE_LEVEL_OFF}")
    parser.add_argument("--qtm-ranked-alignments", action="store_true",
                        help="the alignment task: every row aligned and ranked by its qTM, with alignments.tsv")
    parser.add_argument("sgseek_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.rank_key_c is None:
        args.rank_key_c = 0.0 if args.ranking == "default" else STRETCH
    # --ranking=default's homology list: the contact-shell region (sgseek --rank-region-tm=2), graded through the
    # index's clu/graded table (sgseek --rank-graded); the alignment task ranks by its own qTM
    graded = None
    if args.ranking == "default" and not args.qtm_ranked_alignments:
        graded = Path(args.rep_letters).parent / "graded" if args.rep_letters else None
        if graded is None or not (graded / "ptr.npy").is_file():
            parser.error(f"--ranking=default grades through the index's edges: no table at {graded} "
                         "(python -m algorithms.sgseek.index.graded_edges INDEX)")
    if bool(args.sequence_bypass_geometry_target) != bool(args.sequence_bypass_target):
        parser.error("--sequence-bypass-target and --sequence-bypass-geometry-target go together")
    if args.sequence_bypass_prefilter == "scan" and not args.sequence_bypass_target:
        parser.error("--sequence-bypass-prefilter=scan is the sequence bypass's: --sequence-bypass-target")
    if args.sequence_bypass_prefilter == "scan":
        from .sequence_bypass import validate_tokens
        validate_tokens(args.sequence_bypass_target, args.sequence_bypass_geometry_target)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    sgseek_args = args.sgseek_args[1:] if args.sgseek_args[:1] == ["--"] else args.sgseek_args
    if args.letter_scan_tracks == "auto":  # as the adapter resolves it
        args.letter_scan_tracks = auto_scan_tracks(args.rep_letters)
    if "--coarse-refine" not in sgseek_args:
        parser.error("the search aligns the representatives with --coarse-refine")
    union = args.entrance_source == "union"
    segments = args.entrance_source != "letter-scan"
    head = segments and segment_head(args.segment_index)
    if not (args.letter_scan_tracks and (not segments or args.segment_index and (args.segment_weights or head))):
        parser.error("the search's entrance takes the shared letter scan (--letter-scan-tracks) and, unless "
                     "--entrance-source=letter-scan, the segment search (--segment-index, --segment-weights unless the "
                     "index carries its vector head)")
    if head and args.segment_weights:
        parser.error("the segment index carries its vector head: no --segment-weights")
    if union and not (args.segment_search_top and 0 < args.segment_search_top < args.entrance_size):
        parser.error("the search joins the segment search's list (--segment-search-top S < --entrance-size) to the letter scan's")
    if not union and args.segment_search_top:
        parser.error("--entrance-source=letter-scan or segment-search takes the whole --entrance-size from one list: no "
                     "--segment-search-top")
    if not segments and args.segment_index:
        parser.error("--entrance-source=letter-scan runs no segment search: no --segment-index")
    # the segment search's share of the entrance
    share = args.segment_search_top if union else args.entrance_size if segments else 0
    if not (args.graph_walk and args.graph_walk_late_nomination and args.graph_walk_inproc):
        parser.error("the search ends with the graph walk in sgseek: --graph-walk, --graph-walk-late-nomination and "
                     "--graph-walk-inproc")
    # the sequence bypass beside the search, or before it
    overlap = args.sequence_bypass_overlap == "1" and bool(args.sequence_bypass_target)
    walk_stream = args.graph_walk_stream or WALK_STREAM
    walk_scored = None if args.graph_walk_scored == WALK_SCORED_OFF else args.graph_walk_scored

    started = time.perf_counter()
    threads = ["--threads", str(args.threads)]
    record = {"candidates": args.entrance_size}
    # the run's queries, every one counted whether or not it has hits (the adapter's query_outputs)
    record["queries"] = len(Path(args.query_db + ".lookup").read_text().splitlines())
    # the index's caches, keyed to the database the search opens
    target = Path(args.target_db).name
    tokens = Path(args.rep_letters)
    letter_keys = cache(tokens / f"keys-{target}.npy", "the letter scan's key map")
    segment_keys = cache(Path(args.segment_index) / f"keys-{target}.npy", "the segment index's keys") if segments else None
    graph, budget, width = args.graph_walk.split(":")
    beam = Path(graph).with_suffix(".beam")
    for name in ("ptr.npy", "dst.npy", f"keys-{target}.npy"):
        cache(beam / name, "the graph as sgseek walks it")
    if walk_scored:
        cache(beam / "aligned.npy", "the graph's edge kinds (python -m algorithms.sgseek.index.edge_kinds)")
    try:
        tau = sub_level_tau(args.nominate_level)
    except ValueError as error:
        parser.error(str(error))
    sub_names = cache(sub_level_names(tokens.parent, tau), f"the sub level at {tau} (--nominate-level={NOMINATE_LEVEL_OFF} "
                      "searches without it)", "python -m algorithms.sgseek.index.build_index, or python -m algorithms.sgseek.index.sub_cluster on an earlier index,") \
        if tau else None

    foldseek_args = shlex.split(args.foldseek_args)
    # learned coarse letters: the engine opens a copy of the query database with learned_a in _ss, and gets the
    # index's matrix and gaps; other readers keep the original query database
    from algorithms.sgseek import coarse_letters
    try:
        args.coarse_letters = coarse_letters.resolve(args.coarse_letters, args.rep_letters)
        if args.coarse_letters == "learned":
            coarse_letters.check_line(foldseek_args)
    except ValueError as error:
        parser.error(str(error))
    engine_queries = args.query_db
    # a model's tracks: the queries lettered by the index's encoder once, for the coarse alignment and the letter
    # scan; every target entry's letters from the index, handed to the session before the search
    coarse_tracks = None
    if args.coarse_letters == coarse_letters.TRACKS:
        if args.learned_letters:
            parser.error("the coarse alignment's tracks letter the queries by the index's encoder: no --learned-letters")
        index = coarse_letters.index_of(tokens)
        # with the index's vector head, the queries' vectors from the same pass of the encoder
        query_set, record["coarse_letters"] = coarse_letters.query_tracks(
            args.query_db, tokens, args.library, output / "query-letters", args.segment_index if head else None)
        coarse_tracks = {**dict(zip(("keys", "offsets", "letters"), coarse_letters.targets_of(index, args.target_db))),
                         **coarse_letters.session_tracks(index), "queries": query_set}
        print(f"coarse letters: {record['coarse_letters']['queries']} queries' tracks by "
              f"{record['coarse_letters']['encoder']} in {record['coarse_letters']['seconds']} s", flush=True)
    if args.coarse_letters == "learned":
        index = coarse_letters.index_of(tokens)
        foldseek_args += coarse_letters.foldseek_args(index)
        engine_queries, record["coarse_letters"] = coarse_letters.query_db(args.query_db, tokens, args.library,
                                                                           output / "coarse-queries")
        record["coarse_letters"]["foldseek_args"] = coarse_letters.foldseek_args(index)
        print(f"coarse letters: {record['coarse_letters']['queries']} queries' {coarse_letters.LETTERS} by "
              f"{record['coarse_letters'].get('encoder')}; {' '.join(coarse_letters.foldseek_args(index))}", flush=True)
    argv = [f"--qrs={engine_queries}", f"--rfs={args.target_db}", f"-o={output / 'gtalign'}",
            "--foldseek-args=" + " ".join(foldseek_line(threads, foldseek_args)),
            f"--rep-letters={tokens}", f"--rep-letter-keys={letter_keys}", f"--letter-scan-tracks={args.letter_scan_tracks}",
            f"--list-size={args.entrance_size}", f"--nhits={max(2000, args.entrance_size)}",
            "--nalns=1", "--no-file-sort", *sgseek_args]
    # the driver's coefficient to the last digit, so sgseek orders the representatives as the adapter does; the
    # budget NOMINATE_TM's unless sgseek's own --nominate-tm is given
    argv += [f"--rank-key-c={args.rank_key_c!r}"]
    if nominate_default(sgseek_args):
        argv += [f"--nominate-tm={NOMINATE_TM}"]
    # the hits table the adapter reads, which sgseek writes; the segment search's list joins the letter scan's
    argv += [f"--graph-walk={beam}:{budget}:{width}", f"--hits-table={output / 'normalized_hits.tsv'}",
             f"--entrance-union={args.entrance_size - share}"]
    argv += [] if union else [f"--entrance-source={args.entrance_source}"]
    if args.qtm_ranked_alignments:
        argv += [f"--alignments-table={output / 'alignments.tsv'}"]
    if graded:
        argv += ["--rank-region-tm=2", f"--rank-graded={graded}"]
    learned = any(t.split(":")[0].startswith("learned_") for t in args.letter_scan_tracks.split(","))
    if args.learned_letters and not learned:
        parser.error("--learned-letters letters the queries for learned tracks (learned_a, learned_b, ...)")
    if learned and not args.learned_letters and not (Path(tokens) / "learned_model.bin").exists():
        parser.error("learned tracks: the index's encoder (<rep-letters>/learned_model.bin, the engine letters "
                     "the queries) or --learned-letters (torch letters them here)")
    lettering: dict = {}
    if learned and args.learned_letters:
        # letter the queries on a thread while the session opens; joined before the search
        def letter_queries() -> None:
            try:
                from algorithms.sgseek.index import learned_letters
                lettering["record"] = learned_letters.query_letters(args.query_db, args.learned_letters,
                                                                    output / "query-letters")
            except BaseException as error:  # re-raised before the search
                lettering["error"] = error
        lettering["thread"] = threading.Thread(target=letter_queries)
        lettering["thread"].start()
        argv += [f"--letter-scan-query-letters={output / 'query-letters'}"]
    elif coarse_tracks:
        argv += [f"--letter-scan-query-letters={output / 'query-letters'}"]
    if segments:
        # the segment search in sgseek: the queries embedded by the index's vector head or Progres's exported
        # weights
        weights = []
        if head:
            record["segment_vectors"] = "vector head"
        else:
            weights = [cache(native_weights(args.segment_weights) / "inv_freq.npy", "Progres's weights for sgseek",
                             "python -m algorithms.sgseek.index.export_progres_native").parent]
        argv += [f"--segment-index={args.segment_index}", f"--segment-keys={segment_keys}",
                 *(f"--segment-weights={w}" for w in weights), f"--segment-top={share}"]
        if head and coarse_tracks:
            argv += [f"--segment-query-vectors={output / 'query-letters'}"]
    record.update({} if union else {"entrance_source": args.entrance_source})
    # the pool's key; nothing when off (the walk as before it)
    argv += [f"--graph-walk-scored={walk_scored}"] if walk_scored else []
    # the rounds per query; nothing when off (the search as before it)
    argv += ["--graph-walk-stream=1"] if walk_stream == "1" else []
    # the nominations' second level (the default); nothing at members (the search as before it)
    argv += [f"--nominate-level=sub:{sub_names}"] if sub_names else []
    # the sequence bypass's device budget, left free by the arena (beside the search or before it)
    spare = bypass_device_spare(args.sequence_bypass_target, args.sequence_bypass_prefilter) \
        if args.sequence_bypass_target else 0
    # the arena also leaves room for torch's CUDA context when it letters the queries
    arena_spare = spare + (__import__("learned_letters").QUERY_DEVICE_MB if spare and lettering else 0)
    argv += [f"--device-spare={arena_spare}"] if spare else []
    record["ctalign_argv"] = [args.library, *argv]
    print("argv: " + " ".join(record["ctalign_argv"]), flush=True)
    bypassed: dict = {}
    # pipeline the scan bypass when there is room for the correspondence beside the tokens
    pipelined = bool(spare) and args.sequence_bypass_prefilter == "scan" and not args.qtm_ranked_alignments and \
        spare - scan_device_need(args.sequence_bypass_target) >= BYPASS_PIPELINE_MIN_ALIGN_MB

    def bypass() -> None:
        """The sequence bypass's AA search and its correspondence (nothing of the structure search's), into
        bypassed."""
        try:
            began = time.perf_counter()
            from .sequence_bypass import scan_pipeline, search
            correspondence = argparse.Namespace(
                aa=output / "sequence-bypass", aa_target=args.sequence_bypass_target,
                target=args.sequence_bypass_geometry_target,
                out=output / "sequence-bypass" / "correspondence", query=args.query_db, build_keymap=False,
                library=args.library, alignments=args.qtm_ranked_alignments,
                prefilter=args.sequence_bypass_prefilter,
                # the homology list's merge: every aligned pair held for HitsTable::WriteEvidence (engine_merge)
                evidence_rows=None if args.qtm_ranked_alignments else [],
                budget=spare << 20)
            if pipelined:
                # the correspondence gets what the scan leaves of the spare
                correspondence.budget = (spare - scan_device_need(args.sequence_bypass_target)) << 20
                found = scan_pipeline(args.library, args.query_db, args.sequence_bypass_target,
                                      output / "sequence-bypass", correspondence)
            else:
                found = search(args.library, args.query_db, args.sequence_bypass_target, output / "sequence-bypass",
                               prefilter=args.sequence_bypass_prefilter)
                from .sequence_correspondence import prepare
                found["correspondence"] = prepare(correspondence)
            # its span from the process's start (the search's span beside it)
            found["overlap"], found["device_budget_mb"] = overlap, spare
            if correspondence.evidence_rows is not None:
                found["evidence_rows"] = correspondence.evidence_rows   # popped by engine_merge
            found["span_seconds"] = [began - started, time.perf_counter() - started]
            bypassed["record"] = found
        except BaseException as error:  # re-raised by the caller once it has joined
            bypassed["error"] = error

    def bypass_before() -> None:
        bypass()
        if "error" in bypassed:
            raise bypassed["error"]
        record["sequence_bypass"] = bypassed["record"]

    bypassing = threading.Thread(target=bypass)
    # a scan prefilter beside the search waits at the scan gate until the search's letter scan returns
    gated = overlap and args.sequence_bypass_prefilter == "scan"
    with engine.Session(args.library, argv) as session:
        if coarse_tracks:
            began_tracks = time.perf_counter()
            session.coarse_tracks(**coarse_tracks)
            record["coarse_letters"]["tracks_seconds"] = round(time.perf_counter() - began_tracks, 3)
        if overlap:
            if gated:
                engine.scan_gate(args.library, True)
            bypassing.start()
        elif spare:
            bypass_before()
        searched = time.perf_counter()
        try:
            if lettering:
                lettering["thread"].join()
                if "error" in lettering:
                    raise RuntimeError(f"the learned query letters failed: {lettering['error']!r}")
                record["learned_query_letters"] = lettering["record"]
            session.search()
            failed = None
        except RuntimeError as error:
            failed = error
        if gated:
            engine.scan_gate(args.library, False)  # open, whether or not the search reached its letter scan
        # the structure search's span from the process's start
        record["search_span_seconds"] = [searched - started, time.perf_counter() - started]
        if overlap:
            # the sequence bypass joined before the session closes (its calls hold the library's lock) and before the
            # merge
            bypassing.join()
            if "error" in bypassed:
                raise bypassed["error"]
            record["sequence_bypass"] = bypassed["record"]
        record["process_seconds"] = time.perf_counter() - started
        record["ctalign_returncode"] = 1 if failed else 0
        if not failed:
            record.update(record_of(session.report()))
            budget_tm = next(float(o.partition("=")[2]) for o in reversed(argv) if o.startswith("--nominate-tm="))
            record.update(nominate_tm=budget_tm)
            # the sequence bypass's pairs merged by the engine, which holds the table's rows, before the session
            # closes (the alignment task merges by qTM after it, merge_by_qtm)
            if args.sequence_bypass_target and not args.qtm_ranked_alignments:
                engine_merge(args, session, output, record, started)
        closing = time.perf_counter()
        if leave:
            session.leave()
    # the session's close (its device and host memory freed, its threads joined), from the process's start
    record["session_close_seconds"] = [closing - started, time.perf_counter() - started]
    if args.sequence_bypass_target and not failed and args.qtm_ranked_alignments:
        merge_alignments(output, record, started)
    (output / "twostage.json").write_text(json.dumps(record, indent=2) + "\n")
    if failed:
        raise SystemExit(f"sgseek: {failed}")


def engine_merge(args, session, output: Path, record: dict, started: float) -> None:
    """The sequence bypass's aligned pairs and the structure rows scored by evidence beyond chance into
    normalized_hits.tsv by the engine (Session.hits_evidence, HitsTable::WriteEvidence), the structure rows kept as
    structure_hits.tsv"""
    began = time.perf_counter()
    (output / "normalized_hits.tsv").rename(output / "structure_hits.tsv")
    parts = record["sequence_bypass"].pop("evidence_rows")
    qids = [x for p in parts for x in p[0]]
    tids = [x for p in parts for x in p[1]]
    es = np.concatenate([p[2] for p in parts]) if parts else np.zeros(0)
    tms = np.concatenate([p[3] for p in parts]) if parts else np.zeros(0)
    with open(args.sequence_bypass_geometry_target + ".lookup", "rb") as lookup:
        targets = sum(chunk.count(b"\n") for chunk in iter(lambda: lookup.read(1 << 24), b""))
    rows, added = session.hits_evidence(output / "normalized_hits.tsv", qids, tids, es, tms, targets)
    record["sequence_bypass"].update(merge="engine evidence", aa_pairs=len(qids), aa_pairs_new=added,
                                     rows=rows, targets=targets, merge_seconds=time.perf_counter() - began)
    record["process_seconds"] = time.perf_counter() - started


def merge_alignments(output: Path, record: dict, started: float) -> None:
    """The alignment task's merge (sequence_bypass.merge_by_qtm): every aligned pair of the sequence bypass ranked
    with the structure rows by qTM, the structure rows kept as structure_hits.tsv and structure_alignments.tsv."""
    from .sequence_bypass import merge_by_qtm
    began = time.perf_counter()
    structure = output / "structure_hits.tsv"
    (output / "normalized_hits.tsv").rename(structure)
    (output / "alignments.tsv").rename(output / "structure_alignments.tsv")
    record["sequence_bypass"].update(merge_by_qtm(
        structure, output / "structure_alignments.tsv", output / "sequence-bypass" / "correspondence" / "alignments.tsv",
        output / "normalized_hits.tsv", output / "alignments.tsv"))
    record["sequence_bypass"]["merge_seconds"] = time.perf_counter() - began
    record["process_seconds"] = time.perf_counter() - started


if __name__ == "__main__":
    main()
