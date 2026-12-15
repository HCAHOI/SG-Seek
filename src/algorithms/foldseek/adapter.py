from __future__ import annotations

import csv
import heapq
import json
import os
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

from benchmark.core import run_command

from ..base import Adapter, PairCase, SearchBatch, structure_id


def _tmp(default: Path) -> Path:
    """A --tmp for a Foldseek workflow (search, createindex)."""
    root = os.environ.get("BENCHMARK_FOLDSEEK_TMP")
    return Path(tempfile.mkdtemp(prefix="foldseek-", dir=root)) if root else default

class FoldseekAdapter(Adapter):
    def build_index(self, item: SearchBatch, directory: Path) -> bool:
        directory.mkdir(parents=True, exist_ok=True)
        self.target_db = str(directory / "target")
        # A target named as a Foldseek database prefix (its .dbtype exists) is searched as it is: a database the
        # dataset did not build, a spike-in or a shard, needs no createdb, and its size is its own, not the dataset's.
        self.built_target = not Path(str(item.target_dir) + ".dbtype").is_file()
        if not self.built_target:
            self.target_db = str(item.target_dir)
        built = self.built_target
        if self.built_target:
            self._stage(["createdb", str(item.target_dir), self.target_db], directory, "createdb")
        # Experimental amino-acid control: Foldseek's bundled MMseqs2 primitives, on the full target sequences, with a
        # separately encoded GPU database. The structural padded database encodes 3Di, not amino acids.
        if self.config.get("sequence_only", False):
            if self.variant != "gpu":
                raise ValueError("sequence_only currently requires the GPU variant")
            self.target_count = sum(1 for _ in open(self.target_db + ".lookup"))
            padded = self.target_db + "-aa-gpu"
            ready = Path(padded + ".ready")
            if not ready.is_file():
                if Path(padded + ".dbtype").exists():
                    raise ValueError(f"incomplete amino-acid database: {padded}")
                self._stage(["base:makepaddedseqdb", self.target_db, padded,
                             "--sub-mat", "aa:blosum62.out,nucl:nucleotide.out",
                             "--mask", "1", "--mask-prob", "0.9"], directory, "aa-padding")
                ready.write_text("BLOSUM62; mask=1; mask-prob=0.9\n")
                built = True
            self.target_db = padded
            return built
        # Only CPU search uses the original database's k-mer index.
        if (self.variant == "cpu" and self.config.get("index", "file") != "memory"
                and not Path(self.target_db + ".idx").is_file()):
            self._stage(["createindex", self.target_db, str(_tmp(directory / "tmp-index"))], directory, "createindex")
            built = True
        self.target_count = len(Path(self.target_db + ".lookup").read_text().splitlines())
        if self.variant == "gpu":
            padded = self.target_db + "-gpu"
            # A prebuilt database keeps its padded copy beside it; running makepaddedseqdb over an existing copy
            # corrupts it, so it is built once and found the next time.
            clusters = ["--cluster-search", "1"] if Path(self.target_db + "_seq.dbtype").is_file() else []
            if self.built_target or not Path(padded + ".dbtype").is_file():
                self._stage(["makepaddedseqdb", self.target_db, padded, *clusters], directory, "makepaddedseqdb")
                built = True
            self.target_db = padded
        return built

    def prepare_search(self, item: SearchBatch, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.query_db = str(directory / "foldseek.tsv.query")
        self._stage(["createdb", str(item.query_dir), self.query_db], directory, "createdb")
        counts = {"query_count": len(Path(self.query_db + ".lookup").read_text().splitlines()),
                  "target_count": self.target_count}
        (directory / "foldseek.tsv.complete.json").write_text(json.dumps(counts))

    def _stage(self, arguments: list[str], directory: Path, name: str) -> None:
        result = run_command(
            [self.executable, *arguments, "--threads", str(self.config["cpu_threads"])],
            directory / f"prepare-{name}-{Path(arguments[-1]).name}", cwd=self.root,
            env=self.config.get("environment"),
            monitor_gpu=False, timeout_seconds=self.config.get("timeout_seconds", 3600))
        if result.status != "ok":
            raise RuntimeError(f"Foldseek {name} failed: {result.stderr_path}")

    def command(self, item: PairCase | SearchBatch, artifact_dir: Path) -> list[str]:
        assert isinstance(item, SearchBatch)
        tmp = _tmp(artifact_dir / "tmp")
        return [sys.executable, "-m", "algorithms.foldseek.run",
                "--executable", self.executable, "--query-db", self.query_db,
                "--target-db", self.target_db,
                "--output", str(artifact_dir / "foldseek.tsv"),
                "--tmp", str(tmp), "--threads", str(self.config["cpu_threads"]),
                "--timeout", str(self.config.get("timeout_seconds", 3600)),
                "--variant", self.variant,
                *(["--sequence-only"] if self.config.get("sequence_only", False) else []),
                *(["--alignments"] if self.config.get("alignments", False) else []),
                *(["--qtmscore"] if self.config.get("rank") == "qtmscore" else []),
                "--", *self.arguments(item, artifact_dir)]

    # Ranked by E-value ascending, the ordering the Foldseek paper reports its benchmark in.
    def parse(self, item: PairCase | SearchBatch, artifact_dir: Path) -> dict:
        assert isinstance(item, SearchBatch)
        completion = json.loads((artifact_dir / "foldseek.tsv.complete.json").read_text())
        # A prebuilt database supplies its own count, including for unlabelled query-only datasets.
        target_count = item.metadata["target_count"] if getattr(self, "built_target", True) else self.target_count
        expected = {"query_count": item.metadata["query_count"], "target_count": target_count}
        if completion != expected:
            raise ValueError("Foldseek database counts differ from the requested dataset")
        rank = self.config.get("rank", "evalue")
        alignments = self.config.get("alignments", False)
        if rank not in ("evalue", "tmalign", "qtmscore"):
            raise ValueError(f"{self.name}: rank must be evalue, tmalign or qtmscore, not {rank}")
        if rank == "qtmscore" and not alignments:
            raise ValueError(f"{self.name}: rank = \"qtmscore\" reads the alignments' qtmscore: alignments = true")
        sign = 1.0 if rank == "tmalign" else -1.0
        cap = self.config.get("max_hits_per_query")
        rows: list[tuple] = []
        # With a cap each query keeps a bounded heap of its best rows under the final order (score, then bit score,
        # then file order), so an exhaustive search's hundreds of millions of rows never sit in memory at once.
        heaps: dict[str, list] = {}
        with (artifact_dir / "foldseek.tsv").open() as handle:
            for index, fields in enumerate(csv.reader(handle, delimiter="\t")):
                if len(fields) >= 5:
                    score = float(fields[8]) if rank == "qtmscore" else sign * float(fields[3])
                    row = (structure_id(fields[0]), structure_id(fields[1]),
                           score, float(fields[4]), *(fields[5:8] if alignments else ()))
                    if cap is None:
                        rows.append(row)
                        continue
                    heap = heaps.setdefault(row[0], [])
                    entry = (score, row[3], -index, row)
                    if len(heap) < cap:
                        heapq.heappush(heap, entry)
                    elif entry > heap[0]:
                        heapq.heapreplace(heap, entry)
        if cap is not None:
            rows = [entry[3] for entry in sorted((e for heap in heaps.values() for e in heap), key=lambda e: -e[2])]
        # E-values below the smallest positive double all print as 0, and hits that tie there are ordered by bit
        # score: sorting on it first survives write_hits' stable sort.
        rows.sort(key=lambda row: row[3], reverse=True)
        metrics = self.write_hits([row[:4] for row in rows], artifact_dir, cap)
        if alignments:
            # the hit table's order (score, then bit score), in the evaluators' alignment format
            rows.sort(key=lambda row: row[2], reverse=True)
            path = artifact_dir / "alignments.tsv"
            with path.open("w", newline="") as handle:
                csv.writer(handle, delimiter="\t").writerows((q, t, score, *alignment) for q, t, score, _, *alignment in rows)
            metrics["alignments"] = str(path)
        return {**metrics, "accepted_targets": completion["target_count"]}

    # foldseek.tsv duplicates the hit and alignment tables; the search's result database and its tmp directory are
    # only convertalis' input. A search run with --remove-tmp-files 0 keeps tmp: its prefilter databases are the
    # stage-loss analysis's input (scripts/analysis/stage_losses.py).
    def native_outputs(self, artifact_dir: Path) -> list[Path]:
        args = self.config.get("args", [])
        args = args.get("search", []) if isinstance(args, Mapping) else args
        keep = any(a == "--remove-tmp-files" and b == "0" for a, b in zip(args, args[1:]))
        return [artifact_dir / "foldseek.tsv", *sorted(artifact_dir.glob("foldseek.tsv.db*")),
                *([] if keep else [artifact_dir / "tmp"])]
