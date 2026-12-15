"""Reseek v3 (Edgar, rcedgar/reseek) as a search: the target structures are converted once to Reseek's database
format (.bcb, the index build), the queries are converted inside each search (run.py).

The configured args are run.py's --mode (fast, sensitive, verysensitive) and --stats (family, superfamily, fold: the
statistical model, which sets both the alignment weights and the P-value); --arg=--mode=fast overrides one.
--arg=--db=PATH names a .bcb database built beforehand: no build, and the target (the same structures) only counts
them. Hits are ranked by Reseek's P-value, ties by its test statistic; the score column is -log10 P.
alignments = true writes each query's first max_alignments hits' alignments (Reseek's residue indices, 1-based) for
the geometric evaluators, and reseek_lengths.tsv, each structure's length as Reseek read it, so the evaluation can
check that Reseek's residues are the evaluator's.
"""
import csv
import heapq
import math
import re
import subprocess
import sys
from pathlib import Path

from ..base import Adapter, SearchBatch, structure_id

CIGAR = re.compile(r"(\d+)([MIDS])")


def cigar(text, qlo, qhi, tlo, thi):
    """Reseek's CIGAR without its leading S (the query residues before qlo), checked against the alignment ends;
    I advances the query and D the target, as the evaluators read it."""
    ops = [(int(n), op) for n, op in CIGAR.findall(text)]
    if "".join(f"{n}{op}" for n, op in ops) != text:
        raise ValueError(f"unexpected Reseek CIGAR {text!r}")
    kept = [(n, op) for n, op in ops if op != "S"]
    q = sum(n for n, op in kept if op in "MI")
    t = sum(n for n, op in kept if op in "MD")
    if q != qhi - qlo + 1 or t != thi - tlo + 1:
        raise ValueError(f"Reseek CIGAR {text!r} spans {q}/{t}, ends {qlo}-{qhi}/{tlo}-{thi}")
    return "".join(f"{n}{op}" for n, op in kept)


def score(pvalue):
    return -math.log10(pvalue) if pvalue > 0 else 400.0  # beyond any printed P-value (Reseek prints %.4g)


class ReseekAdapter(Adapter):
    def _structures(self, item):
        target = Path(item.target_dir)
        if target.is_dir():
            return target
        structures = item.metadata.get("structure_dir")
        if structures and Path(structures).is_dir():
            return Path(structures)
        raise ValueError("Reseek needs a .bcb database or a directory of coordinate files as its target")

    def build_index(self, item, directory):
        prebuilt = [arg.split("=", 1)[1] for arg in self.config.get("args", []) if arg.startswith("--db=")]
        if prebuilt:  # a database built beforehand (its build timed on its own); the target names the structures
            self.database = Path(prebuilt[-1])
            return False
        directory.mkdir(parents=True, exist_ok=True)
        self.database = directory / "targets.bcb"
        subprocess.run([self.executable, "-convert", str(self._structures(item)), "-bcb", str(self.database),
                        "-nochainchar", "-threads", str(self.config["cpu_threads"]),  # may crash: see run.py
                        "-log", str(directory / "convert.log")], check=True)
        return True

    def command(self, item, artifact_dir):
        if not isinstance(item, SearchBatch):
            raise ValueError("Reseek adapter supports directory search")
        return [sys.executable, "-m", "algorithms.reseek.run", "--reseek", self.executable,
                "--queries", str(item.query_dir), "--db", str(self.database), "--out", str(artifact_dir / "reseek"),
                "--threads", str(self.config["cpu_threads"]), *self.arguments(item, artifact_dir)]

    def native_outputs(self, artifact_dir):
        return [artifact_dir / "reseek"]

    def parse(self, item, artifact_dir):
        cap = self.config.get("max_hits_per_query")
        alignments = bool(self.config.get("alignments"))
        keep = int(self.config.get("max_alignments", 4000))
        rows, hit_heaps, aln_heaps, lengths = [], {}, {}, {}

        def push(heaps, q, entry, limit):
            heap = heaps.setdefault(q, [])
            if len(heap) < limit:
                heapq.heappush(heap, entry)
            elif entry > heap[0]:
                heapq.heapreplace(heap, entry)

        with (artifact_dir / "reseek" / "hits.tsv").open() as handle:
            for serial, line in enumerate(handle):
                f = line.rstrip("\n").split("\t")
                q, t = structure_id(f[0]), structure_id(f[1])
                row = (q, t, score(float(f[8])), float(f[9]))
                if cap is None:
                    rows.append(row)
                else:
                    push(hit_heaps, q, (row[2], row[3], -serial, row), cap)
                if alignments:
                    qlo, qhi, tlo, thi, ql, tl = map(int, f[2:8])
                    lengths[q], lengths[t] = ql, tl
                    push(aln_heaps, q, (row[2], row[3], -serial, row + (qlo, tlo, cigar(f[10], qlo, qhi, tlo, thi))), keep)
        if cap is not None:
            rows = [e[3] for heap in hit_heaps.values() for e in heap]
        # ties on -log10 P keep the higher test statistic first: write_hits' sort is stable
        rows.sort(key=lambda row: (row[2], row[3]), reverse=True)
        out = self.write_hits([row[:3] for row in rows], artifact_dir, cap)
        if alignments:
            path = artifact_dir / "alignments.tsv"
            ranked = sorted((e for heap in aln_heaps.values() for e in heap), reverse=True)
            with path.open("w", newline="") as handle:
                csv.writer(handle, delimiter="\t").writerows((q, t, s, qlo, tlo, c) for _, _, _, (q, t, s, _, qlo, tlo, c) in ranked)
            with (artifact_dir / "reseek_lengths.tsv").open("w", newline="") as handle:
                csv.writer(handle, delimiter="\t").writerows(sorted(lengths.items()))
            out["alignments"] = str(path)
        out["query_outputs"] = len({row[0] for row in rows})
        return out
