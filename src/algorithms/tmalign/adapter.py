"""Exhaustive TM-align (USalign's TMalign mode) as a search: every query against every target; no index.

ranking = "avg_tm" ranks a target by the mean of the query- and target-normalised TM-scores (homology), "qtm" by the
query-normalised one (geometry); alignments = true keeps each query's first max_alignments pairs' alignments for the
geometric evaluators' TM-align -I rescoring.
"""
import csv
import heapq
import sys
from itertools import groupby
from pathlib import Path

from ..base import Adapter, SearchBatch, structure_id


def cigar(query, reference):
    ops = []
    for q, t in zip(query, reference):
        if q == "-" and t == "-":
            continue
        ops.append("D" if q == "-" else "I" if t == "-" else "M")
    return "".join(str(sum(1 for _ in group)) + op for op, group in groupby(ops))


def _blocks(text):
    """TMalign -outfmt 1 records: (target name, TM1, TM2, query row, target row)."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith(">") and i + 3 < len(lines):
            h1, q, h2, t = lines[i], lines[i + 1], lines[i + 2], lines[i + 3]
            tm1 = float(h1.rsplit("TM-score=", 1)[1])
            tm2 = float(h2.rsplit("TM-score=", 1)[1])
            yield h2[1:].split("\t")[0], tm1, tm2, q, t
            i += 4
        else:
            i += 1


class TMalignAdapter(Adapter):
    def build_index(self, item, directory):
        return False  # aligns every query-target pair from the structure files; nothing to build

    def prepare_search(self, item, directory):
        directory.mkdir(parents=True, exist_ok=True)

    def command(self, item, artifact_dir):
        if not isinstance(item, SearchBatch):
            raise ValueError("TM-align adapter supports directory search")
        target = item.target_dir if item.target_dir.is_dir() else Path(item.metadata.get("structure_dir", item.target_dir))
        if not target.is_dir():
            raise ValueError("TM-align needs a directory of coordinate files")
        return [sys.executable, "-m", "algorithms.tmalign.run", "--tmalign", self.executable,
                "--queries", str(item.query_dir), "--targets", str(target), "--out", str(artifact_dir / "tmalign"),
                "--workers", str(self.config["cpu_threads"]), *(["--alignments"] if self.config.get("alignments") else [])]

    def native_outputs(self, artifact_dir):
        return [artifact_dir / "tmalign"]

    def parse(self, item, artifact_dir):
        ranking = self.config.get("ranking", "avg_tm")
        keep = int(self.config.get("max_alignments", 4000))
        alignments = bool(self.config.get("alignments"))
        rows, heaps, queries = [], {}, set()
        for part in sorted((artifact_dir / "tmalign" / "parts").glob("*.txt")):
            text = part.read_text()
            if alignments:
                header = next(line for line in text.splitlines() if line.startswith(">"))
                q = structure_id(header[1:].split("\t")[0])
                queries.add(q)
                for target, tm1, tm2, qrow, trow in _blocks(text):
                    score = tm1 if ranking == "qtm" else (tm1 + tm2) / 2
                    row = (q, structure_id(target), score)
                    rows.append(row)
                    heap = heaps.setdefault(q, [])
                    entry = (score, structure_id(target), cigar(qrow, trow))
                    if len(heap) < keep:
                        heapq.heappush(heap, entry)
                    elif entry > heap[0]:
                        heapq.heapreplace(heap, entry)
            else:
                for line in text.splitlines():
                    if not line or line.startswith("#"):
                        continue
                    f = line.split("\t")
                    q, t, tm1, tm2 = structure_id(f[0]), structure_id(f[1]), float(f[2]), float(f[3])
                    queries.add(q)
                    rows.append((q, t, tm1 if ranking == "qtm" else (tm1 + tm2) / 2))
        out = self.write_hits(rows, artifact_dir)
        if alignments:
            path = artifact_dir / "alignments.tsv"
            with path.open("w", newline="") as handle:
                w = csv.writer(handle, delimiter="\t")
                for q, heap in heaps.items():
                    for score, target, c in sorted(heap, reverse=True):
                        w.writerow((q, target, score, 1, 1, c))
            out["alignments"] = str(path)
        out["query_outputs"] = len(queries)
        return out
