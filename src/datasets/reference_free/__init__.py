"""Reference-free search benchmarks: no labels, each reported hit scored by its own alignment against the
structures."""
from __future__ import annotations

import csv
import gzip
import re
from pathlib import Path

from algorithms import SearchBatch, structure_id
from datasets import manifest

workload = "search"
manifest_name = "search.json"
CIGAR = re.compile(r"(\d+)([MID])")


def load(path: Path) -> list[SearchBatch]:
    row = manifest.read(path)
    if type(row["query_count"]) is not int or row["query_count"] <= 0:
        raise ValueError("query_count must be a positive integer")
    return [SearchBatch(Path(row.pop("query_dir")), Path(row.pop("target_dir")), row)]


# (query, target, score, query indices, target indices) per line, 0-based residue indices of the aligned pairs.
def read_alignments(path: Path) -> list[tuple[str, str, float, list[int], list[int]]]:
    rows = []
    with open(path, newline="") as handle:
        for fields in csv.reader(handle, delimiter="\t"):
            if len(fields) < 6:
                continue
            qi, ti = pairs(int(fields[3]), int(fields[4]), fields[5])
            if qi:
                rows.append((structure_id(fields[0]), structure_id(fields[1]), float(fields[2]), qi, ti))
    return rows


def pairs(qstart: int, tstart: int, cigar: str) -> tuple[list[int], list[int]]:
    q, t = qstart - 1, tstart - 1
    qi, ti = [], []
    for length, op in CIGAR.findall(cigar):
        n = int(length)
        if op == "M":
            qi.extend(range(q, q + n))
            ti.extend(range(t, t + n))
            q, t = q + n, t + n
        elif op == "I":
            q += n
        else:
            t += n
    return qi, ti


def structure_files(directory: Path) -> dict[str, Path]:
    """structure_id -> file, for .pdb and .pdb.gz files."""
    return {structure_id(p.name): p for p in directory.iterdir() if p.name.endswith((".pdb", ".pdb.gz", ".ent"))}


def read_ca(path: Path) -> tuple[list[tuple[float, float, float]], list[float]]:
    """CA coordinates and B-factors of the first model's ATOM records, altloc ' ' or 'A', in file order."""
    opener = gzip.open if path.name.endswith(".gz") else open
    coords, bfactors = [], []
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith("ENDMDL"):
                break
            if line.startswith("ATOM") and line[12:16] == " CA " and line[16:17] in (" ", "A"):
                coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
                bfactors.append(float(line[60:66]))
    return coords, bfactors


def hit_table(metrics: dict) -> Path:
    metrics.pop("normalized_hits", None)
    alignments = metrics.pop("alignments", None)
    if not alignments:
        raise ValueError("a reference-free benchmark needs each hit's alignment: run the algorithm with its alignment "
                         "output (metrics['alignments'], datasets.reference_free)")
    return Path(alignments)
