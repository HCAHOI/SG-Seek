"""Query-target pairs of >= 95 % global amino-acid identity (the evaluator's exclude_identity95): exhaustive and exact.
A lossless filter (a pair at >= 95 % identity shares one of k+1 disjoint blocks of the query exactly, k the edits it
allows) proposes candidates; Edlib's NW traceback decides (exact matches / alignment columns)."""
import math
import re
import subprocess
import time
from pathlib import Path

from algorithms import structure_id
from benchmark.config import path
from . import common as c
from datasets import manifest


def identity(query, target):
    k = math.floor(len(query) * .05 / .95 + 1e-10)
    import edlib
    r = edlib.align(query, target, mode="NW", task="path", k=k)
    if r["editDistance"] < 0:
        return None
    ops = [(int(n), op) for n, op in re.findall(r"(\d+)([=XID])", r["cigar"])]
    length = sum(n for n, _ in ops)
    same = sum(n for n, op in ops if op == "=")
    fraction = same / length
    return (fraction, r["editDistance"], r["cigar"]) if fraction >= .95 - 1e-12 else None


def records(db):
    names = {int(r.split("\t")[0]): r.split("\t")[1] for r in Path(str(db) + ".lookup").read_text().splitlines()}
    with Path(db).open("rb") as data, Path(str(db) + ".index").open() as idx:
        for line in idx:
            key, offset, size = map(int, line.split())
            data.seek(offset)
            yield names[key], data.read(size).rstrip(b"\0\n").decode()


def query_db():
    """The CATH34k queries as a Foldseek database (createdb of the query directory, as the Foldseek adapter makes it)."""
    db = path("index") / "cath34k-queries" / "queries"
    if not Path(str(db) + ".dbtype").exists():
        db.parent.mkdir(parents=True, exist_ok=True)
        meta = manifest.read("cath34k")
        subprocess.run([c.foldseek(), "createdb", meta["query_dir"], str(db)], check=True)
    return db


def build(target_db, out):
    """Writes out/analysis/identity95.json (pairs per query) and identity95-pairs.tsv."""
    saved = out / "analysis/identity95.json"
    if saved.exists():
        return saved
    import ahocorasick
    began = time.monotonic()
    queries = {structure_id(name): seq for name, seq in records(query_db())}
    assert len(queries) == 550
    patterns = {}
    for q, seq in queries.items():
        k = math.floor(len(seq) * .05 / .95 + 1e-10)
        pieces = k + 1
        for i in range(pieces):
            patterns.setdefault(seq[len(seq) * i // pieces:len(seq) * (i + 1) // pieces], set()).add(q)
    auto = ahocorasick.Automaton()
    for pattern, qs in patterns.items():
        auto.add_word(pattern, tuple(qs))
    auto.make_automaton()
    pairs = {q: [] for q in queries}
    scanned = checked = accepted = 0
    dest = out / "analysis/identity95-pairs.tsv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as f:
        f.write("query\ttarget\tglobal_identity\tquery_length\ttarget_length\tedit_distance\tcigar\n")
        for target, seq in records(target_db):
            scanned += 1
            for q in sorted({q for _, qs in auto.iter(seq) for q in qs}):
                qseq = queries[q]
                if min(len(qseq), len(seq)) / max(len(qseq), len(seq)) < .95:
                    continue
                checked += 1
                r = identity(qseq, seq)
                if r is not None:
                    frac, dist, cigar = r
                    pairs[q].append(structure_id(target))
                    accepted += 1
                    f.write(f"{q}\t{target}\t{frac:.12g}\t{len(qseq)}\t{len(seq)}\t{dist}\t{cigar}\n")
            if scanned % 100000 == 0:
                c.log(f"IDENTITY scanned={scanned} checked={checked} accepted={accepted}")
    assert scanned == c.count(target_db)
    c.save(saved, {"target_domains": scanned, "candidate_alignments": checked, "accepted_pairs": accepted, "pairs": pairs,
                   "per_query_counts": {q: len(ts) for q, ts in pairs.items()}, "source_pairs": str(dest),
                   "wall_seconds": time.monotonic() - began})
    return saved
