"""Uniform training-data overlap: for each method's released training data, the evaluation structures it overlaps,
by one measure for every cell: the same identifier, or global sequence identity >= 95 % (Edlib global (NW) alignment,
exact matches / alignment columns), the definition of scripts/analysis/plmsearch_overlap.py.

    python scripts/analysis/overlap_uniform.py --out DIR [--workers 4] [--sample F]

Training sets: SG-Seek's pool-clean (its sequences from pool_sequences.py), SCOP40 as shipped by Reseek (test_data/scop40.cal.gz, commit
0fb5c70), PLMSearch's train/scope40_train and train/caths40 (d6df1dc data package), TM-Vec's training accessions as
current UniProt sequences (tmvec_overlap.py's proxy FASTA). Evaluation sets: the queries of SCOP140, CATH (= the
TED-G3D queries), PDB20 and AFDB590k; the targets of SCOP140, CATH, PDB20, AFDB590k and TED-G3D 1M and 5M; the HOMSTRAD
structures.

Identifiers are compared within one namespace: SCOPe sid, CATH domain ID, UniProt accession (an AFDB entry or TED
domain by the accession of its AFDB entry); a PDB-chain entry (SCOP140 and PDB20 targets, HOMSTRAD structures) by a
training domain of the same chain, as plmsearch_overlap.py matched SCOP140 targets. Identity search is exhaustive: identity >= 0.95 allows at most
e = floor(0.05/0.95 * len) edit columns of either sequence's length, so one of an evaluation sequence's e + 1 disjoint
blocks occurs unedited in the training sequence (pigeonhole); an Aho-Corasick automaton over every evaluation block
finds the candidate pairs, the length ratio >= 0.95 bound prunes them, and Edlib aligns the rest. Edlib's path is
computed from the optimal distance alone, so bounding it at e gives the same alignment as an unbounded call.

--sample F scans a random fraction F of each training set (profiling) and stores the timings.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing as mp
import os
import random
import re
import subprocess
import time
from pathlib import Path

import ahocorasick
import edlib

from benchmark.config import path

IDENTITY = 0.95
DATA = path("data") / "processed"
FOLDSEEK = path("foldseek")
OVERLAP = path("grid") / "analysis" / "overlap"
POOL = OVERLAP / "pool" / "pool-clean.fasta"   # pool_sequences.py
RESEEK = path("reseek").parent / "src/test_data/scop40.cal.gz"
PLM = path("plmsearch") / "mnt/data/lw/plmsearch_new/plmsearch_data/train"   # install/plmsearch.sh extracts it
TMVEC = path("tmvec") / "overlap/training-uniprot-proxy.fasta"   # tmvec_overlap.py
TMVEC_IDS = path("tmvec") / "overlap/training-accessions.txt"   # all 414,024 (69 without a sequence)
QUERY_SETS = (("scop140", "SCOP140 queries"), ("cath34k", "CATH queries"), ("pdb20", "PDB20 queries"),
              ("afdb590k-top1000", "AFDB590k queries"))
TARGET_SETS = {"SCOP140 targets": "scop140", "CATH targets": "cath34k", "PDB20 targets": "pdb20",
               "AFDB590k targets": "afdb590k-top1000", "HOMSTRAD structures": "homstrad",
               "TED-G3D 1M targets": "ted-g3d", "TED-G3D 5M targets": "ted-g3d-5m"}   # member lists in members-large.tsv
# Chain-level entries: their identifier matches a training domain (SCOPe sid, CATH domain ID) of the same PDB chain.
CHAIN_SETS = {"SCOP140 targets": lambda n: n[:4].lower() + n[4:].upper(),                  # 101mA
              "PDB20 targets": lambda n: n.split("_")[0].lower() + n.split("_", 1)[1].upper(),  # 16VP_A
              "HOMSTRAD structures": lambda n: n.split("__")[1][:4].lower() + n.split("__")[1][4:].upper()}  # AAA__1d2na
TRAINING_ALL = ("SG-Seek pool-clean", "SCOP40 (Reseek)", "PLMSearch scope40_train", "PLMSearch caths40", "TM-Vec")
UNIONS = {"PLMSearch (scope40_train + caths40)": ("PLMSearch scope40_train", "PLMSearch caths40")}

SID = re.compile(r"d[0-9][a-z0-9]{3}[a-z0-9._][a-z0-9_]")
CATH = re.compile(r"[0-9][a-z0-9]{3}[A-Za-z0-9][0-9]{2}")
AFDB = re.compile(r"AF-([A-Z0-9]{6,10}(?:-[0-9]+)?)-F\d+")
UNIPROT = re.compile(r"(?:[A-Z0-9]{6}|[A-Z0-9]{10})(?:-[0-9]+)?")


def key(name: str):
    """The identifier in its namespace; equal keys are the same identifier."""
    if SID.fullmatch(name):
        return "scop:" + name
    if CATH.fullmatch(name):
        return "cath:" + name
    m = AFDB.match(name)
    if m:
        return "uniprot:" + m.group(1)
    if UNIPROT.fullmatch(name):
        return "uniprot:" + name
    return "other:" + name


def chain_of(name: str):
    """The PDB chain (pdb lowercase + chain uppercase) of a SCOPe sid or CATH domain ID, as plmsearch_overlap.py."""
    if SID.fullmatch(name):
        return name[1:5] + name[5].upper()
    if CATH.fullmatch(name):
        return name[:4] + name[4].upper()
    return None


def records(db: Path):
    """(name, sequence) of a Foldseek database's entries."""
    names = dict(line.split("\t")[:2] for line in Path(str(db) + ".lookup").read_text().splitlines())
    with open(db, "rb") as data, open(str(db) + ".index") as index:
        for line in index:
            k, offset, size = line.split()
            data.seek(int(offset))
            yield names[k], data.read(int(size)).rstrip(b"\0\n").decode().upper()


def fasta(path: Path):
    name, seq = None, []
    with (gzip.open(path, "rt") if path.suffix == ".gz" else open(path)) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(seq).upper()
                name, seq = line[1:].split()[0], []
            elif line:
                seq.append(line)
    if name is not None:
        yield name, "".join(seq).upper()


def reseek_scop40():
    """Reseek's SCOP40 CAL records: '>sid/class' then one residue per line (residue, x, y, z)."""
    out, name, aa = [], None, []
    with gzip.open(RESEEK, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if name is not None:
                    out.append((name, "".join(aa).upper()))
                name, aa = line[1:].strip().split("/")[0], []
            elif line.strip():
                aa.append(line.split()[0])
    out.append((name, "".join(aa).upper()))
    return out


def stem(name: str) -> str:
    for suffix in (".gz", ".pdb", ".ent", ".cif"):
        if name.lower().endswith(suffix):
            name = name[:-len(suffix)]
    return name


def query_sequences(ds: str, scratch: Path) -> list[tuple[str, str]]:
    meta = json.loads((DATA / ds / "search.json").read_text())
    db = scratch / ds / "queries"
    db.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(FOLDSEEK), "createdb", str(DATA / ds / meta["query_dir"]), str(db), "--threads", "1", "-v", "1"],
                   check=True, stdout=subprocess.DEVNULL)
    return [(stem(n), s) for n, s in records(db)]


def edits(length: int) -> int:
    return math.floor(length * (1 - IDENTITY) / IDENTITY + 1e-10)


def identity(a: str, b: str) -> float | None:
    """Exact matches / alignment columns of Edlib's global alignment, when at least IDENTITY (a is the evaluation
    sequence; the bound e(a) holds for any pair at >= IDENTITY)."""
    if min(len(a), len(b)) < IDENTITY * max(len(a), len(b)):
        return None
    result = edlib.align(a, b, mode="NW", task="path", k=edits(len(a)))
    if result["editDistance"] < 0:
        return None
    ops = re.findall(r"(\d+)([=XID])", result["cigar"])
    value = sum(int(n) for n, op in ops if op == "=") / sum(int(n) for n, _ in ops)
    return value if value >= IDENTITY - 1e-12 else None


EVAL_SEQS: list[str] = []
AUTOMATON = None


def build(unique: list[str]):
    blocks: dict[str, list[int]] = {}
    for u, seq in enumerate(unique):
        pieces = edits(len(seq)) + 1
        for i in range(pieces):
            block = seq[len(seq) * i // pieces:len(seq) * (i + 1) // pieces]
            if block:
                blocks.setdefault(block, []).append(u)
    automaton = ahocorasick.Automaton()
    for block, us in blocks.items():
        automaton.add_word(block, tuple(us))
    automaton.make_automaton()
    return automaton, len(blocks)


def scan(task):
    """Identity hits (training index, evaluation index, identity) of a chunk of unique training sequences."""
    start, seqs = task
    hits, candidates, aligned = [], 0, 0
    for j, seq in enumerate(seqs, start):
        found = {u for _, us in AUTOMATON.iter(seq) for u in us}
        candidates += len(found)
        for u in found:
            a = EVAL_SEQS[u]
            if min(len(a), len(seq)) < IDENTITY * max(len(a), len(seq)):
                continue
            aligned += 1
            value = identity(a, seq)
            if value is not None:
                hits.append((j, u, value))
    return hits, candidates, aligned, sum(map(len, seqs))


def main() -> None:
    global AUTOMATON
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sample", type=float, default=1.0)
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--ted-limit", type=int, default=0, help="first N TED-G3D targets only (testing)")
    parser.add_argument("--sets", default="", help="comma-separated evaluation sets (default: all)")
    parser.add_argument("--training", default="", help="comma-separated training sets (default: all)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    clock = {"start": time.time()}

    wanted = set(filter(None, args.sets.split(","))) or {label for _, label in QUERY_SETS} | set(TARGET_SETS)
    TRAINING = tuple(t for t in TRAINING_ALL if not args.training or t in args.training.split(","))
    evals = {label: query_sequences(ds, args.out / "scratch") for ds, label in QUERY_SETS if label in wanted}
    for e, ds in TARGET_SETS.items():
        if e in wanted:
            target = json.loads((DATA / ds / "search.json").read_text())["target_dir"]
            evals[e] = list(records(DATA / ds / target))[:args.ted_limit or None]
    loaders = {"SG-Seek pool-clean": lambda: list(fasta(args.pool)), "SCOP40 (Reseek)": reseek_scop40,
               "PLMSearch scope40_train": lambda: list(fasta(PLM / "scope40_train/protein.fasta")),
               "PLMSearch caths40": lambda: list(fasta(PLM / "caths40/protein.fasta")), "TM-Vec": lambda: list(fasta(TMVEC))}
    training = {t: loaders[t]() for t in TRAINING}
    clock["loaded"] = time.time()

    # Identifier overlap (always over the whole training set).
    id_hits = {}
    id_only = {"TM-Vec": TMVEC_IDS.read_text().split()}
    for t, rows in training.items():
        keys, chains = {}, {}
        for n in [n for n, _ in rows] + id_only.get(t, []):
            keys.setdefault(key(n), n)
            if chain_of(n):
                chains.setdefault(chain_of(n), n)
        id_hits[t] = {}
        for e, rows_e in evals.items():
            if e in CHAIN_SETS:
                id_hits[t][e] = {n: chains[CHAIN_SETS[e](n)] for n, _ in rows_e if CHAIN_SETS[e](n) in chains}
            else:
                id_hits[t][e] = {n: keys[key(n)] for n, _ in rows_e if key(n) in keys}

    # Identity overlap.
    unique, where = [], {}
    for e, rows in evals.items():
        for n, s in rows:
            if s not in where:
                where[s] = len(unique)
                unique.append(s)
    owners: list[list[tuple[str, str]]] = [[] for _ in unique]
    for e, rows in evals.items():
        for n, s in rows:
            owners[where[s]].append((e, n))
    EVAL_SEQS[:] = unique
    AUTOMATON, n_blocks = build(unique)
    clock["automaton"] = time.time()

    rng = random.Random(0)
    train_unique, tasks = {}, []
    offset = 0
    for t in TRAINING:
        seqs = sorted({s for _, s in training[t]})
        if args.sample < 1:
            seqs = sorted(rng.sample(seqs, max(1, round(len(seqs) * args.sample))))
        train_unique[t] = (offset, seqs)
        for i in range(0, len(seqs), 500):
            tasks.append((offset + i, seqs[i:i + 500]))
        offset += len(seqs)
    flat = [s for t in TRAINING for s in train_unique[t][1]]
    seq_names = {}
    for t in TRAINING:
        for n, s in training[t]:
            seq_names.setdefault((t, s), []).append(n)

    identity_hits = {t: {e: {} for e in evals} for t in TRAINING}
    every = open(args.out / "identity95-pairs-all.tsv", "w")
    every.write("training_set\tevaluation_set\tevaluation_id\tevaluation_length\ttraining_id\ttraining_length\tidentity\n")
    stats = {"candidates": 0, "aligned": 0, "residues": 0}
    with mp.get_context("fork").Pool(args.workers) as pool:
        for done, (hits, cand, aligned, residues) in enumerate(pool.imap_unordered(scan, tasks, chunksize=1), 1):
            stats["candidates"] += cand
            stats["aligned"] += aligned
            stats["residues"] += residues
            for j, u, value in hits:
                t = next(t for t in TRAINING if train_unique[t][0] <= j < train_unique[t][0] + len(train_unique[t][1]))
                for e, n in owners[u]:
                    for m in seq_names[t, flat[j]]:
                        every.write(f"{t}\t{e}\t{n}\t{len(unique[u])}\t{m}\t{len(flat[j])}\t{value:.6f}\n")
                    best = identity_hits[t][e].get(n)
                    if best is None or value > best[1]:
                        identity_hits[t][e][n] = (seq_names[t, flat[j]][0], value)
            if done % 50 == 0:
                (args.out / "progress.json").write_text(json.dumps(dict(tasks_done=done, tasks=len(tasks),
                                                                        elapsed=time.time() - clock["start"], **stats)))
    every.close()
    clock["scanned"] = time.time()

    def cell(ids: dict, ident: dict, e: str):
        either = sorted(set(ids) | set(ident))
        return {"total": len(evals[e]), "id": len(ids), "identity95": len(ident), "either": len(either),
                "members": either if e not in TARGET_SETS else f"{e}: see members-large.tsv",
                "identity95_matches": {n: [m, round(v, 4)] for n, (m, v) in sorted(ident.items())}
                if e not in TARGET_SETS else None}

    table = {}
    with open(args.out / "members-large.tsv", "w") as ted, open(args.out / "identity95-pairs.tsv", "w") as pairs:
        ted.write("training_set\tevaluation_set\ttarget\tid_match\tidentity95_match\tidentity\n")
        pairs.write("training_set\tevaluation_set\tevaluation_id\ttraining_id\tidentity\n")
        sets = {t: (id_hits[t], identity_hits[t]) for t in TRAINING}
        for u, parts in UNIONS.items():
            if not all(p in TRAINING for p in parts):
                continue
            ids = {e: {k: v for p in parts for k, v in id_hits[p][e].items()} for e in evals}
            ident = {e: {} for e in evals}
            for p in parts:
                for e in evals:
                    for n, (m, v) in identity_hits[p][e].items():
                        if n not in ident[e] or v > ident[e][n][1]:
                            ident[e][n] = (m, v)
            sets[u] = (ids, ident)
        for t, (ids, ident) in sets.items():
            table[t] = {e: cell(ids[e], ident[e], e) for e in evals}
            for e in evals:
                for n, (m, v) in sorted(ident[e].items()):
                    pairs.write(f"{t}\t{e}\t{n}\t{m}\t{v:.6f}\n")
            for e in [e for e in TARGET_SETS if e in evals]:
                for n in sorted(set(ids[e]) | set(ident[e])):
                    m = ident[e].get(n)
                    ted.write(f"{t}\t{e}\t{n}\t{ids[e].get(n, '')}\t{m[0] if m else ''}\t{f'{m[1]:.6f}' if m else ''}\n")

    summary = {
        "measure": "same identifier (SCOPe sid, CATH domain ID, or UniProt accession; AFDB entries and TED domains by "
                   "their AFDB entry's accession; a PDB-chain entry by a training domain of the same chain), or Edlib global (NW) exact matches / alignment columns >= 0.95",
        "pool_fasta": str(args.pool), "sample_fraction": args.sample, "ted_limit": args.ted_limit or None, "workers": args.workers,
        "training_entries": {t: len(rows) for t, rows in training.items()},
        "training_identifiers_only": {t: len(v) for t, v in id_only.items()},
        "training_unique_sequences_scanned": {t: len(train_unique[t][1]) for t in TRAINING},
        "evaluation_entries": {e: len(rows) for e, rows in evals.items()},
        "evaluation_unique_sequences": len(unique), "automaton_blocks": n_blocks, **stats,
        "seconds": {"load": clock["loaded"] - clock["start"], "automaton": clock["automaton"] - clock["loaded"],
                    "scan": clock["scanned"] - clock["automaton"], "total": time.time() - clock["start"]},
        "table": table}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for t, row in table.items():
        print(t, {e: (c["id"], c["identity95"], c["either"]) for e, c in row.items()}, flush=True)
    print(json.dumps(summary["seconds"]), flush=True)


if __name__ == "__main__":
    main()
