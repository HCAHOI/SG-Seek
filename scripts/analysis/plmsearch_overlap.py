"""Overlap of PLMSearch's SS-predictor training proteins (train.py defaults: train/scope40_train, train/caths40 in its
data package) with our SCOP140 and CATH evaluation sets, by the definition of our own encoder's training-overlap report
(as for SG-Seek's training pool): same ID, or Edlib global (NW) exact matches / alignment columns >= 0.95.

Exhaustive: identity >= 0.95 allows at most floor(0.05/0.95 * shorter length) edit columns, so splitting the shorter
sequence into edits+1 disjoint blocks leaves one block exact in the other (pigeonhole); every candidate pair passing
the length bound and sharing that block is aligned with Edlib. IDs: SCOP140 queries and the training set are SCOPe
domains (sid); a SCOP140 target is a PDB chain, matched to a training domain of the same PDB chain. CATH: domain IDs.

    python plmsearch_overlap.py      (writes plm-train-overlap/summary.json under the baselines path)
"""
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import multiprocessing as mp

import edlib
import numpy as np

from benchmark import analysis as t
from benchmark.config import path  # noqa: E402

R, W = t.R, t.W
TRAIN = path("plmsearch") / "mnt/data/lw/plmsearch_new/plmsearch_data/train"   # install/plmsearch.sh extracts it
Q = path("grid") / "analysis" / "representations" / "inputs"
P = path("data") / "processed"
OUT = R / "plm-train-overlap"
K = 8


def read_fasta(path):
    out, name, cur = [], None, []
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith(">"):
            if name is not None:
                out.append((name, "".join(cur).upper()))
            name, cur = line[1:], []
        else:
            cur.append(line.strip())
    if name is not None:
        out.append((name, "".join(cur).upper()))
    return out


def ours(ds, side):
    root = Q / f"{ds}-{side}"
    ids = [x.decode() if isinstance(x, bytes) else str(x) for x in np.load(root / "ids.npy")]
    off = np.load(root / "offsets.npy")
    aa = np.load(root / "aa-ascii.npy", mmap_mode="r")
    return [(n, aa[off[i]:off[i + 1]].tobytes().decode().upper()) for i, n in enumerate(ids)]


TRAIN_SEQS = []
KMERS = defaultdict(list)
SHORT = []


def load_index(seqs):
    TRAIN_SEQS[:] = seqs
    KMERS.clear()
    for j, s in enumerate(seqs):
        for km in {s[p:p + K] for p in range(len(s) - K + 1)}:
            KMERS[km].append(j)
    SHORT[:] = [j for j, u in enumerate(seqs) if len(u) < 4 * K]


def candidates(s):
    """Every training sequence that can be >= 95% identical to s: when both have >= 4K residues, the shorter one's
    exact block (see module docstring) is >= K long, so they share a K-mer; shorter ones are all checked."""
    if len(s) < 4 * K:
        return range(len(TRAIN_SEQS))
    found = set(SHORT)
    for p in range(len(s) - K + 1):
        found.update(KMERS.get(s[p:p + K], ()))
    return found


def identity(a, b):
    ops = re.findall(r"(\d+)([=XID])", edlib.align(a, b, mode="NW", task="path")["cigar"] or "")
    cols = sum(int(n) for n, _ in ops)
    return sum(int(n) for n, op in ops if op == "=") / cols if cols else 0.0


def best_match(s):
    best = None
    for j in candidates(s):
        u = TRAIN_SEQS[j]
        lo, hi = sorted((len(s), len(u)))
        if lo < 0.95 * hi:
            continue
        x = identity(s, u)
        if x >= 0.95 and (best is None or x > best[1]):
            best = (j, x)
    return best


def identity95(evals, train):
    load_index([s for _, s in train])
    with mp.get_context("fork").Pool(len(os.sched_getaffinity(0))) as pool:  # the CPUs this process may use
        found = pool.map(best_match, [s for _, s in evals], chunksize=16)
    return {n: (train[b[0]][0][:60], round(b[1], 4)) for (n, _), b in zip(evals, found) if b}


def main():
    OUT.mkdir(exist_ok=True)
    res = {"definition": "same ID, or Edlib NW exact matches / alignment columns >= 0.95 (the paper's overlap rule)",
           "training": {}}
    scope = read_fasta(TRAIN / "scope40_train/protein.fasta")
    cath = read_fasta(TRAIN / "caths40/protein.fasta")
    res["training"] = {"scope40_train": len(scope), "caths40": len(cath),
                       "scope40_train_headers": [h for h, _ in scope[:3]], "caths40_headers": [h for h, _ in cath[:3]]}
    print(res["training"], flush=True)
    sid = re.compile(r"\b(d[0-9][a-z0-9]{3}[a-z0-9._][a-z0-9_])\b")
    cdom = re.compile(r"\b([0-9][a-z0-9]{3}[A-Za-z0-9][0-9]{2})\b")
    scope_ids = {}
    scope_sccs = {}
    for h, _ in scope:
        m = sid.search(h)
        if m:
            scope_ids[m.group(1)] = h
            c = re.search(r"\b([a-l]\.\d+\.\d+\.\d+)\b", h)
            if c:
                scope_sccs[m.group(1)] = c.group(1)
    cath_ids = {}
    for h, _ in cath:
        m = cdom.search(h)
        if m:
            cath_ids[m.group(1)] = h
    res["training"]["parsed_ids"] = {"scope": len(scope_ids), "scope_with_sccs": len(scope_sccs), "cath": len(cath_ids)}
    print(res["training"]["parsed_ids"], flush=True)

    sets = {}
    for ds, train, ids in (("scop140", scope, scope_ids), ("cath34k", cath, cath_ids)):
        chains = {(k[1:5] + k[5].upper()) for k in ids} if ds == "scop140" else set()
        for side in ("queries", "targets"):
            ev = ours(ds, side)
            if ds == "scop140" and side == "targets":
                idhit = {n for n, _ in ev if n in chains}
            else:
                idhit = {n for n, _ in ev if n in ids}
            ihit = identity95(ev, train)
            sets[f"{ds}-{side}"] = dict(entries=len(ev), id_overlap=len(idhit), identity95_overlap=len(ihit),
                                        either=len(idhit | set(ihit)), id_examples=sorted(idhit)[:10],
                                        identity95_examples={k: v for k, v in list(ihit.items())[:10]},
                                        members=sorted(idhit | set(ihit)))
            print(ds, side, {k: v for k, v in sets[f"{ds}-{side}"].items() if k != "members"}, flush=True)
    res["sets"] = sets
    if scope_sccs:
        lst = [l.split() for l in open(P / "scop140/evaluation/scope_140_targets.list")]
        sf = {".".join(x[1].split(".")[:3]) for x in lst}
        fam = {x[1] for x in lst}
        train_sf = {".".join(c.split(".")[:3]) for c in scope_sccs.values()}
        train_fam = set(scope_sccs.values())
        res["scop140_query_classes_in_training"] = dict(superfamilies=len(sf), superfamilies_in_training=len(sf & train_sf),
                                                        families=len(fam), families_in_training=len(fam & train_fam))
        print(res["scop140_query_classes_in_training"], flush=True)
    t.save(OUT / "summary.json", res)


if __name__ == "__main__":
    with t.exclusive():
        main()
