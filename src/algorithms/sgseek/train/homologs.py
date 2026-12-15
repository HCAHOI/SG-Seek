#!/usr/bin/env python3
"""Remote homologues without structure labels: pairs in a Foldseek database supported by sequence evidence (the sequence bypass
scan, then BLOSUM62 alignment, E below --evalue) refined structurally from the free start, and their TM-align rows.

    python -m algorithms.sgseek.train.homologs mine  --db <prefix> --library <libsgseek.so> --work <dir> (--query-names FILE | --queries N)
                            [--evalue 1e-3] [--max-seqs 2000] [--cut 30] [--seed 0]
    python -m algorithms.sgseek.train.homologs split --db <prefix> --work <dir> [--seed 0]
    python -m algorithms.sgseek.train.homologs label --db <prefix> --foldseek <bin> --work <dir> [--queries-from FILE] [--threads 30]

mine writes pairs.npz (q, t keys, E-value, the sequence alignment's min-TM, the free start's refined tmq / tmr) and prints
counts by the refined min-TM band. split divides the queries with a mined pair in halves (--seed's permutation of
their keys; the recorded encoder's split had no recorded seed, 0 is this one's): train-queries.txt, the first half's
names, and measure-queries.txt, the rest. label runs TM-align on the mined pairs (those of --queries-from's queries
when given) and keeps the rows whose two chains have MIN_LENGTH residues or more: homolog-pairs-<tag>.tsv in
train.pairs.COLUMNS, <tag> the --queries-from file's stem (all without it).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

MIN_LENGTH = 80   # as learned_letters.MIN_LENGTH: the training readers skip pairs with a shorter chain


def csr(pairs):
    from collections import defaultdict
    by = defaultdict(list)
    for q, t in pairs:
        by[int(q)].append(int(t))
    qs = sorted(by)
    order = [(q, t) for q in qs for t in sorted(by[q])]
    return (np.array(qs, np.int64), np.r_[0, np.cumsum([len(by[q]) for q in qs])].astype(np.int64),
            np.array([t for _, t in order], np.int64), order)


def mine(a) -> int:
    from algorithms.sgseek.index import scan_cluster
    from algorithms.sgseek import engine, sequence_bypass as sb
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    tokens = work / "tokens"
    if not (tokens / "build.json").exists():
        sb.make_tokens(a.library, a.db, str(tokens))
    keys, offsets, letters = sb.read_sequences(a.db)
    names = {}
    for line in open(a.db + ".lookup"):
        k, n = line.split("\t")[:2]
        names[n] = int(k)
    if a.query_names:
        want = [names[n.strip()] for n in Path(a.query_names).read_text().split() if n.strip() in names]
    else:
        want = np.random.default_rng(a.seed).choice(keys, a.queries, replace=False).tolist()
    pos = {int(k): i for i, k in enumerate(keys.tolist())}
    sel = [pos[k] for k in want]
    qoff = np.r_[0, np.cumsum([offsets[i + 1] - offsets[i] for i in sel])].astype(np.int64)
    qlet = np.concatenate([letters[offsets[i]:offsets[i + 1]] for i in sel])
    counts, entries, _scores, sec = engine.aa_scan(a.library, str(tokens), qlet, qoff, a.max_seqs, a.cut)
    tkeys = np.load(tokens / "keys.npy")
    pairs = {(int(want[i]), int(tkeys[e])) for i in range(len(want)) for e in entries[i, :counts[i]].tolist()
             if int(tkeys[e]) != int(want[i])}
    qs, offs, ts, order = csr(pairs)
    print(f"NOTE queries {len(want)}, scan pairs {len(order)} ({sec})", flush=True)
    rows, _, _, _ = engine.seq_align(a.library, a.db, a.db, qs, offs, ts, runs=False, tmcover=0.0)
    ev = {(int(r["q"]), int(r["t"])): (float(r["evalue"]), min(float(r["qtm"]), float(r["ttm"]))) for r in rows}
    keep = [(q, t) for q, t in order if ev.get((q, t), (np.inf, 0))[0] < a.evalue]
    qs, offs, ts, order = csr(keep)
    print(f"NOTE E < {a.evalue}: {len(order)} pairs over {len(qs)} queries", flush=True)
    with engine.Session(a.library, scan_cluster.session_options(a.db) + ["--keep-arena"]) as session:
        free = session.align_free(qs, offs, ts)
    ref = {(int(q), int(t)): (x, y) for q, t, x, y in zip(free["q"], free["t"], free["tmq"], free["tmr"])}
    q = np.array([p[0] for p in order]); t = np.array([p[1] for p in order])
    e = np.array([ev[p][0] for p in order]); stm = np.array([ev[p][1] for p in order])
    tmq = np.array([ref.get(p, (0, 0))[0] for p in order]); tmr = np.array([ref.get(p, (0, 0))[1] for p in order])
    np.savez(work / "pairs.npz", q=q, t=t, evalue=e, seq_mintm=stm, tmq=tmq, tmr=tmr)
    mt = np.minimum(tmq, tmr)
    for lo, hi in ((0, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.7), (0.7, 1.01)):
        print(f"RESULT refined min-TM {lo}-{hi}: {int(((mt >= lo) & (mt < hi)).sum())} pairs", flush=True)
    print("DONE", flush=True)
    return 0


def split(a) -> int:
    work = Path(a.work)
    names = {}
    for line in open(a.db + ".lookup"):
        k, n = line.split("\t")[:2]
        names[int(k)] = n
    queries = np.unique(np.load(work / "pairs.npz")["q"])
    queries = queries[np.random.default_rng(a.seed).permutation(len(queries))]
    half = (len(queries) + 1) // 2
    (work / "train-queries.txt").write_text("".join(f"{names[int(k)]}\n" for k in np.sort(queries[:half])))
    (work / "measure-queries.txt").write_text("".join(f"{names[int(k)]}\n" for k in np.sort(queries[half:])))
    print(f"RESULT queries {len(queries)}: {half} train-queries.txt, {len(queries) - half} measure-queries.txt", flush=True)
    return 0


def label(a) -> int:
    """TM-align (Foldseek's tmalign module, as train.collect labels) of the mined pairs, optionally those of the
    query names in --queries-from, rows with both chains of MIN_LENGTH or more."""
    import subprocess
    from algorithms.sgseek.train import pairs as repr_data
    work = Path(a.work)
    z = np.load(work / "pairs.npz")
    q, t = z["q"], z["t"]
    if a.queries_from:
        names = {}
        for line in open(a.db + ".lookup"):
            k, n = line.split("\t")[:2]
            names[n] = int(k)
        keep = {names[n.strip()] for n in Path(a.queries_from).read_text().split() if n.strip() in names}
        m = np.isin(q, list(keep))
        q, t = q[m], t[m]
    tag = Path(a.queries_from).stem if a.queries_from else "all"
    lw = work / f"tm-{tag}"
    lw.mkdir(exist_ok=True)
    order = np.lexsort((t, q))
    with open(lw / "pairs.tsv", "w") as f:
        f.writelines(f"{x}\t{y}\t0\t0\n" for x, y in zip(q[order].tolist(), t[order].tolist()))
    run = lambda *x: subprocess.run([a.foldseek, *map(str, x), "-v", "1"], check=True)  # noqa: E731
    run("tsv2db", lw / "pairs.tsv", lw / "pref", "--output-dbtype", "7")
    run("tmalign", a.db, a.db, lw / "pref", lw / "aln", "-a", "--threads", a.threads)
    run("convertalis", a.db, a.db, lw / "aln", lw / "aln.tsv", "--format-output", repr_data.COLUMNS,
        "--threads", a.threads)
    rows = kept = 0
    with open(lw / "aln.tsv") as f, open(work / f"homolog-pairs-{tag}.tsv", "w") as g:
        for line in f:
            r = line.split("\t", 8)
            rows += 1
            if min(int(r[4]), int(r[7])) >= MIN_LENGTH:
                g.write(line)
                kept += 1
    print(f"RESULT labelled {len(q)} pairs, {rows} rows, {kept} with both chains >= {MIN_LENGTH} in "
          f"{work / f'homolog-pairs-{tag}.tsv'}", flush=True)
    print("DONE", flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--db", required=True); m.add_argument("--library", required=True); m.add_argument("--work", required=True)
    m.add_argument("--query-names"); m.add_argument("--queries", type=int, default=1000); m.add_argument("--seed", type=int, default=0)
    m.add_argument("--evalue", type=float, default=1e-3); m.add_argument("--max-seqs", type=int, default=2000)
    m.add_argument("--cut", type=int, default=30)
    sp = sub.add_parser("split")
    sp.add_argument("--db", required=True); sp.add_argument("--work", required=True)
    sp.add_argument("--seed", type=int, default=0)
    lb = sub.add_parser("label")
    lb.add_argument("--db", required=True); lb.add_argument("--foldseek", required=True); lb.add_argument("--work", required=True)
    lb.add_argument("--queries-from"); lb.add_argument("--threads", type=int, default=os.cpu_count())
    a = p.parse_args(argv)
    return {"mine": mine, "split": split, "label": label}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
