#!/usr/bin/env python3
"""The trunk's training pairs and hard negatives from an exhaustive search of the clean pool.

    python -m algorithms.sgseek.train.collect pairs     --data <dir> --library <libsgseek.so> [--queries 1000]
                                                         [--seed 20261017] [--screen 0.3] [--chunk 64] [--pack 64]
                                                         [--profile 10] [--tm-cores LIST] [--tm-threads N]
    python -m algorithms.sgseek.train.collect exact     --data <dir> [--threads 8]
    python -m algorithms.sgseek.train.collect negatives --data <dir> [--per-query 32]

<dir> holds pool-clean (train.pairs refill); every output is written there.
pairs: --seed's random draw of --queries pool entries, each against every other pool entry. Each chunk of queries is
screened on the GPU by the engine's free-start refinement (--pack queries a pairset, a launch per query); every screened
pair's two TM-scores are kept (screen-<chunk>.npz: q, t, tmq, tmr). The pairs whose screen min-TM reaches --screen are
labelled by Foldseek's tmalign module on the CPU (on --tm-cores when given), overlapped with the next chunk's screen;
every survivor's TM-scores are kept (labels-<chunk>.npz: q, t, qtm, ttm) and the rows at min-TM >= 0.3 make
pairs-exhaustive.tsv (train.pairs.COLUMNS). The first --profile queries run as a chunk of their own and the projected
total is printed before the rest. Resumable: a chunk whose files exist is skipped.
exact: Foldseek's qtmscore / ttmscore come from its approximate path; each row of pairs-exhaustive.tsv is rescored by
the exact TM-score at the row's own alignment and superposition (u, t move the target onto the query). The two scores
replace columns 11-12 (pairs-exact.tsv); its rows at min-TM >= 0.4 are pairs-train.tsv.
negatives: each query's screened pairs that are not partners (TM-align's min-TM below 0.3 where the pair was
labelled, the screen's min-TM below 0.3 otherwise), the --per-query first by the screen's min-TM, as
hard-negatives.tsv: query, target, rank among the query's screened pairs, the screen's min-TM, the min-TM the pair was
judged by, 1 if labelled by TM-align else 0.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from algorithms.sgseek.train.pairs import COLUMNS, FOLDSEEK

KEEP = 0.3    # a training pair's floor on TM-align's min-TM (pairs-exhaustive.tsv), and a negative's ceiling
TRAIN = 0.4   # pairs-train.tsv's floor on the exact min-TM
CIGAR = re.compile(r"(\d+)([MID])")
CAS: dict[str, np.ndarray] = {}


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def keys_by_name(pool: str) -> dict[str, int]:
    from algorithms.sgseek.index import alphabet_eval as ae
    return {v: k for k, v in ae.read_lookup(pool + ".lookup").items()}


def session_argv(pool: str, pack: int) -> list[str]:
    """The build's session for exhaustive lists: --pack queries a pairset (0: the derived pairset), each launch one
    query's pairs (--launch-per-query) when packed."""
    from algorithms.sgseek.index import scan_cluster
    argv = scan_cluster.session_options(pool) + ["--keep-arena"]
    if pack:
        argv = [x if not x.startswith("--dev-queries-per-portion") else f"--dev-queries-per-portion={pack}"
                for x in argv] + ["--launch-per-query"]
    return argv


def label(a, pool: str, data: Path, c: int, pairs: np.ndarray, names: dict[str, int]) -> dict:
    """TM-align of the chunk's survivors: rows at min-TM >= KEEP to pairs-<c>.tsv, every survivor's two TM-scores to
    labels-<c>.npz."""
    work = data / f"tm-{c}"
    work.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    with open(work / "pairs.tsv", "w") as f:
        f.writelines(f"{q}\t{t}\t0\t0\n" for q, t in pairs[order].tolist())
    pin = ["taskset", "-c", a.tm_cores, "nice", "-n", "5"] if a.tm_cores else []
    run = lambda *x: subprocess.run([*pin, a.foldseek, *map(str, x), "-v", "1"], check=True)  # noqa: E731
    run("tsv2db", work / "pairs.tsv", work / "pref", "--output-dbtype", "7")
    run("tmalign", pool, pool, work / "pref", work / "aln", "-a", "--threads", a.tm_threads)
    run("convertalis", pool, pool, work / "aln", work / "aln.tsv", "--format-output", COLUMNS, "--threads", a.tm_threads)
    q, t, qtm, ttm, kept = [], [], [], [], []
    with open(work / "aln.tsv") as f:
        for line in f:
            r = line.split("\t", 12)
            x, y = float(r[10]), float(r[11])
            q.append(names[r[0]])
            t.append(names[r[1]])
            qtm.append(x)
            ttm.append(y)
            if r[0] != r[1] and min(x, y) >= KEEP:
                kept.append(line)
    np.savez(data / f"labels-{c}.npz", q=np.array(q, np.int64), t=np.array(t, np.int64),
             qtm=np.array(qtm, np.float32), ttm=np.array(ttm, np.float32))
    with open(data / f"pairs-{c}.tsv", "w") as g:
        g.writelines(kept)
    subprocess.run(["rm", "-rf", str(work)], check=True)
    m = np.minimum(np.array(qtm), np.array(ttm))
    return {"labelled": len(q), "kept": len(kept), "ge0.4": int((m >= 0.4).sum()), "ge0.5": int((m >= 0.5).sum()),
            "ge0.7": int((m >= 0.7).sum()), "seconds": time.perf_counter() - t0}


def pairs(a) -> int:
    from algorithms.sgseek import engine
    data = Path(a.data)
    pool = str(data / "pool-clean")
    keys = np.sort(np.loadtxt(pool + "_ca.index", dtype=np.int64, usecols=0))
    names = keys_by_name(pool)
    qrows = np.sort(np.random.default_rng(a.seed).choice(len(keys), a.queries, replace=False))
    np.save(data / "queries.npy", keys[qrows])
    (data / "collect.json").write_text(json.dumps({"pool": pool, "entries": len(keys), "queries": a.queries,
                                                   "seed": a.seed, "screen": a.screen, "keep": KEEP,
                                                   "pack": a.pack, "chunk": a.chunk}, indent=1) + "\n")
    chunks = [qrows[:a.profile]] + [qrows[i:i + a.chunk] for i in range(a.profile, len(qrows), a.chunk)]
    log(f"{a.queries} queries (seed {a.seed}) x {len(keys)} entries in {len(chunks)} chunks")
    totals = {"screened": 0, "passed": 0, "labelled": 0, "kept": 0, "ge0.4": 0, "ge0.5": 0, "ge0.7": 0}
    began = time.perf_counter()
    labelling: threading.Thread | None = None
    failure: list[BaseException] = []
    done = {}

    def labels_of(c, survivors):
        try:
            done[c] = label(a, pool, data, c, survivors, names)
        except BaseException as e:   # surfaced on the main thread
            failure.append(e)

    with engine.Session(a.library, session_argv(pool, a.pack)) as session:
        for c, rows_q in enumerate(chunks):
            if (data / f"pairs-{c}.tsv").is_file() and (data / f"screen-{c}.npz").is_file():
                log(f"chunk {c} done earlier")
                continue
            t0 = time.perf_counter()
            if (data / f"screen-{c}.npz").is_file():
                z = np.load(data / f"screen-{c}.npz")
                q, t, tmq, tmr = z["q"], z["t"], z["tmq"], z["tmr"]
            else:
                rows = session.align_free(*engine.csr({int(keys[r]): np.delete(keys, r).tolist() for r in rows_q}))
                q, t = rows["q"].astype(np.int64), rows["t"].astype(np.int64)
                tmq, tmr = rows["tmq"].astype(np.float32), rows["tmr"].astype(np.float32)
                np.savez(data / f"screen-{c}.npz", q=q.astype(np.int32), t=t.astype(np.int32), tmq=tmq, tmr=tmr)
            screen_s = time.perf_counter() - t0
            passed = np.minimum(tmq, tmr) >= a.screen
            n_pairs = len(rows_q) * (len(keys) - 1)
            totals["screened"] += n_pairs
            totals["passed"] += int(passed.sum())
            if labelling is not None:
                labelling.join()
            if failure:
                raise failure[0]
            labelling = threading.Thread(target=labels_of, args=(c, np.stack((q[passed], t[passed]), 1)))
            labelling.start()
            print(f"RESULT chunk={c} queries={len(rows_q)} screened={n_pairs} rows={len(q)} passed={int(passed.sum())} "
                  f"screen_s={screen_s:.1f} pairs_per_s={n_pairs / max(screen_s, 1e-9):.0f}", flush=True)
            if c == 0:
                labelling.join()
                if failure:
                    raise failure[0]
                lab = done[0]
                per_query = screen_s / len(rows_q)
                print(f"PROJECTED from the first {len(rows_q)} queries: screen {screen_s:.1f} s ({per_query:.1f} s a "
                      f"query), TM-align {lab['seconds']:.1f} s on {a.tm_threads} threads (overlapped); "
                      f"{a.queries} queries ~{per_query * a.queries / 3600:.2f} h", flush=True)
        if labelling is not None:
            labelling.join()
        if failure:
            raise failure[0]
    for c in range(len(chunks)):
        lab = done.get(c)
        if lab is None:   # a chunk done in an earlier run: its counts from its files
            z = np.load(data / f"labels-{c}.npz")
            m = np.minimum(z["qtm"], z["ttm"])
            lab = {"labelled": len(m), "kept": sum(1 for _ in open(data / f"pairs-{c}.tsv")),
                   "ge0.4": int((m >= 0.4).sum()), "ge0.5": int((m >= 0.5).sum()), "ge0.7": int((m >= 0.7).sum())}
        for k in ("labelled", "kept", "ge0.4", "ge0.5", "ge0.7"):
            totals[k] += lab[k]
    with open(data / "pairs-exhaustive.tsv", "w") as g:
        for c in range(len(chunks)):
            with open(data / f"pairs-{c}.tsv") as f:
                for line in f:
                    g.write(line)
    print(f"RESULT collect queries={a.queries} seed={a.seed} screened={totals['screened']} passed={totals['passed']} "
          f"labelled={totals['labelled']} kept_ge0.3={totals['kept']} ge0.4={totals['ge0.4']} ge0.5={totals['ge0.5']} "
          f"ge0.7={totals['ge0.7']} wall_h={(time.perf_counter() - began) / 3600:.2f}", flush=True)
    print("COLLECT-DONE", flush=True)
    return 0


def d0(length: int) -> float:
    return max(1.24 * np.cbrt(length - 15) - 1.8, 0.5) if length > 21 else 0.5


def exact_line(line: str) -> str:
    """The row with its qtmscore / ttmscore replaced by the exact TM-scores at its own alignment and superposition."""
    f = line.rstrip("\n").split("\t")
    q, t = CAS.get(f[0]), CAS.get(f[1])
    if q is None or t is None:
        tmq = tmt = np.nan
    else:
        qi, ti, parts = int(f[2]) - 1, int(f[5]) - 1, []
        for n, op in CIGAR.findall(f[8]):
            n = int(n)
            if op == "M":
                parts.append(np.stack((np.arange(qi, qi + n), np.arange(ti, ti + n)), 1))
                qi, ti = qi + n, ti + n
            elif op == "I":
                qi += n
            else:
                ti += n
        p = np.concatenate(parts) if parts else np.zeros((0, 2), np.int64)
        p = p[(p[:, 0] < len(q)) & (p[:, 1] < len(t))]
        u = np.array(f[14].split(","), float).reshape(3, 3)
        tr = np.array(f[15].split(","), float)
        d2 = ((t[p[:, 1]] @ u.T + tr - q[p[:, 0]]) ** 2).sum(1)
        tmq = float((1 / (1 + d2 / d0(len(q)) ** 2)).sum() / len(q))
        tmt = float((1 / (1 + d2 / d0(len(t)) ** 2)).sum() / len(t))
    f[10], f[11] = f"{tmq:.4f}", f"{tmt:.4f}"
    return "\t".join(f) + "\n"


def exact(a) -> int:
    from algorithms.sgseek.index import alphabet_eval as ae
    data = Path(a.data)
    t0 = time.perf_counter()
    for _k, name, ca, _ss in ae.read_structures(str(data / "pool-clean"), fast=True):
        CAS[name] = ca
    log(f"{len(CAS)} structures read in {time.perf_counter() - t0:.0f} s")
    rows = kept = 0
    with open(data / "pairs-exhaustive.tsv") as f, open(data / "pairs-exact.tsv", "w") as g, \
            open(data / "pairs-train.tsv", "w") as h, Pool(a.threads) as pool:
        while block := f.readlines(1 << 28):
            for line in pool.imap(exact_line, block, chunksize=2000):
                g.write(line)
                r = line.split("\t", 12)
                if min(float(r[10]), float(r[11])) >= TRAIN:
                    h.write(line)
                    kept += 1
            rows += len(block)
            log(f"{rows} rows, {kept} at exact min-TM >= {TRAIN}")
    print(f"RESULT exact rows={rows} train={kept} seconds={time.perf_counter() - t0:.0f}", flush=True)
    return 0


def chunk_negatives(screen: Path, labels: Path, per_query: int):
    """One chunk's negatives: (q, t, rank, screen min-TM, judged min-TM, labelled) arrays, each query's first
    per_query non-partners in the screen's order (ties by target key)."""
    z = np.load(screen)
    q, t = z["q"].astype(np.int64), z["t"].astype(np.int64)
    s = np.minimum(z["tmq"], z["tmr"]).astype(np.float32)
    lab = np.load(labels)
    lk = (lab["q"].astype(np.int64) << 32) | lab["t"].astype(np.int64)
    lo = np.argsort(lk)
    lk, lm = lk[lo], np.minimum(lab["qtm"], lab["ttm"])[lo]
    k = (q << 32) | t
    at = np.clip(np.searchsorted(lk, k), 0, max(0, len(lk) - 1))
    labelled = (lk[at] == k) if len(lk) else np.zeros(len(k), bool)
    judged = np.where(labelled, lm[at] if len(lk) else s, s)
    order = np.lexsort((t, -s, q))
    q, t, s, judged, labelled = q[order], t[order], s[order], judged[order], labelled[order]
    rank = np.arange(len(q)) - np.searchsorted(q, q)
    neg = (judged < KEEP) & (q != t)
    q, t, s, judged, labelled, rank = q[neg], t[neg], s[neg], judged[neg], labelled[neg], rank[neg]
    keep = np.arange(len(q)) - np.searchsorted(q, q) < per_query
    return q[keep], t[keep], rank[keep], s[keep], judged[keep], labelled[keep]


def negatives(a) -> int:
    from algorithms.sgseek.index import alphabet_eval as ae
    data = Path(a.data)
    names = ae.read_lookup(str(data / "pool-clean.lookup"))
    chunks = sorted(int(re.fullmatch(r"screen-(\d+)\.npz", f.name).group(1)) for f in data.glob("screen-*.npz"))
    written = from_labels = queries = 0
    with open(data / "hard-negatives.tsv", "w") as g:
        for c in chunks:
            if not (data / f"labels-{c}.npz").is_file():
                raise SystemExit(f"chunk {c}: no labels-{c}.npz")
            q, t, rank, s, judged, labelled = chunk_negatives(data / f"screen-{c}.npz", data / f"labels-{c}.npz",
                                                              a.per_query)
            g.writelines(f"{names[x]}\t{names[y]}\t{r}\t{u:.4f}\t{v:.4f}\t{int(w)}\n"
                         for x, y, r, u, v, w in zip(q.tolist(), t.tolist(), rank.tolist(), s.tolist(),
                                                     judged.tolist(), labelled.tolist()))
            written += len(q)
            from_labels += int(labelled.sum())
            queries += len(np.unique(q))
    print(f"RESULT negatives={written} queries={queries} per_query={a.per_query} labelled={from_labels} "
          f"screen_only={written - from_labels}", flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("pairs")
    c.add_argument("--data", required=True)
    c.add_argument("--library", required=True)
    c.add_argument("--foldseek", default=FOLDSEEK)
    c.add_argument("--queries", type=int, default=1000)
    c.add_argument("--seed", type=int, default=20261017)
    c.add_argument("--screen", type=float, default=0.3)
    c.add_argument("--chunk", type=int, default=64)
    c.add_argument("--pack", type=int, default=64)
    c.add_argument("--profile", type=int, default=10)
    c.add_argument("--tm-cores", help="CPU list TM-align is pinned to (taskset -c), apart from the screen's")
    c.add_argument("--tm-threads", default=str(os.cpu_count()))
    e = sub.add_parser("exact")
    e.add_argument("--data", required=True)
    e.add_argument("--threads", type=int, default=os.cpu_count())
    n = sub.add_parser("negatives")
    n.add_argument("--data", required=True)
    n.add_argument("--per-query", type=int, default=32)
    a = p.parse_args(argv)
    return {"pairs": pairs, "exact": exact, "negatives": negatives}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
