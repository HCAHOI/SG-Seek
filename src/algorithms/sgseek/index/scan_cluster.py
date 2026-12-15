#!/usr/bin/env python3
"""Cluster structures using word candidates and structural alignment."""

from __future__ import annotations

import contextlib
import json
import sys
import time
from itertools import chain
from pathlib import Path

import numpy as np

from algorithms.sgseek.index import afdb_cluster_db  # noqa: E402
from algorithms.sgseek.index import scan_mates  # noqa: E402
from algorithms.sgseek.index import alphabet_eval as ae  # noqa: E402
from algorithms.sgseek import engine  # noqa: E402

# the build's session: the coarse alignment's parameters, the search's line with no E-value cut (every listed pair
# kept)
FOLDSEEK_ARGS = ["-s", "9.5", "-e", "1e10", "--max-seqs", "2000", "--alignment-type", "2", "--alignment-mode", "1",
                 "--gpu", "1", "--prefilter-mode", "1", "--threads", "30"]

# sgseek's options of the search ([sgseek] in configs/algorithms.toml), which the join test reuses
SGSEEK_OPTIONS = ["-v", "--outfmt=1", "--sort=0", "-s", "0", "--pre-score=0", "--dev-min-length=3", "--io-unpinned",
                   "--speed=9", "--dev-queries-per-portion=auto",
                   "--dev-queries-total-length-per-portion=50000", "--convergence=1", "--refinement=0"]
# the index build's superpositions refined as the search's are (soft, the build's default): [sgseek]
# --soft-refinement and --soft-starts in configs/algorithms.toml; grid keeps sgseek's fragment grids
# (the same F_max, a third less superposition time: Table S7)
REFINEMENT = {"grid": [], "soft": ["--soft-refinement=6", "--soft-starts=3"]}
INDEX_REFINEMENT = "soft"


def alphabets(npz) -> list[str]:
    return sorted(k[:-4] for k in npz.keys() if k.endswith("_tok"))


def subset(npz, idx: np.ndarray) -> dict:
    """The structures idx of a letters file (names, keys, <alphabet>_len/_tok, and the learned factors' sizes and
    word rule when given)."""
    # names held as bytes (build_index) come back as str
    names = np.asarray(npz["names"])
    out = {"names": (names[idx].astype(str) if names.dtype.kind == "S" else names[idx]),
           "keys": np.asarray(npz["keys"])[idx]}
    for key in ("learned_sizes", "learned_partial"):
        if key in npz:
            out[key] = np.asarray(npz[key])
    from algorithms.sgseek.coarse_letters import gather_entries
    for a in alphabets(npz):
        lens = np.asarray(npz[f"{a}_len"])
        offs = np.concatenate(([0], np.cumsum(lens)))
        tok = np.asarray(npz[f"{a}_tok"])
        out[f"{a}_len"] = lens[idx]
        # the entries' runs copied in parts, not as one view an entry
        picked = np.asarray(lens[idx], np.int64)
        offsets = np.zeros(len(idx) + 1, np.int64)
        np.cumsum(picked, out=offsets[1:])
        out[f"{a}_tok"] = np.empty(int(offsets[-1]), tok.dtype)
        gather_entries(tok[None], offs[idx].astype(np.int64), picked, offsets, out[f"{a}_tok"][None])
    return out


def assign(batch: list[int], candidates: dict[int, list[int]], tm: dict[tuple[int, int], float],
           reps: set[int], rep_of: dict[int, int], threshold: float) -> None:
    """In batch order: join the representative (among the aligned candidates) with the highest TM-score >=
    threshold, else become one."""
    for q in batch:
        best, chosen = threshold, None
        for c in candidates.get(q, ()):
            score = tm.get((q, c))
            if c in reps and score is not None and score >= best:
                best, chosen = score, c
        if chosen is None:
            reps.add(q)
            rep_of[q] = q
        else:
            rep_of[q] = chosen


def assign_by_words(batch: list[int], candidates: dict[int, list[int]], reps: set[int], rep_of: dict[int, int],
                    scores: dict[int, dict[int, int]] | None = None, minimum: int = 0) -> None:
    """The join without alignment (--join words): in batch order, join the first candidate in word-hit order that
    is a representative, if its score (most word hits in one band) is at least minimum, else become one."""
    for q in batch:
        first = next((c for c in candidates.get(q, ()) if c in reps), None)
        chosen = first if first is not None and (scores is None or scores.get(q, {}).get(first, 0) >= minimum) else None
        if chosen is None:
            reps.add(q)
            rep_of[q] = q
        else:
            rep_of[q] = chosen


@contextlib.contextmanager
def nvtx(name: str):
    """An NVTX range named name around the code under it, for an nsys trace's time windows (the replay's, benchmark
    index-build --nsys); nothing without torch's CUDA."""
    try:
        import torch
        cuda = torch.cuda.is_available()
    except ImportError:
        cuda = False
    if cuda:
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if cuda:
            torch.cuda.nvtx.range_pop()


def release_cache() -> None:

    try:
        import torch
    except ImportError:  # the CPU tests' stubs rank without torch
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextlib.contextmanager
def gpu_locked(path: str | None):
    """An exclusive flock on path while the code under it runs (none without a path): a batch's GPU work holds the
    GPU lock, the CPU work between batches does not, so other GPU runs interleave."""
    if not path:
        yield
        return
    import fcntl
    with open(path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def session_options(db: str, coarse_args=(), refinement: str = "grid") -> list[str]:
    """The build's sgseek session, its superpositions refined by REFINEMENT[refinement]"""
    return [f"--qrs={db}", f"--rfs={db}", "--coarse-device=gpu", "--coarse-refine",
            "--foldseek-args=" + " ".join([*FOLDSEEK_ARGS, *coarse_args]), "--nalns=1", "--no-file-sort", *SGSEEK_OPTIONS,
            *REFINEMENT[refinement]]


def align(session: engine.Session, pairs: dict[int, list[int]], gpu_lock: str | None = None
          ) -> tuple[dict[tuple[int, int], tuple[float, float]], float]:
    """sgseek's TM-scores of the listed (query key, target key) pairs, both from the session's database"""
    t0 = time.perf_counter()
    queries, offsets, targets = engine.csr(pairs)
    ALIGN_PROFILE["subdb"] += time.perf_counter() - t0
    rows, seconds = align_rows(session, queries, offsets, targets, gpu_lock)
    t0 = time.perf_counter()
    tm = dict(zip(zip(rows["q"].tolist(), rows["t"].tolist()), zip(rows["tmq"].tolist(), rows["tmr"].tolist())))
    ALIGN_PROFILE["parse"] += time.perf_counter() - t0
    return tm, seconds


def align_rows(session: engine.Session, queries: np.ndarray, offsets: np.ndarray, targets: np.ndarray,
               gpu_lock: str | None = None) -> tuple[np.ndarray, float]:
    """align()'s call on the list as the interface's arrays (engine.csr's: the queries in key order): sgseek's
    rows (engine.ROW: q, t, tmq, tmr) and the seconds."""
    started = time.perf_counter()
    with gpu_locked(gpu_lock):
        rows = session.align(queries, offsets, targets)
    seconds = time.perf_counter() - started
    ALIGN_PROFILE["sgseek"] += seconds
    # the call's report (its host ledger among it), kept for the build's profile
    t0 = time.perf_counter()
    ALIGN_PROFILE["ledger"].append(session.report())
    ALIGN_PROFILE["report"] += time.perf_counter() - t0
    return rows, seconds


def scored_pairs(session: engine.Session, pq: np.ndarray, pt: np.ndarray, gpu_lock: str | None = None
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """align_rows' call on the pairs (pq[i], pt[i]) (keys below 2^31): the queries in key order, as engine.csr
    lists them, each query's targets in their order."""
    t0 = time.perf_counter()
    order_q = np.argsort(pq, kind="stable")
    queries_k, counts = np.unique(pq, return_counts=True)
    ALIGN_PROFILE["subdb"] += time.perf_counter() - t0
    rows, seconds = align_rows(session, queries_k, np.r_[0, np.cumsum(counts)].astype(np.int64), pt[order_q], gpu_lock)
    t0 = time.perf_counter()
    # each pair's row: rows by (q, t)
    assert len(pq) == 0 or (max(int(pq.max()), int(pt.max())) < 1 << 31 and min(int(pq.min()), int(pt.min())) >= 0)
    code = rows["q"].astype(np.int64) << 32 | rows["t"].astype(np.int64)
    by = np.argsort(code, kind="stable")
    want = pq << 32 | pt
    at = np.minimum(np.searchsorted(code[by], want), max(len(code) - 1, 0))
    found = (code[by][at] == want) if len(code) else np.zeros(len(want), bool)
    tmq, tmr = rows["tmq"][by][at], rows["tmr"][by][at]
    ALIGN_PROFILE["parse"] += time.perf_counter() - t0
    return found, tmq, tmr, seconds


def probe_run(session, args, probe_mask, probe_ranks, keys, index_of, rep_of, position, lengths, chunk=16) -> None:
    """The recall probe's superpositions: each sampled structure onto every final representative before it in the
    order and at most twice as long (the build's eligibility rule over the final representatives), in chunks of
    queries; written with the k-mer ranks to args.probe_out (npz: q, t, tmq, tmr; rank_q, rank_t in rank order;
    rep_of_q, the structure's representative in this build)."""
    t_all = time.perf_counter()
    rep_rows = np.flatnonzero((rep_of[keys] == keys))
    rep_pos, rep_len = position[rep_rows], lengths[rep_rows].astype(np.int64)
    by = np.argsort(rep_pos)
    rep_rows, rep_pos, rep_len = rep_rows[by], rep_pos[by], rep_len[by]
    sample = np.flatnonzero(probe_mask)
    out = {"q": [], "t": [], "tmq": [], "tmr": []}
    pairs = 0
    for s in range(0, len(sample), chunk):
        part = sample[s:s + chunk]
        pq, pt = [], []
        for i in part:
            n = int(np.searchsorted(rep_pos, position[i]))
            ok = rep_len[:n] <= 2 * int(lengths[i])
            t = keys[rep_rows[:n][ok]]
            pq.append(np.full(len(t), keys[i], np.int64))
            pt.append(t)
        pq, pt = np.concatenate(pq), np.concatenate(pt)
        if not len(pq):
            continue
        found, tmq, tmr, _ = scored_pairs(session, pq, pt, args.gpu_lock)
        out["q"].append(pq[found]); out["t"].append(pt[found])
        out["tmq"].append(np.asarray(tmq)[found]); out["tmr"].append(np.asarray(tmr)[found])
        pairs += len(pq)
        print(json.dumps({"probe": s + len(part), "of": len(sample), "pairs": pairs,
                          "seconds": round(time.perf_counter() - t_all, 1)}), file=sys.stderr, flush=True)
    ranks = np.concatenate(probe_ranks) if probe_ranks else np.zeros((0, 2), np.int64)
    np.savez(args.probe_out, **{k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()},
             rank_q=ranks[:, 0], rank_t=ranks[:, 1], sample=keys[sample], rep_of_q=rep_of[keys[sample]],
             pairs=pairs, seconds=time.perf_counter() - t_all)


def backward_queries(position: np.ndarray, lengths: np.ndarray, carried: np.ndarray, new_reps: np.ndarray) -> np.ndarray:
    """An update's backward pass's queries"""
    order = np.argsort(position, kind="stable")
    lengths = np.asarray(lengths, np.int64)[order]
    none = np.iinfo(np.int64).max
    # the shortest new representative strictly before each place in the order
    shortest = np.r_[none, np.minimum.accumulate(np.where(new_reps[order], lengths, none))[:-1]]
    return order[carried[order] & (shortest <= 2 * lengths)]


def backward_pairs(qidx: np.ndarray, offsets: np.ndarray, targets: np.ndarray, position: np.ndarray,
                   lengths: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """An update's backward pass from the word index's lists of new representative (rank(arrays=True), as
    candidate_pairs takes them)"""
    row = np.repeat(np.arange(len(qidx), dtype=np.int64), np.diff(offsets))
    q = qidx[row]
    ok = (targets != q) & (position[targets] > position[q]) & (2 * lengths[targets].astype(np.int64) >= lengths[q])
    seen = np.cumsum(ok)
    before = np.r_[0, seen][offsets[:-1]][row]
    keep = ok & (seen - before <= k)
    return row[keep], targets[keep]


# Device bytes the backward pass's slabs are planned with, counted from the arrays the code makes
RANK_BYTES = 128
# An update's word index within the engine's --device-spare: a window's bytes at most (code, position as int32, id,
# tail) and the postings one rank() part reads
UPDATE_WINDOW_BYTES = 20
UPDATE_PART = 1 << 24
WINDOW_SCRATCH = 128


def device_free() -> int | None:
    """The device's free bytes once torch's cached blocks are handed back; None without a device (the CPU tests)."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    torch.cuda.empty_cache()
    return int(torch.cuda.mem_get_info()[0])


def slab_residues(free: int, window_bytes: int, part: int) -> int:
    """The residues one slab of the backward pass's word index may hold"""
    return max(1, (int(free) - RANK_BYTES * int(part)) // (2 * int(window_bytes)))


def slabs(ids: np.ndarray, lengths: np.ndarray, residues: int | None) -> list[np.ndarray]:
    """ids in order, in consecutive runs of at most `residues` residues (a longer structure alone); one run without
    a bound."""
    ids = np.asarray(ids, np.int64)
    if residues is None or not len(ids):
        return [ids] if len(ids) else []
    cum = np.cumsum(np.asarray(lengths, np.int64)[ids])
    cuts = [0]
    while cuts[-1] < len(ids):
        before = int(cum[cuts[-1] - 1]) if cuts[-1] else 0
        cuts.append(max(cuts[-1] + 1, int(np.searchsorted(cum, before + residues, side="right"))))
    return [ids[a:b] for a, b in zip(cuts[:-1], cuts[1:])]


def merge_lists(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]], top: int
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each query's first `top` of several word indexes' lists of the same queries over disjoint structures (each
    rank(arrays=True, scores=True)'s (offsets, targets, scores)), in rank's order"""
    nq = len(parts[0][0]) - 1
    row = np.concatenate([np.repeat(np.arange(nq, dtype=np.int64), np.diff(o)) for o, _t, _s in parts])
    target = np.concatenate([t for _o, t, _s in parts]).astype(np.int64)
    score = np.concatenate([s for _o, _t, s in parts]).astype(np.int64)
    o = np.lexsort((target, -score, row))
    row, target, score = row[o], target[o], score[o]
    keep = np.arange(len(row)) - np.searchsorted(row, row) < top
    row, target, score = row[keep], target[keep], score[keep]
    return np.r_[0, np.cumsum(np.bincount(row, minlength=nq))].astype(np.int64), target, score


def backward_lists(index, batches: list[np.ndarray], allowed_of, pending: np.ndarray, lengths: np.ndarray,
                   residues: int | None, top: int, gpu_lock: str | None = None, report: dict | None = None
                   ) -> list[tuple[np.ndarray, np.ndarray]]:
    """The backward pass's lists"""
    parts = slabs(pending, lengths, residues)
    if report is not None:
        report.update(slabs=len(parts), slab_residues=residues,
                      slab_sizes=[int(np.asarray(lengths, np.int64)[p].sum()) for p in parts])
    none = np.zeros(0, np.int64)
    caps = [1 + (index.m if index.m is not None else index.derived_m(allowed_of(q), none)) for q in batches]
    counts: list = [None] * len(batches)  # capped counts: of the slabs counted so far, then of every index
    lists: list = [None] * len(batches)

    def build(ids):
        with gpu_locked(gpu_lock):
            slab = index.slab()
            if residues is not None:
                # a chunk's window scratch within the slab's own bytes
                slab.chunk = max(1, min(slab.chunk, residues * index.window_bytes() // WINDOW_SCRATCH))
            slab.add(ids)
        return slab

    def capped(a, b, cap):
        total = b if a is None else np.minimum(a.astype(np.int64) + b, cap)
        return total.astype(np.uint16 if cap < 1 << 16 else np.int32)

    def rank(idx, b, ids, totals):
        allowed = allowed_of(batches[b])
        if ids is not None and not allowed[ids].any():
            return  # none of the slab's structures can be listed
        with gpu_locked(gpu_lock):
            got, _read = idx.rank(batches[b], top=top, allowed=allowed, arrays=True, scores=True, totals=totals)
            release_cache()
        lists[b] = got if lists[b] is None else merge_lists([lists[b], got], top)

    for ids in parts[:-1]:
        slab = build(ids)
        for b, qidx in enumerate(batches):
            with gpu_locked(gpu_lock):
                counts[b] = capped(counts[b], slab.word_counts(qidx, caps[b]), caps[b])
        del slab
        release_cache()
    last = build(parts[-1]) if parts else None
    for b, qidx in enumerate(batches):
        totals = None  # no slab: the index's own counts are every count
        if last is not None:
            with gpu_locked(gpu_lock):
                totals = capped(capped(counts[b], last.word_counts(qidx, caps[b]), caps[b]),
                                index.word_counts(qidx, caps[b]), caps[b])
            counts[b] = totals if len(parts) > 1 else None
        rank(index, b, None, totals)
        if last is not None:
            rank(last, b, parts[-1], totals)
    del last
    release_cache()
    for ids in parts[:-1]:
        slab = build(ids)
        for b in range(len(batches)):
            rank(slab, b, ids, counts[b])
        del slab
        release_cache()
    return [(o, t) for o, t, _s in lists]


def candidate_pairs(qidx: np.ndarray, offsets: np.ndarray, targets: np.ndarray, position: np.ndarray,
                    lengths: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The clustering's candidates from the word index's lists (rank(arrays=True)"""
    row = np.repeat(np.arange(len(qidx), dtype=np.int64), np.diff(offsets))
    q = qidx[row]
    ok = (targets != q) & (position[targets] < position[q]) & (2 * lengths[q].astype(np.int64) >= lengths[targets])
    seen = np.cumsum(ok)
    # the passing entries of earlier queries' lists
    before = np.r_[0, seen][offsets[:-1]][row]
    keep = ok & (seen - before <= k)
    return row[keep], targets[keep]


def float_text(values: np.ndarray) -> list[str]:
    """Each float64 as Python's str prints it, each distinct bit pattern printed once (the edges file's TM-scores
    take at most 10,001 values, JsonTM's four decimals)."""
    bits, inverse = np.unique(values.view(np.int64), return_inverse=True)
    text = [repr(v) for v in bits.view(np.float64).tolist()]
    return [text[i] for i in inverse.tolist()]


# Where align() spends its time, summed over calls: the list's packing into arrays ("subdb", the key the query subdb's
# writing had), sgseek itself (with each call's report) and the rows into the scores.
ALIGN_PROFILE: dict = {"subdb": 0.0, "sgseek": 0.0, "parse": 0.0, "report": 0.0, "ledger": []}


def extend_state(clu: np.ndarray, old_names: dict[int, str], new_key: dict[str, int]) -> tuple[dict[int, int], dict]:
    """rep_of for an earlier hierarchy's rows (representative key, member key) on another database, matched by name"""
    rep_of, counts = {}, {"kept": 0, "removed": 0, "orphans": 0}
    for r, m in clu.tolist():
        mk = new_key.get(old_names[m])
        rk = new_key.get(old_names[r])
        if mk is None:
            counts["removed"] += 1
        elif rk is None:
            counts["orphans"] += 1
        else:
            rep_of[mk] = rk
            counts["kept"] += 1
    return rep_of, counts


def extend_edges(edges: np.ndarray, old_names: dict[int, str], new_key: dict[str, int]) -> np.ndarray:
    """An earlier hierarchy's aligned pairs (its edges file's rows"""
    old = np.fromiter(old_names, np.int64, len(old_names))
    new = np.array([new_key.get(old_names[k], -1) for k in old.tolist()], np.int64)
    o = np.argsort(old)
    old, new = old[o], new[o]
    keys = edges[:, :2].astype(np.int64)
    at = np.minimum(np.searchsorted(old, keys), max(len(old) - 1, 0))
    ends = np.where(old[at] == keys, new[at], -1) if len(old) else np.full(keys.shape, -1)
    keep = (ends >= 0).all(1)
    out = edges[keep].copy()
    out[:, :2] = ends[keep]
    return out


# an edges .npy row: the two keys, the two TM-scores in ten-thousandths (JsonTM's four decimals, float_text) and
# joined
EDGE_RECORD = np.dtype([("query", "<i4"), ("candidate", "<i4"), ("tm_query", "<u2"), ("tm_refn", "<u2"), ("joined", "u1")])


def edge_records(rows: np.ndarray) -> np.ndarray:
    """Edges rows (float64: keys, two TM-scores, joined) as EDGE_RECORD rows; SystemExit when a row would not read
    back as it is (read_edges)."""
    out = np.empty(len(rows), EDGE_RECORD)
    for i, name in enumerate(EDGE_RECORD.names):
        column = rows[:, i]
        out[name] = np.rint(column * 10000) if name.startswith("tm_") else column
    if not np.array_equal(edge_rows_of(out), rows):
        raise SystemExit("edges rows that EDGE_RECORD does not hold exactly (TM-scores of more than four decimals, keys "
                         "beyond int32)")
    return out


def edge_rows_of(records: np.ndarray) -> np.ndarray:
    """EDGE_RECORD rows as the (n, 5) float64 edges rows the text gives."""
    out = np.empty((len(records), 5), np.float64)
    out[:, 0], out[:, 1], out[:, 4] = records["query"], records["candidate"], records["joined"]
    out[:, 2], out[:, 3] = records["tm_query"] / 10000.0, records["tm_refn"] / 10000.0
    return out


def as_rows(edges: np.ndarray) -> np.ndarray:
    """Edges as (n, 5) float64 rows: EDGE_RECORD rows converted, float64 rows as they are."""
    return edge_rows_of(edges) if edges.dtype.names else edges


def edges_of(clu: str | Path) -> Path:
    """An index's edges file in its clu directory: edges.npy, or edges.tsv in an index built before it."""
    npy = Path(clu) / "edges.npy"
    return npy if npy.exists() or not (Path(clu) / "edges.tsv").exists() else Path(clu) / "edges.tsv"


def read_edges(path: str | Path) -> np.ndarray:
    """An edges file (edges_of's) as (n, 5) float64 rows."""
    if str(path).endswith(".npy"):
        return edge_rows_of(np.load(path, mmap_mode="r"))
    return np.fromfile(path, dtype=np.float64, sep=" ").reshape(-1, 5)


class EdgeFile:
    """The --edges file: text rows appended a batch at a time (.tsv), or EDGE_RECORD rows (.npy) written at close;
    rows() gives them back once it is closed: the .npy's records mapped, the text's (n, 5) float64 rows (as_rows reads
    either)."""

    def __init__(self, path: str | Path):
        self.path, self.binary = Path(path), str(path).endswith(".npy")
        self.text = None if self.binary else open(path, "a")
        self.records: list[np.ndarray] = []
        self.kept: list[np.ndarray] = []  # the text file's rows, a batch an array

    def write(self, rows: np.ndarray) -> None:
        if self.binary:
            self.records.append(edge_records(rows))
        else:
            write_edges(self.text, rows)
            self.text.flush()
            self.kept.append(rows)

    def close(self) -> None:
        if self.binary:
            # the records copied into the file a batch at a time, not concatenated
            out = np.lib.format.open_memmap(self.path, mode="w+", dtype=EDGE_RECORD,
                                            shape=(sum(map(len, self.records)),))
            at = 0
            while self.records:
                part = self.records.pop(0)
                out[at:at + len(part)] = part
                at += len(part)
            out.flush()
            del out
        else:
            self.text.close()

    def rows(self) -> np.ndarray:
        if self.binary:
            return np.load(self.path, mmap_mode="r")
        return np.concatenate(self.kept) if self.kept else np.zeros((0, 5))


def write_edges(handle, rows: np.ndarray) -> None:
    """Edges file rows (float64, as the products hold them) written as the build writes its own: keys and joined as
    integers, the TM-scores by float_text."""
    for at in range(0, len(rows), 1 << 20):
        part = rows[at:at + (1 << 20)]
        handle.write("".join(map("{}\t{}\t{}\t{}\t{}\n".format, part[:, 0].astype(np.int64).tolist(),
                                 part[:, 1].astype(np.int64).tolist(), float_text(part[:, 2]), float_text(part[:, 3]),
                                 part[:, 4].astype(np.int64).tolist())))


WORD_HITS = "adaptive:4"  # --word-hits: the one value the index build passes (build_index.py), the default


WORD_INDEXES = ("torch", "native")


def adaptive_index(npz, spec: str, listed: int, kind: str = "torch", library: str | None = None, session=None):
    """--word-hits adaptive:4"""
    rest, _, alphabet = spec.rpartition(":")
    if alphabet not in ("3di", "learned"):
        rest, alphabet = spec, None
    base, _, kmax = rest.partition(":kmax")
    if base != WORD_HITS or (kmax and not kmax.isdigit()):
        raise SystemExit(f"--word-hits takes {WORD_HITS}[:kmax<K>][:3di|:learned] only")
    if kind not in WORD_INDEXES:
        raise SystemExit(f"--word-index takes {' or '.join(WORD_INDEXES)}, not {kind}")
    if kind == "native":
        letters = scan_mates.word_letters(npz, alphabet or "joint", int(kmax) if kmax else None)
        return engine.WordIndex(library, *letters, None, band=4, listed=listed, session=session)
    return scan_mates.GPUAdaptiveWordIndex(npz, None, band=4, listed=listed, **({"kmax": int(kmax)} if kmax else {}),
                                           **({"alphabet": alphabet} if alphabet else {}))


def build_hierarchy(args, tokens: dict, extend: dict | None = None) -> tuple[dict, dict]:
    """The clustering (see the module's docstring) over the structures' letters given in memory (gpu_scan.tokens'
    arrays), with extend an earlier hierarchy carried onto this database (build_index.py --update)"""
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    # an NpzFile reads an array from the archive at every access; a packed directory is mapped
    npz = {k: np.asarray(v) for k, v in tokens.items()}
    names = ae.NameTable.of(args.db + ".lookup")
    tracks = [(t.rsplit(":", 1)[0], float(t.rsplit(":", 1)[1])) for t in args.tracks.split(",")]
    first = tracks[0][0].partition("@")[0]
    lengths = np.asarray(npz[f"{first}_len"])
    keys = np.asarray(npz["keys"]).astype(np.int64)
    # length-descending, ties by key: the order every join respects
    order = np.lexsort((keys, -lengths))
    position = np.empty(len(order), dtype=np.int64)
    position[order] = np.arange(len(order))
    # a key's row, and its representative's key (-1 while it is not placed): arrays over the keys
    index_of = np.full(int(keys.max()) + 1 if len(keys) else 0, -1, np.int64)
    index_of[keys] = np.arange(len(keys))
    word_index = None  # the representatives' word index on the GPU, made at the first batch
    word_hit_stats = None
    reps: set[int] = set()
    rep_idx: list[int] = []
    rep_of = np.full(len(index_of), -1, np.int64)
    totals = {"scan_seconds": 0.0, "scan_cells": 0, "verify_seconds": 0.0, "pairs_verified": 0,
              "batches": []}
    started = time.perf_counter()
    carried_reps: set[int] = set()
    if extend is not None:
        # an earlier hierarchy carried onto this database by name; only the structures it does not place are visited,
        # in the same order and under the same join rule, as one more stretch of the build (the forward pass)
        new_key = dict(zip(names.take(keys), keys.tolist()))
        carried, totals["extend"] = extend_state(extend["clu"], extend["names"], new_key)
        rep_of[np.fromiter(carried, np.int64, len(carried))] = np.fromiter(carried.values(), np.int64, len(carried))
        reps = set(carried.values())
        carried_reps = set(reps)
        placed = rep_of[keys] >= 0
        rep_idx = index_of[sorted(reps)].tolist()
        order = order[rep_of[keys[order]] < 0]
        totals["extend"].update(source=extend["source"], inserted=len(order))
    edges = EdgeFile(args.edges) if args.edges else None
    if edges:
        totals["edges"] = 0
        if extend is not None and extend.get("edges") is not None:
            # the earlier hierarchy's aligned pairs carried with it, first: the graph and the sub level read them as
            # the build's own (without them its graph over the carried representative had word-hit edges alone)
            carried = extend_edges(extend["edges"], extend["names"], new_key)
            edges.write(carried)
            totals["edges"] = totals["extend"]["edges_carried"] = len(carried)
    # one sgseek session for the clustering's calls, closed when it ends; --join words aligns nothing and opens none
    join = getattr(args, "join", "tm")
    coarse_args = list(getattr(args, "coarse_args", None) or [])
    # the word index: torch's, or the engine's on the clustering's session (which sizes its arena beside it)
    word_kind = getattr(args, "word_index", "torch")
    spare = []
    if extend is not None and word_kind == "torch":
        # an update's word index holds every carried representative from its first batch, and grows by the new ones
        # while the engine's arena lives
        resident = int(lengths[rep_idx].sum()) + int(lengths[order].sum())
        spare = [f"--device-spare={(UPDATE_WINDOW_BYTES * resident + RANK_BYTES * UPDATE_PART + (1 << 30)) >> 20}"]
        totals["extend"]["device_spare_mb"] = int(spare[0].split("=")[1])
    refinement = getattr(args, "refinement", INDEX_REFINEMENT)
    session = engine.Session(args.library, session_options(args.db, coarse_args, refinement) + spare) \
        if join == "tm" else None
    # the tracks path: every structure's letters and the model's matrices and gaps (engine.Session.coarse_tracks)
    coarse_tracks = getattr(args, "coarse_tracks", None)
    if session is not None and coarse_tracks:
        session.coarse_tracks(**coarse_tracks)
    # args.batches (the replay's limit, None at the build): the first that many batches visited, the rest not
    limit = getattr(args, "batches", None)
    # the recall probe: sampled structures' k-mer ranks at their batch, then
    # their superpositions onto every representative before them in the order and at most twice as long
    probe = getattr(args, "probe", None)
    probe_list = getattr(args, "probe_list", 1000)
    probe_ranks: list[np.ndarray] = []
    probe_mask = np.zeros(len(keys), dtype=bool)
    if probe is not None:
        probe_keys = np.load(probe).astype(np.int64)
        probe_mask[index_of[probe_keys]] = True
    for start in range(0, len(order), args.batch):
        if limit is not None and start // args.batch >= limit:
            break
        with nvtx(f"batch {start // args.batch}"):
            bidx = order[start:start + args.batch]
            qidx = np.asarray(bidx, dtype=np.int64)
            candidates: dict[int, list[int]] = {}
            if len(qidx):
                # a representative more than twice the batch's longest query can join none of it
                reach_len = 2 * lengths[qidx].max()
                # two-hit diagonal word hits over the same targets (the representatives in reach and the batch's own
                # structures), on the GPU from an index the representatives' windows stay in (GPUAdaptiveWordIndex
                t0 = time.perf_counter()
                with gpu_locked(args.gpu_lock):
                    if word_index is None:
                        word_index = adaptive_index(npz, args.word_hits, args.list, word_kind, args.library, session)
                        if extend is not None:
                            word_index.part = UPDATE_PART
                        # the scores beside the lists: --join words reads them, the TM join does not
                        word_index.keep_scores = join != "tm"
                        word_hits_added = 0
                    word_index.add(np.asarray(rep_idx[word_hits_added:], np.int64))
                    word_hits_added = len(rep_idx)
                    allowed = np.zeros(len(keys), dtype=bool)
                    reps_now = np.asarray(rep_idx, np.int64)
                    # and before the batch's last structure: every one of them in a build from scratch, not an
                    # update's carried representative after it
                    allowed[reps_now[(lengths[reps_now] <= reach_len) & (position[reps_now] < position[qidx].max())]] = True
                    allowed[qidx] = True
                    lists, read = word_index.rank(qidx, top=args.list, allowed=allowed, arrays=True)
                    if extend is not None:
                        release_cache()
                totals["seed_seconds"] = totals.get("seed_seconds", 0.0) + time.perf_counter() - t0
                totals["seed_postings"] = totals.get("seed_postings", 0) + int(read * len(qidx))
                word_hit_stats = word_index.last  # the bound m and how many positions each word length read
                t0 = time.perf_counter()
                prow, ptarget = candidate_pairs(qidx, *lists, position, lengths, args.k)
                if probe is not None and probe_mask[qidx].any():
                    # the probe's structures of this batch: their candidates in rank order from a list of
                    # probe_list under the same rule (allowed, self, order, length), as the build's would be
                    sq = qidx[probe_mask[qidx]]
                    with gpu_locked(args.gpu_lock):
                        plists, _ = word_index.rank(sq, top=probe_list, allowed=allowed, arrays=True)
                    srow, starget = candidate_pairs(sq, *plists, position, lengths, probe_list)
                    probe_ranks.append(np.column_stack([keys[sq[srow]], keys[starget]]))
                pq, pt = keys[qidx[prow]], keys[ptarget]
                if len(prow):
                    starts = np.flatnonzero(np.r_[True, prow[1:] != prow[:-1]])
                    candidates = dict(zip(pq[starts].tolist(), (t.tolist() for t in np.split(pt, starts[1:]))))
                totals["candidates_seconds"] = totals.get("candidates_seconds", 0.0) + time.perf_counter() - t0
            tm: dict[tuple[int, int], float] = {}
            if candidates and join == "tm":
                # the TM-scores only: the build keeps no hit records
                found, tmq, tmr, seconds = scored_pairs(session, pq, pt, args.gpu_lock)
                totals["verify_seconds"] += seconds
                totals["pairs_verified"] += len(pq)
                t0 = time.perf_counter()
                # a join needs the fold over most of both chains: the smaller normalisation
                tm = dict(zip(zip(pq[found].tolist(), pt[found].tolist()), np.minimum(tmq, tmr)[found].tolist()))
                ALIGN_PROFILE["parse"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            batch_keys = [int(keys[i]) for i in qidx]
            before = len(reps)
            if join == "tm":
                assign(batch_keys, candidates, tm, reps, rep_of, args.tm)
            else:
                # the word index's scores are by structure id; the candidates by key
                last = word_index.last_scores if len(qidx) else {}
                scores = {int(keys[i]): {int(keys[t]): s for t, s in last.get(int(i), {}).items()} for i in qidx}
                assign_by_words(batch_keys, candidates, reps, rep_of, scores, getattr(args, "join_hits", 2))
            totals["assign_seconds"] = totals.get("assign_seconds", 0.0) + time.perf_counter() - t0
            t0 = time.perf_counter()
            if edges and tm:
                # the aligned pairs in the candidates' order; joined, the pair whose candidate is the query's
                # representative
                eq, et, etq, etr = pq[found], pt[found], tmq[found], tmr[found]
                ej = rep_of[eq] == et
                rows = np.column_stack([eq, et, etq, etr, ej]).astype(np.float64)
                edges.write(rows)
                totals["edges"] += len(eq)
            new = keys[qidx][rep_of[keys[qidx]] == keys[qidx]]
            rep_idx.extend(index_of[new].tolist())
            assert len(reps) - before == len(new)
            totals["edges_seconds"] = totals.get("edges_seconds", 0.0) + time.perf_counter() - t0
            totals["batches"].append({"entries": len(bidx), "new_representatives": len(new),
                                      "representatives": len(reps), "seconds": round(time.perf_counter() - started, 1),
                                      **({"seeds": word_hit_stats} if len(qidx) else {})})
            print(json.dumps(totals["batches"][-1]), file=sys.stderr, flush=True)
    if extend is not None and session is not None and edges:
        # the backward pass
        new_rep = np.zeros(len(keys), dtype=bool)
        new_rep[index_of[np.fromiter(reps - carried_reps, np.int64)]] = True
        reach = backward_queries(position, lengths, placed, new_rep)
        in_reach = np.zeros(len(keys), dtype=bool)
        in_reach[reach] = True
        # the new representative in the build's order, those a carried structure in reach follows
        queries = np.flatnonzero(new_rep)
        queries = queries[np.argsort(position[queries], kind="stable")]
        if len(reach):
            ranked = position[reach]
            # the last carried structure in reach at least half each representative's length (reach is in the order)
            last = np.searchsorted(-2 * lengths[reach].astype(np.int64), -lengths[queries].astype(np.int64), side="right")
            first = np.searchsorted(ranked, position[queries], side="right")
            queries = queries[first < last]
        else:
            queries = queries[:0]
        back = {"queries": len(queries), "targets": len(reach), "pairs": 0, "edges": 0, "seed_seconds": 0.0,
                "verify_seconds": 0.0}
        started_back = time.perf_counter()
        pair_q, pair_t = [], []
        if len(queries):
            t0 = time.perf_counter()
            with gpu_locked(args.gpu_lock):
                # the last forward batch's representative too, so the words are counted over every structure
                word_index.add(np.asarray(rep_idx[word_hits_added:], np.int64))
                free = device_free()
            # the carried structures in reach that the index lacks, in slabs of what the free memory holds
            pending = reach[~word_index.stored[reach]]
            residues = None if free is None else slab_residues(free, word_index.window_bytes(), word_index.part)
            back.update(pending=len(pending), free_bytes=free)

            def allowed_of(qidx):
                # the carried structures in reach of the batch's longest-first representative: after its first, at
                # least half its last's length
                return in_reach & (position > position[qidx[0]]) & (2 * lengths.astype(np.int64) >= lengths[qidx[-1]])
            batches = [queries[start:start + args.batch] for start in range(0, len(queries), args.batch)]
            lists = backward_lists(word_index, batches, allowed_of, pending, lengths, residues, args.list,
                                   args.gpu_lock, back)
            for qidx, listed in zip(batches, lists):
                prow, ptarget = backward_pairs(qidx, *listed, position, lengths, args.k)
                # the carried structure is the pair's query, as it would have been in a build from scratch
                pair_q.append(ptarget)
                pair_t.append(qidx[prow])
            back["seed_seconds"] = time.perf_counter() - t0
        word_index = None
        release_cache()
        if pair_q:
            # each pair as the carried structure (query) and the new representative (candidate), in the build's order
            # of both
            sq, st = np.concatenate(pair_q), np.concatenate(pair_t)
            o = np.lexsort((position[st], position[sq]))
            pq_all, pt_all = keys[sq[o]], keys[st[o]]
            chunk = args.batch * args.k
            for start in range(0, len(pq_all), chunk):
                pq, pt = pq_all[start:start + chunk], pt_all[start:start + chunk]
                found, tmq, tmr, seconds = scored_pairs(session, pq, pt, args.gpu_lock)
                back["verify_seconds"] += seconds
                back["pairs"] += len(pq)
                eq, et, etq, etr = pq[found], pt[found], tmq[found], tmr[found]
                rows = np.column_stack([eq, et, etq, etr, np.zeros(len(eq))]).astype(np.float64)
                edges.write(rows)
                totals["edges"] += len(eq)
                back["edges"] += len(eq)
        back["seconds"] = round(time.perf_counter() - started_back, 1)
        back.update(seed_seconds=round(back["seed_seconds"], 1), verify_seconds=round(back["verify_seconds"], 1))
        totals["backward"] = back
        print(json.dumps({"backward": back}), file=sys.stderr, flush=True)
    if probe is not None and session is not None:
        probe_run(session, args, probe_mask, probe_ranks, keys, index_of, rep_of, position, lengths)
    if session is not None:
        session.close()
    if edges:
        edges.close()
    # the cluster-search layout: groups in representative key order, the representative first
    members = np.flatnonzero(rep_of >= 0)
    rep = rep_of[members]
    clu_rows = np.column_stack([rep, members])[np.lexsort((members, members != rep, rep))]
    groups, sizes = np.unique(rep, return_counts=True)
    with (work / "clu.tsv").open("w") as clu:
        for at in range(0, len(clu_rows), 1 << 20):
            clu.writelines(f"{r}\t{m}\n" for r, m in clu_rows[at:at + (1 << 20)].tolist())
    (work / "reps.keys").write_text("".join(f"{r}\n" for r in groups.tolist()))
    with (work / "db.lookup").open("w") as lookup:
        for at in range(0, len(members), 1 << 20):
            part = members[at:at + (1 << 20)]
            lookup.writelines(f"{k}\t{n}\t{k}\n" for k, n in zip(part.tolist(), names.take(part)))
    summary = {"entries": len(members), "representatives": len(groups), "compression": round(len(members) / len(groups), 3),
               "largest_cluster": int(sizes.max()), "tracks": args.tracks, "list": args.list, "k": args.k,
               "tm": args.tm, "refinement": refinement, "join": join, "join_hits": getattr(args, "join_hits", 2) if join == "words" else None, "batch": args.batch, "seeds": args.word_hits, "verify_seeded": True,
               "verify_arg": None, **({"coarse_args": coarse_args} if coarse_args else {}),
               **({"coarse_tracks": {k: v for k, v in coarse_tracks.items() if k in ("sizes", "bias", "aa_factor",
                   "gap_open", "gap_extend")}} if coarse_tracks else {}),
               "seconds": round(time.perf_counter() - started, 1),
               **{k: v for k, v in totals.items() if k != "batches"},
               "verify_profile": {k: (round(v, 1) if isinstance(v, float) else v) for k, v in ALIGN_PROFILE.items()},
               "batches": totals["batches"]}
    (work / "build.json").write_text(json.dumps(summary, indent=1) + "\n")
    if args.out:
        afdb_cluster_db.finalize(args.db, work, args.out, args.foldseek, args.threads)
    # names: the database's by key, which holds every placed structure's
    products = {"reps": subset(npz, np.sort(index_of[groups])),
                "clu": clu_rows.reshape(-1, 2),
                "names": names,
                "edges": edges.rows() if edges else None}
    return summary, products


def cap_rows(ptr, dst, w, cap: int, *extra, device=None):
    """Each CSR row's `cap` heaviest entries (all of a row at or under it), rows kept in order; `extra` per-arc
    arrays cut alike."""
    ptr, dst, w = np.asarray(ptr, np.int64), np.asarray(dst, np.int64), np.asarray(w, np.float64)
    row = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    from algorithms.sgseek.index import gpu_scan
    o = gpu_scan.lexsort((dst, -w, row), device)
    rank = np.arange(len(o)) - np.repeat(ptr[:-1], np.diff(ptr))
    keep = o[rank < cap]
    keep.sort()
    counts = np.bincount(row[keep], minlength=len(ptr) - 1)
    return (np.r_[0, np.cumsum(counts)], dst[keep], w[keep], *(np.asarray(x)[keep] for x in extra))


def word_hit_edges(reps: dict, clu: np.ndarray, names: dict[int, str], top: int, batch: int = 20000,
                   word_hits: str = WORD_HITS, gpu_lock: str | None = None, word_index: str = "torch",
                   library: str | None = None) -> tuple[dict, tuple]:
    """The graph's candidate edges over a finished hierarchy, without sgseek"""
    from algorithms.sgseek.index import gpu_scan
    keys = np.asarray(reps["keys"]).astype(np.int64)
    report = {"representatives": len(keys), "top": top, "seeds": word_hits, "rank_seconds": 0.0}
    report.update(index_seconds=0., lookup_seconds=0.)
    started = time.perf_counter()
    # every representative's first `top` others, as (query index, candidate index, rank)
    q_of, c_of, r_of = [], [], []
    clock = {"assemble": 0.0, "pack": 0.0, "collect": 0.0}
    sort_on = "cuda" if _cuda() else None  # the large sorts on the GPU, under its lock
    qpos = np.arange(len(keys))
    report["queries"] = len(qpos)
    kind, word_index = word_index, None  # every representative's windows on the GPU, made at the first batch
    for start in range(0, len(qpos), batch):
        qidx = qpos[start:start + batch]
        t0 = time.perf_counter()
        # every representative's windows indexed on the GPU once, each batch of queries looked up in it, the bound m
        # derived for the list this fills (top)
        with gpu_locked(gpu_lock):
            if word_index is None:
                word_index = adaptive_index(reps, word_hits, top, kind, library)
                word_index.keep_scores = False
                for a in range(0, len(keys), 100000):
                    word_index.add(np.arange(a, min(a + 100000, len(keys)), dtype=np.int64))
                if sort_on == "cuda":
                    import torch
                    torch.cuda.synchronize()
                report["index_seconds"] = time.perf_counter() - t0
            lookup_started = time.perf_counter()
            ranked, _read = word_index.rank(qidx, top=top)
            report["lookup_seconds"] += time.perf_counter() - lookup_started
        report["rank_seconds"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        counts = np.fromiter((len(ts) for ts in ranked.values()), dtype=np.int64, count=len(ranked))
        count = int(counts.sum())
        q_of.append(np.repeat(np.fromiter(ranked, dtype=np.int64, count=len(ranked)), counts))
        c_of.append(np.fromiter(chain.from_iterable(ranked.values()), dtype=np.int64, count=count))
        r_of.append(np.arange(count, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts))
        clock["collect"] += time.perf_counter() - t0
    del word_index
    q_of, c_of, r_of = (np.concatenate(x) if x else np.zeros(0, np.int64) for x in (q_of, c_of, r_of))
    # each unordered pair once at its earliest rank, kept with the representative that listed it there (the first in
    # query order on a tie).
    t0 = time.perf_counter()
    n = len(keys)
    pair = np.minimum(q_of, c_of) * n + np.maximum(q_of, c_of)
    span = int(r_of.max()) + 1 if len(r_of) else 1
    with gpu_locked(gpu_lock):
        o = gpu_scan.argsort((pair * span + r_of) * 2 + (q_of > c_of), sort_on)
        first = o[np.r_[True, pair[o][1:] != pair[o][:-1]]]
        first = first[gpu_scan.argsort(r_of[first] * n + q_of[first], sort_on)]  # rank, then query
    report["pairs_listed"] = len(pair)
    report["pairs_verified"] = len(first)
    # the pairs by query database key (each query's candidates in rank order)
    qk, ck = keys[q_of[first]], keys[c_of[first]]
    with gpu_locked(gpu_lock):
        o = gpu_scan.argsort(qk * span + r_of[first], sort_on)  # each query's candidates in rank order
    qk, ck = qk[o], ck[o]
    # no TM: each pair weighted by its listing rank alone (1 at rank 0), the proxy's own order, at four decimals
    # (Python's round, as the edges file's text had them)
    weights = np.array([round(1.0 - r / span, 4) for r in range(span)], dtype=np.float64)
    rank_weight = weights[r_of[first][o]]
    clock["assemble"] += time.perf_counter() - t0
    report["edges"] = len(qk)
    t0 = time.perf_counter()
    names_out, rep_of, node_of_key = gpu_scan.rep_nodes_of(clu, names)
    ends = node_of_key[rep_of[np.stack([qk, ck], axis=1)]]
    keep = ends[:, 0] != ends[:, 1]
    with gpu_locked(gpu_lock):
        lo, hi, w = gpu_scan.best_pairs(ends[keep].min(1), ends[keep].max(1), rank_weight[keep], sort_on)
    clock["pack"] = time.perf_counter() - t0
    report.update({f"{k}_seconds": round(v, 1) for k, v in clock.items()})
    report["seconds"] = round(time.perf_counter() - started, 1)
    return report, (names_out, lo, hi, w)


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def selftest() -> None:
    # 1 and 2 are long; 3 matches 1; 4 matches 3 (a member, not a representative) and 2 below threshold; 5 has no
    # candidates
    reps: set[int] = set()
    rep_of: dict[int, int] = {}
    assign([1, 2], {}, {}, reps, rep_of, 0.5)
    tm = {(3, 1): 0.7, (3, 2): 0.6, (4, 3): 0.9, (4, 2): 0.4}
    assign([3, 4, 5], {3: [2, 1], 4: [3, 2]}, tm, reps, rep_of, 0.5)
    assert reps == {1, 2, 4, 5} and rep_of == {1: 1, 2: 2, 3: 1, 4: 4, 5: 5}, (reps, rep_of)
    npz = {"names": np.array(["a", "b", "c"]), "keys": np.array([7, 8, 9]),
           "x_len": np.array([2, 1, 3]), "x_tok": np.array([1, 2, 3, 4, 5, 6])}
    s = subset(npz, np.array([2, 0]))
    assert list(s["x_tok"]) == [4, 5, 6, 1, 2] and list(s["keys"]) == [9, 7] and list(s["x_len"]) == [3, 2]
    # an earlier hierarchy {a: a, b}, {c: c, d} onto a database without c (d is orphaned) and with new e, keys moved
    clu = np.array([[0, 0], [0, 1], [2, 2], [2, 3]])
    rep_of, counts = extend_state(clu, {0: "a", 1: "b", 2: "c", 3: "d"}, {"a": 10, "b": 11, "d": 13, "e": 14})
    assert rep_of == {10: 10, 11: 10} and counts == {"kept": 2, "removed": 1, "orphans": 1}, (rep_of, counts)
    # its aligned pairs onto that database: b-a (joined) and d-b kept under the new keys, the two touching c dropped
    edges = np.array([[1, 0, 0.7, 0.6, 1], [2, 0, 0.4, 0.3, 0], [3, 1, 0.35, 0.3, 0], [3, 2, 0.8, 0.9, 1]])
    carried = extend_edges(edges, {0: "a", 1: "b", 2: "c", 3: "d"}, {"a": 10, "b": 11, "d": 13, "e": 14})
    assert carried.tolist() == [[11, 10, 0.7, 0.6, 1], [13, 11, 0.35, 0.3, 0]], carried
    print("selftest ok")
