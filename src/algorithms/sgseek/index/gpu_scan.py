#!/usr/bin/env python3
"""Compute structural letters and graph edges between cluster representatives."""

from __future__ import annotations

import sys
import time
from itertools import islice
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
from algorithms.sgseek.index import alphabet_eval as ae  # noqa: E402
from algorithms.prefetch import prefetched  # noqa: E402

THREEDI = "ACDEFGHIKLMNPQRSTVWY"


def encode(text: str, letters: str) -> np.ndarray:
    index = {c: i for i, c in enumerate(letters)}
    return np.array([index.get(c, len(letters)) for c in text], dtype=np.int16)


def _tokenize(job):
    alphabets, ca, ss, aa = job
    out = []
    for a in alphabets:
        if a == "3di":
            out.append(encode(ss, THREEDI))
        elif a == "aa":
            out.append(encode(aa, THREEDI))  # the amino acids, in the same 20-letter order
        else:
            tok, _make, letters = ae.ALPHABETS[a]
            out.append(encode(tok(ca), letters))
    return out


def tokens(prefix: str, alphabets: list[str], device: str | None = None, *, prefetch=False, fused=False, stats=None,
           learned=None, library=None, wanted=None, vectors=None) -> dict:
    if vectors and not learned:
        raise ValueError("the vectors come from the learned letters' encoder pass (learned)")
    if wanted is not None and not learned:
        raise ValueError("only the learned letters are computed for some of a database's entries (wanted)")
    if learned:
        # the learned letters' tracks (one a factor: learned_a, learned_b, ...) and their sizes, on the device; the
        # entries named in wanted only, when given
        from algorithms.sgseek.index import learned_letters
        if not all(a.startswith("learned_") for a in alphabets):
            raise ValueError("a learned model gives its own tracks, learned_a, learned_b, ...")
        return learned_letters.db_letters(prefix, learned, device or "cuda", stats=stats, library=library,
                                          wanted=wanted, vectors=vectors)
    if device and set(alphabets) <= {"3di", "contact5d"}:
        return tokens_device(prefix, alphabets, device, prefetch=prefetch, fused=fused, stats=stats)
    keys, names, per = [], [], {a: [] for a in alphabets}
    structures = ae.read_structures(prefix)
    aa_index = {k: (o, n) for k, o, n in ae.read_index(prefix + ".index")} if "aa" in alphabets else {}
    aa_file = open(prefix, "rb") if "aa" in alphabets else None

    def jobs():
        for key, name, ca, ss in structures:
            keys.append(key)
            names.append(name)
            aa = ""
            if aa_file is not None:
                o, n = aa_index[key]
                aa_file.seek(o)
                aa = aa_file.read(n).rstrip(b"\0\n").decode()
            yield alphabets, ca, ss, aa
    for job in jobs():
        for a, t in zip(alphabets, _tokenize(job)):
            per[a].append(t)
    out = {"keys": np.array(keys), "names": np.array(names)}
    for a in alphabets:
        lengths = np.array([len(t) for t in per[a]])
        out[f"{a}_len"] = lengths
        out[f"{a}_tok"] = np.concatenate(per[a]) if per[a] else np.zeros(0, dtype=np.int16)
    return out


def tokens_device(prefix: str, alphabets: list[str], device: str, part: int = 50000, *, prefetch=False, fused=False, stats=None) -> dict:
    """tokens() with contact5d on the device (alphabet_eval.contact5d_codes_batch) and 3Di by a lookup table,
    entries read in parts: the same arrays as the per-structure processes (tests/test_tokens_gpu.py)."""
    lut = np.full(256, len(THREEDI), np.int16)
    for i, c in enumerate(THREEDI):
        lut[ord(c)] = i
    keys, names, per = [], [], {a: [] for a in alphabets}
    began = time.perf_counter()
    clock = {"read_work": 0., "read_wait": 0., "contact5d": 0., "pack_3di": 0.}

    def chunks():
        source = iter(ae.read_structures(prefix, fast=prefetch))
        while True:
            t = time.perf_counter()
            buf = list(islice(source, part))
            clock["read_work"] += time.perf_counter() - t
            if not buf:
                return
            yield buf

    source = prefetched(chunks()) if prefetch else chunks()
    while True:
        t = time.perf_counter()
        buf = next(source, None)
        clock["read_wait"] += time.perf_counter() - t
        if buf is None:
            break
        t = time.perf_counter()
        if "contact5d" in alphabets:
            per["contact5d"].extend(ae.contact5d_codes_batch([ca for _k, _n, ca, _s in buf], device, fused=fused))
        clock["contact5d"] += time.perf_counter() - t
        t = time.perf_counter()
        if "3di" in alphabets:
            per["3di"].extend(lut[np.frombuffer(ss.encode(), np.uint8)] for _k, _n, _ca, ss in buf)
        keys.extend(k for k, _n, _ca, _s in buf)
        names.extend(n for _k, n, _ca, _s in buf)
        clock["pack_3di"] += time.perf_counter() - t
    t = time.perf_counter()
    out = {"keys": np.array(keys), "names": np.array(names)}
    for a in alphabets:
        out[f"{a}_len"] = np.array([len(t) for t in per[a]])
        out[f"{a}_tok"] = np.concatenate(per[a]) if per[a] else np.zeros(0, dtype=np.int16)
    clock["assemble"] = time.perf_counter() - t
    if stats is not None:
        stats.update(prefetch=prefetch, fused=fused, fast_decode=prefetch, entries=len(keys), seconds=clock, wall_seconds=time.perf_counter() - began,
                     read_timing="read_work overlaps compute when prefetched; read_wait is consumer wait")
    return out


def lexsort(keys, device=None):
    """NumPy's stable lexicographic order, using bounded sequential GPU sorts for large graphs."""
    if device is None or len(keys[-1]) < 1_000_000:
        return np.lexsort(keys)
    import torch
    order = torch.arange(len(keys[-1]), device=device)
    for key in keys:  # primary key last, as np.lexsort
        values = torch.as_tensor(np.ascontiguousarray(key), device=device)
        order = order[torch.argsort(values[order], stable=True)]
        del values
    result = order.cpu().numpy()
    del order
    torch.cuda.empty_cache()
    return result


def pack_arrays(tokens: dict, out: str | Path) -> dict:
    """Token arrays as a directory of .npy arrays, the tokens as bytes (X included); returns the arrays as written."""
    Path(out).mkdir(parents=True, exist_ok=True)
    packed = {}
    for name, array in tokens.items():
        array = np.asarray(array)
        if name.endswith("_tok"):
            array = array.astype(np.uint8)
        np.save(Path(out) / f"{name}.npy", array)
        packed[name] = array
    return packed


def rep_pairs_of(e: np.ndarray, nodes, *, device=None, part: int = 1 << 25):
    """Every aligned pair of the clustering (its rows as an (n, 5) float64 array"""
    from algorithms.sgseek.index.scan_cluster import as_rows
    names, rep_of, node_of_key = nodes
    # each pair's key and weight made `part` edges at a time, so the edges' temporaries stay small
    keys, weights = [np.zeros(0, np.int64)], [np.zeros(0)]
    for at in range(0, len(e), part):
        rows = as_rows(e[at:at + part])
        ends = node_of_key[rep_of[rows[:, :2].astype(np.int64)]]
        keep = ends[:, 0] != ends[:, 1]
        ends = ends[keep]
        keys.append(pair_keys(ends.min(1), ends.max(1)))
        weights.append(np.minimum(rows[keep, 2], rows[keep, 3]))
    return (names, *best_of_keys(np.concatenate(keys), np.concatenate(weights), device))


def rep_nodes_of(clu: np.ndarray, name_of_key: dict[int, str]):
    """The representatives of the hierarchy's (representative key, member key) rows"""
    rep_of = np.full(clu.max() + 1, -1, dtype=np.int64)
    rep_of[clu[:, 1]] = clu[:, 0]
    reps = np.unique(clu[:, 0])
    node_of_key = np.full(len(rep_of), -1, dtype=np.int64)
    node_of_key[reps] = np.arange(len(reps))
    take = getattr(name_of_key, "take", None)  # alphabet_eval.NameTable's, many at once
    return (take(reps) if take else [name_of_key[int(k)] for k in reps]), rep_of, node_of_key


def argsort(key, device: str | None = None) -> np.ndarray:
    """The order sorting int64 keys (ties in no set order): torch on `device` when given ("cuda": 10^8 keys in
    about a second), numpy otherwise (minutes at 10^8 on the compute box)."""
    key = np.asarray(key, np.int64)
    if device is None or len(key) < 1_000_000:
        return np.argsort(key)
    import torch
    order = torch.sort(torch.as_tensor(key, device=device)).indices.cpu().numpy()
    if device != "cpu":
        torch.cuda.empty_cache()
    return order


def best_pairs(lo, hi, w, device: str | None = None):
    """Each unordered pair (lo < hi) once at its best weight, sorted by (lo, hi): int32 nodes, float32 weights (the
    file's four decimals survive; float16 would put 0.3 at 0.2998, below tau 0.3)."""
    return best_of_keys(pair_keys(lo, hi), w, device)


def pair_keys(lo, hi) -> np.ndarray:
    """best_pairs' int64 key of each (lo, hi)."""
    return (np.asarray(lo, np.int64) << 32) | np.asarray(hi, np.int64)


def best_of_keys(key, w, device: str | None = None):
    """best_pairs from pair_keys' keys."""
    o = argsort(key, device)
    key = key[o]
    # no pairs (a clustering joined by word hits keeps no aligned pairs): no groups
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]) if len(key) else np.zeros(0, np.int64)
    best = np.maximum.reduceat(np.asarray(w, np.float64)[o], starts) if len(key) else np.zeros(0)
    key = key[starts]
    return (key >> 32).astype(np.int32), (key & 0xFFFFFFFF).astype(np.int32), best.astype(np.float32)


def hop_graph_of(names, lo, hi, w, tau: float, *, device=None):
    """The TM-edge graph over a hierarchy's representatives from rep_pairs_of's arrays, at weight >= tau:
    (representative names, name -> node, CSR pointer, neighbour, weight)."""
    m = w >= tau
    src, dst, w = np.r_[lo[m], hi[m]].astype(np.int64), np.r_[hi[m], lo[m]].astype(np.int64), np.r_[w[m], w[m]]
    o = np.argsort(src, kind="stable") if device is None else lexsort((src,), device)
    return (names, {n: i for i, n in enumerate(names)}, np.searchsorted(src[o], np.arange(len(names) + 1)),
            dst[o], w[o])
