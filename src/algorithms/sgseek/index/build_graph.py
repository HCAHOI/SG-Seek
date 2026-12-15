#!/usr/bin/env python3
"""Build the representative graph from aligned clustering edges."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]


def graph_of(edges, union, k: int, *, device=None) -> dict:
    """SG-Seek's graph"""
    from algorithms.base import structure_id
    from algorithms.sgseek.index import scan_cluster
    from algorithms.sgseek.index import gpu_scan
    names, _, ptr, dst, w = edges
    kp, kd, kw = scan_cluster.cap_rows(ptr, dst, w, k, device=device)
    src = np.repeat(np.arange(len(kp) - 1), np.diff(kp))
    a, b, x = np.r_[src, kd], np.r_[kd, src], np.r_[kw, kw]
    if union:
        bnames, _, bptr, bdst, bw = union
        index = {structure_id(n): i for i, n in enumerate(names)}
        back = np.array([index.get(structure_id(n), -1) for n in bnames], np.int64)
        bsrc = back[np.repeat(np.arange(len(bptr) - 1), np.diff(bptr))]
        bdd = back[np.asarray(bdst, np.int64)]
        ok = (bsrc >= 0) & (bdd >= 0)
        a, b, x = np.r_[a, bsrc[ok]], np.r_[b, bdd[ok]], np.r_[x, np.asarray(bw)[ok]]
    n = len(names)
    o = gpu_scan.lexsort((-x, b, a), device)          # one edge per (a, b), its best weight first
    a, b, x = a[o], b[o], x[o]
    first = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])]
    a, b, x = a[first], b[first], x[first]
    out_ptr = np.r_[0, np.cumsum(np.bincount(a, minlength=n))]
    print(f"{n} nodes, {len(b)} directed edges, median degree {np.median(np.diff(out_ptr))}")
    return {"names": np.asarray(names), "ptr": out_ptr, "dst": b.astype(np.int64), "w": x.astype(np.float32)}


def aligned_graph(aligned, *, device=None) -> dict:
    """The graph: every edge of the clustering's aligned part (gpu_scan.hop_graph_of's tuple at TM >= 0.3) over all
    of its nodes, as graph_of makes it from a part with every node and no edge."""
    names = list(aligned[0])
    if not len(aligned[3]):
        return {"names": np.asarray(names), "ptr": np.zeros(len(names) + 1, np.int64), "dst": np.zeros(0, np.int64),
                "w": np.zeros(0, np.float32)}
    none = (names, {n: i for i, n in enumerate(names)}, np.zeros(len(names) + 1, np.int64), np.zeros(0, np.int64),
            np.zeros(0, np.float32))
    return graph_of(none, aligned, 0, device=device)
