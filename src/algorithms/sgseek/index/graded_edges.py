"""The ranking's edge table: an index's verified edges with their TM_avg, as sgseek --rank-graded reads it.

    python -m algorithms.sgseek.index.graded_edges INDEX [OUT]      (OUT: INDEX/clu/graded)

INDEX/clu/edges.npy (every entry against its verified candidates); each edge undirected, its weight the larger TM_avg
of its two directions. Writes OUT/names.txt (one structure id a node, the names the hits table writes), ptr.npy
(int64, nodes + 1), dst.npy (int32) and w.npy (float32): CSR by node; graded.json, its record. An index-build output
(build_index writes it last).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from algorithms import structure_id


def write(index: Path, out: Path | None = None) -> dict:
    clu = Path(index) / "clu"
    out = Path(out) if out else clu / "graded"
    keys, names = [], []
    for line in (clu / "db.lookup").open():
        f = line.split("\t")
        if len(f) >= 2:
            keys.append(int(f[0]))
            names.append(structure_id(f[1]))
    node = {k: i for i, k in enumerate(keys)}
    e = np.load(clu / "edges.npy")
    z = (e["tm_query"].astype(np.float64) + e["tm_refn"]) / 2e4
    ok = (e["query"] != e["candidate"]) & ~np.isnan(z)
    u = np.array([node[int(k)] for k in e["query"][ok]], np.int64)
    v = np.array([node[int(k)] for k in e["candidate"][ok]], np.int64)
    w = z[ok].astype(np.float32)
    src, dst, ww = np.concatenate([u, v]), np.concatenate([v, u]), np.concatenate([w, w])
    # one entry per (src, dst), the larger weight
    order = np.lexsort((-ww, dst, src))
    src, dst, ww = src[order], dst[order], ww[order]
    first = np.r_[True, (src[1:] != src[:-1]) | (dst[1:] != dst[:-1])]
    src, dst, ww = src[first], dst[first], ww[first]
    ptr = np.zeros(len(names) + 1, np.int64)
    np.cumsum(np.bincount(src, minlength=len(names)), out=ptr[1:])
    out.mkdir(parents=True, exist_ok=True)
    (out / "names.txt").write_text("".join(n + "\n" for n in names))
    np.save(out / "ptr.npy", ptr)
    np.save(out / "dst.npy", dst.astype(np.int32))
    np.save(out / "w.npy", ww.astype(np.float32))
    record = {"score": "edge TM_avg", "nodes": len(names), "directed_edges": int(len(dst)),
              "names_unique": len(set(names)) == len(names)}
    (out / "graded.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("index", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    a = p.parse_args()
    print(json.dumps(write(a.index, a.out)))


if __name__ == "__main__":
    main()
