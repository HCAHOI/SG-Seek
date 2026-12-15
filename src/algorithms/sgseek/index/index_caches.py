"""The search's caches, made with the index (python -m algorithms.sgseek.index.build_index's last step) once its
cluster-search database is padded (afdb_cluster_db.finalize)"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def keys_of(target: str) -> dict[str, int]:
    """The database's keys by name, from its lookup."""
    keys = {}
    with open(target + ".lookup") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 2:
                keys[fields[1]] = int(fields[0])
    return keys


def make(out: str | Path, reps: list[str], segments: list[str], graph: dict) -> list[Path]:
    """The three caches of the index at out from what the build made: the packed letters' names (reps), the segment
    index's (segments) and the graph's arrays (graph: names, ptr, dst); returns their paths."""
    out = Path(out)
    target = str(out / f"{out.name}-sclu-gpu")
    db = Path(target).name
    keys = keys_of(target)
    made = []
    letters = out / "clu" / "reps"
    np.save(letters / f"keys-{db}.npy", np.array([keys.get(n, -1) for n in reps], dtype=np.int64))
    made.append(letters / f"keys-{db}.npy")
    missing = [n for n in segments if n not in keys]
    if missing:
        raise SystemExit(f"the segment index names {len(missing)} representatives {target} lacks: {missing[:3]}")
    np.save(out / "segidx" / f"keys-{db}.npy", np.array([keys[n] for n in segments], dtype=np.int64))
    made.append(out / "segidx" / f"keys-{db}.npy")
    return made + graph_cache(out / "graph.beam", target, graph, keys)


def graph_cache(beam: Path, target: str, graph: dict, keys: dict[str, int] | None = None) -> list[Path]:
    """<beam>/{ptr,dst,keys-<db>,aligned}.npy for the graph of aligned edges (graph: names, ptr, dst) on the padded
    database target; returns their paths."""
    db = Path(target).name
    keys = keys_of(target) if keys is None else keys
    beam.mkdir(exist_ok=True)
    np.save(beam / "ptr.npy", graph["ptr"].astype(np.int64))
    np.save(beam / "dst.npy", graph["dst"].astype(np.int32))
    np.save(beam / f"keys-{db}.npy", np.array([keys.get(str(n), -1) for n in graph["names"]], dtype=np.int64))
    np.save(beam / "aligned.npy", np.ones(len(graph["dst"]), np.uint8))
    return [beam / "ptr.npy", beam / "dst.npy", beam / f"keys-{db}.npy", beam / "aligned.npy"]


def edge_kinds(graph, aligned) -> np.ndarray:
    """Each edge of the graph (graph: names, ptr, dst) 1 if the clustering aligned it (aligned:
    graph-aligned-hop.npz's names, ptr, dst, which build_graph.graph_of added), else 0; uint8 in dst's order."""
    from algorithms.base import structure_id
    names = np.asarray(graph["names"])
    n = len(names)
    index = {structure_id(str(name)): i for i, name in enumerate(names)}
    back = np.array([index.get(structure_id(str(name)), -1) for name in aligned["names"]], np.int64)
    bptr = np.asarray(aligned["ptr"], np.int64)
    a, b = back[np.repeat(np.arange(len(bptr) - 1), np.diff(bptr))], back[np.asarray(aligned["dst"], np.int64)]
    ok = (a >= 0) & (b >= 0)
    pairs = np.unique(a[ok] * n + b[ok])
    src = np.repeat(np.arange(n, dtype=np.int64), np.diff(np.asarray(graph["ptr"], np.int64)))
    return np.isin(src * n + np.asarray(graph["dst"], np.int64), pairs).astype(np.uint8)


def write_edge_kinds(out: str | Path) -> Path:
    """graph.beam/aligned.npy for an index built before it, from its graph.npz and graph-aligned-hop.npz; graph.npz
    must be the graph graph.beam holds."""
    out = Path(out)
    graph, beam = np.load(out / "graph.npz"), out / "graph.beam"
    if not (np.array_equal(graph["ptr"], np.load(beam / "ptr.npy")) and np.array_equal(graph["dst"], np.load(beam / "dst.npy"))):
        raise SystemExit(f"{out}/graph.npz is not the graph {beam} holds")
    kinds = edge_kinds(graph, np.load(out / "graph-aligned-hop.npz"))
    np.save(beam / "aligned.npy", kinds)
    print(f"{beam / 'aligned.npy'}: {len(kinds)} edges, {int(kinds.sum())} aligned")
    return beam / "aligned.npy"
