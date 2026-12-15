"""python -m algorithms.sgseek.index.index_caches: the search's caches, each keyed to the padded database the search opens."""
import sys
from pathlib import Path

import numpy as np
import pytest

from algorithms.sgseek.index import index_caches  # noqa: E402


def test_the_caches_key_the_representatives_in_the_padded_database(tmp_path):
    out = tmp_path / "idx"
    (out / "clu" / "reps").mkdir(parents=True)
    (out / "segidx").mkdir()
    # the padded database renumbers: c is 7, a 3, b 5; d is not in it
    (out / "idx-sclu-gpu.lookup").write_text("3\ta\t0\n5\tb\t0\n7\tc\t0\n")
    reps = ["c", "a", "b", "d"]
    segments = ["a", "b", "c"]   # the segment index's own (sorted) order
    graph = {"names": np.array(["b", "d"]), "ptr": np.array([0, 1, 2]), "dst": np.array([1, 0]),
             "w": np.array([0.5, 0.5], np.float32)}
    made = index_caches.make(out, reps, segments, graph)
    db = "keys-idx-sclu-gpu.npy"
    assert np.load(out / "clu" / "reps" / db).tolist() == [7, 3, 5, -1]
    assert np.load(out / "segidx" / db).tolist() == [3, 5, 7]
    beam = out / "graph.beam"
    assert np.load(beam / "ptr.npy").dtype == np.int64 and np.load(beam / "dst.npy").dtype == np.int32
    assert np.load(beam / "dst.npy").tolist() == [1, 0] and np.load(beam / db).tolist() == [5, -1]
    assert np.load(beam / "aligned.npy").tolist() == [1, 1]
    assert sorted(made) == sorted([out / "clu" / "reps" / db, out / "segidx" / db, beam / "ptr.npy", beam / "dst.npy",
                                   beam / db, beam / "aligned.npy"])
    # the segment search's targets must all be in the database
    with pytest.raises(SystemExit, match="lacks"):
        index_caches.make(out, reps, ["a", "z"], graph)


def test_edge_kinds_mark_the_aligned_edges_in_the_graph_s_order(tmp_path):
    # the graph: a - b (k-mer and aligned), a - c (k-mer only), b - c (aligned only); the aligned part names its nodes in
    # its own order and one node the graph lacks
    graph = {"names": np.array(["a", "b", "c"]), "ptr": np.array([0, 2, 4, 6]), "dst": np.array([1, 2, 0, 2, 0, 1])}
    aligned = {"names": np.array(["c", "b", "a", "z"]), "ptr": np.array([0, 2, 4, 5, 6]), "dst": np.array([1, 3, 0, 2, 1, 0])}
    kinds = index_caches.edge_kinds(graph, aligned)
    assert kinds.dtype == np.uint8 and kinds.tolist() == [1, 0, 1, 1, 0, 1]
    # an index built before the cache: from its graph.npz and graph-aligned-hop.npz, checked against graph.beam
    out = tmp_path / "idx"
    (out / "graph.beam").mkdir(parents=True)
    np.savez(out / "graph.npz", **graph)
    np.savez(out / "graph-aligned-hop.npz", **aligned)
    np.save(out / "graph.beam" / "ptr.npy", graph["ptr"].astype(np.int64))
    np.save(out / "graph.beam" / "dst.npy", graph["dst"].astype(np.int32))
    assert np.load(index_caches.write_edge_kinds(out)).tolist() == [1, 0, 1, 1, 0, 1]
    np.save(out / "graph.beam" / "dst.npy", graph["dst"][::-1].astype(np.int32))
    with pytest.raises(SystemExit, match="not the graph"):
        index_caches.write_edge_kinds(out)
