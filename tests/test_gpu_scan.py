"""gpu_scan: the parts that run without a GPU."""
import sys
from pathlib import Path

import numpy as np
import pytest



def test_pack_round_trip(tmp_path):
    from algorithms.sgseek.index import gpu_scan
    arrays = {"names": np.array(["a", "bb"]), "keys": np.array([3, 4]), "x_len": np.array([2, 1]),
              "x_tok": np.array([1, 15, 20], dtype=np.int16)}
    packed = gpu_scan.pack_arrays(arrays, tmp_path / "t")
    got = {f.stem: np.load(f) for f in (tmp_path / "t").glob("*.npy")}
    assert got["x_tok"].dtype == np.uint8 and list(got["x_tok"]) == [1, 15, 20]
    assert list(got["names"]) == ["a", "bb"] and list(got["keys"]) == [3, 4]
    assert all(np.array_equal(packed[k], got[k]) for k in arrays)  # what it hands on is what it wrote


def test_hop_graph_of_the_hierarchys_pairs():
    """Five representatives A-E (keys 0-4; 5 a member of A, 6 of C): A-B 0.5 through the member, B-C 0.45, C-D 0.35
    through the member, C-E 0.2, a joined A-member edge (inside one cluster) and D-E at exactly 0.3."""
    from algorithms.sgseek.index import gpu_scan
    clu = np.array([[0, 0], [0, 5], [1, 1], [2, 2], [2, 6], [3, 3], [4, 4]])
    names = {k: n for k, n in enumerate("ABCDExy")}
    e = np.array([[5, 1, 0.6, 0.5, 0], [1, 2, 0.45, 0.7, 0], [6, 3, 0.35, 0.4, 0], [2, 4, 0.2, 0.9, 0],
                  [5, 0, 0.9, 0.9, 1], [1, 0, 0.3, 0.2, 0], [3, 4, 0.3, 0.5, 0]])
    pairs_ = gpu_scan.rep_pairs_of(e, gpu_scan.rep_nodes_of(clu, names))
    assert (pairs_[1].dtype, pairs_[2].dtype, pairs_[3].dtype) == (np.int32, np.int32, np.float32)
    assert (pairs_[1] < pairs_[2]).all() and [pairs_[0][i] for i in pairs_[1]] == ["A", "B", "C", "C", "D"]
    # the edges file's records, and the edges a few at a time, give the same pairs
    from algorithms.sgseek.index import scan_cluster
    for edges, part in ((scan_cluster.edge_records(e), 1 << 25), (e, 2), (scan_cluster.edge_records(e), 3)):
        other = gpu_scan.rep_pairs_of(edges, gpu_scan.rep_nodes_of(clu, names), part=part)
        assert other[0] == pairs_[0] and all(np.array_equal(a, b) for a, b in zip(other[1:], pairs_[1:]))

    def undirected(graph):  # each undirected edge once, at its weight
        names_, node_of, ptr, dst, w = graph
        assert names_ == list("ABCDE") and node_of == {n: i for i, n in enumerate(names_)}
        return sorted({(*sorted((names_[i], names_[d])), round(float(x), 4))
                       for i in range(len(names_)) for d, x in zip(dst[ptr[i]:ptr[i + 1]], w[ptr[i]:ptr[i + 1]])})
    # each pair at min(tm_query, tm_refn) of its best edge; D-E at exactly tau stays
    assert undirected(gpu_scan.hop_graph_of(*pairs_, 0.4)) == [("A", "B", 0.5), ("B", "C", 0.45)]
    assert undirected(gpu_scan.hop_graph_of(*pairs_, 0.3)) == [("A", "B", 0.5), ("B", "C", 0.45), ("C", "D", 0.35),
                                                              ("D", "E", 0.3)]


def test_best_pairs_keeps_each_pair_once_at_its_best_weight_in_order():
    import numpy as np
    from algorithms.sgseek.index import gpu_scan
    rng = np.random.default_rng(3)
    a, b = rng.integers(0, 40, 3000), rng.integers(0, 40, 3000)
    keep = a != b
    lo, hi, w = np.minimum(a, b)[keep], np.maximum(a, b)[keep], rng.integers(0, 50, 3000)[keep] / 50
    best = {}
    for x, y, v in zip(lo.tolist(), hi.tolist(), w.tolist()):
        best[x, y] = max(best.get((x, y), -1.0), v)
    plo, phi, pw = gpu_scan.best_pairs(lo, hi, w)
    assert list(zip(plo.tolist(), phi.tolist())) == sorted(best)
    assert np.allclose(pw, [best[k] for k in sorted(best)]) and pw.dtype == np.float32 and plo.dtype == np.int32


def test_argsort_on_the_gpu_orders_as_numpy():
    import numpy as np
    from algorithms.sgseek.index import gpu_scan
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    key = np.random.default_rng(5).permutation(3_000_000).astype(np.int64) * 7
    assert np.array_equal(key[gpu_scan.argsort(key, "cuda")], np.sort(key))
