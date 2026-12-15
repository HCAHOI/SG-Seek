"""build_graph.py: the search graph."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from algorithms.sgseek.index import build_graph  # noqa: E402


def k_best_with_reverse(ptr, dst, w, k: int):
    """The reference, a loop: each node's best k neighbours by weight, then the reverse edges added (the per-node
    graph_variant the vectorised form replaced, without its diversity rule)."""
    n = len(ptr) - 1
    out = []
    for p in range(n):
        out.append(sorted(((int(dst[j]), float(w[j])) for j in range(ptr[p], ptr[p + 1])), key=lambda x: -x[1])[:k])
    both = [dict(v) for v in out]
    for p in range(n):
        for c, tm in out[p]:
            both[c].setdefault(p, tm)
    return [list(d.items()) for d in both]


def test_the_graph_matches_the_loop():
    rng = np.random.default_rng(2)
    n = 30
    pairs = {tuple(sorted(rng.choice(n, 2, replace=False))) for _ in range(90)}
    weight = {p: float(rng.integers(1, 1000)) / 1000 for p in pairs}
    adj = {i: [] for i in range(n)}
    for (a, b), x in weight.items():
        adj[a].append((b, x))
        adj[b].append((a, x))
    ptr = np.cumsum([0] + [len(adj[i]) for i in range(n)])
    dst = np.array([c for i in range(n) for c, _ in adj[i]])
    w = np.array([x for i in range(n) for _, x in adj[i]])
    names = [f"r{i}" for i in range(n)]
    z = build_graph.graph_of((names, {}, ptr, dst, w), None, 4)
    fast = [dict(zip(z["dst"][z["ptr"][i]:z["ptr"][i + 1]].tolist(), z["w"][z["ptr"][i]:z["ptr"][i + 1]].tolist()))
            for i in range(n)]
    slow = [dict(a) for a in k_best_with_reverse(ptr, dst, w, 4)]
    assert [set(f) for f in fast] == [set(s) for s in slow]


def test_large_gpu_lexsort_preserves_ties_and_float_order():
    import pytest
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from algorithms.sgseek.index import gpu_scan
    rng = np.random.default_rng(18)
    keys = (rng.integers(0, 31, 1_000_017), -rng.integers(0, 9, 1_000_017).astype(np.float64) / 8,
            rng.integers(0, 3000, 1_000_017))
    assert np.array_equal(gpu_scan.lexsort(keys, "cuda"), np.lexsort(keys))
