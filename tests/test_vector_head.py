"""algorithms.sgseek.train.vector_head: the pooling head's per-set softmax, the segment rows and the recall count.
CPU only; skipped without torch."""
import numpy as np
import pytest


def test_pool_head_pools_each_set_alone():
    torch = pytest.importorskip("torch")
    from algorithms.sgseek.train import vector_head as sv
    torch.manual_seed(3)
    head = sv.head_class()(hidden=8, width=12, heads=2, out=5)
    x = torch.randn(25, 8)
    seg = torch.tensor([1] * 10 + [0] * 15)
    both = head(x, seg, 2)
    alone = [head(x[seg == s], torch.zeros(int((seg == s).sum()), dtype=torch.long), 1) for s in (0, 1)]
    assert torch.allclose(both, torch.cat(alone), atol=1e-5)
    assert torch.allclose(both.norm(dim=1), torch.ones(2), atol=1e-5)


def test_segment_rows_and_chunks():
    torch = pytest.importorskip("torch")
    from algorithms.sgseek.train import vector_head as sv
    offs = np.array([0, 10, 25])
    rows, seg = sv.segment_rows(offs, np.array([0, 2, 1]), np.array([2, 0, 5]), np.array([5, 3, 7]), "cpu")
    assert rows.tolist() == [2, 3, 4, 25, 26, 27, 15, 16]
    assert seg.tolist() == [0, 0, 0, 1, 1, 1, 2, 2]
    assert sv.chunks_of(np.array([3, 3, 5, 1]), 6) == [(0, 2), (2, 4)]
    assert sv.chunks_of(np.array([9, 2]), 6) == [(0, 1), (1, 2)]


def test_recall_counts_bands():
    from algorithms.sgseek.train import vector_head as sv
    truth = {"a": {1: 0.55, 2: 0.75, 3: 0.45, 4: 0.31}, "b": {0: 0.9, 5: 0.2}}
    out = sv.recall([np.array([1, 3]), np.array([2, 5])], ["a", "b"], truth)
    assert out == {"0.3-0.4": [0, 1], "0.4-0.5": [1, 1], "0.5-0.7": [1, 1], "0.7-1.01": [0, 2], "all": [1, 3]}
