"""alphabet_eval.contact5d_codes_batch on the GPU gives tokens_contact5d's letters, entry for entry."""
import sys
from pathlib import Path

import numpy as np
import pytest

from algorithms.sgseek.index import alphabet_eval as ae  # noqa: E402

torch = pytest.importorskip("torch")


def cpu_codes(ca):
    letters = ae.LETTERS[:15]
    return np.array([letters.index(c) if c in letters else 15 for c in ae.tokens_contact5d(ca)], np.int16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@pytest.mark.parametrize("fused", [False, True])
def test_batch_equals_per_entry(fused):
    rng = np.random.default_rng(11)
    cas = []
    for n in [1, 2, 3, 4, 5, 6, 7, 8, 13, 40, 120, 300, 700] + list(rng.integers(3, 400, 60)):
        steps = rng.normal(size=(n, 3))
        steps *= 3.8 / np.linalg.norm(steps, axis=1, keepdims=True)
        cas.append(np.cumsum(steps, axis=0))
    # integer grid walks: exact distance ties, where the first minimum must win
    for n in (30, 90):
        cas.append(np.cumsum(rng.integers(-2, 3, size=(n, 3)), axis=0).astype(np.float64))
    t = np.arange(40)
    cas.append(np.stack([2.3 * np.cos(t * 100 / 180 * np.pi), 2.3 * np.sin(t * 100 / 180 * np.pi), 1.5 * t], axis=1))
    for budget in (1 << 26, 5000):
        got = ae.contact5d_codes_batch(cas, "cuda", budget, fused=fused)
        assert [len(g) for g in got] == [len(c) for c in cas]
        for c, g in zip(cas, got):
            assert np.array_equal(g, cpu_codes(c)), len(c)


def test_token_prefetch_preserves_chunk_boundaries_and_order(monkeypatch):
    from algorithms.sgseek.index import gpu_scan
    rows = [(i, str(i), np.zeros((7 + i, 3)), "A" * (7 + i)) for i in range(11)]
    monkeypatch.setattr(ae, "read_structures", lambda prefix, **kw: iter(rows))
    monkeypatch.setattr(ae, "contact5d_codes_batch",
                        lambda cas, device, **kw: [np.arange(len(c), dtype=np.int16) for c in cas])
    reference = gpu_scan.tokens_device("unused", ["3di", "contact5d"], "cpu", part=3)
    report = {}
    pipelined = gpu_scan.tokens_device("unused", ["3di", "contact5d"], "cpu", part=3, prefetch=True, stats=report)
    assert all(np.array_equal(reference[k], pipelined[k]) for k in reference)
    assert report["entries"] == len(rows)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_fused_partner_positions_keep_first_tie_and_short_chain_sentinels():
    from algorithms.sgseek.partners import partners
    rng = np.random.default_rng(7)
    ca = rng.integers(-3, 4, size=(3, 67, 3)).astype(np.float64)
    ca[0] = 0  # all distances tie: the first allowed residue must win
    c = torch.tensor(ca, device="cuda")
    lengths = torch.tensor([67, 31, 4], device="cuda")
    ar = torch.arange(67, device="cuda")
    d = ((c[:, :, None] - c[:, None]) ** 2).sum(-1).sqrt()
    valid = ar[None] < lengths[:, None]
    d.masked_fill_(((ar[:, None] - ar[None]).abs() < 6)[None] | ~valid[:, None, :], float("inf"))
    best = d.argmin(2)
    ok = torch.isfinite(d.gather(2, best[..., None]).squeeze(2)) & valid
    expected = torch.where(ok, best, -1)
    assert torch.equal(partners(c, lengths), expected)
