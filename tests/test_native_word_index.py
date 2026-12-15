"""The engine's word index (engine.WordIndex, method/sgseek/src/libmycu/cuwords) lists exactly what torch's
(scan_mates.GPUAdaptiveWordIndex, the reference) lists: offsets, targets and scores byte for byte, the word counts, the
lists chosen by given totals, the backward pass's slabs and the statistics, for single alphabets and codes read by
factors with and without a tail. Marked box: they need the engine's build (benchmark build --algorithm sgseek-gpu,
or SGSEEK_LIB) and a CUDA device."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from algorithms.sgseek.index import scan_cluster  # noqa: E402
from algorithms.sgseek.index import scan_mates  # noqa: E402

LIB = Path(os.environ.get("SGSEEK_LIB", ROOT / "build/method/sgseek-gpu/stage/lib/libsgseek.so"))


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


pytestmark = [pytest.mark.box, pytest.mark.skipif(not LIB.is_file() or not _cuda(),
                                                  reason="the engine's build and a CUDA device")]


def _letters(rng, kind: str, lens: np.ndarray) -> tuple[dict, str, dict]:
    """Toy letters: the joint 3Di x contact5d alphabet, 3Di alone, or a code read by factors (3 x 2), X now and then."""
    total = int(lens.sum())
    if kind == "factors":
        t = {"learned_a_len": lens, "learned_b_len": lens, "learned_sizes": np.array([3, 2]),
             "learned_partial": np.array(True), "learned_a_tok": rng.integers(0, 4, total).astype(np.uint8),
             "learned_b_tok": rng.integers(0, 3, total).astype(np.uint8)}
        return t, "learned", {"kmax": 6}
    t = {"3di_len": lens, "contact5d_len": lens, "3di_tok": rng.integers(0, 4, total).astype(np.int16),
         "contact5d_tok": rng.integers(0, 3, total).astype(np.int16)}
    t["3di_tok"][rng.random(total) < 0.02] = 20
    t["contact5d_tok"][rng.random(total) < 0.02] = 15
    return t, ("joint" if kind == "joint" else "3di"), {}


def _pair(t, alphabet, kw, m=None, listed=20):
    from algorithms.sgseek import engine
    torch_index = scan_mates.GPUAdaptiveWordIndex(t, m, band=4, listed=listed, alphabet=alphabet, **kw)
    native = engine.WordIndex(LIB, *scan_mates.word_letters(t, alphabet, kw.get("kmax")), m, band=4, listed=listed)
    torch_index.keep_scores = native.keep_scores = False
    return torch_index, native


def _equal(a, b, what):
    assert len(a) == len(b), what
    for x, y in zip(a, b):
        assert x.dtype == y.dtype and x.tobytes() == y.tobytes(), what


def _stats(last: dict) -> dict:
    return {k: v for k, v in last.items() if k != "lists_seconds"}


CASES = [("joint", 63), ("3di", 63), ("factors", 63), ("factors", 7)]


@pytest.mark.parametrize("kind, head_bits", CASES)
def test_lists_counts_and_totals_equal_torch_s(monkeypatch, kind, head_bits):
    monkeypatch.setattr(scan_mates, "HEAD_BITS", head_bits)
    rng = np.random.default_rng(31)
    lens = np.r_[0, 1, 2, rng.integers(3, 80, 400)]
    t, alphabet, kw = _letters(rng, kind, lens)
    for m, chunk, part in ((None, 1 << 27, 1 << 26), (5, 300, 1 << 10), (40, 1 << 27, 7)):
        a, b = _pair(t, alphabet, kw, m)
        assert (a.head < a.kmax) == (b.head < b.kmax) == (head_bits < 63 and kind == "factors")
        a.chunk = b.chunk = chunk
        a.part = b.part = part
        order = rng.permutation(len(lens))
        for step in range(4):
            stored = order[:(step + 1) * 60]
            a.add(stored)
            b.add(stored)
            queries = order[200 + step * 40:200 + (step + 1) * 40]   # not stored: one another's targets
            queries = np.r_[queries, stored[-10:]]
            allowed = rng.random(len(lens)) < 0.9
            got_a, read_a = a.rank(queries, 9, allowed=allowed, arrays=True, scores=True)
            got_b, read_b = b.rank(queries, 9, allowed=allowed, arrays=True, scores=True)
            _equal(got_a, got_b, (m, chunk, step))
            assert read_a == read_b and _stats(a.last) == _stats(b.last), (m, chunk, step)
            cap = 1 + (m if m is not None else a.derived_m(None, np.zeros(0, np.int64)))
            counts_a, counts_b = a.word_counts(stored[:30], cap), b.word_counts(stored[:30], cap)
            assert counts_a.dtype == counts_b.dtype and np.array_equal(counts_a, counts_b)
            for totals in (counts_a, rng.integers(0, 12, counts_a.shape)):
                ta, _ = a.rank(stored[:30], 9, allowed=allowed, arrays=True, scores=True, totals=totals)
                tb, _ = b.rank(stored[:30], 9, allowed=allowed, arrays=True, scores=True, totals=totals)
                _equal(ta, tb, ("totals", m, step))
        b.keep_scores = a.keep_scores = True
        queries = np.arange(0, len(lens), 7)
        la, _ = a.rank(queries, 5)
        lb, _ = b.rank(queries, 5)
        assert la == lb and a.last_scores == b.last_scores
        footprint = b.bytes()
        assert footprint["resident"] == footprint["windows"] * b.window_bytes()


@pytest.mark.parametrize("kind, head_bits", CASES)
def test_slabbed_backward_lists_equal_torch_s(monkeypatch, kind, head_bits):
    """scan_cluster.backward_lists with each index kind, whatever the slabs' size: the same lists."""
    monkeypatch.setattr(scan_mates, "HEAD_BITS", head_bits)
    rng = np.random.default_rng(23)
    lens = rng.integers(3, 60, 400)
    t, alphabet, kw = _letters(rng, kind, lens)
    base = np.arange(0, len(lens), 3)
    pending = np.setdiff1d(np.arange(len(lens)), base)
    pending = pending[np.argsort(-lens[pending], kind="stable")]
    batches = [base[:40], base[40:90], base[90:]]
    allowed = rng.random(len(lens)) < 0.85
    for residues in (None, 4000, 300, 1):
        a, b = _pair(t, alphabet, kw)
        a.add(base)
        b.add(base)
        got_a = scan_cluster.backward_lists(a, batches, lambda q: allowed, pending, lens, residues, 20)
        got_b = scan_cluster.backward_lists(b, batches, lambda q: allowed, pending, lens, residues, 20)
        for x, y in zip(got_a, got_b):
            _equal(x, y, residues)


def test_the_index_hands_its_scratch_back():
    """After an add or a rank the device holds the segments alone: its free memory less the segments' bytes is what it
    was before the index was opened (within a few MB of the stream and context)."""
    from algorithms.sgseek import engine
    rng = np.random.default_rng(2)
    lens = rng.integers(50, 400, 3000)
    t, alphabet, _kw = _letters(rng, "joint", lens)
    before = engine.WordIndex(LIB, *scan_mates.word_letters(t, alphabet), None).bytes()["device_free"]
    index = engine.WordIndex(LIB, *scan_mates.word_letters(t, alphabet), None, listed=100)
    for start in range(0, len(lens), 500):
        index.add(np.arange(start, start + 500))
        index.rank(np.arange(start, start + 100), 100, arrays=True)
        after = index.bytes()
        assert abs(before - after["device_free"] - after["resident"]) < (64 << 20), (before, after)
