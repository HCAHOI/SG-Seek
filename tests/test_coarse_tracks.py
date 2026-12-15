"""The coarse alignment's tracks off the device: learned_letters.py's TM weights, the log-odds matrix every candidate's
track gets, the hard and soft mutual information of aligned letters, and the alignment head's shape. CPU only; the
soft terms are skipped without torch."""
import sys
from pathlib import Path

import numpy as np
import pytest


from algorithms.sgseek.index import learned_letters as ll  # noqa: E402


def test_tm_term_is_tm_alignment_s_per_pair_score():
    L = np.array([100, 100, 300])
    d0 = 1.24 * np.cbrt(L - 15) - 1.8
    w = ll.tm_term(np.array([0.0, d0[1], 2 * d0[2]]), L)
    assert np.allclose(w, [1.0, 0.5, 0.2])
    assert ll.tm_term(np.array([1.0]), np.array([10]))[0] == pytest.approx(1 / (1 + 4.0))   # d0 floor 0.5


def test_log_odds_matrix_is_symmetric_in_quarter_bits():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 6, 20000)
    y = np.where(rng.random(20000) < 0.6, x, rng.integers(0, 6, 20000))   # aligned letters agree more than chance
    w = rng.random(20000)
    M, st = ll.log_odds_matrix(x, y, w, 6)
    assert M.dtype == np.int16 and np.array_equal(M, M.T)
    assert (np.diag(M) > 0).all() and (M[~np.eye(6, dtype=bool)] < 0).all()
    raw = np.bincount(x * 6 + y, weights=w, minlength=36).reshape(6, 6)
    J = raw + raw.T + 1.0
    P = J / J.sum()
    m = P.sum(1)
    assert np.array_equal(M, np.rint(4 * np.log2(P / np.outer(m, m))).astype(np.int16))
    assert st["expected_bits"] < 0 < st["mi_bits"] and st["letters_used"] == 6


def test_joint_mi_bits_of_agreeing_and_independent_letters():
    k = 8
    x = np.repeat(np.arange(k), 10 * k)
    assert ll.joint_mi_bits(ll.symmetric_joint(x, x, np.ones(len(x)), k)) == pytest.approx(3.0)
    y = np.tile(np.arange(k), 10 * k)
    assert ll.joint_mi_bits(ll.symmetric_joint(x, y, np.ones(len(x)), k)) == pytest.approx(0.0, abs=1e-12)


def test_soft_mi_of_one_hot_letters_is_the_hard_one():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    k = 5
    x, y = rng.integers(0, k, 3000), rng.integers(0, k, 3000)
    y[:1500] = x[:1500]
    w = rng.random(3000)
    eye = torch.eye(k, dtype=torch.float64)
    soft = ll.soft_mi(eye[x], eye[y], torch.as_tensor(w))
    assert float(soft) / np.log(2) == pytest.approx(ll.joint_mi_bits(ll.symmetric_joint(x, y, w, k)), abs=1e-9)


def test_align_head_reads_the_trunk_width_and_gives_its_letters():
    torch = pytest.importorskip("torch")
    head = ll.align_head_class()(32)
    assert head.config == {"hidden": 32, "letters": ll.ALIGN_LETTERS, "source": "trunk"}
    assert head(torch.randn(7, 32)).shape == (7, ll.ALIGN_LETTERS)
    model = ll.model_class()(hidden=32, sizes=(7, 5), state_norm=True)
    z = 2.0 + torch.randn(40, 32)
    assert torch.allclose(ll.standardized(model, z), (z - model.state_mean) / torch.sqrt(model.state_var + 1e-5))
    with pytest.raises(SystemExit):
        ll.standardized(ll.model_class()(hidden=32, sizes=(7, 5)), z)
