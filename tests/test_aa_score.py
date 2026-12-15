"""AaScore's tables, bias, mask and statistics equal MMseqs2's exactly; the scan's scores equal a reference ungapped
local alignment computed here."""
from __future__ import annotations

import ctypes
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parent)]
LIB = ROOT / "build/method/sgseek-gpu/stage/lib/libsgseek.so"
LETTERS = b"ACDEFGHIKLMNPQRSTVWY"

pytestmark = pytest.mark.box


@pytest.fixture(scope="module")
def lib():
    if not LIB.is_file():
        pytest.skip("needs the compute box's library")
    return ctypes.CDLL(str(LIB))


def _sequences(rng, count=400):
    """Random sequences of 1 to 700 residues, a third with low-complexity stretches (repeats of a short unit, runs of
    one letter), some with X, B, Z, U and lowercase letters; then runs of one letter at either end."""
    out = []
    for i in range(count):
        n = int(rng.integers(1, 700))
        s = bytearray(rng.choice(list(LETTERS), n).tolist())
        if i % 3 == 0 and n > 30:
            unit = bytes(rng.choice(list(LETTERS), int(rng.integers(1, 6))).tolist())
            at, k = int(rng.integers(0, n - 20)), int(rng.integers(10, min(120, n)))
            s[at:at + k] = (unit * (k // len(unit) + 1))[:len(s[at:at + k])]
        if i % 7 == 0:
            for _ in range(3):
                s[int(rng.integers(0, n))] = rng.choice(list(b"XBZUOJxa"))
        out.append(bytes(s))
    # runs of one letter at the start, inside and at the end (more than 6 are masked, a leading run of A never)
    out += [b"A" * 9 + b"CDEFG", b"C" * 9 + b"DEFGH", b"DEF" + b"L" * 7 + b"PQ", b"DEF" + b"L" * 6 + b"PQ", b"KR" + b"S" * 8,
            b"A" * 12, b"W" * 7]
    return out


def test_tables_equal_mmseqs2s(lib):
    from mmseqs_tables import tables
    ours, theirs = tables(str(LIB), 0), tables(str(LIB), 1)
    assert np.array_equal(ours["code"][:255], theirs["code"][:255]) and ours["code"][255] == 20
    for name in ("blosum", "background", "ratio"):
        assert np.array_equal(ours[name], theirs[name]), name


def test_local_bias_equals_calc_local_aa_bias_correction(lib):
    call = lib.sgseek_aa_bias
    call.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
    from mmseqs_tables import tables
    code = tables(str(LIB), 0)["code"]
    for s in _sequences(np.random.default_rng(3)):
        codes = code[np.frombuffer(s, np.uint8)].tobytes()
        ours, theirs = np.zeros(len(s), np.float32), np.zeros(len(s), np.float32)
        assert call(0, codes, len(s), ours.ctypes.data) == 0 and call(1, codes, len(s), theirs.ctypes.data) == 0
        assert np.array_equal(ours.view(np.int32), theirs.view(np.int32))


def test_mask_equals_makepaddedseqdbs(lib):
    call = lib.sgseek_aa_mask
    call.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
    masked = 0
    for s in _sequences(np.random.default_rng(5)):
        ours, theirs = np.zeros(len(s), np.uint8), np.zeros(len(s), np.uint8)
        assert call(0, s, len(s), ours.ctypes.data) == 0 and call(1, s, len(s), theirs.ctypes.data) == 0
        assert np.array_equal(ours, theirs)
        masked += int((ours == 20).sum())
    assert masked > 1000  # the low-complexity stretches were masked


def test_statistics_equal_evalue_computation(lib):
    call = lib.sgseek_aa_stats
    call.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong, ctypes.c_longlong,
                     ctypes.c_void_p, ctypes.c_void_p]
    rng = np.random.default_rng(7)
    scores = np.concatenate([np.arange(0, 3001, dtype=np.float64), rng.integers(0, 20000, 2000).astype(np.float64)])
    for dbresidues in (982, 171_000_000, 1_500_000_000, 5_000_000_000):
        qlens = rng.integers(1, 3000, len(scores)).astype(np.float64)
        ours = [np.zeros(len(scores)) for _ in range(2)]
        theirs = [np.zeros(len(scores)) for _ in range(2)]
        assert call(0, scores.ctypes.data, qlens.ctypes.data, len(scores), dbresidues, *(a.ctypes.data for a in ours)) == 0
        assert call(1, scores.ctypes.data, qlens.ctypes.data, len(scores), dbresidues, *(a.ctypes.data for a in theirs)) == 0
        assert np.array_equal(ours[0], theirs[0]) and np.array_equal(ours[1], theirs[1])


def test_scan_scores_are_the_profiles_best_ungapped_segments(lib, tmp_path):
    if not shutil.which("nvidia-smi"):
        pytest.skip("needs a GPU")
    from mmseqs_tables import tables
    from algorithms.sgseek import engine
    t = tables(str(LIB), 0)
    rng = np.random.default_rng(11)
    targets = _sequences(rng, 300)
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in targets])]).astype(np.int64)
    codes, _masked = engine.aa_tokens(str(LIB), np.frombuffer(b"".join(targets), np.uint8), offsets)
    np.save(tmp_path / "aa_tok.npy", codes)
    np.save(tmp_path / "aa_len.npy", np.diff(offsets))
    # half precision is exact only up to 2048, so no score may pass it
    queries = [targets[5][:200], _sequences(rng, 1)[0][:250], targets[40][:250], bytes(rng.choice(list(LETTERS), 900).tolist())]
    # random queries at each one-track tile shape's edges
    queries += [bytes(rng.choice(list(LETTERS), n).tolist())
                for n in (3, 32, 33, 65, 96, 97, 160, 161, 224, 225, 320, 321, 448, 449, 512, 513)]
    qoff = np.concatenate([[0], np.cumsum([len(s) for s in queries])]).astype(np.int64)
    counts, entries, scores, _seconds = engine.aa_scan(str(LIB), tmp_path, np.frombuffer(b"".join(queries), np.uint8),
                                                       qoff, 50, 30)
    # the same directory with its letters packed six to a word: the same lists
    from algorithms.sgseek import sequence_bypass
    packed = tmp_path / "packed"
    packed.mkdir()
    np.save(packed / "aa_pack.npy", sequence_bypass.pack_letters(codes, np.diff(offsets)))
    np.save(packed / "aa_len.npy", np.diff(offsets))
    again = engine.aa_scan(str(LIB), packed, np.frombuffer(b"".join(queries), np.uint8), qoff, 50, 30)
    for x, y in zip((counts, entries, scores), again[:3]):
        assert np.array_equal(x, y)
    bias = lib.sgseek_aa_bias
    bias.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
    for q, s in enumerate(queries):
        qc = t["code"][np.frombuffer(s, np.uint8)]
        b = np.zeros(len(s), np.float32)
        bias(0, qc.tobytes(), len(s), b.ctypes.data)
        b = b.astype(np.float64)
        rounded = np.where(b < 0, b - 0.5, b + 0.5).astype(np.int16)
        profile = (t["blosum"][:, qc] + rounded[None, :]).astype(np.int8).astype(np.int64)  # [letter, position]
        best = []
        for k in range(len(targets)):
            tc = codes[offsets[k]:offsets[k + 1]]
            score = profile[tc]  # [target position, query position]
            h = np.zeros(len(s) + 1, np.int64)
            top = 0
            for row in score:
                h[1:] = np.maximum(h[:-1] + row, 0)
                top = max(top, int(h.max()))
            best.append(top)
        best = np.array(best)
        assert best.max() < 2048
        expected = np.sort(best[best > 30])[::-1][:50]
        got = scores[q, :counts[q]]
        assert np.array_equal(got.astype(np.int64), expected), q
        assert np.array_equal(best[entries[q, :counts[q]]], got.astype(np.int64))
