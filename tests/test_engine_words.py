"""engine.WordIndex, the engine's word index behind scan_cluster's --word-index native: its arguments to the library
and what it makes of the answers, against the stub libsgseek.so (tests/native/stub_sgseek.c logs every
sgseek_words_* call). The lists themselves are compared with torch's index on the compute box
(tests/test_native_word_index.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from algorithms.sgseek import engine  # noqa: E402
from algorithms.sgseek.index import scan_cluster  # noqa: E402
from algorithms.sgseek.index import scan_mates  # noqa: E402


@pytest.fixture
def stub(tmp_path, monkeypatch):
    import engine_stub
    library = engine_stub.build(tmp_path / "build")
    log = tmp_path / "words.log"
    monkeypatch.setenv("STUB_SGSEEK_WORDS", str(log))

    def calls():
        lines = log.read_text().splitlines() if log.exists() else []
        log.write_text("")
        return lines
    return library, calls


def _letters(lens, seed=0):
    rng = np.random.default_rng(seed)
    total = int(np.sum(lens))
    return {"keys": np.arange(len(lens)), "3di_len": np.asarray(lens), "contact5d_len": np.asarray(lens),
            "3di_tok": rng.integers(0, 20, total).astype(np.int16), "contact5d_tok": rng.integers(0, 15, total).astype(np.int16)}


def test_open_add_and_plan(stub):
    library, calls = stub
    lens = [30, 40, 50, 20, 10]
    t = _letters(lens)
    tok, lengths, sizes, kmax, head = scan_mates.word_letters(t, "joint")
    index = engine.WordIndex(library, tok, lengths, sizes, kmax, head, None, listed=100)
    # no session; two bytes a letter (302 joint letters), 150 residues, one letter a residue, the default kmax
    assert calls() == [f"open 0 2 5 150 1 5 5 4 300 {int(tok[0])}", f"plan {1 << 26} {1 << 26}"]
    index.chunk = 60   # runs of at most 60 residues: [0], [1] (30 + 40 crosses 60), then [2], [3, 4]
    index.add([0, 1, 2])
    index.add([2, 3, 4])   # 2 is stored: only 3 and 4
    assert calls() == [f"plan 60 {1 << 26}", "add 0", "add 1", "add 2", "add 3 4"]
    assert index.stored.tolist() == [True] * 5
    index.part = 1 << 24
    assert calls() == [f"plan 60 {1 << 24}"]
    assert index.window_bytes() == 14 and index.bytes()["device_free"] == 60   # code, int16 position, id
    index.close()
    assert calls() == ["close 0"]


def test_rank_arguments_and_answers(stub):
    library, calls = stub
    lens = [30, 40, 50, 20, 10, 25]
    t = _letters(lens)
    index = engine.WordIndex(library, *scan_mates.word_letters(t, "joint"), None, listed=100)
    index.add([0, 1, 2, 3])
    calls()
    allowed = np.array([True, False, True, True, True, True])
    queries = np.array([3, 5, 0])
    # m derived as the torch index derives it: from the allowed targets
    m = index.derived_m(allowed, np.array([5]))
    T, L = 5, np.mean([30, 50, 20, 10, 25])
    assert m == max(1, int(np.ceil(np.sqrt(2.0 * T * 100 / (4 * L)))))
    (offsets, targets, scores), read = index.rank(queries, top=5, allowed=allowed, arrays=True, scores=True)
    # the fresh structures are the queries not added (5); allowed holds five
    assert calls() == [f"rank 3 1 5 5 {m} 0 -1 -1: 5", "take 1 1 1 0"]
    # the stub lists (q + 1) % 6 and (q + 2) % 6, scores 3 and 2, those allowed: 3 -> 4 5; 5 -> 0 (1 not allowed); 0 -> 2
    assert offsets.tolist() == [0, 2, 3, 4] and targets.tolist() == [4, 5, 0, 2] and scores.tolist() == [3, 2, 3, 2]
    assert read == 5.0
    assert index.last == {"positions": 6, "skipped": 3, "m": m, "read_2": 3, "read_3": 0, "read_4": 0, "read_5": 0,
                          "lists_seconds": index.last["lists_seconds"]}
    assert index.last_scores == {3: {4: 3, 5: 2}, 5: {0: 3}, 0: {2: 2}}
    lists, _ = index.rank(queries, top=1)
    assert lists == {3: [4], 5: [0], 0: [1]}
    calls()
    index.keep_scores = False
    index.m = 7
    pair, _ = index.rank(queries, top=5, arrays=True)
    assert len(pair) == 2 and index.last_scores == {} and calls()[0] == "rank 3 1 5 -1 7 0 -1 -1: 5"


def test_counts_totals_and_slabs(stub):
    library, calls = stub
    t = _letters([30, 40, 50, 20])
    index = engine.WordIndex(library, *scan_mates.word_letters(t, "joint"), None)
    index.add([0, 1, 2, 3])
    calls()
    counts = index.word_counts([1, 2], 3)
    assert counts.shape == (4, 4) and (counts == 3).all()   # two windows a query in the stub, kmax 5
    assert calls() == [f"rank 2 0 0 -1 {index.derived_m(None, np.zeros(0, np.int64))} 0 -1 3:", "take 0 0 0 1"]
    with pytest.raises(AssertionError, match="each word length"):
        index.rank([1, 2], 5, totals=np.zeros((3, 4)))
    index.rank([1, 2], 5, arrays=True, totals=counts.astype(np.uint16))
    assert calls()[0].split()[6:8] == ["16", "3"]   # 16 totals, the last 3
    with pytest.raises(AssertionError, match="stored"):
        engine.WordIndex(library, *scan_mates.word_letters(t, "joint"), None).word_counts([0], 3)
    index.chunk = 99
    calls()
    slab = index.slab()
    log = calls()
    assert log[0].startswith("open 0 2 4 140 1 5 5 4 300 ") and log[1] == f"plan 99 {1 << 26}"
    assert slab.stored.tolist() == index.stored.tolist() and slab.stored is not index.stored
    assert slab.chunk == 99 and slab.tok is index.tok and slab.keep_scores == index.keep_scores


def test_errors_and_the_session(stub, tmp_path):
    library, calls = stub
    t = _letters([30, 40])
    index = engine.WordIndex(library, *scan_mates.word_letters(t, "joint"), None)
    index.m = -1
    with pytest.raises(RuntimeError, match="sgseek_words_rank: the word index: m below zero"):
        index.rank([0], 5)
    with pytest.raises(NotImplementedError):
        index.rank([0], 5, positions=True)
    index.close()
    with pytest.raises(RuntimeError, match="closed"):
        index.add([0])
    with pytest.raises(ValueError, match="allowed holds"):
        engine.WordIndex(library, *scan_mates.word_letters(t, "joint"), 3).rank([0], 5, allowed=np.ones(3, bool))
    with pytest.raises(ValueError, match="letters"):
        engine.WordIndex(library, np.zeros(5, np.uint8), np.array([30, 40]), (300,), 5, 5, None)
    calls()
    with engine.Session(library, ["--qrs=x"]) as session:
        on = engine.WordIndex(library, *scan_mates.word_letters(t, "joint"), None, session=session)
        slab = on.slab()
        assert slab.session is session
        del slab
        on.close()
    assert [c.split()[0] for c in calls() if c.startswith(("open 1", "close 1"))] == ["open", "open", "close", "close"]


def test_adaptive_index_kinds(stub):
    library, calls = stub
    t = _letters([30, 40, 50])
    index = scan_cluster.adaptive_index(t, "adaptive:4:kmax4", 100, "native", str(library))
    assert isinstance(index, engine.WordIndex) and index.kmax == 4 and index.listed == 100 and index.m is None
    assert calls()[0].split()[:8] == ["open", "0", "2", "3", "120", "1", "4", "4"]
    three = scan_cluster.adaptive_index(t, "adaptive:4:3di", 100, "native", str(library))
    # 3Di alone: 20 letters in a byte, scan_mates.default_kmax(22) = 9
    assert three.kmax == 9 and calls()[0].split()[:8] == ["open", "0", "1", "3", "120", "1", "9", "9"]
    with pytest.raises(SystemExit, match="--word-index"):
        scan_cluster.adaptive_index(t, "adaptive:4", 100, "cuda", str(library))


def test_word_letters_are_the_torch_index_s(tmp_path):
    """scan_mates.word_letters reads t as GPUAdaptiveWordIndex's __init__ does: a learned code read by factors keeps
    its factor letters, its head the letters whose code fits an int64."""
    t = _letters([3, 4])
    tok, _lens, sizes, kmax, head = scan_mates.word_letters(t, "joint")
    want, _lens, _sizes = scan_mates.word_tokens_flat(t, "joint")
    assert tok.dtype == np.int16 and np.array_equal(tok, want) and sizes == (300,) and (kmax, head) == (5, 5)
    rng = np.random.default_rng(4)
    factors = {"learned_a_len": np.array([5, 6]), "learned_b_len": np.array([5, 6]), "learned_partial": True,
               "learned_a_tok": rng.integers(0, 77, 11).astype(np.uint8),
               "learned_b_tok": rng.integers(0, 77, 11).astype(np.uint8), "learned_sizes": np.array([76, 76])}
    tok, _lens, sizes, kmax, head = scan_mates.word_letters(factors, "learned")
    assert tok.dtype == np.uint8 and tok.shape == (2, 11) and sizes == (76, 76) and (kmax, head) == (12, 10)
    # track-major, the torch index's interleaved letters by residue; tracks that are rows of one array are read in place
    interleaved, _lens, _sizes = scan_mates.word_tokens_flat(factors, "learned")
    assert np.array_equal(tok.T.reshape(-1), interleaved)
    stacked = np.stack([factors["learned_a_tok"], factors["learned_b_tok"]])
    rows = {**factors, "learned_a_tok": stacked[0], "learned_b_tok": stacked[1]}
    assert scan_mates.word_letters(rows, "learned")[0] is stacked
    # rows of a mapped file, seen through np.asarray as build_hierarchy sees them
    np.save(tmp_path / "stacked.npy", stacked)
    mapped = np.load(tmp_path / "stacked.npy", mmap_mode="r")
    rows = {**factors, "learned_a_tok": np.asarray(mapped[0]), "learned_b_tok": np.asarray(mapped[1])}
    got = scan_mates.word_letters(rows, "learned")[0]
    assert np.shares_memory(got, mapped) and got.shape == (2, 11) and np.array_equal(got, stacked)
    with pytest.raises(AssertionError):
        scan_mates.word_letters(t, "joint", kmax=8)
