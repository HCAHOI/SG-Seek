"""scan_mates.GPUAdaptiveWordIndex follows its rule: a CPU reference of adaptive word lengths, written directly."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
from algorithms.sgseek.index import scan_mates  # noqa: E402


def _adaptive_reference(t, targets, queries, m, band, top, kmax, allowed=None, alphabet="joint"):
    """GPUAdaptiveWordIndex's rule on the CPU, directly: at each query position the shortest joint word of 2..kmax
    valid letters that occurs at most m times among the targets' positions, else nothing; two-hit bands; count, id."""
    tok, lens, (size,) = scan_mates.word_tokens_flat(t, alphabet)
    offs = np.r_[0, np.cumsum(lens)]
    seqs = {s: [int(x) for x in tok[offs[s]:offs[s + 1]]] for s in set(targets) | set(queries)}
    occ = {}
    for s, x in seqs.items():
        for i in range(len(x) - 1):
            if x[i] < size and x[i + 1] < size:
                for k in range(2, kmax + 1):
                    if i + k <= len(x):
                        occ.setdefault(tuple(x[i:i + k]), []).append((s, i))
    out = {}
    for q in queries:
        x = seqs[q]
        bands = {}
        for i in range(len(x) - 1):
            hits = []
            for k in range(2, kmax + 1):
                w = x[i:i + k]
                if len(w) < k or any(c >= size for c in w):
                    break
                if len(occ.get(tuple(w), [])) <= m:
                    hits = occ.get(tuple(w), [])
                    break
            for s, j in hits:
                if s != q and (allowed is None or allowed[s]):
                    bands[(s, (j - i) // band)] = bands.get((s, (j - i) // band), 0) + 1
        best = {}
        for (s, _d), n in bands.items():
            if n >= 2:
                best[s] = max(best.get(s, 0), n)
        out[q] = [s for s, _n in sorted(best.items(), key=lambda x: (-x[1], x[0]))][:top]
    return out


@pytest.mark.parametrize("alphabet", ["joint", "3di", "contact5d", "learned"])
def test_the_adaptive_index_follows_its_rule(alphabet):
    """GPUAdaptiveWordIndex: structures added over batches (segments merged), queries not added being targets of one
    another, an allowed mask, and queries among the added (word_hit_edges): the CPU reference's lists."""
    torch = __import__("pytest").importorskip("torch")
    if not torch.cuda.is_available():
        __import__("pytest").skip("no CUDA device")
    rng = np.random.default_rng(13)
    lens = np.r_[0, 1, 2, rng.integers(3, 60, 300)]
    total = int(lens.sum())
    t = {"3di_len": lens, "contact5d_len": lens,
         "3di_tok": rng.integers(0, 4, total).astype(np.int16), "contact5d_tok": rng.integers(0, 3, total).astype(np.int16)}
    t["3di_tok"][rng.random(total) < 0.02] = 20
    t["contact5d_tok"][rng.random(total) < 0.02] = 15
    # the learned letters' two tracks under their own names, the same sizes
    t.update({"learned_a_len": lens, "learned_b_len": lens, "learned_a_tok": t["3di_tok"].copy(),
              "learned_b_tok": t["contact5d_tok"].copy()})
    for m, chunk in ((5, 1 << 27), (40, 1 << 27), (10 ** 6, 1 << 27), (40, 64)):
        index = scan_mates.GPUAdaptiveWordIndex(t, m, band=4, part=1 << 12, alphabet=alphabet)
        index.chunk = chunk  # 64: each add built from several segments, as an --extend build's one add of all its representatives
        order = rng.permutation(len(lens))
        for b in range(3):
            index.add(order[b * 50:(b + 1) * 50])
            queries = order[200 + b * 30:200 + (b + 1) * 30]
            allowed = rng.random(len(lens)) < 0.9
            got, _read = index.rank(queries, top=7, allowed=allowed)
            want = _adaptive_reference(t, set(order[:(b + 1) * 50].tolist()), queries.tolist(), m, 4, 7, index.kmax, allowed, alphabet)
            assert got == want, (m, chunk, b)
        index.add(np.arange(len(lens)))
        queries = np.arange(0, len(lens), 9)
        got, _read = index.rank(queries, top=7)
        index.keep_scores = False
        ids_only, _ = index.rank(queries, top=7)
        assert ids_only == got and index.last_scores == {}
        assert got == _adaptive_reference(t, set(range(len(lens))), queries.tolist(), m, 4, 7, index.kmax, alphabet=alphabet), m


@pytest.mark.parametrize("alphabet", ["joint", "3di", "contact5d"])
def test_saved_index_accepts_external_queries_without_indexing_them(tmp_path, alphabet):
    import pytest
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    # The external query is identical to target 0: unlike the build's self query, it must retrieve target 0.
    lens = np.array([8, 8, 8])
    d = np.array([0, 1, 2, 3, 0, 1, 2, 3] * 2 + [4] * 8)
    t = {"3di_len": lens, "contact5d_len": lens, "3di_tok": d, "contact5d_tok": d.copy()}
    original = scan_mates.GPUAdaptiveWordIndex(t, None, listed=128, alphabet=alphabet)
    original.add(np.arange(3))
    original.save(tmp_path / "words")
    loaded = scan_mates.GPUAdaptiveWordIndex.load(tmp_path / "words", listed=128)
    query = {"3di_len": lens[:1], "contact5d_len": lens[:1], "3di_tok": d[:8], "contact5d_tok": d[:8]}
    a, _ = original.rank([0], top=2, query_tokens=query)
    b, _ = loaded.rank([0], top=2, query_tokens=query)
    assert a == b and a[0] == [0, 1]


def test_learned_words_are_the_product_of_every_factor():
    """The learned alphabet: every learned factor's letter at a position as one letter of the product of the sizes the
    arrays give (X, the product, where any factor is X); ll1n's 20 x 15 without them; kmax from that base."""
    rng = np.random.default_rng(2)
    lens = np.array([5, 7])
    sizes = (6, 5, 4)
    tok = [rng.integers(0, s + 1, lens.sum()) for s in sizes]   # s: the factor's X
    t = {f"learned_{c}_{x}": (lens if x == "len" else tok[i].astype(np.uint8)) for i, c in enumerate("abc")
         for x in ("len", "tok")}
    t["learned_sizes"] = np.array(sizes)
    code, got_lens, size = scan_mates.word_tokens_flat(t, "learned")
    bad = (tok[0] >= 6) | (tok[1] >= 5) | (tok[2] >= 4)
    assert size == (120,) and np.array_equal(got_lens, lens)
    assert np.array_equal(code, np.where(bad, 120, (tok[0] * 5 + tok[1]) * 4 + tok[2]))
    two = {k: v for k, v in t.items() if k.startswith(("learned_a", "learned_b"))}
    code2, _lens, size2 = scan_mates.word_tokens_flat(two, "learned")
    assert size2 == (300,) and np.array_equal(code2, np.where((tok[0] >= 20) | (tok[1] >= 15), 300, tok[0] * 15 + tok[1]))
    assert scan_mates.default_kmax(76 * 76 + 2) == 3 and scan_mates.default_kmax(18 ** 3 + 2) == 3


def test_kmax_is_the_same_at_every_database_size():
    """kmax does not depend on the number of structures; by default the longest code beside a 21-bit id."""
    assert [scan_mates.default_kmax(b) for b in (302, 22, 17)] == [5, 9, 10]
    lens = np.full(5_000_000, 2)
    tok = np.zeros(len(lens) * 2, dtype=np.int64)
    t = {"3di_len": lens, "contact5d_len": lens, "3di_tok": tok, "contact5d_tok": tok}
    pytest.importorskip("torch")
    assert scan_mates.GPUAdaptiveWordIndex(t, None).kmax == 5
    assert scan_mates.GPUAdaptiveWordIndex(t, None, kmax=7).kmax == 7
    with pytest.raises(AssertionError):
        scan_mates.GPUAdaptiveWordIndex(t, None, kmax=8)


def test_word_hit_positions_leave_the_lists_unchanged():
    """rank(positions=True): the same lists, and every kept hit (i, j) a shared word of a listed pair, all of each
    listed pair's word hits by the CPU rule."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    rng = np.random.default_rng(5)
    lens = rng.integers(10, 60, 120)
    total = int(lens.sum())
    tok = rng.integers(0, 4, total).astype(np.int16)
    t = {"learned_a_len": lens, "learned_b_len": lens, "learned_a_tok": tok, "learned_b_tok": tok.copy()}
    index = scan_mates.GPUAdaptiveWordIndex(t, 30, band=4, part=1 << 10, alphabet="learned")
    index.add(np.arange(len(lens)))
    queries = np.arange(0, len(lens), 7)
    plain, _ = index.rank(queries, top=5)
    kept, _ = index.rank(queries, top=5, positions=True)
    assert kept == plain
    h = index.last_positions
    offs = np.r_[0, np.cumsum(lens)]
    listed = {(q, x) for q, xs in kept.items() for x in xs}
    assert {(q, x) for q, x in zip(h["query"].tolist(), h["target"].tolist())} == listed
    for q, x, i, j in zip(*(h[c].tolist() for c in ("query", "target", "i", "j"))):
        assert tok[offs[q] + i:offs[q] + i + 2].tolist() == tok[offs[x] + j:offs[x] + j + 2].tolist()
    key = np.stack([h[c] for c in ("query", "target", "i", "j")], 1)
    order = np.lexsort((key[:, 3], key[:, 2], key[:, 1], np.searchsorted(queries, key[:, 0])))
    assert np.array_equal(order, np.arange(len(key)))


def _factor_letters(rng, sizes, lens):
    return {**{f"learned_{c}_len": lens for c in "abc"[:len(sizes)]},
            **{f"learned_{c}_tok": rng.integers(0, s, lens.sum()).astype(np.uint8) for c, s in zip("abc", sizes)},
            "learned_sizes": np.array(sizes), "learned_partial": np.array(True)}


@pytest.mark.parametrize("sizes, head_bits", [((3, 2), 63), ((2, 3, 2), 63), ((3, 2), 7), ((2, 3, 2), 6)])
def test_factor_words_follow_metrics_rule(tmp_path, monkeypatch, sizes, head_bits):
    """A code read by factors (learned_partial): the index's lists are learned_letters.word_lists' with partial words,
    at the same m, top and longest word, with the whole word in the int64 code or its last letters in the int32 tail
    (a few head bits)."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from algorithms.sgseek.index import learned_letters as ll
    monkeypatch.setattr(scan_mates, "HEAD_BITS", head_bits)
    rng = np.random.default_rng(5)
    lens = rng.integers(1, 40, 60)
    t = _factor_letters(rng, sizes, lens)
    F, kmax_letters, m, top = len(sizes), 3, 6, 10
    index = scan_mates.GPUAdaptiveWordIndex(t, m, band=4, listed=top, alphabet="learned", kmax=F * kmax_letters)
    assert (index.head < index.kmax) == (head_bits < 63)
    index.add(np.arange(30))
    index.add(np.arange(30, len(lens)))   # two segments, merged
    queries = np.arange(0, len(lens), 3)
    got, _read = index.rank(queries, top)
    codes = [t[f"learned_{c}_tok"] for c in "abc"[:F]]
    want, _read = ll.word_lists(codes, sizes, lens, queries, top, m, partial=True, kmax=kmax_letters)
    assert {int(q): got[int(q)] for q in queries} == want
    # saved and loaded, read by external queries
    index.save(tmp_path / "words")
    loaded = scan_mates.GPUAdaptiveWordIndex.load(tmp_path / "words", listed=top)
    loaded.m = m
    assert loaded.rank(queries, top, query_tokens=t)[0] == index.rank(queries, top, query_tokens=t)[0]


def test_factor_words_kmax():
    """Six residues of factor letters; the first letters whose code fits an int64 in it, the rest in the tail."""
    assert [scan_mates.head_letters(s, 6 * len(s)) for s in ((76, 76), (18, 18, 18), (20, 15))] == [10, 14, 12]
    t = _factor_letters(np.random.default_rng(1), (76, 76), np.array([3, 4]))
    assert scan_mates.word_tokens_flat(t, "learned")[2] == (76, 76)
    del t["learned_partial"]
    assert scan_mates.word_tokens_flat(t, "learned")[2] == (76 * 76,)


@pytest.mark.parametrize("tails", [False, True])
@pytest.mark.parametrize("counts", [(0, 0), (0, 71), (83, 0), (83, 71)])
def test_merge_matches_stable_lexicographic_sort(tails, counts):
    """Duplicates, empty segments and chunk boundaries retain every payload in stable order."""
    torch = pytest.importorskip("torch")
    index = scan_mates.GPUAdaptiveWordIndex.__new__(scan_mates.GPUAdaptiveWordIndex)
    index.torch, index.dev = torch, "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(99)
    segs = []
    for batch, n in enumerate(counts):
        key = torch.tensor(rng.integers(0, 4, n), device=index.dev)
        tail = torch.tensor(rng.choice([0, 1, 2, 2**31 - 1], n), dtype=torch.int32,
                            device=index.dev) if tails else None
        pos = torch.arange(n, dtype=torch.int16, device=index.dev)
        sid = torch.full((n,), batch, dtype=torch.int32, device=index.dev)
        o = index._order(key, tail)
        segs.append((key[o], pos[o], sid[o], 1, None if tail is None else tail[o]))
    joined = [torch.cat([s[j] for s in segs]) for j in (0, 1, 2)]
    tail = torch.cat([s[4] for s in segs]) if tails else None
    order = index._order(joined[0], tail)
    got = index._merge(*segs, step=7)
    for col, expected in zip(got[:3], joined):
        assert torch.equal(col, expected[order])
    assert got[3] == 2
    assert got[4] is None if tail is None else torch.equal(got[4], tail[order])


def test_factor_segments_without_merge_preserve_candidates(tmp_path, monkeypatch):
    """Memory-limited segmentation preserves lists, scores, hit positions and saved queries."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    monkeypatch.setattr(scan_mates, "HEAD_BITS", 7)
    t = _factor_letters(np.random.default_rng(17), (3, 2), np.full(60, 35))
    merged = scan_mates.GPUAdaptiveWordIndex(t, 20, alphabet="learned", kmax=6)
    split = scan_mates.GPUAdaptiveWordIndex(t, 20, alphabet="learned", kmax=6)
    monkeypatch.setattr(split, "_merge_fits", lambda x, y: False)
    for start in range(0, 40, 10):
        merged.add(np.arange(start, start + 10))
        split.add(np.arange(start, start + 10))
    assert len(merged.segments) == 1 and len(split.segments) == 4
    q = np.arange(0, 60, 3)
    for allowed in (None, np.arange(60) % 4 != 0):
        assert split.rank(q, 7, allowed=allowed, positions=True) == merged.rank(q, 7, allowed=allowed, positions=True)
        assert split.last_scores == merged.last_scores
        for col in merged.last_positions:
            assert np.array_equal(split.last_positions[col], merged.last_positions[col])
    split.save(tmp_path / "split")
    loaded = scan_mates.GPUAdaptiveWordIndex.load(tmp_path / "split")
    loaded.m = 20
    assert loaded.rank(q, 7, query_tokens=t) == merged.rank(q, 7, query_tokens=t)


@pytest.mark.parametrize("alphabet, head_bits", [("joint", 63), ("learned", 63), ("learned", 7)])
def test_slabbed_word_index_lists_equal_one_index(monkeypatch, alphabet, head_bits):
    """scan_cluster.backward_lists over an index and slabs of the other structures (each with the summed word counts)
    lists what one index over all of them lists, whatever the slabs' size; codes read by factors with a tail too."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from algorithms.sgseek.index import scan_cluster
    monkeypatch.setattr(scan_mates, "HEAD_BITS", head_bits)
    rng = np.random.default_rng(23)
    lens = rng.integers(3, 60, 400)
    if alphabet == "learned":
        t, kw = _factor_letters(rng, (3, 2), lens), {"alphabet": "learned", "kmax": 6}
    else:
        total = int(lens.sum())
        t = {"3di_len": lens, "contact5d_len": lens, "3di_tok": rng.integers(0, 4, total).astype(np.int16),
             "contact5d_tok": rng.integers(0, 3, total).astype(np.int16)}
        kw = {}
    base = np.arange(0, len(lens), 3)
    pending = np.setdiff1d(np.arange(len(lens)), base)
    pending = pending[np.argsort(-lens[pending], kind="stable")]
    batches = [base[:40], base[40:90], base[90:]]
    allowed = rng.random(len(lens)) < 0.85
    one = scan_mates.GPUAdaptiveWordIndex(t, None, band=4, listed=20, **kw)
    one.add(base)
    one.add(pending)
    want = [one.rank(q, 20, allowed=allowed, arrays=True)[0] for q in batches]
    for residues in (None, 4000, 300, 1):
        index = scan_mates.GPUAdaptiveWordIndex(t, None, band=4, listed=20, **kw)
        assert (index.head < index.kmax) == (head_bits < 63)
        index.add(base)
        got = scan_cluster.backward_lists(index, batches, lambda q: allowed, pending, lens, residues, 20)
        for (o, x), (wo, wx) in zip(got, want):
            assert np.array_equal(o, wo) and np.array_equal(x, wx), residues
