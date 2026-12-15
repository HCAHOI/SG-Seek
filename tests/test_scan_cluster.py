"""scan_cluster: the greedy join rule, the letters subset, the build's alignment, the graph's listing."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

from algorithms.sgseek.index import scan_cluster  # noqa: E402



def _listed(lists: dict, queries, arrays: bool):
    """A fake word index's lists as rank() returns them: by query id, or with arrays as (offsets, targets)."""
    if not arrays:
        return lists
    out = [lists[int(q)] for q in queries]
    return (np.r_[0, np.cumsum([len(x) for x in out])].astype(np.int64),
            np.array([t for x in out for t in x], dtype=np.int64))

def test_selftest():
    scan_cluster.selftest()


def lock_held(path) -> bool:
    import fcntl
    with open(path, "w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True


# build's join test: TM (tm_query, tm_refn) by (query key, candidate key); (5, 2) is submitted but not reported. The
# session is the stub libsgseek.so (tests/engine_stub.py): its rows from the table, its argv logged, and it fails a
# call made without the GPU lock when TEST_GPU_LOCK names the lock.
def test_build_edges(tmp_path, monkeypatch):
    """The edges run also takes --gpu-lock: held during each batch's word-hit listing and alignment (the fake
    word index and the fake sgseek check), free between batches (checked at each batch's assign)."""
    import engine_stub
    lock = tmp_path / "gpu.lock"
    checks = []

    class WordIndex:  # GPUAdaptiveWordIndex: every allowed target but the query, in key order (index order here)
        last: dict = {}

        def __init__(self, t, m, band=4, listed=100):
            pass

        def add(self, ids):
            pass

        def rank(self, queries, top, allowed=None, arrays=False):
            if os.environ.get("TEST_GPU_LOCK"):
                checks.append(("rank", lock_held(lock)))
            return _listed({int(q): [j for j in range(len(allowed)) if allowed[j] and j != int(q)][:top] for q in queries}, queries, arrays), 0.0

    assign = scan_cluster.assign

    def checked_assign(*a):
        if os.environ.get("TEST_GPU_LOCK"):
            checks.append(("between", lock_held(lock)))
        assign(*a)

    monkeypatch.setattr(scan_cluster.scan_mates, "GPUAdaptiveWordIndex", WordIndex)
    monkeypatch.setattr(scan_cluster, "assign", checked_assign)
    # (5, 2) is submitted but not reported
    sgseek = str(engine_stub.build(tmp_path / "build"))
    monkeypatch.setenv("STUB_SGSEEK_TM", str(engine_stub.tm_table(tmp_path / "tm.bin", {
        (2, 1): (0.4, 0.45), (3, 1): (0.7, 0.6), (3, 2): (0.35, 0.3), (4, 1): (0.2, 0.25), (4, 2): (0.55, 0.6),
        (4, 3): (0.9, 0.9), (5, 1): (0.1, 0.2)})))
    monkeypatch.setenv("STUB_SGSEEK_ARGV", str(tmp_path / "argv.log"))
    keys = np.arange(1, 6)
    lengths = np.array([40, 35, 30, 25, 20])
    letters = {"names": np.array([f"n{k}" for k in keys]), "keys": keys, "3di_len": lengths,
               "3di_tok": np.zeros(lengths.sum(), dtype=np.uint8)}
    (tmp_path / "db.lookup").write_text("".join(f"{k}\tn{k}\t{k}\n" for k in keys))
    edges = tmp_path / "edges.tsv"
    summaries = {}
    for name, path in (("plain", None), ("edges", str(edges))):
        if path:
            monkeypatch.setenv("TEST_GPU_LOCK", str(lock))
        summaries[name], products = scan_cluster.build_hierarchy(argparse.Namespace(
            db=str(tmp_path / "db"), work=str(tmp_path / name), out=None, library=sgseek, tracks="3di:1", batch=2,
            list=100, k=10, tm=0.5, foldseek="foldseek", threads=1, word_hits="adaptive:4",
            gpu_lock=str(lock) if path else None, edges=path), letters)
    assert checks == [("rank", True), ("between", False)] * 3, checks
    # one session per clustering run, the search's polish: the coarse alignment, then the refinement
    sessions = [line.split("\t") for line in (tmp_path / "argv.log").read_text().splitlines()]
    assert len(sessions) == 2 and all("--coarse-refine" in a and "--coarse-device=gpu" in a for a in sessions)
    clu = (tmp_path / "plain" / "clu.tsv").read_text()
    assert clu == "1\t1\n1\t3\n2\t2\n2\t4\n5\t5\n"  # 4's candidate 3 is a member: TM 0.9, no join
    assert (tmp_path / "edges" / "clu.tsv").read_text() == clu
    rows = [line.split("\t") for line in edges.read_text().splitlines()]
    assert rows == [["2", "1", "0.4", "0.45", "0"], ["3", "1", "0.7", "0.6", "1"], ["3", "2", "0.35", "0.3", "0"],
                    ["4", "1", "0.2", "0.25", "0"], ["4", "2", "0.55", "0.6", "1"], ["4", "3", "0.9", "0.9", "0"],
                    ["5", "1", "0.1", "0.2", "0"]]
    assert summaries["edges"]["pairs_verified"] == 8 and summaries["edges"]["edges"] == 7
    assert "edges" not in summaries["plain"]
    assert scan_cluster.json.loads((tmp_path / "edges" / "build.json").read_text())["edges"] == 7
    # what it hands on: the representatives' letters, the hierarchy's rows, the names, the edges as the file has them
    assert products["reps"]["keys"].tolist() == [1, 2, 5]
    assert products["clu"].tolist() == [[1, 1], [1, 3], [2, 2], [2, 4], [5, 5]]
    assert products["edges"].tolist() == [[float(x) for x in r] for r in rows]


def test_word_hit_edges(monkeypatch):
    """Representatives 10 = 20 (identical tokens), 30 sharing 10's first half, 40 unrelated; top 1. Word hits: 10
    lists 20, 20 lists 10 (the same pair, listed once), 30 lists 10, 40 nothing. Every pair at rank 0, weight 1; the
    member 11 is no node."""
    from algorithms.sgseek.index import gpu_scan
    rng = np.random.default_rng(7)
    d, c = rng.integers(0, 20, 40), rng.integers(0, 15, 40)
    d3, c3 = np.r_[d[:20], rng.integers(0, 20, 20)], np.r_[c[:20], rng.integers(0, 15, 20)]
    tok = {"3di": [d, d, d3, rng.integers(0, 20, 40)], "contact5d": [c, c, c3, rng.integers(0, 15, 40)]}
    keys = np.array([10, 20, 30, 40])
    reps = {"names": np.array([f"n{k}" for k in keys]), "keys": keys, **{f"{a}_len": np.full(4, 40) for a in tok},
            **{f"{a}_tok": np.concatenate(t).astype(np.uint8) for a, t in tok.items()}}
    clu = np.array([[10, 10], [10, 11], [20, 20], [30, 30], [40, 40]])
    names = {k: f"n{k}" for k in (10, 11, 20, 30, 40)}
    # the word hits rank on the GPU; here its reference, the CPU ranking cut to the top (tests/test_word_index.py)
    from test_word_index import _adaptive_reference

    class WordIndex:  # GPUAdaptiveWordIndex over every representative: its CPU reference
        def __init__(self, t, m, band=4, listed=100):
            self.t, self.m, self.band = t, m, band

        def add(self, ids):
            pass

        def rank(self, queries, top, allowed=None, arrays=False):
            n = len(self.t["3di_len"])
            return _adaptive_reference(self.t, set(range(n)), [int(q) for q in queries], self.m or 10 ** 9, self.band,
                                       top, 4, allowed), 0.0
    monkeypatch.setattr(scan_cluster.scan_mates, "GPUAdaptiveWordIndex", WordIndex)
    for batch in (2, 1):  # the batch of queries changes nothing
        report, (node_names, lo, hi, w) = scan_cluster.word_hit_edges(reps, clu, names, top=1, batch=batch)
        assert report["pairs_listed"] == 3 and report["pairs_verified"] == 2 and report["edges"] == 2, report
        assert node_names == ["n10", "n20", "n30", "n40"]
        assert lo.tolist() == [0, 0] and hi.tolist() == [1, 2] and np.allclose(w, 1.0)
        assert lo.dtype == np.int32 and w.dtype == np.float32
        _, _, ptr, dst, _ = gpu_scan.hop_graph_of(node_names, lo, hi, w, 0.3)
        assert dst[ptr[0]:ptr[1]].tolist() == [1, 2] and ptr[4] - ptr[3] == 0


def test_word_hit_edges_weigh_each_pair_by_its_earliest_rank(monkeypatch):
    """Every listed pair once at its earliest rank (each lists every other in key order, top 3: rank 0 (10,20) (10,30)
    (10,40), rank 1 (20,30) (20,40), rank 2 (30,40)), weighted 1 - rank / 3 at four decimals."""

    class WordIndex:  # GPUAdaptiveWordIndex: every other representative in key order (index order here)
        def __init__(self, t, m, band=4, listed=100):
            self.n = len(t["keys"])

        def add(self, ids):
            pass

        def rank(self, queries, top, allowed=None, arrays=False):
            return {int(q): [j for j in range(self.n) if j != int(q)][:top] for q in queries}, 0.0

    monkeypatch.setattr(scan_cluster.scan_mates, "GPUAdaptiveWordIndex", WordIndex)
    keys = np.array([10, 20, 30, 40])
    reps = {"names": np.array([f"n{k}" for k in keys]), "keys": keys,
            **{f"{a}_len": np.full(4, 40) for a in ("3di", "contact5d")},
            **{f"{a}_tok": np.zeros(160, dtype=np.uint8) for a in ("3di", "contact5d")}}
    report, (_, lo, hi, w) = scan_cluster.word_hit_edges(reps, np.stack([keys, keys], axis=1),
                                                         {k: f"n{k}" for k in keys}, top=3, batch=2)
    assert (report["pairs_verified"], report["edges"]) == (6, 6), report
    got = {(int(a), int(b)): float(x) for a, b, x in zip(lo, hi, w)}
    assert got == {(0, 1): np.float32(1.0), (0, 2): np.float32(1.0), (0, 3): np.float32(1.0),
                   (1, 2): np.float32(0.6667), (1, 3): np.float32(0.6667), (2, 3): np.float32(0.3333)}


def test_cap_rows_keeps_each_rows_heaviest_entries_in_order():
    import numpy as np
    from algorithms.sgseek.index import scan_cluster
    ptr, dst, w = np.array([0, 3, 4]), np.array([5, 6, 7, 8]), np.array([0.2, 0.9, 0.5, 0.1])
    p2, d2, w2 = scan_cluster.cap_rows(ptr, dst, w, 2)
    assert p2.tolist() == [0, 2, 3] and d2.tolist() == [6, 7, 8] and w2.tolist() == [0.9, 0.5, 0.1]


def test_assign_by_words_joins_the_first_representative_in_word_hit_order():
    # 3's first candidate (9) is no representative; its second (1) is: it joins 1. 4 has none and becomes one;
    # 5 then joins 4, a representative made earlier in the same batch.
    reps, rep_of = {1, 2}, {1: 1, 2: 2}
    scan_cluster.assign_by_words([3, 4, 5], {3: [9, 1, 2], 4: [9], 5: [4, 1]}, reps, rep_of)
    assert rep_of == {1: 1, 2: 2, 3: 1, 4: 4, 5: 4} and reps == {1, 2, 4}


def test_no_aligned_pairs_give_an_empty_hop_graph():
    # clustering by word hits alone keeps no aligned pairs: the graph's aligned part is empty, not an error
    from algorithms.sgseek.index import gpu_scan
    lo, hi, w = gpu_scan.best_pairs(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))
    assert len(lo) == len(hi) == len(w) == 0
    names, node, ptr, dst, wt = gpu_scan.hop_graph_of(["a", "b"], lo, hi, w, 0.3)
    assert list(ptr) == [0, 0, 0] and len(dst) == len(wt) == 0


def test_assign_by_words_needs_the_first_representatives_score():
    # 3's first representative candidate (1) has 4 hits: joined at minimum 4; 4's (2) has 3: it becomes one
    reps, rep_of = {1, 2}, {1: 1, 2: 2}
    scan_cluster.assign_by_words([3, 4], {3: [9, 1], 4: [2, 1]}, reps, rep_of, {3: {9: 7, 1: 4}, 4: {2: 3, 1: 9}}, 4)
    assert rep_of == {1: 1, 2: 2, 3: 1, 4: 4}


def test_candidate_pairs_and_float_text_are_the_loops_they_replace():
    rng = np.random.default_rng(7)
    n, nq, k = 300, 40, 10
    position = rng.permutation(n)
    lengths = rng.integers(20, 400, n).astype(np.int32)
    qidx = rng.choice(n, nq, replace=False)
    lists = [rng.choice(n, rng.integers(0, 60), replace=False) for _ in range(nq)]
    offsets = np.r_[0, np.cumsum([len(x) for x in lists])].astype(np.int64)
    targets = np.concatenate(lists).astype(np.int64)
    expected = []
    for i, q in enumerate(qidx.tolist()):
        kept = [t for t in lists[i].tolist() if t != q and position[t] < position[q] and 2 * lengths[q] >= lengths[t]]
        expected += [(i, t) for t in kept[:k]]
    row, target = scan_cluster.candidate_pairs(qidx, offsets, targets, position, lengths, k)
    assert list(zip(row.tolist(), target.tolist())) == expected
    values = np.array([0.5, 1.0, 0.0, -0.0, 0.1234, 0.3, 0.30000000000000004, 0.5])
    assert scan_cluster.float_text(values) == [f"{v}" for v in values.tolist()]


class ToyWords:
    """GPUAdaptiveWordIndex's rule on the CPU for the backward pass's slabs: one alphabet (letters below `size` valid),
    a window at each position whose first two letters are valid, at each the shortest word of 2..kmax valid letters
    occurring at most m times among the windows held (or as totals give), two-hit bands; score descending, then id. A
    slab holds what it adds of what its index lacks; the queries are stored."""
    part, chunk = 1 << 20, 1 << 27

    def __init__(self, seqs, m, size=4, kmax=4, band=4):
        self.seqs, self.m, self.size, self.kmax, self.band = seqs, m, size, kmax, band
        self.n = len(seqs)
        self.stored, self.own = np.zeros(self.n, bool), []

    def slab(self):
        import copy
        out = copy.copy(self)
        out.stored, out.own = self.stored.copy(), []
        return out

    def add(self, ids):
        for i in np.asarray(ids, np.int64).tolist():
            if not self.stored[i]:
                self.stored[i] = True
                self.own.append(i)

    def window_bytes(self):
        return 18

    def derived_m(self, allowed, new):
        return self.m

    def _word(self, s, i, k):
        w = tuple(self.seqs[s][i:i + k])
        return w if len(w) == k and all(c < self.size for c in w) else None

    def _windows(self, queries):
        return [(q, i) for q in queries for i in range(len(self.seqs[q]) - 1) if self._word(q, i, 2)]

    def _count(self, word):
        k = len(word)
        return sum(self._word(s, j, k) == word for s in self.own for j in range(len(self.seqs[s]) - 1))

    def word_counts(self, queries, cap):
        assert self.stored[queries].all()
        return np.array([[min(cap, self._count(w)) if (w := self._word(q, i, k)) else 0
                          for q, i in self._windows(queries)] for k in range(2, self.kmax + 1)], np.int64)

    def rank(self, queries, top, allowed=None, arrays=False, scores=False, totals=None):
        assert arrays and self.stored[queries].all()
        windows = self._windows(queries)
        out = {int(q): {} for q in queries}
        for w, (q, i) in enumerate(windows):
            for k in range(2, self.kmax + 1):
                word = self._word(q, i, k)
                if word is None:
                    break
                if (totals[k - 2][w] if totals is not None else self._count(word)) <= self.m:
                    for s in self.own:
                        for j in range(len(self.seqs[s]) - 1):
                            if s != q and (allowed is None or allowed[s]) and self._word(s, j, k) == word:
                                band = out[q].setdefault((s, (j - i) // self.band), 0)
                                out[q][(s, (j - i) // self.band)] = band + 1
                    break
        lists = []
        for q in queries:
            best = {}
            for (s, _d), c in out[int(q)].items():
                if c >= 2:
                    best[s] = max(best.get(s, 0), c)
            lists.append(sorted(best.items(), key=lambda x: (-x[1], x[0]))[:top])
        offsets = np.r_[0, np.cumsum([len(x) for x in lists])].astype(np.int64)
        listed = (offsets, np.array([s for x in lists for s, _c in x], np.int64))
        return (listed + (np.array([c for x in lists for _s, c in x], np.int64),) if scores else listed), 0.0


def test_slabs_are_consecutive_runs_within_the_bound():
    lengths = np.array([30, 10, 25, 25, 5, 60, 20])
    ids = np.array([5, 0, 2, 3, 6, 1, 4])  # in the order given: 60 (alone), 30 | 25 25 | 20 10 5
    assert [s.tolist() for s in scan_cluster.slabs(ids, lengths, 50)] == [[5], [0], [2, 3], [6, 1, 4]]
    assert [s.tolist() for s in scan_cluster.slabs(ids, lengths, 1000)] == [ids.tolist()]
    assert [s.tolist() for s in scan_cluster.slabs(ids, lengths, None)] == [ids.tolist()]
    assert [s.tolist() for s in scan_cluster.slabs(ids, lengths, 1)] == [[i] for i in ids.tolist()]
    assert scan_cluster.slabs(ids[:0], lengths, 50) == []


def test_slab_residues_are_the_free_memory_less_a_rank_part_over_twice_a_window():
    # 30 GiB free, a 2^26-posting part at 128 B: 22 GiB for slabs; 18 B a window, twice while merged
    assert scan_cluster.slab_residues(30 << 30, 18, 1 << 26) == (22 << 30) // 36
    assert scan_cluster.slab_residues(1 << 30, 18, 1 << 26) == 1   # less than a part free: one structure a slab


def test_merged_lists_order_by_score_then_id_and_keep_the_first_top():
    # query 0: (7, 5) (3, 5) | (2, 9) (8, 5); query 1: nothing | (4, 2); query 2: (1, 3) | nothing
    a = (np.array([0, 2, 2, 3]), np.array([3, 7, 1]), np.array([5, 5, 3]))
    b = (np.array([0, 2, 3, 3]), np.array([2, 8, 4]), np.array([9, 5, 2]))
    offsets, targets, scores = scan_cluster.merge_lists([a, b], 3)
    assert offsets.tolist() == [0, 3, 4, 5] and targets.tolist() == [2, 3, 7, 4, 1] and scores.tolist() == [9, 5, 5, 2, 3]
    offsets, targets, _ = scan_cluster.merge_lists([a, b], 1)
    assert offsets.tolist() == [0, 1, 2, 3] and targets.tolist() == [2, 4, 1]


def _toy_words(seed=11, n=70):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(8, 40, n)
    seqs = [rng.integers(0, 5, x).tolist() for x in lengths]   # 4: invalid
    return seqs, lengths, rng


def _single_index_lists(seqs, base, pending, batches, allowed_of, m, top):
    one = ToyWords(seqs, m)
    one.add(base)
    one.add(pending)
    return [one.rank(q, top, allowed=allowed_of(q), arrays=True)[0] for q in batches]


def test_slabbed_backward_lists_are_one_index_s_lists():
    """The backward pass's lists from the index of the representatives and the pending structures in any number of
    slabs, each counting its words with the others' (word_counts, rank(totals=)), equal one index's over all of them;
    with each slab's own counts instead they differ (a word rare in one slab but not in all is read too short)."""
    seqs, lengths, rng = _toy_words()
    n = len(seqs)
    base = np.arange(0, n, 3)
    pending = np.setdiff1d(np.arange(n), base)
    pending = pending[np.argsort(-lengths[pending], kind="stable")]   # the build's order: longest first
    batches = [base[:8], base[8:15], base[15:]]
    allowed = rng.random(n) < 0.8
    allowed_of = lambda q: allowed.copy()
    m, top = 6, 5
    want = _single_index_lists(seqs, base, pending, batches, allowed_of, m, top)
    for residues in (None, 10 ** 6, 400, 120, 1):
        index = ToyWords(seqs, m)
        index.add(base)
        report = {}
        got = scan_cluster.backward_lists(index, batches, allowed_of, pending, lengths, residues, top, report=report)
        assert report["slabs"] == len(scan_cluster.slabs(pending, lengths, residues))
        for (o, t), (wo, wt) in zip(got, want):
            assert o.tolist() == wo.tolist() and t.tolist() == wt.tolist(), residues
    assert report["slabs"] == len(pending)
    # the subtlety the summed counts settle: each slab ranking by its own counts lists other structures
    index = ToyWords(seqs, m)
    index.add(base)
    own = []
    for q in batches:
        parts = [index.rank(q, top, allowed=allowed_of(q), arrays=True, scores=True)[0]]
        for ids in scan_cluster.slabs(pending, lengths, 120):
            slab = index.slab()
            slab.add(ids)
            parts.append(slab.rank(q, top, allowed=allowed_of(q), arrays=True, scores=True)[0])
        own.append(scan_cluster.merge_lists(parts, top)[:2])
    assert any(o.tolist() != wo.tolist() or t.tolist() != wt.tolist() for (o, t), (wo, wt) in zip(own, want))


def test_backward_lists_rank_a_slab_only_where_it_can_be_listed():
    seqs, lengths, _ = _toy_words(5, 30)
    base, pending = np.arange(0, 30, 2), np.arange(1, 30, 2)
    batches = [base[:5], base[5:]]
    allowed = np.zeros(30, bool)
    allowed[pending[:3]] = True   # the first slab only
    calls = []

    class Counting(ToyWords):
        def rank(self, queries, top, **kw):
            calls.append(tuple(self.own))
            return super().rank(queries, top, **kw)
    index = Counting(seqs, 6)
    index.add(base)
    got = scan_cluster.backward_lists(index, batches, lambda q: allowed, pending, lengths,
                                      int(lengths[pending[:3]].sum()), 5)
    assert sorted(set(calls)) == sorted({tuple(base.tolist()), tuple(pending[:3].tolist())})
    want = _single_index_lists(seqs, base, pending, batches, lambda q: allowed, 6, 5)
    assert all(o.tolist() == wo.tolist() and t.tolist() == wt.tolist() for (o, t), (wo, wt) in zip(got, want))
