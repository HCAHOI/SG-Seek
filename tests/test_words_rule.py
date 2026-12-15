"""The engine's word index rule (method/sgseek/src/libmycu/cuwords/cuwords_rule.cuh) against a direct Python reference:
tests/native/words_rule_check.cpp runs the index's steps on the CPU through the header's functions (the kernels' own),
compiled with g++; the reference reads words as letter tuples. Single alphabets and codes read by factors (with and
without a tail), several segments merged or not, the batch's fresh structures, allowed masks, given totals, counts and
parts. The device kernels themselves are compared with torch's index on the GPU (tests/test_native_word_index.py)."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parent / "native" / "words_rule_check.cpp"


@pytest.fixture(scope="module")
def checker(tmp_path_factory):
    if shutil.which("g++") is None:
        pytest.skip("no C++ compiler")
    out = tmp_path_factory.mktemp("words") / "words_rule_check"
    built = subprocess.run(["g++", "-std=c++17", "-O1", "-Wall", "-Wextra", "-o", str(out), str(SOURCE)],
                           capture_output=True, text=True, check=False)
    assert built.returncode == 0, built.stderr
    return out


def run(checker, case: dict) -> dict:
    """The checker's output for a case: stats, and lists or counts."""
    words = [case["step"], case["kmax"], case["head"], case["band"], len(case["lens"]), int(case.get("merge", 1)),
             *case["sizes"], *case["lens"], *case["tok"], len(case["adds"])]
    for ids in case["adds"]:
        words += [len(ids), *ids]
    words += [len(case["queries"]), *case["queries"], len(case["fresh"]), *case["fresh"], case["top"], case["m"],
              case.get("cap", -1), case.get("part", 1 << 30)]
    allowed = case.get("allowed")
    words += [0] if allowed is None else [1, *np.asarray(allowed, np.int64).tolist()]
    totals = case.get("totals")
    words += [0] if totals is None else [int(np.size(totals)), *np.asarray(totals, np.int64).reshape(-1).tolist()]
    got = subprocess.run([str(checker)], input=" ".join(str(int(x)) for x in words), capture_output=True, text=True,
                         check=True).stdout
    out = {}
    for line in got.splitlines():
        name, *values = line.split()
        out[name] = np.array([int(v) for v in values], np.int64)
    return out


def reference(case: dict) -> dict:
    """The rule directly: a window at each residue whose first two letters are valid; at each query window the
    shortest word of 2..kmax valid letters that occurs at most m times among the stored and fresh windows (or whose
    given total is), its occurrences hits on diagonal bands; pairs of two hits or more in a band, by score then id."""
    sizes, step, kmax, band = case["sizes"], case["step"], case["kmax"], case["band"]
    lens = np.asarray(case["lens"], np.int64)
    tok = np.asarray(case["tok"], np.int64)
    toff = np.r_[0, np.cumsum(lens * step)]

    def letters(s, p):
        at, end = toff[s] + p * step, toff[s + 1]
        return tuple(int(tok[at + j]) if at + j < end else sizes[j % step] + 1 for j in range(kmax))

    def windows(s):
        out = []
        for p in range(max(0, int(lens[s]) * step - 2 + step) // step):
            word = letters(s, p)
            if word[0] < sizes[0] and word[1] < sizes[1 % step]:
                out.append((p, word))
        return out

    occ: dict = {}
    for s in [i for ids in case["adds"] for i in ids] + list(case["fresh"]):
        for p, word in windows(s):
            for k in range(2, kmax + 1):
                occ.setdefault(word[:k], []).append((s, p))
    queries, allowed, totals, m = case["queries"], case.get("allowed"), case.get("totals"), case["m"]
    rows = [(r, p, word) for r, q in enumerate(queries) for p, word in windows(q)]
    read = [0] * (kmax - 1)
    counts = []
    postings = 0
    bands = [{} for _ in queries]
    for w, (r, p, word) in enumerate(rows):
        counts.append([len(occ.get(word[:k], [])) for k in range(2, kmax + 1)])
        for k in range(2, kmax + 1):
            if any(word[j] >= sizes[j % step] for j in range(k)):
                break
            seen = totals[k - 2][w] if totals is not None else len(occ.get(word[:k], []))
            if seen <= m:
                hits = occ.get(word[:k], [])
                read[k - 2] += 1
                postings += len(hits)
                for s, j in hits:
                    if s != queries[r] and (allowed is None or allowed[s]):
                        key = (s, (j - p) // band)
                        bands[r][key] = bands[r].get(key, 0) + 1
                break
    out = {"read": read, "skipped": len(rows) - sum(read), "postings": postings, "windows": len(rows)}
    if case.get("cap", -1) >= 0:
        out["counts"] = np.minimum(np.array(counts, np.int64).reshape(len(rows), kmax - 1).T, case["cap"]).reshape(-1)
        return out
    lists = []
    for r in range(len(queries)):
        best: dict = {}
        for (s, _d), c in bands[r].items():
            if c >= 2:
                best[s] = max(best.get(s, 0), c)
        lists.append(sorted(best.items(), key=lambda x: (-x[1], x[0]))[:case["top"]])
    out["offsets"] = np.r_[0, np.cumsum([len(x) for x in lists])].astype(np.int64)
    out["targets"] = np.array([s for x in lists for s, _c in x], np.int64)
    out["scores"] = np.array([c for x in lists for _s, c in x], np.int64)
    return out


def _case(rng, sizes, kmax, head, n=90, band=4):
    step = len(sizes)
    lens = rng.integers(0, 45, n)
    lens[:3] = [0, 1, 2]
    # letters below each factor's size, its X now and then
    tok = np.zeros(int(lens.sum()) * step, np.int64)
    for j in range(step):
        part = rng.integers(0, sizes[j], int(lens.sum()))
        part[rng.random(len(part)) < 0.03] = sizes[j]
        tok[j::step] = part
    order = rng.permutation(n)
    return {"step": step, "sizes": list(sizes), "kmax": kmax, "head": head, "band": band, "lens": lens.tolist(),
            "tok": tok.tolist(), "adds": [order[:25].tolist(), order[25:40].tolist(), order[40:50].tolist(),
                                          order[50:55].tolist()],
            "queries": np.r_[order[45:50], order[60:75]].tolist(), "fresh": order[60:75].tolist(), "top": 6,
            "m": 6}


SHAPES = [((4,), 5, 5), ((3, 2), 6, 6), ((3, 2), 6, 3), ((3, 2, 2), 7, 4)]


def _same(got, want, lists=True):
    assert got["stats"].tolist() == [want["windows"], want["skipped"], want["postings"], *want["read"]]
    if lists:
        for name in ("offsets", "targets", "scores"):
            assert got[name].tolist() == np.asarray(want[name]).tolist(), name


@pytest.mark.parametrize("sizes, kmax, head", SHAPES)
def test_lists_follow_the_rule(checker, sizes, kmax, head):
    """Several segments (merged or not), the batch's fresh structures, an allowed mask, small parts, two bands."""
    rng = np.random.default_rng(5)
    for band, m, merge, part, allow in ((4, 6, 1, 1 << 30, False), (3, 2, 0, 7, True), (4, 40, 1, 3, True),
                                        (2, 10 ** 6, 0, 1, False)):
        case = _case(rng, sizes, kmax, head, band=band)
        case.update(m=m, merge=merge, part=part)
        if allow:
            case["allowed"] = (rng.random(len(case["lens"])) < 0.8).astype(np.int64)
        _same(run(checker, case), reference(case))


@pytest.mark.parametrize("sizes, kmax, head", SHAPES)
def test_counts_and_given_totals(checker, sizes, kmax, head):
    """Counts of every length (invalid words too) capped; totals given choose the words in place of the index's own:
    its own counts capped above m list what no totals do, other totals as the reference reads them."""
    rng = np.random.default_rng(9)
    case = _case(rng, sizes, kmax, head)
    case.update(queries=case["adds"][0][:12], fresh=[], cap=7, m=6)
    got = run(checker, case)
    want = reference(case)
    assert got["counts"].tolist() == want["counts"].tolist()
    assert got["stats"].tolist()[:1] == [want["windows"]]
    lists = dict(case, cap=-1)
    plain = run(checker, lists)
    _same(plain, reference(lists))
    nw = want["windows"]
    _same(run(checker, dict(lists, totals=got["counts"].reshape(kmax - 1, nw))), reference(lists))
    other = rng.integers(0, 12, (kmax - 1, nw))
    _same(run(checker, dict(lists, totals=other)), reference(dict(lists, totals=other)))


def test_merged_segments_list_what_separate_ones_do(checker):
    rng = np.random.default_rng(3)
    case = _case(rng, (3, 2), 6, 3)
    case["adds"] = [list(range(i, i + 4)) for i in range(0, 60, 4)]
    a, b = run(checker, dict(case, merge=1)), run(checker, dict(case, merge=0))
    for name in ("stats", "offsets", "targets", "scores"):
        assert a[name].tolist() == b[name].tolist()
