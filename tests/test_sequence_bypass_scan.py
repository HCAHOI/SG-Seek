"""The sequence bypass's scan prefilter with the engine stubbed: tokens, records, and a correspondence equal to the
Marv path's from the same pairs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_sequence_correspondence import ALIGNMENTS, NAMES, _case, _engine, _flat  # noqa: E402


def unpack_letters(words: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """pack_letters' codes back, a byte each."""
    lengths = np.asarray(lengths, np.int64)
    first = np.concatenate([[0], np.cumsum((lengths + 5) // 6)])
    starts = np.concatenate([[0], np.cumsum(lengths)])
    i = np.arange(starts[-1], dtype=np.int64)
    entry = np.repeat(np.arange(len(lengths)), lengths)
    k = i - starts[entry]
    return ((words[first[entry] + k // 6] >> (5 * (k % 6)).astype(np.uint32)) & 31).astype(np.uint8)


def _database(path: Path, entries: dict[int, bytes], order: list[int]) -> str:
    """A Foldseek-format database in two data parts, the records in `order`, a gap byte between two of them; the index
    by key."""
    blobs, index, at = [], [], 0
    for i, key in enumerate(order):
        body = entries[key] + b"\n\0" + (b"#" if i == 1 else b"")
        index.append((key, at, len(entries[key]) + 2))
        blobs.append(body)
        at += len(body)
    data = b"".join(blobs)
    db = str(path / "db")
    Path(db).write_bytes(data[:7])
    Path(db + ".1").write_bytes(data[7:])
    Path(db).rename(db + ".0")
    Path(db + ".index").write_text("".join(f"{k}\t{o}\t{n}\n" for k, o, n in sorted(index)))
    Path(db + ".lookup").write_text("".join(f"{k}\tname{k}\t0\n" for k in sorted(entries)))
    Path(db + ".dbtype").write_bytes(b"\0\0\0\0")
    return db


ENTRIES = {3: b"ACDEF", 1: b"KLMNPQRSTV", 7: b"", 2: b"WY"}


def test_read_sequences_takes_each_record_less_its_newline_and_null(tmp_path):
    from algorithms.sgseek.sequence_bypass import lookup_offsets, read_sequences
    db = _database(tmp_path, ENTRIES, [3, 1, 7, 2])
    keys, offsets, letters = read_sequences(db)
    assert keys.tolist() == [3, 1, 7, 2]  # the data's order
    assert [letters[offsets[i]:offsets[i + 1]].tobytes() for i in range(4)] == [ENTRIES[k] for k in keys.tolist()]
    lines = Path(db + ".lookup").read_bytes()
    at = lookup_offsets(db, keys)
    assert [lines[a:].split(b"\n", 1)[0].split(b"\t")[1] for a in at.tolist()] == [b"name3", b"name1", b"name7", b"name2"]


def test_tokens_are_made_once_and_refused_for_a_changed_database(tmp_path, monkeypatch):
    from algorithms.sgseek import engine, sequence_bypass
    db = _database(tmp_path, ENTRIES, [3, 1, 7, 2])
    seen = []

    def aa_tokens(lib, letters, offsets):
        seen.append((letters.tobytes(), offsets.tolist()))
        return letters % 21, 2  # codes, as the engine's are, below 5 bits
    monkeypatch.setattr(engine, "aa_tokens", aa_tokens)
    record = sequence_bypass.make_tokens("lib.so", db, str(tmp_path / "tok"))
    assert seen == [(b"ACDEFKLMNPQRSTVWY", [0, 5, 15, 15, 17])]
    assert record["entries"] == 4 and record["residues"] == 17 and record["masked"] == 2
    assert np.load(tmp_path / "tok" / "aa_len.npy").tolist() == [5, 10, 0, 2]
    assert np.load(tmp_path / "tok" / "keys.npy").tolist() == [3, 1, 7, 2]
    # the letters packed six to a word, read back as made
    assert not (tmp_path / "tok" / "aa_tok.npy").exists()
    tok = tmp_path / "tok"
    assert unpack_letters(np.load(tok / "aa_pack.npy"), np.load(tok / "aa_len.npy")).tobytes() == \
        bytes(b % 21 for b in b"ACDEFKLMNPQRSTVWY")
    sequence_bypass.validate_tokens(str(tmp_path / "tok"), db)
    with pytest.raises(FileExistsError):
        sequence_bypass.make_tokens("lib.so", db, str(tmp_path / "tok"))
    Path(db + ".lookup").write_text(Path(db + ".lookup").read_text() + "9\tname9\t0\n")
    with pytest.raises(ValueError, match="another state"):
        sequence_bypass.validate_tokens(str(tmp_path / "tok"), db)


def test_scan_path_gives_the_marv_paths_correspondence(tmp_path, monkeypatch):
    """The Marv path's records name the padded database's keys (the target's plus 100, mapped by the keymap); the scan's
    name the target's own (through the token directory's keys): from the same pairs, the same pairs held for the merge
    and the same files."""
    from algorithms.sgseek import engine, sequence_bypass
    from algorithms.sgseek.sequence_correspondence import prepare, records
    calls = []
    _engine(monkeypatch, calls)
    # the Marv path, as tests/test_sequence_correspondence.py runs it
    aa, aa_target, target, query = _case(tmp_path / "marv")
    marv_rows, scan_rows = [], []
    prepare(argparse.Namespace(aa=aa, aa_target=aa_target, target=target, out=aa / "correspondence", query=query,
                               library="lib.so", evidence_rows=marv_rows))
    # the scan path over the same target: its token directory names the target's keys in an order of its own
    _, _, target2, query2 = _case(tmp_path / "scan")
    tokens = tmp_path / "scan" / "tok"
    tokens.mkdir()
    keys = np.array(sorted(NAMES, reverse=True), np.int64)
    np.save(tokens / "keys.npy", keys)
    np.save(tokens / "lookup_offsets.npy", sequence_bypass.lookup_offsets(target2, keys))
    pairs = {}
    for q, t in ALIGNMENTS:
        pairs.setdefault(q, []).append(t)
    monkeypatch.setattr(sequence_bypass, "read_sequences",
                        lambda db: (np.array([1, 0], np.int64), np.array([0, 3, 5], np.int64), np.zeros(5, np.uint8)))

    def aa_scan(lib, tok, letters, offsets, max_seqs, cut):
        assert (Path(tok), max_seqs, cut) == (tokens, 2000, 30)
        counts = np.array([len(pairs[1]), len(pairs[0])])
        entries = np.zeros((2, max_seqs), np.int32)
        scores = np.zeros((2, max_seqs), np.float32)
        for row, q in enumerate((1, 0)):
            entries[row, :counts[row]] = [int(np.flatnonzero(keys == t)[0]) for t in pairs[q]]
            scores[row, :counts[row]] = np.arange(counts[row], 0, -1) + 30
        return counts, entries, scores, {}
    monkeypatch.setattr(engine, "aa_scan", aa_scan)
    out = tmp_path / "scan" / "bypass"
    record = sequence_bypass.search("lib.so", query2, str(tokens), out, prefilter="scan")
    assert record["prefilter"] == "scan" and record["pairs"] == len(ALIGNMENTS)
    written = dict(records(out / "foldseek.tsv.pref"))
    assert [row.split("\t")[0] for row in written[0]] == [str(t) for t in pairs[0]]
    assert written[1][0] == f"{pairs[1][0]}\t32\t0"
    prepare(argparse.Namespace(aa=out, aa_target=str(tokens), target=target2, out=out / "correspondence", query=query2,
                               library="lib.so", prefilter="scan", evidence_rows=scan_rows))
    assert _flat(marv_rows) == _flat(scan_rows) and len(_flat(scan_rows)) == 10
    name = "block-aligner.tsv"
    assert (aa / "correspondence" / name).read_bytes() == (out / "correspondence" / name).read_bytes()
    assert json.loads((out / "search.json").read_text())["cut"] == 30


def _pipeline_case(tmp_path: Path, monkeypatch, nq: int = 7, nt: int = 40):
    """Query and target databases, a token directory, and a stubbed engine whose lists and rows depend on keys alone."""
    from algorithms.sgseek import engine, sequence_bypass
    rng = np.random.default_rng(5)
    qkeys = rng.permutation(np.arange(3, 3 + 2 * nq, 2))
    entries = {int(k): bytes(rng.choice(list(b"ACDEFGHIKLMNPQRSTVWY"), size=int(rng.integers(5, 30)))) for k in qkeys}
    (tmp_path / "q").mkdir()
    query = _database(tmp_path / "q", entries, [int(k) for k in qkeys])
    target = tmp_path / "t"
    target.mkdir()
    tkeys = np.arange(100, 100 + nt)
    (target / "db").write_bytes(b"A" * (nt * 12))
    (target / "db.index").write_text("".join(f"{k}\t{12 * i}\t12\n" for i, k in enumerate(tkeys.tolist())))
    (target / "db.lookup").write_text("".join(f"{k}\ttarget{k}.pdb\t0\n" for k in tkeys.tolist()))
    tokens = tmp_path / "tok"
    tokens.mkdir()
    order = rng.permutation(nt)  # the token directory's own entry order
    np.save(tokens / "keys.npy", tkeys[order])
    np.save(tokens / "lookup_offsets.npy", sequence_bypass.lookup_offsets(str(target / "db"), tkeys[order]))

    def lists(key: int):
        """a query's scan list: entries (into keys.npy) and scores, descending, from its key alone"""
        r = np.random.default_rng(key)
        n = int(r.integers(0, nt))  # a query may have none
        picked = r.choice(nt, size=n, replace=False)
        return picked, np.sort(r.integers(31, 90, size=n))[::-1].astype(np.float32)

    calls = {"scan": [], "align": [], "hold": [], "release": 0}

    def scan_rows(letters, offsets, max_seqs):
        # the queries are recognised by their letters
        by_letters = {v: k for k, v in entries.items()}
        keys = [by_letters[letters[offsets[i]:offsets[i + 1]].tobytes()] for i in range(len(offsets) - 1)]
        counts = np.zeros(len(keys), np.int64)
        found = np.zeros((len(keys), max_seqs), np.int32)
        scores = np.zeros((len(keys), max_seqs), np.float32)
        for i, k in enumerate(keys):
            e, s = lists(k)
            counts[i], found[i, :len(e)], scores[i, :len(e)] = len(e), e, s
        return keys, counts, found, scores

    def aa_scan(lib, tok, letters, offsets, max_seqs, cut):
        keys, counts, found, scores = scan_rows(letters, offsets, max_seqs)
        calls["scan"].append(keys)
        return counts, found, scores, {}

    class AaScanIndex:
        def __init__(self, lib, tok):
            assert Path(tok) == tokens
            self.load_seconds = 0.5

        def batch(self, letters, offsets, max_seqs, cut):
            assert (max_seqs, cut) == (2000, 30)
            keys, counts, found, scores = scan_rows(letters, offsets, max_seqs)
            calls["scan"].append(keys)
            return counts, found, scores, {"call": 1.0, "profiles": 0.0, "scans": 1.0, "gate": 0.0}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            calls["scan"].append("closed")

    def seq_align(lib, q, t, queries, offsets, targets, segcap=8, tmcover=0.0, dbresidues=0, runs=True, budget=0):
        calls["align"].append(queries.tolist())
        rows = np.zeros(len(targets), engine.SEQ_ROW)
        rows["q"] = np.repeat(queries, np.diff(offsets))
        rows["t"] = targets
        for k, (qk, tk) in enumerate(zip(rows["q"].tolist(), targets.tolist())):
            r = np.random.default_rng(qk * 1000 + tk)
            rows[k]["bits"] = int(r.integers(10, 80))
            rows[k]["evalue"] = float(10 ** r.uniform(-8, 1))
            rows[k]["qlen"], rows[k]["tlen"] = int(r.integers(60, 120)), int(r.integers(60, 120))
            rows[k]["nmatch"] = int(r.integers(10, 60))
            rows[k]["qtm"], rows[k]["ttm"] = float(r.uniform(.3, .9)), float(r.uniform(.3, .9))
            rows[k]["status"] = int(r.choice([0, 0, 0, 1, 2, 4]))
        return rows, None, None, {"call": 1.0, "prepare": 0.5, "device": 0.5, "rows": 0.0}
    monkeypatch.setattr(engine, "aa_scan", aa_scan)
    monkeypatch.setattr(engine, "AaScanIndex", AaScanIndex)
    monkeypatch.setattr(engine, "seq_align", seq_align)
    monkeypatch.setattr(engine, "seq_align_hold", lambda lib, q, t: calls["hold"].append((q, t)))
    monkeypatch.setattr(engine, "seq_align_release", lambda lib: calls.__setitem__("release", calls["release"] + 1))
    return query, str(target / "db"), tokens, calls


def _namespace(out: Path, tokens: Path, target: str, query: str):
    return argparse.Namespace(aa=out, aa_target=str(tokens), target=target, out=out / "correspondence", query=query,
                              build_keymap=False, library="lib.so", alignments=False, prefilter="scan",
                              evidence_rows=[], budget=1 << 28)


@pytest.mark.parametrize("batches", [1, 3, 7, 20])
def test_the_pipelined_scan_bypass_writes_the_unpipelined_files(tmp_path, monkeypatch, batches):
    """scan_pipeline writes byte for byte the files of search(prefilter="scan") then prepare, and holds the same pairs for
    the evidence merge in the same order, for any batch count."""
    from algorithms.sgseek import sequence_bypass
    from algorithms.sgseek.sequence_correspondence import prepare
    query, target, tokens, calls = _pipeline_case(tmp_path, monkeypatch)
    plain = tmp_path / "plain"
    record = sequence_bypass.search("lib.so", query, str(tokens), plain, prefilter="scan")
    plain_args = _namespace(plain, tokens, target, query)
    plain_corr = prepare(plain_args)
    assert calls["hold"] == [] and len(calls["align"]) == 1
    calls["scan"].clear(), calls["align"].clear()
    piped = tmp_path / "piped"
    piped_args = _namespace(piped, tokens, target, query)
    found = sequence_bypass.scan_pipeline("lib.so", query, str(tokens), piped, piped_args, batches=batches)
    for name in sequence_bypass.PIPELINE_FILES:
        assert (piped / "correspondence" / name).read_bytes() == (plain / "correspondence" / name).read_bytes(), name
    assert _flat(piped_args.evidence_rows) == _flat(plain_args.evidence_rows)
    assert sorted(p.name for p in (piped / "correspondence").iterdir()) == sorted([*sequence_bypass.PIPELINE_FILES,
                                                                                   "features.json"])
    # the batches: the queries by key, contiguous, each scanned once, then aligned in the same order
    keys = sorted(int(k) for k in sequence_bypass.read_sequences(query)[0])
    scanned = [k for batch in calls["scan"][:-1] for k in batch]
    assert scanned == keys and calls["scan"][-1] == "closed" and len(calls["scan"]) - 1 == min(batches, len(keys))
    aligned = [k for batch in calls["align"] for k in batch]
    assert aligned == sorted(aligned) and set(aligned) <= set(keys)
    assert calls["hold"] == [(query, target)] and calls["release"] == 1
    assert found["pairs"] == record["pairs"] and found["queries"] == record["queries"]
    for name in ("prefilter_pairs", "aligned", "block_aligner_pairs"):
        assert found["correspondence"][name] == plain_corr[name], name
    assert plain_corr["aligned"] == len(_flat(plain_args.evidence_rows)) > 20 and plain_corr["block_aligner_pairs"] > 0
    assert found["pipeline"]["batches"] == min(batches, len(keys)) == len(found["pipeline"]["correspondence"])
    assert found["scan_seconds"]["load"] == 0.5


def test_the_next_batch_is_scanned_while_one_is_aligned(tmp_path, monkeypatch):
    """The second batch is scanned while the first is aligned; a failed scan fails the pipeline."""
    import threading
    from algorithms.sgseek import engine, sequence_bypass
    query, target, tokens, calls = _pipeline_case(tmp_path, monkeypatch)
    second = threading.Event()
    stub_batch, stub_align = engine.AaScanIndex.batch, engine.seq_align

    def batch(self, *args):
        out = stub_batch(self, *args)
        if len(calls["scan"]) == 2:
            second.set()
        return out

    def seq_align(*args, **kwargs):
        if not calls["align"]:
            assert second.wait(10), "the second batch was not scanned while the first was aligned"
        return stub_align(*args, **kwargs)
    monkeypatch.setattr(engine.AaScanIndex, "batch", batch)
    monkeypatch.setattr(engine, "seq_align", seq_align)
    found = sequence_bypass.scan_pipeline("lib.so", query, str(tokens), tmp_path / "piped",
                                          _namespace(tmp_path / "piped", tokens, target, query), batches=3)
    spans = found["pipeline"]
    assert spans["scan"][1][1] <= spans["correspondence"][0][1]

    def broken(self, *args):
        raise RuntimeError("the scan failed")
    monkeypatch.setattr(engine.AaScanIndex, "batch", broken)
    with pytest.raises(RuntimeError, match="the scan failed"):
        sequence_bypass.scan_pipeline("lib.so", query, str(tokens), tmp_path / "broken",
                                      _namespace(tmp_path / "broken", tokens, target, query), batches=3)
    assert calls["release"] == 2


def test_letters_pack_six_to_a_word_from_each_entry_s_own_word_and_read_back():
    from algorithms.sgseek.sequence_bypass import pack_letters
    rng = np.random.default_rng(3)
    lengths = np.array([5, 0, 6, 7, 1, 12, 13, 0, 3], np.int64)
    codes = rng.integers(0, 21, lengths.sum()).astype(np.uint8)
    words = pack_letters(codes, lengths, part=3)
    assert words.dtype == np.uint32 and len(words) == int(((lengths + 5) // 6).sum())
    assert words[0] == sum(int(c) << (5 * k) for k, c in enumerate(codes[:5]))  # entry 0, one word
    assert words[1] == sum(int(c) << (5 * k) for k, c in enumerate(codes[5:11]))  # entry 2 starts a word
    assert np.array_equal(unpack_letters(words, lengths), codes)
    with pytest.raises(ValueError, match="5 bits"):
        pack_letters(np.array([32], np.uint8), np.array([1]))
