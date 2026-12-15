from pathlib import Path

import numpy as np
import pytest

from algorithms.sgseek import sequence_correspondence as module


def test_split_records_use_global_offsets(tmp_path):
    prefix = tmp_path / "db"
    (tmp_path / "db.0").write_bytes(b"a\n\0")
    (tmp_path / "db.1").write_bytes(b"")
    (tmp_path / "db.2").write_bytes(b"b\nc\n\0")
    (tmp_path / "db.index").write_text("19\t3\t5\n2\t0\t3\n")
    assert list(module.records(prefix)) == [(2, ["a"]), (19, ["b", "c"])]
    module.write_records(tmp_path / "copy", module.records(prefix), 5)
    assert list(module.records(tmp_path / "copy")) == [(2, ["a"]), (19, ["b", "c"])]


def test_keymap_equals_the_name_join_and_refuses_changed_lookups(tmp_path):
    from algorithms.sgseek.sequence_correspondence import keymap
    aa, target = str(tmp_path / "t-aa-gpu"), str(tmp_path / "t")
    Path(target + ".lookup").write_text("0\tA\t0\n1\tB\t0\n2\tC\t1\n5\tD\t2\n")
    Path(aa + ".lookup").write_text("3\tD\t0\n0\tB\t0\n1\tC\t0\n2\tX\t0\n")
    table = keymap(aa, target)
    assert table[:, 0].tolist() == [1, 2, -1, 5]
    lines = Path(aa + ".lookup").read_bytes()
    assert [lines[table[k, 1]:].split(b"\t")[1] for k in (0, 1, 3)] == [b"B", b"C", b"D"]
    assert (keymap(aa, target, build=False) == table).all()
    Path(target + ".lookup").write_text("0\tA\t0\n")
    with pytest.raises(ValueError, match="other lookups"):
        keymap(aa, target)
    Path(str(tmp_path / "fresh") + ".lookup").write_text("0\tA\t0\n")
    with pytest.raises(FileNotFoundError):  # the search never builds it inside the timed path
        keymap(str(tmp_path / "fresh"), target, build=False)


def test_the_marv_prefilter_runs_in_the_engine(tmp_path, monkeypatch):
    from algorithms.sgseek import engine, sequence_bypass
    target = str(tmp_path / "aa")
    Path(target + ".dbtype").write_bytes(b"a")
    Path(target + ".ready").write_text("BLOSUM62; mask=1; mask-prob=0.9\n")
    calls = []
    monkeypatch.setattr(engine, "aa_prefilter", lambda *a: calls.append(a) or 3)
    record = sequence_bypass.search("lib.so", "q", target, tmp_path / "out")
    assert calls == [("lib.so", "q", target, 2000, str(tmp_path / "out" / "foldseek.tsv") + ".pref")]
    assert record["prefilter"] == "engine"


# the sequence bypass's correspondence on the engine, fed one table of alignments:
# (query key, target key) -> (bits, E, qlen, tlen, aligned pairs, qTM, tTM, status)
ALIGNMENTS = {
    (0, 11): (50, 1e-10, 120, 115, 108, -1, -1, 0),  # ties t12 on E and bits: align's order (tlen)
    (0, 12): (50, 1e-10, 120, 110, 108, -1, -1, 0),
    (0, 13): (30, 1.00049e-3, 100, 100, 60, -1, -1, 0),
    (0, 14): (29, 1.0006e-3, 100, 100, 60, .49996, .7, 0),
    (0, 15): (28, 2.0, 100, 100, 60, .4999, .9, 0),
    (0, 16): (27, 3.0, 100, 250, 90, .8, .8, 0),
    (0, 17): (26, 4.0, 100, 100, 40, -1, -1, 0),
    (0, 18): (40, 1e-5, 100, 300, 20, -1, -1, 2),  # a block-aligner row
    (0, 19): (0, float("inf"), 100, 100, 0, -1, -1, 1),  # no alignment: no row
    (1, 12): (70, 1e-20, 80, 110, 80, .9, .9, 0),
    (1, 13): (20, 5.0, 80, 100, 70, .6, .55, 0),
}
NAMES = {11: "t11", 12: "t12", 13: "t13", 14: "t14", 15: "t15", 16: "t16", 17: "t17", 18: "t18", 19: "t19"}


def _case(tmp_path):
    from algorithms.sgseek.sequence_correspondence import write_records
    aa, db = tmp_path / "aa", tmp_path / "db"
    aa.mkdir(parents=True)
    db.mkdir()
    # the padded AA database's keys are the target's plus 100
    Path(f"{db}/t.lookup").write_text("".join(f"{k}\t{n}.pdb\t0\n" for k, n in NAMES.items()))
    Path(f"{db}/t-aa.lookup").write_text("".join(f"{k + 100}\t{n}.pdb\t0\n" for k, n in NAMES.items()))
    Path(f"{db}/t").write_bytes(b"A" * 1000)
    Path(f"{db}/t.index").write_text("".join(f"{k}\t0\t1\n" for k in NAMES))
    Path(f"{db}/q.lookup").write_text("0\tqa\t0\n1\tqb\t0\n")
    pref = {}
    for q, t in ALIGNMENTS:
        pref.setdefault(q, []).append(f"{t + 100}\t9\t0")
    write_records(aa / "foldseek.tsv.pref", [(q, rows[::-1]) for q, rows in sorted(pref.items())], 7)
    return aa, f"{db}/t-aa", f"{db}/t", f"{db}/q"


def _align_order(q):
    rows = [(t, *ALIGNMENTS[q, t]) for qq, t in ALIGNMENTS if qq == q and not ALIGNMENTS[qq, t][7] & 1]
    return sorted(rows, key=lambda r: (r[2], -r[1], r[4], r[0]))  # Matcher::compareHits


def _engine(monkeypatch, calls):
    from algorithms.sgseek import engine

    def seq_align(lib, query, target, queries, offsets, targets, segcap=8, tmcover=0.0, dbresidues=0, runs=True, budget=0):
        calls.append((len(queries), segcap, tmcover, dbresidues, runs))
        rows = np.zeros(len(targets), engine.SEQ_ROW)
        rows["q"] = np.repeat(queries, np.diff(offsets))
        rows["t"] = targets
        for k, (q, t) in enumerate(zip(rows["q"].tolist(), targets.tolist())):
            b, e, ql, tl, n, qtm, ttm, status = ALIGNMENTS[q, t]
            for name, value in zip(("bits", "evalue", "qlen", "tlen", "nmatch", "qtm", "ttm", "status"),
                                   (b, e, ql, tl, n, qtm, ttm, status)):
                rows[k][name] = value
        return rows, None, None, {"call": 1.0, "prepare": 0.0, "device": 0.0, "rows": 0.0}
    monkeypatch.setattr(engine, "seq_align", seq_align)


def _prepare(tmp_path, name, evidence=True):
    import argparse
    from algorithms.sgseek.sequence_correspondence import prepare
    aa, aa_target, target, query = _case(tmp_path / name)
    out = aa / "correspondence"
    rows = [] if evidence else None
    record = prepare(argparse.Namespace(aa=aa, aa_target=aa_target, target=target, out=out, query=query,
                                        library="lib.so", evidence_rows=rows))
    return record, out, rows


def _by_query(path):
    blocks = {}
    for line in path.read_text().splitlines():
        blocks.setdefault(line.split("\t")[0], []).append(line)
    return blocks


def _flat(parts):
    """The evidence merge's pairs as rows: (query, target, E, TM)"""
    return [row for qids, tids, es, tms in parts for row in zip(qids, tids, es.tolist(), tms.tolist())]


def test_the_engine_path_holds_every_aligned_pair_for_the_evidence_merge(tmp_path, monkeypatch):
    """Every aligned pair (no retention rule) held for the engine's merge, each query's in align's order, its TM the
    mean of qTM and tTM where measured (-1 where not); TM for every pair in the call (tmcover 0), E against the target's
    residues as align counts them (1,000 bytes less newline and null of 9 entries)."""
    calls = []
    _engine(monkeypatch, calls)
    record, out, rows = _prepare(tmp_path, "evidence")
    assert calls == [(2, 0, 0.0, 1000 - 2 * 9, False)]
    assert record["dbresidues"] == 982 and record["block_aligner_pairs"] == 1
    assert (record["prefilter_pairs"], record["aligned"]) == (11, 10)  # the pair without an alignment: no row
    want = [(name, f"t{t}", e, (qtm + ttm) / 2 if qtm > 0 else -1.0)
            for q, name in ((0, "qa"), (1, "qb"))
            for t, _b, e, _ql, _tl, _n, qtm, ttm, _s in _align_order(q)]
    assert _flat(rows) == want
    assert [r[1] for r in want[:4]] == ["t12", "t11", "t18", "t13"]  # E, then bits, then the shorter target
    assert (out / "block-aligner.tsv").read_text() == "qa\tt18\n"
    assert sorted(p.name for p in out.iterdir()) == ["block-aligner.tsv", "features.json"]
    # without the merge (the alignment task's first call): TM only where it can reach the coverage bound
    calls.clear()
    _prepare(tmp_path, "plain", evidence=False)
    assert calls == [(2, 0, .5, 982, False)]


def test_engine_path_batches_whole_queries(tmp_path, monkeypatch):
    from algorithms.sgseek import sequence_correspondence as module
    calls = []
    _engine(monkeypatch, calls)
    _record, one, one_rows = _prepare(tmp_path, "one")
    monkeypatch.setattr(module, "BATCH_PAIRS", 2)
    _record, two, two_rows = _prepare(tmp_path, "two")
    assert [c[0] for c in calls] == [2, 1, 1]  # a query's pairs never split across calls
    assert _flat(one_rows) == _flat(two_rows)
    assert (one / "block-aligner.tsv").read_bytes() == (two / "block-aligner.tsv").read_bytes()


def test_runs_cigar_is_foldseeks_convention():
    from algorithms.sgseek.sequence_correspondence import runs_cigar
    assert runs_cigar([[0, 0, 5]]) == "5M"
    # the query's skipped residues (I) before the target's (D) between two runs; runs that touch join
    assert runs_cigar([[2, 0, 3], [7, 3, 4], [11, 9, 1], [12, 10, 2]]) == "3M2I4M2D3M"
    assert runs_cigar([[0, 0, 2], [3, 5, 1]]) == "2M1I3D1M"
    with pytest.raises(ValueError):
        runs_cigar([[5, 5, 2], [3, 8, 1]])


def test_the_alignment_task_aligns_every_pair_and_the_merge_ranks_every_row_by_qtm(tmp_path, monkeypatch):
    """--qtm-ranked-alignments: every aligned pair aligned again with runs and TM, its qTM the engine's own (the last
    column as the sixth), into alignments.tsv. merge_by_qtm: every row scored by its own alignment's qTM, a pair with
    both alignments the higher's, all rows by score descending, the alignments in the same order."""
    import argparse
    from algorithms.sgseek import engine
    from algorithms.sgseek.sequence_correspondence import prepare
    from algorithms.sgseek.sequence_bypass import merge_by_qtm
    calls = []
    _engine(monkeypatch, calls)
    plain = engine.seq_align

    def seq_align(lib, query, target, queries, offsets, targets, segcap=8, tmcover=0.0, dbresidues=0, runs=True, budget=0):
        rows, _o, _r, seconds = plain(lib, query, target, queries, offsets, targets, segcap, tmcover, dbresidues, runs,
                                      budget)
        if not runs:
            return rows, None, None, seconds
        # a pair's runs: (t % 3) + 1 runs of 2 pairs, the query skipping one residue and the target two between them
        counts = np.array([t % 3 + 1 for t in targets.tolist()], np.int64)
        run_offsets = np.zeros(len(rows) + 1, np.int64)
        np.cumsum(counts, out=run_offsets[1:])
        flat = np.array([[1 + 3 * j, 4 + 4 * j, 2] for n in counts.tolist() for j in range(n)], np.int32).reshape(-1, 3)
        return rows, run_offsets, flat, seconds
    monkeypatch.setattr(engine, "seq_align", seq_align)

    def run(name, alignments):
        aa, aa_target, target, query = _case(tmp_path / name)
        out = aa / "correspondence"
        record = prepare(argparse.Namespace(aa=aa, aa_target=aa_target, target=target, out=out, query=query,
                                            library="lib.so", alignments=alignments))
        return record, out
    off, off_out = run("off", False)
    on, on_out = run("on", True)
    assert not (off_out / "alignments.tsv").exists() and "alignments" not in off
    # the second call: every aligned pair (10), runs, TM for every pair
    assert calls[-1] == (2, 64, 0.0, 982, True) and on["alignments"]["pairs"] == 10
    assert on["alignments"]["score_differs"] == on["alignments"]["tm_differs"] == 0
    lines = [line.split("\t") for line in (on_out / "alignments.tsv").read_text().splitlines()]
    assert len(lines) == 10
    cigar = {1: "2M", 2: "2M1I2D2M", 0: "2M1I2D2M1I2D2M"}
    for q, t, qstart, tstart, cig, qtm, ttm, last in lines:
        key = int(t[1:])
        assert (qstart, tstart, cig) == ("2", "5", cigar[(key % 3 + 1) % 3])
        assert float(qtm) == ALIGNMENTS["qa qb".split().index(q), key][5] and last == qtm
    # the merge: qa's t12 has a structure row too, qTM 0.5 against its AA -1: the structure one; t99 is structure only
    structure, structure_aln = tmp_path / "structure.tsv", tmp_path / "structure_aln.tsv"
    structure.write_text("qa\tt99\t0.7\t0.7\t10\t100\r\nqa\tt12\t0.5\t0.5\t10\t100\r\nqb\tt13\t0.05\t0.3\t10\t100\r\n")
    structure_aln.write_text("qa\tt99\t0.7\t3\t4\t10M\nqa\tt12\t0.5\t1\t1\t10M\nqb\tt13\t0.05\t5\t6\t7M1I2M\n")
    counts = merge_by_qtm(structure, structure_aln, on_out / "alignments.tsv", tmp_path / "hits.tsv", tmp_path / "aln.tsv")
    hits = [line.split("\t") for line in (tmp_path / "hits.tsv").read_text().splitlines()]
    aligned = [line.split("\t") for line in (tmp_path / "aln.tsv").read_text().splitlines()]
    assert [line[:3] for line in aligned] == hits and all(len(line) == 6 for line in aligned)
    scores = [float(h[2]) for h in hits]
    assert scores == sorted(scores, reverse=True)
    by = {(h[0], h[1]): (h[2], *a[3:]) for h, a in zip(hits, aligned)}
    assert by["qa", "t99"] == ("0.7", "3", "4", "10M") and by["qa", "t12"] == ("0.5", "1", "1", "10M")
    # qb's t13: its AA qTM 0.6 above the structure row's 0.05, so the AA correspondence
    assert by["qb", "t13"] == ("0.6", "2", "5", cigar[(13 % 3 + 1) % 3])
    assert set(by) == {(line[0], line[1]) for line in lines} | {("qa", "t99")}
    assert counts["aa_rows"] == 10 and counts["aa_rows_new"] == 8
    assert counts["aa_alignment_kept"] == 1 and counts["structure_alignment_kept"] == 1
    with pytest.raises(ValueError, match="order"):
        structure_aln.write_text("qa\tt12\t0.5\t1\t1\t10M\nqa\tt99\t0.7\t3\t4\t10M\nqb\tt13\t0.05\t5\t6\t7M1I2M\n")
        merge_by_qtm(structure, structure_aln, on_out / "alignments.tsv", tmp_path / "x.tsv", tmp_path / "y.tsv")
