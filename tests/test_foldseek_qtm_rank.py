"""The Foldseek adapter's opt-in re-rank by qtmscore (rank = "qtmscore", with alignments = true): each query's hits by
their alignment's exact query-normalised TM-score, descending, written as the score column of the hit table and of the
alignment table; convertalis asked for qtmscore with --exact-tmscore 1; the default ranking as before."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from algorithms import SearchBatch
from algorithms.foldseek.adapter import FoldseekAdapter

# query, target, alnlen, evalue, bits, qstart, tstart, cigar, qtmscore
FOLDSEEK = ("q1.pdb\tb.pdb\t10\t1e-5\t40\t2\t3\t5M\t0.81\n"
            "q1.pdb\ta.pdb\t10\t1e-9\t60\t1\t1\t4M1I2M\t0.42\n"
            "q1.pdb\tc.pdb\t10\t1e-5\t45\t1\t2\t3M\t0.81\n"
            "q2.pdb\ta.pdb\t10\t1e-3\t20\t1\t1\t3M\t0.95\n"
            "q2.pdb\td.pdb\t10\t1e-8\t70\t4\t1\t6M\t0.30\n")


def _parse(tmp_path: Path, **config):
    adapter = FoldseekAdapter("foldseek-ref", {"variant": "cpu", "version": "x", "workloads": ["search"],
                                                "executable": "foldseek", "cpu_threads": 1, **config}, tmp_path)
    (tmp_path / "foldseek.tsv.complete.json").write_text(json.dumps({"query_count": 2, "target_count": 4}))
    (tmp_path / "foldseek.tsv").write_text(FOLDSEEK)
    return adapter.parse(SearchBatch(tmp_path, tmp_path, {"query_count": 2, "target_count": 4}), tmp_path)


def _per_query(path: str) -> dict[str, list[list[str]]]:
    out: dict[str, list[list[str]]] = {}
    for line in Path(path).read_text().splitlines():
        fields = line.split("\t")
        out.setdefault(fields[0], []).append(fields)
    return out


def test_qtmscore_rank_orders_each_query_by_its_alignment_qtm(tmp_path):
    metrics = _parse(tmp_path, alignments=True, rank="qtmscore")
    hits, alignments = _per_query(metrics["normalized_hits"]), _per_query(metrics["alignments"])
    # q1: b and c tie at 0.81 (the higher bit score first: c), then a; q2: a, then d
    assert [(h[1], float(h[2])) for h in hits["q1"]] == [("c", 0.81), ("b", 0.81), ("a", 0.42)]
    assert [(h[1], float(h[2])) for h in hits["q2"]] == [("a", 0.95), ("d", 0.30)]
    assert [a[:3] for a in alignments["q1"]] == [h[:3] for h in hits["q1"]]
    assert alignments["q1"][0][3:] == ["1", "2", "3M"] and alignments["q2"][1][3:] == ["4", "1", "6M"]


def test_the_default_rank_stays_the_evalue(tmp_path):
    metrics = _parse(tmp_path, alignments=True)
    hits = _per_query(metrics["normalized_hits"])
    assert [h[1] for h in hits["q1"]] == ["a", "c", "b"] and [h[1] for h in hits["q2"]] == ["d", "a"]
    assert float(hits["q1"][0][2]) == -1e-9


def test_qtmscore_rank_needs_the_alignments(tmp_path):
    with pytest.raises(ValueError, match="alignments = true"):
        _parse(tmp_path, rank="qtmscore")


def test_convertalis_writes_the_exact_qtmscore_only_for_the_rerank(tmp_path, monkeypatch):
    from algorithms.foldseek import run

    class Done:
        status = "ok"

    def convertalis(*extra):
        calls = []
        monkeypatch.setattr(run, "run_command", lambda command, *a, **k: calls.append(command) or Done())
        monkeypatch.setattr(sys, "argv", ["run", "--executable", "foldseek", "--variant", "cpu", "--alignments", *extra,
                                          "--output", str(tmp_path / "f.tsv"), "--tmp", str(tmp_path), "--threads", "2",
                                          "--query-db", "q", "--target-db", "t", "--", "-s", "9.5"])
        run.main()
        assert "-a" in calls[0]
        return calls[1]
    plain = convertalis()   # the baselines: the alignment, Foldseek's order, no exact TM-score
    assert plain[plain.index("--format-output") + 1].endswith(",qstart,tstart,cigar") and "--exact-tmscore" not in plain
    ranked = convertalis("--qtmscore")
    assert ranked[ranked.index("--format-output") + 1].endswith(",qstart,tstart,cigar,qtmscore")
    assert ranked[ranked.index("--exact-tmscore") + 1] == "1"
