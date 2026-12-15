"""What orders a search's hit table, for the two tools whose ranking score is not a TM-score.

Synthetic output files only; neither tool is run.
"""
from __future__ import annotations

import json
from pathlib import Path

from algorithms import SearchBatch, make_adapter

ROOT = Path(__file__).resolve().parents[1]


def _batch(tmp_path: Path, queries: list[str], target_count: int) -> SearchBatch:
    query_dir, target_dir = tmp_path / "queries", tmp_path / "targets"
    query_dir.mkdir()
    target_dir.mkdir()
    for name in queries:
        (query_dir / name).write_text("ATOM\n")
    return SearchBatch(query_dir, target_dir,
                       {"query_count": len(queries), "target_count": target_count})


def _rows(path: str) -> list[list[str]]:
    return [line.split("\t") for line in Path(path).read_text().splitlines()]


def test_scop_evaluation_keeps_empty_requested_queries(tmp_path, monkeypatch):
    import subprocess
    from types import SimpleNamespace
    from datasets.scop140.adapter import _evaluate_search

    batch = _batch(tmp_path, ["q1.pdb", "q2.pdb", "q3.pdb"], 1)
    batch.metadata.update({
        "query_aliases": {q: q for q in ("q1", "q2", "q3", "not_requested")},
        "target_aliases": {"t1": "t1"},
        "evaluate_ordered_lists.pl": "unused", "combinetable.pdb70": "unused",
        "scope_140_targets.list": "unused",
    })
    hits = tmp_path / "hits.tsv"
    hits.write_text("q1\tt1\t1\nq2\tunlabelled\t0.5\n")
    artifact = tmp_path / "evaluation"
    artifact.mkdir()

    def evaluate(command, **kwargs):
        ordered = Path(command[2])
        assert {p.name for p in ordered.iterdir()} == {"q1", "q2", "q3"}
        assert (ordered / "q1").read_text() == "t1\tq1\t1.0\n"
        assert (ordered / "q2").read_text() == (ordered / "q3").read_text() == ""
        rows = []
        for i, score in enumerate((1, 0, 0)):
            fields = [""] * 23
            fields[0], fields[1], fields[17] = str(i), f"q{i + 1}", str(score)
            rows.append("\t".join(fields))
        return SimpleNamespace(stdout="\n".join(rows), stderr="", returncode=0)

    monkeypatch.setattr(subprocess, "run", evaluate)
    assert _evaluate_search(hits, "native", batch, artifact) == 1 / 3


def test_foldseek_hits_rank_by_evalue_and_record_the_bit_score(tmp_path):
    adapter = make_adapter("foldseek-cpu", {
        "adapter": "foldseek", "variant": "cpu", "version": "test", "workloads": ["search"],
        "executable": "foldseek", "cpu_threads": 1, "args": {"search": []}}, ROOT)
    batch = _batch(tmp_path, ["q1.pdb"], 3)
    artifact = tmp_path / "case"
    artifact.mkdir()
    (artifact / "foldseek.tsv.complete.json").write_text(
        json.dumps({"query_count": 1, "target_count": 3}))
    # query, target, alnlen, evalue, bits. The two zero E-values tie, and the better bit score
    # breaks the tie; the weakest hit has the largest E-value and the highest bit score, so a
    # table ranked by bits would put it first.
    (artifact / "foldseek.tsv").write_text(
        "q1.pdb\tweak.pdb\t100\t9.5\t999\n"
        "q1.pdb\tsecond.pdb\t100\t0.000E+00\t150\n"
        "q1.pdb\tbest.pdb\t100\t0.000E+00\t400\n")

    rows = _rows(adapter.parse(batch, artifact)["normalized_hits"])
    assert [row[1] for row in rows] == ["best", "second", "weak"]
    assert [row[2] for row in rows] == ["-0.0", "-0.0", "-9.5"]
    assert [row[3] for row in rows] == ["400.0", "150.0", "999.0"]
