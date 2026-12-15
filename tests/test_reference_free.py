"""The reference-free evaluators (datasets.reference_free): the alignment format, the TMalign -I alignment and the
cumulative curves, and the Foldseek adapter's alignment table."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from algorithms.foldseek.adapter import FoldseekAdapter
from algorithms import SearchBatch
from datasets.reference_free import load, pairs, read_alignments
from datasets.reference_free.tmalign import alignment_fasta, curve, per_query


def test_cigar_pairs_follow_foldseeks_convention():
    # I: a query residue against a gap; D: a target residue against a gap (the script's cigar_to_tuples)
    assert pairs(3, 5, "2M1I1M2D1M") == ([2, 3, 5, 6], [4, 5, 6, 9])


def _tmalign_pairs(fasta: str) -> list[tuple[int, int]]:
    """TMalign's -I reading (TMalign.cpp, i_opt == 3): residue indices of the positions where neither row has a gap."""
    _, q, _, t = fasta.split()
    out, i1, i2 = [], -1, -1
    for a, b in zip(q, t):
        i1 += a != "-"
        i2 += b != "-"
        if a != "-" and b != "-":
            out.append((i1, i2))
    return out


def test_tmalign_alignment_keeps_the_pairs_and_every_residue():
    qi, ti = pairs(4, 2, "3M2I2M1D4M")
    fasta = alignment_fasta(20, 15, qi, ti)
    assert _tmalign_pairs(fasta) == list(zip(qi, ti))
    _, q, _, t = fasta.split()
    assert len(q) == len(t) and len(q.replace("-", "")) == 20 and len(t.replace("-", "")) == 15


def test_curve_ranks_by_score_and_reports_the_last_rank_at_half():
    rows = [("a", "x", 3.0, 0.9, 0.1), ("a", "y", 2.0, 0.3, 0.6), ("b", "z", 1.0, 0.55, 0.2), ("b", "w", 0.5, 0.1, 0.1)]
    by_score = curve(rows, lambda r: r[2], lambda r: r[3], 3)
    assert (by_score["last_rank_tm_ge_0.5"], by_score["sum"], by_score["alignments"]) == (3, 1.75, 3)
    assert by_score["count_tm_ge_0.5"] == 2
    assert curve(rows, lambda r: r[2], lambda r: max(r[3], r[4]), 10)["last_rank_tm_ge_0.5"] == 3
    assert curve(rows, lambda r: r[3], lambda r: r[3], 2)["sum"] == 1.45


def test_alignment_table_round_trips_and_manifest_paths_resolve(tmp_path):
    (tmp_path / "a.tsv").write_text("AF-X-F1-model_v1.pdb\tAF-Y-F1-model_v1.pdb\t-0.001\t2\t5\t3M1D2M\nq\tt\t1\t1\t1\t4I\n")
    assert read_alignments(tmp_path / "a.tsv") == [("AFXF1model_v1", "AFYF1model_v1", -0.001, [1, 2, 3, 4, 5], [4, 5, 6, 8, 9])]
    (tmp_path / "search.json").write_text(json.dumps({"query_count": 1, "query_dir": "queries", "target_dir": "db/targets",
                                                      "structure_dir": "/abs/structures", "TMalign": "evaluation/TMalign"}))
    [batch] = load(tmp_path / "search.json")
    assert batch.target_dir == tmp_path / "db/targets" and batch.metadata["structure_dir"] == "/abs/structures"
    assert batch.metadata["TMalign"] == str(tmp_path / "evaluation/TMalign")


def test_foldseek_adapter_writes_the_alignment_table_in_hit_order(tmp_path):
    config = {"variant": "cpu", "version": "x", "workloads": ["search"], "executable": "foldseek", "cpu_threads": 1,
              "alignments": True}
    adapter = FoldseekAdapter("foldseek-ref", config, tmp_path)
    (tmp_path / "foldseek.tsv.complete.json").write_text(json.dumps({"query_count": 1, "target_count": 3}))
    (tmp_path / "foldseek.tsv").write_text("q.pdb\tb.pdb\t10\t1e-5\t40\t2\t3\t5M\n"
                                           "q.pdb\ta.pdb\t10\t1e-9\t60\t1\t1\t4M1I2M\n"
                                           "q.pdb\tc.pdb\t10\t1e-5\t45\t1\t2\t3M\n")
    item = SearchBatch(tmp_path, tmp_path, {"query_count": 1, "target_count": 3})
    metrics = adapter.parse(item, tmp_path)
    lines = Path(metrics["alignments"]).read_text().splitlines()
    assert [line.split("\t")[1] for line in lines] == ["a", "c", "b"]   # E-value, then bit score in a tie
    assert lines[0].split("\t")[3:] == ["1", "1", "4M1I2M"]
    hits = Path(metrics["normalized_hits"]).read_text().splitlines()
    assert [line.split("\t")[:2] for line in hits] == [["q", "a"], ["q", "c"], ["q", "b"]]


def test_per_query_cut_keeps_each_querys_best_by_score():
    hits = [("a", "x", 1.0), ("b", "y", 5.0), ("a", "z", 3.0), ("a", "w", 2.0), ("b", "v", 0.5)]
    assert per_query(hits, 2) == [("b", "y", 5.0), ("a", "z", 3.0), ("a", "w", 2.0), ("b", "v", 0.5)]
    assert per_query(hits, None) is hits
