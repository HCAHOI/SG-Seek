"""The baseline table's columns, folded from synthetic records and artifacts.

No tool, no dataset: every input here is a few lines written into tmp_path.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from benchmark import table

# Evaluator rows as evaluate_ordered_lists.pl prints them querywise: one per query, each the
# query index, the file name, then T, Fmax, P, TP, precision, recall, score for fold,
# superfamily and family. The table averages each level's Fmax over the queries scored at that
# level and sums their true positives, so these two rows give 0.10, 0.30, 0.67 and 80, 433, 652.
def _fmax_row(index, name, fold, sf, fa, tp_fold, tp_sf, tp_fa):
    return "\t".join((
        index, name,
        "977", fold, "800", tp_fold, "0.10", "0.08", "0.31",
        "1500", sf, "900", tp_sf, "0.48", "0.29", "0.28",
        "700", fa, "800", tp_fa, "0.81", "0.93", "0.25",
    ))


FMAX_LINE = "\n".join((
    _fmax_row("0", "q001A", "0.08", "0.28", "0.65", "30", "200", "300"),
    _fmax_row("1", "q002A", "0.12", "0.32", "0.69", "50", "233", "352"),
))


def _record(**fields) -> dict:
    return {"algorithm": "tmalign", "dataset": "homstrad", "workload": "pairwise", "repeat": 0,
            "status": "ok", "runtime_seconds": 0.5, "raw_artifact": "results/run/raw/case",
            "timing_scope": "batch_amortized", "query_count": None, **fields}


def _run(tmp_path: Path) -> Path:
    run_dir = tmp_path / "results" / "run"
    (run_dir / "raw" / "case").mkdir(parents=True)
    records = [
        _record(tm_score=0.8, rmsd_angstrom=1.0, reference_alignment_accuracy=0.9),
        _record(tm_score=0.6, rmsd_angstrom=2.0, reference_alignment_accuracy=0.7),
        _record(tm_score=0.4, rmsd_angstrom=3.0),
        # A pair the tool reported no alignment for: it is not valid and its zero is not a mean.
        _record(status="no_alignment", tm_score=0.0, rmsd_angstrom=None),
    ]
    (run_dir / "records.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records))
    return run_dir


def _search_run(tmp_path: Path) -> Path:
    run_dir = _run(tmp_path)
    artifact = run_dir / "raw" / "search"
    artifact.mkdir()
    with (run_dir / "records.jsonl").open("a") as handle:
        handle.write(json.dumps(_record(
            algorithm="usalign", dataset="scop140", workload="search", query_count=3,
            runtime_seconds=30.0, raw_artifact="results/run/raw/search", fmax=0.67,
            timing_scope="command")) + "\n")
    # Two of the three queries came back with hits.
    (artifact / "normalized_hits.tsv").write_text("q1\tt1\t0.9\nq1\tt2\t0.8\nq2\tt1\t0.5\n")
    (artifact / "fmax.txt").write_text(FMAX_LINE + "\n")
    (artifact / "batch.json").write_text(json.dumps(
        {"preparation_seconds": 12.25, "process_seconds": 17.5,
         "argv": ["USalign", "--threads", "8"]}))
    (artifact / "fanout.json").write_text(json.dumps({"items": 560, "workers": 128}))
    return run_dir


def _cells(text: str, method: str) -> list[str]:
    row = next(line for line in text.splitlines() if line.startswith(f"| {method}"))
    return [cell.strip() for cell in row.strip("|").split("|")]


def test_fmax_levels_reads_all_three_levels():
    assert table.fmax_levels(FMAX_LINE) == {
        "fold": "0.10", "superfamily": "0.30", "family": "0.67"}
    # A query with no true targets at a level prints an empty Fmax there, which is not a zero:
    # it drops out of that level's mean rather than pulling it down.
    one_blank = FMAX_LINE.replace("\t0.08\t", "\t\t", 1)
    assert table.fmax_levels(one_blank)["fold"] == "0.12"
    all_blank = "\n".join(row.replace("\t0.08\t", "\t\t").replace("\t0.12\t", "\t\t")
                          for row in FMAX_LINE.splitlines())
    assert table.fmax_levels(all_blank)["fold"] == "-"
    assert table.fmax_levels("nothing here") == {}


def test_answered_queries_counts_distinct_queries(tmp_path):
    path = tmp_path / "normalized_hits.tsv"
    path.write_text("q1\tt1\t0.9\nq1\tt2\t0.8\nq2\tt1\t0.5\n")
    assert table.answered_queries(path) == 2
    assert table.answered_queries(tmp_path / "absent.tsv") is None


def test_pairwise_row_has_the_table_columns(tmp_path):
    run_dir = _run(tmp_path)
    text = table.write(run_dir, tmp_path)
    assert table.PAIRWISE_COLUMNS[3:6] == ("TM-score \u2191", "RMSD (\u00c5) \u2193", "RefAcc \u2191")
    method, dataset, valid, tm, rmsd, accuracy, per_pair, e2e, index_build = _cells(text, "tmalign")
    assert index_build == "-"  # historical records have no build measurement
    assert (method, dataset, valid) == ("tmalign", "homstrad", "75%")
    # Means over the three valid pairs only, and RefAcc over the two that carry one.
    assert (tm, rmsd, accuracy) == ("0.6000", "2.00", "0.8000")
    # Four records at half a second each is a two-second wall over four requested pairs.
    assert (per_pair, e2e) == ("500.0", "2.0")


def test_search_row_reports_fmax_levels_and_answered_queries(tmp_path):
    run_dir = _search_run(tmp_path)
    text = table.write(run_dir, tmp_path)
    method, dataset, valid, fold, superfamily, family, per_query, e2e, index_build = _cells(text, "usalign")
    assert index_build == "-"
    assert (method, dataset, valid) == ("usalign", "scop140", "67%")
    assert (fold, superfamily, family) == ("0.10", "0.30", "0.67")
    assert (per_query, e2e) == ("9916.7", "29.8")
    assert ("tool process 17.5 s, 560 work items on 128 processes, "
            "8 threads") in text


def test_overlapping_sgseek_legacy_fields_are_not_reported_as_stage_durations(tmp_path):
    run_dir = _search_run(tmp_path)
    (run_dir / "raw/search/twostage.json").write_text(json.dumps({
        "ctalign_argv": ["sgseek"], "process_seconds": 16.0,
        "foldseek_seconds": 10.0, "ctalign_seconds": 6.0,
        "pairs_requested": None, "pairs_reported": 160,
    }))
    text = table.write(run_dir, tmp_path)
    assert "tool process 17.5 s" in text
    assert "overlapping stages; host scopes are not additive" in text
    assert "160 pairs reported" in text
    assert "sgseek 6.0" not in text and "of None" not in text


def test_the_csv_carries_both_workloads(tmp_path):
    run_dir = _search_run(tmp_path)
    table.write(run_dir, tmp_path)
    rows = list(csv.DictReader((run_dir / "table.csv").open()))
    assert [row["workload"] for row in rows] == ["pairwise", "search"]
    assert rows[0]["TM-score \u2191"] == "0.6000" and rows[0]["Fmax fold \u2191"] == "-"
    assert rows[1]["Fmax family \u2191"] == "0.67" and rows[1]["RMSD (\u00c5) \u2193"] == "-"
