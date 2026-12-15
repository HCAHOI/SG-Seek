"""The run summary's one-pass reducer against a grouped aggregation."""
from __future__ import annotations

import random
import statistics
from collections import Counter
from pathlib import Path

import pytest

from benchmark.__main__ import ALIGNED, summarize_records

ROOT = Path(__file__).resolve().parents[1]


def test_streaming_summary_matches_grouped_aggregation() -> None:
    """The one-pass reducer must reproduce what grouping every record would report."""
    random.seed(7)
    rows = []
    for repeat in range(3):
        for i in range(400):
            status = random.choice(["ok"] * 8 + ["no_alignment", "failed"])
            rows.append({
                "algorithm": random.choice(["a", "b"]), "dataset": "d", "workload": "pairwise",
                "repeat": repeat, "status": status, "timing_scope": "batch_amortized",
                "failure_reason": None if status == "ok" else f"reason-{i % 5}",
                "runtime_seconds": random.random(), "query_count": None,
                "peak_cpu_memory_mb": random.random() * 100,
                "peak_gpu_memory_mb": None if i % 3 else random.random() * 10,
                "tm_score": None if i % 7 else random.random(),
                "rmsd_angstrom": random.random() * 5, "aligned_length": random.randint(0, 300),
                "reference_alignment_accuracy": random.random(), "fmax": None,
            })

    # Reference implementation: group every record, then aggregate the lists.
    groups: dict = {}
    for row in rows:
        groups.setdefault((row["algorithm"], row["dataset"]), []).append(row)
    expected = {}
    for (algorithm, dataset), group in sorted(groups.items()):
        aligned = [r for r in group if r["status"] in ALIGNED]
        per_repeat = [sum(r["runtime_seconds"] for r in group if r["repeat"] == k)
                      for k in sorted({r["repeat"] for r in group})]
        def mean(key, rows=aligned):
            values = [float(r[key]) for r in rows if r.get(key) is not None]
            return statistics.fmean(values) if values else None
        expected[f"{algorithm}/{dataset}"] = {
            "records": len(group),
            "successful_records": sum(r["status"] == "ok" for r in group),
            "no_alignment_records": sum(r["status"] == "no_alignment" for r in group),
            "runtime_seconds_total": sum(per_repeat),
            "seconds_per_pair_or_query": sum(per_repeat) / len(group),
            "batch_seconds_mean": statistics.fmean(per_repeat),
            "batch_seconds_stdev": statistics.stdev(per_repeat),
            "peak_cpu_memory_mb": max(r["peak_cpu_memory_mb"] for r in group),
            "peak_gpu_memory_mb": max(r["peak_gpu_memory_mb"] for r in group
                                      if r["peak_gpu_memory_mb"] is not None),
            "tm_score": mean("tm_score"), "rmsd_angstrom": mean("rmsd_angstrom"),
            "aligned_length": mean("aligned_length"),
            "reference_alignment_accuracy": mean("reference_alignment_accuracy"), "fmax": None,
            "failures": dict(Counter(r["failure_reason"] or r["status"]
                                     for r in group if r["status"] != "ok").most_common(3)),
        }

    # The reducer consumes an iterator, so it never holds the records it folds.
    actual = summarize_records(iter(rows))
    assert actual.keys() == expected.keys()
    for key, fields in expected.items():
        for name, value in fields.items():
            got = actual[key][name]
            if isinstance(value, float):
                assert got == pytest.approx(value), (key, name, got, value)
            else:
                assert got == value, (key, name, got, value)
