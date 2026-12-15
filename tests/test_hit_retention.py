"""Bounded run outputs: --max-hits-per-query keeps each query's first hits in the unchanged ranking order, a successful
run drops the tool's own outputs (Adapter.native_outputs) unless --keep-raw, and a run refuses to start below the
results filesystem's free-space floor."""
from __future__ import annotations

import json
from pathlib import Path

from algorithms import SearchBatch
from algorithms.base import Adapter
from algorithms.foldseek.adapter import FoldseekAdapter
from benchmark.__main__ import _disk_check, _remove_native_outputs

# query, target, alnlen, evalue, bits, qstart, tstart, cigar, qtmscore; q1 has an E-value tie broken by bit score
FOLDSEEK = ("q1.pdb\tb.pdb\t10\t1e-5\t40\t2\t3\t5M\t0.81\n"
            "q1.pdb\ta.pdb\t10\t1e-9\t60\t1\t1\t4M1I2M\t0.42\n"
            "q1.pdb\tc.pdb\t10\t1e-5\t45\t1\t2\t3M\t0.81\n"
            "q1.pdb\te.pdb\t10\t1e-5\t45\t1\t2\t3M\t0.10\n"
            "q2.pdb\ta.pdb\t10\t1e-3\t20\t1\t1\t3M\t0.95\n"
            "q2.pdb\td.pdb\t10\t1e-8\t70\t4\t1\t6M\t0.30\n")


def _parse(directory: Path, **config) -> dict:
    directory.mkdir()
    adapter = FoldseekAdapter("foldseek-ref", {"variant": "cpu", "version": "x", "workloads": ["search"],
                                                "executable": "foldseek", "cpu_threads": 1, **config}, directory)
    (directory / "foldseek.tsv.complete.json").write_text(json.dumps({"query_count": 2, "target_count": 5}))
    (directory / "foldseek.tsv").write_text(FOLDSEEK)
    return adapter.parse(SearchBatch(directory, directory, {"query_count": 2, "target_count": 5}), directory)


def _lines(path: str) -> list[str]:
    return Path(path).read_text().splitlines()


def test_a_cap_at_least_every_query_s_hits_writes_the_same_tables(tmp_path):
    for rank in ("evalue", "qtmscore"):
        plain = _parse(tmp_path / f"plain-{rank}", alignments=True, rank=rank)
        capped = _parse(tmp_path / f"capped-{rank}", alignments=True, rank=rank, max_hits_per_query=4)
        assert _lines(capped["normalized_hits"]) == _lines(plain["normalized_hits"])
        assert _lines(capped["alignments"]) == _lines(plain["alignments"])


def test_a_cap_keeps_each_query_s_first_rows_in_the_ranking_order(tmp_path):
    plain = _lines(_parse(tmp_path / "plain", alignments=True)["normalized_hits"])
    capped = _lines(_parse(tmp_path / "capped", alignments=True, max_hits_per_query=2)["normalized_hits"])
    expected, seen = [], {}
    for line in plain:
        query = line.split("\t")[0]
        if seen.get(query, 0) < 2:
            seen[query] = seen.get(query, 0) + 1
            expected.append(line)
    assert capped == expected
    # q1's E-value tie at 1e-5 among b, c and e: the bit score orders c and e (45) before b (40), file order c before e
    assert [line.split("\t")[1] for line in capped if line.startswith("q1")] == ["a", "c"]


def test_write_hits_caps_after_its_stable_sort(tmp_path):
    rows = [("q1", "a", 0.2), ("q1", "b", 0.9), ("q2", "a", 0.5), ("q1", "c", 0.9)]
    Adapter.write_hits(rows, tmp_path, max_per_query=1)
    assert _lines(str(tmp_path / "normalized_hits.tsv")) == ["q1\tb\t0.9", "q2\ta\t0.5"]


def test_native_outputs_are_removed_and_listed(tmp_path):
    adapter = FoldseekAdapter("foldseek-ref", {"variant": "cpu", "version": "x", "workloads": ["search"],
                                                "executable": "foldseek", "cpu_threads": 1}, tmp_path)
    for name in ("foldseek.tsv", "foldseek.tsv.db.0", "foldseek.tsv.db.index", "normalized_hits.tsv",
                 "alignments.tsv", "execution.json"):
        (tmp_path / name).write_text("x" * 10)
    (tmp_path / "tmp" / "inner").mkdir(parents=True)
    (tmp_path / "tmp" / "inner" / "pref").write_text("y" * 5)
    _remove_native_outputs(adapter, tmp_path)
    left = sorted(p.name for p in tmp_path.iterdir())
    assert left == ["alignments.tsv", "execution.json", "normalized_hits.tsv", "retention.json"]
    removed = json.loads((tmp_path / "retention.json").read_text())["removed"]
    assert {r["path"]: r["bytes"] for r in removed} == {
        "foldseek.tsv": 10, "foldseek.tsv.db.0": 10, "foldseek.tsv.db.index": 10, "tmp": 5}


def test_an_adapter_without_native_outputs_writes_no_retention_record(tmp_path):
    adapter = FoldseekAdapter("foldseek-ref", {"variant": "cpu", "version": "x", "workloads": ["search"],
                                                "executable": "foldseek", "cpu_threads": 1}, tmp_path)
    adapter.native_outputs = lambda directory: []
    _remove_native_outputs(adapter, tmp_path)
    assert not (tmp_path / "retention.json").exists()


def test_the_disk_floor(tmp_path):
    assert _disk_check(tmp_path / "results", 0) is None
    message = _disk_check(tmp_path / "results", 10**9)
    assert message is not None and "--min-free-gb" in message
