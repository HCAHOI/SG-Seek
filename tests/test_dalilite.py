"""The DaliLite adapter: targets imported once, queries every pass, each query's summary rows read back by code."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from algorithms import make_adapter  # noqa: E402
from algorithms.base import SearchBatch  # noqa: E402
from benchmark.config import load_config  # noqa: E402

CONFIGS = load_config(ROOT / "configs/algorithms.toml")


def fake_import(calls):
    def import_structures(paths, directory, descending=False):
        directory.mkdir()
        calls.append([p.name for p in paths])
        result = {}
        for index, path in enumerate(paths):
            if path.name.startswith("bad"):
                result[path] = "imported 0 chains"
                continue
            result[path] = directory / (f"zzz{'zyxw'[index]}A.dat" if descending else f"{index:04d}A.dat")
            result[path].touch()
        return result
    return import_structures


def test_targets_imported_once_queries_each_pass_and_rows_read(tmp_path, monkeypatch):
    adapter = make_adapter("dalilite", {**CONFIGS["dalilite"], "cpu_threads": 2}, ROOT)
    queries, targets = tmp_path / "queries", tmp_path / "targets"
    queries.mkdir()
    targets.mkdir()
    (queries / "d1q.pdb").touch()
    for name in ("101mA.pdb.gz", "11asA.pdb.gz", "bad.pdb"):
        (targets / name).touch()
    item = SearchBatch(queries, targets, {"query_count": 1, "target_count": 3})
    calls = []
    monkeypatch.setattr(adapter, "_import_structures", fake_import(calls))
    for repeat in range(2):
        directory = tmp_path / f"run{repeat}"
        directory.mkdir()
        adapter.ensure_index(item, directory / "index-build")
        adapter.prepare_search(item, directory)
        assert (directory / "DAT-query/zzzzA.dat").exists()
        command = adapter.command(item, directory)
        assert command[command.index("--jobs") + 1] == "2" and "--hierarchical" not in command
    assert calls == [["101mA.pdb.gz", "11asA.pdb.gz", "bad.pdb"], ["d1q.pdb"], ["d1q.pdb"]]
    index = tmp_path / "run0/index-build"
    assert (index / "target.list").read_text() == "0000A\n0001A\n"
    assert (index / "target-skipped.tsv").read_text() == "bad.pdb\timported 0 chains\n"

    job = directory / "dali-batch/job-000"
    job.mkdir(parents=True)
    (directory / "stderr.txt").write_text("")
    # The hierarchical search lists the query against itself under its own code (row 1); it is not a target.
    (job / "zzzzA.txt").write_text(
        "# Job: test\n# Query: zzzzA\n# No:  Chain   Z    rmsd lali nres  %id PDB  Description\n"
        "   1:  zzzz-A 20.4  0.0  130   130  100\n"
        "   2:  0001-A 12.5  1.9  120   130   30\n   3:  0000-A  3.1  3.5   60   150   12\n")
    adapter.config["max_hits_per_query"] = 15211
    adapter.write_hits = lambda rows, artifact_dir, max_per_query: {"rows": rows, "cap": max_per_query}
    assert adapter.parse(item, directory)["rows"] == [("d1q", "11asA", 12.5), ("d1q", "101mA", 3.1)]
    assert adapter.parse(item, directory)["cap"] == 15211
    (job / "zzzzA.txt").write_text("# Query: zzzyA\n")
    with pytest.raises(ValueError, match="incomplete"):
        adapter.parse(item, directory)


def test_hierarchical_names_its_representatives_and_blast_database(tmp_path):
    adapter = make_adapter("dalilite-hierarchical", {**CONFIGS["dalilite-hierarchical"], "cpu_threads": 1}, ROOT)
    adapter.index_directory = tmp_path
    assert adapter.hierarchical_arguments() == ["--repset", str(tmp_path / "representatives.list"),
                                                "--BLAST_DB", str(tmp_path / "targets.blast")]


def test_walk_is_refused_without_a_knowledge_base():
    adapter = make_adapter("dalilite", {**CONFIGS["dalilite"], "executable": sys.executable,
                                        "args": ["--walk"], "cpu_threads": 1}, ROOT)
    with pytest.raises(ValueError, match="FSSP"):
        adapter.prepare("search")


def test_batch_runs_every_query_largest_first_from_one_queue(tmp_path):
    import subprocess
    dat1, dat2 = tmp_path / "dat1", tmp_path / "dat2"
    dat1.mkdir()
    dat2.mkdir()
    for code, size in (("0000A", 10), ("0001A", 300), ("0002A", 50)):
        (dat1 / f"{code}.dat").write_text("x" * size)
    (tmp_path / "q.list").write_text("0000A\n0001A\n0002A\n")
    # a stand-in for dali.pl: writes <query>.txt in its directory and logs the order it ran in
    fake = tmp_path / "dali.sh"
    fake.write_text(f'#!/bin/sh\nq=$(cat "$2")\necho "# Query: $q" > "$q.txt"\necho "$q" >> {tmp_path}/order\n')
    fake.chmod(0o755)
    out = tmp_path / "out"
    subprocess.run([sys.executable, "-m", "algorithms.dalilite.run_batch", "--dali", str(fake),
                    "--query-list", str(tmp_path / "q.list"), "--db", "t.list", "--dat1", str(dat1),
                    "--dat2", str(dat2), "--output-dir", str(out), "--jobs", "1", "--", "--clean"],
                   check=True, env={"PYTHONPATH": str(ROOT / "src")})
    assert (tmp_path / "order").read_text().split() == ["0001A", "0002A", "0000A"]
    assert sorted(p.name for p in out.glob("job-*/*.txt")) == ["0000A.txt", "0001A.txt", "0002A.txt"]
