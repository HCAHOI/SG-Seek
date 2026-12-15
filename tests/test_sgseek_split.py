"""One search over several GPUs (algorithms.sgseek.split): the residue-balanced split of the query database, each
part's CPUs, the merge of the parts' outputs and the adapter's --devices. A fake run stands in for run.py; no GPU."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from algorithms import make_adapter
from algorithms.sgseek import split
from algorithms.sgseek.sequence_correspondence import records
from test_sgseek import CONFIG, ROOT, _batch, _query_db  # noqa: E402

# run.py's outputs for its queries, its argv, environment and CPUs beside them; a query named bad fails it, one named
# slow holds it
FAKE_RUN = r'''
import json, os, sys, time
from pathlib import Path
argv = sys.argv[1:]
value = lambda name: argv[argv.index(name) + 1]
output = Path(value("--output"))
names = [line.split("\t")[1] for line in Path(value("--query-db") + ".lookup").read_text().splitlines()]
(output / "seen.json").write_text(json.dumps({"argv": argv, "cuda": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                              "order": os.environ.get("CUDA_DEVICE_ORDER"),
                                              "omp": os.environ.get("OMP_NUM_THREADS"),
                                              "cpus": sorted(os.sched_getaffinity(0))}))
if "bad" in names:
    print("part failed: out of memory", file=sys.stderr)
    sys.exit(3)
if "slow" in names:
    time.sleep(60)
(output / "normalized_hits.tsv").write_bytes("".join(f"{n}\tt{i}\t0.{i}\r\n" for i, n in enumerate(names)).encode())
(output / "alignments.tsv").write_text("".join(f"{n}\tcigar{i}\n" for i, n in enumerate(names)))
(output / "twostage.json").write_text(json.dumps({"queries": len(names), "pairs_requested": len(names),
                                                  "pairs_dispatched": None, "pairs_reported": len(names),
                                                  "candidates": 100}))
'''


def _command(tmp_path: Path, query_db: str) -> list[str]:
    fake = tmp_path / "fake_run.py"
    fake.write_text(FAKE_RUN)
    return [sys.executable, str(fake), "--foldseek", "/bin/true", "--query-db", query_db, "--target-db", "/t",
            "--output", str(tmp_path / "out"), "--threads", "64", "--entrance-size", "100",
            "--", "--coarse-refine", "--threads", "99"]


def _split(command: list[str], devices: str = "0,1", **env) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "algorithms.sgseek.split", "--devices", devices, "--", *command],
                          cwd=ROOT, capture_output=True, text=True, timeout=120,
                          env={**os.environ, "PYTHONPATH": str(ROOT / "src"), **env})


def test_the_split_balances_residues_longest_first_to_the_lightest_part():
    # 10 to part 0, 9 and 8 to part 1, then 2 and 1 to part 0; ties go to the first part
    assert split.balance([(0, 10), (1, 9), (2, 8), (3, 2), (4, 1)], 2) == [[0, 3, 4], [1, 2]]
    assert split.balance([(7, 5), (3, 5)], 2) == [[7], [3]]
    assert split.balance([(0, 1), (1, 1), (2, 1)], 3) == [[0], [1], [2]]
    with pytest.raises(ValueError):
        split.balance([(0, 4)], 2)


def test_each_part_runs_on_its_devices_node_and_the_affinity_splits_evenly_without_one():
    # the V100 box: GPU0 on CPUs 0-15,32-47 and GPU1 on 16-31,48-63
    nodes = [split.cpu_list("0-15,32-47"), split.cpu_list("16-31,48-63\n")]
    assert split.assign_cpus(nodes, set(range(64))) == [sorted(nodes[0]), sorted(nodes[1])]
    # within the process's affinity only
    assert split.assign_cpus(nodes, set(range(8)) | {40, 20}) == [[0, 1, 2, 3, 4, 5, 6, 7, 40], [20]]
    # two devices on one node share it
    assert split.assign_cpus([nodes[0], nodes[0]], set(range(64))) == [
        list(range(16)), list(range(32, 48))]
    # a device without sysfs's list, or none of its CPUs in the affinity: the affinity split evenly
    assert split.assign_cpus([nodes[0], None], set(range(5))) == [[0, 1, 2], [3, 4]]
    assert split.assign_cpus(nodes, set(range(16))) == [list(range(8)), list(range(8, 16))]
    assert split.sysfs_address("00000000:3B:00.0") == "0000:3b:00.0"
    assert split.parse_devices("0,1") == [0, 1]
    for bad in ("", "0,0", "a", "0,", "-1", "0 1"):
        with pytest.raises(ValueError):
            split.parse_devices(bad)


def test_the_parts_merge_as_one_run_writes(tmp_path):
    parts = [tmp_path / "part-0", tmp_path / "part-1"]
    for k, part in enumerate(parts):
        part.mkdir()
        (part / "normalized_hits.tsv").write_bytes(f"q{k}\tt\t0.5\r\nq{k}\tu\t0.4".encode())  # the last row unended
        (part / "structure_hits.tsv").write_text(f"q{k}\ts\t0.1\n")
        (part / "twostage.json").write_text(json.dumps({"queries": k + 2, "pairs_requested": 3, "pairs_reported": 3,
                                                        "pairs_dispatched": None if k else 4}))
    out = tmp_path / "out"
    out.mkdir()
    record = split.merge(parts, out)
    assert (out / "normalized_hits.tsv").read_bytes() == b"q0\tt\t0.5\r\nq0\tu\t0.4\nq1\tt\t0.5\r\nq1\tu\t0.4\n"
    assert (out / "structure_hits.tsv").read_text() == "q0\ts\t0.1\nq1\ts\t0.1\n"
    assert not (out / "alignments.tsv").exists()
    assert record == {"queries": 5, "pairs_requested": 6, "pairs_dispatched": 4, "pairs_reported": 6}
    # a table one part wrote and the other did not is no merge
    (parts[0] / "alignments.tsv").write_text("x\n")
    with pytest.raises(ValueError):
        split.merge(parts, out)


def test_a_split_run_gives_each_part_its_queries_device_and_cpus_and_merges_them(tmp_path):
    db = _query_db(tmp_path / "qdb", [("d0", "M" * 10), ("d1", "M" * 9), ("d2", "M" * 8), ("d3", "MM"), ("d4", "M")])
    command = _command(tmp_path, db)
    done = _split(command, OMP_NUM_THREADS="64")
    assert done.returncode == 0, done.stderr
    out = tmp_path / "out"
    record = json.loads((out / "twostage.json").read_text())
    assert {k: record[k] for k in split.COUNTS} == {"queries": 5, "pairs_requested": 5, "pairs_dispatched": None,
                                                     "pairs_reported": 5}
    parts = record["split"]["parts"]
    assert record["split"]["devices"] == [0, 1] and [p["device"] for p in parts] == [0, 1]
    assert [(p["queries"], p["residues"]) for p in parts] == [(3, 13), (2, 17)]
    assert all(p["seconds"] > 0 and p["record"]["candidates"] == 100 for p in parts)
    directories = [out / "split" / f"part-{k}" for k in range(2)]
    # hits and alignments the parts' in part order, row-aligned
    for table in ("normalized_hits.tsv", "alignments.tsv"):
        assert (out / table).read_bytes() == b"".join((d / table).read_bytes() for d in directories)
    assert [line.split("\t")[0] for line in (out / "normalized_hits.tsv").read_text().splitlines()] == \
        ["d0", "d3", "d4", "d1", "d2"]
    # each part's database: the original records under their own keys, its lookup's rows, the source and dbtypes
    for directory, keys in zip(directories, ([0, 3, 4], [1, 2])):
        for suffix in ("", "_ss", "_ca", "_h"):
            original = {k: rows for k, rows in records(Path(db + suffix)) if k in keys}
            assert dict(records(directory / f"query{suffix}")) == original
            assert (directory / f"query{suffix}.dbtype").read_bytes() == Path(db + suffix + ".dbtype").read_bytes()
        assert (directory / "query.lookup").read_text() == "".join(
            line + "\n" for line in Path(db + ".lookup").read_text().splitlines() if int(line.split("\t")[0]) in keys)
        assert (directory / "query.source").read_text() == Path(db + ".source").read_text()
    # the run's argv but for queries, output and threads; sgseek's own after -- untouched
    cpus = []
    for k, (directory, part) in enumerate(zip(directories, parts)):
        seen = json.loads((directory / "seen.json").read_text())
        expected = list(command[2:])
        expected[expected.index("--query-db") + 1] = str(directory / "query")
        expected[expected.index("--output") + 1] = str(directory)
        expected[expected.index("--threads") + 1] = str(part["threads"])
        assert seen["argv"] == expected and seen["argv"][-3:] == ["--coarse-refine", "--threads", "99"]
        assert (seen["cuda"], seen["order"], seen["omp"]) == (str(k), "PCI_BUS_ID", str(part["threads"]))
        assert seen["cpus"] == part["cpus"] and part["threads"] == len(part["cpus"])
        cpus += part["cpus"]
    assert sorted(cpus) == sorted(os.sched_getaffinity(0))  # no NVML here: the affinity split evenly
    # the adapter reads the merged directory as one run's
    adapter = make_adapter("sgseek", {**CONFIG, "args": {"search": ["--entrance-size=100", "--devices=0,1"]}}, ROOT)
    assert adapter.parse(_batch(tmp_path), out)["query_outputs"] == 5


def test_a_failed_part_stops_the_others_and_fails_the_run_naming_it(tmp_path):
    db = _query_db(tmp_path / "qdb", [("bad", "MKV"), ("slow", "MKV")])
    began = time.perf_counter()
    done = _split(_command(tmp_path, db))
    assert time.perf_counter() - began < 30  # the slow part stopped, not waited for
    assert done.returncode == 3
    assert "part 0 (device 0) exited 3" in done.stderr and "out of memory" in done.stderr
    assert not (tmp_path / "out" / "twostage.json").exists()
    # a command without the run's options is refused before anything runs
    assert _split(["/bin/true", "--output", str(tmp_path / "x")]).returncode == 2


def test_devices_split_the_command_and_name_the_row_and_one_device_changes_nothing(tmp_path):
    def adapter(*extra):
        made = make_adapter("sgseek", {**CONFIG, "args": {"search": ["--entrance-size=100", *extra, "-v"]}}, ROOT)
        made.foldseek.query_db, made.foldseek.target_db = "/a/q", "/a/t"
        return made

    plain = adapter()
    command = plain.command(_batch(tmp_path), tmp_path / "case")
    assert plain.name == "sgseek-n100-compose-start-free-oneprocess-tm0.3"
    one = adapter("--devices=1")
    assert one.name == plain.name and one.command(_batch(tmp_path), tmp_path / "case") == command
    two = adapter("--devices=0,1")
    assert two.name == plain.name + "-split2"
    assert two.command(_batch(tmp_path), tmp_path / "case") == [
        sys.executable, "-m", "algorithms.sgseek.split", "--devices", "0,1", "--", *command]
    for bad in ("--devices=", "--devices=0,0", "--devices=gpu0"):
        with pytest.raises(ValueError, match="--devices"):
            adapter(bad)
