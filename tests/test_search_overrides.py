"""The search workload's run-time controls: per-run tool options, a query subset, a reference
database named by prefix, and a parse that survives a partial database.

Everything here is synthetic and a few kilobytes; no GPU and no built binary.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from algorithms import Adapter, SearchBatch
from algorithms.foldseek.adapter import FoldseekAdapter
from benchmark.__main__ import (
    _apply_overrides,
    env_overrides,
    _query_subset,
    _target_override,
    _run_one,
    parser,
)

ROOT = Path(__file__).resolve().parents[1]

SEARCH_ARGS = [
    "-v", "--qrs={query}", "--rfs={target}", "--outfmt=1", "-o={output}/gtalign",
    "--dev-queries-per-portion=8", "-c", "{output}/gtalign-cache", "--nalns=1",
]


def adapter(**config) -> FoldseekAdapter:
    return FoldseekAdapter("foldseek-gpu", {
        "adapter": "foldseek", "variant": "gpu", "version": "test", "workloads": ["search"],
        "executable": "/bin/true", "cpu_threads": 1, "args": {"search": ["--gpu", "1"]}, **config,
    }, ROOT)


def queries(directory: Path, count: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        (directory / f"q{index:03d}.pdb").write_text("ATOM\n")
    return directory


def batch(tmp_path: Path, target: str | Path, query_count: int = 4, target_count: int = 99) -> SearchBatch:
    return SearchBatch(queries(tmp_path / "queries", query_count), Path(target),
                       {"query_count": query_count, "target_count": target_count})


# --------------------------------------------------------------------------- per-run options

def test_an_override_replaces_the_configured_copy_and_no_arg_drops_one() -> None:
    overridden = _apply_overrides(SEARCH_ARGS, ["--nalns=15211", "--dev-queries-per-portion=16"], ["-c"])
    # The later copy wins in the tool; the earlier one is removed so the argv says which applied.
    assert "--nalns=1" not in overridden and overridden[-2:] == ["--nalns=15211", "--dev-queries-per-portion=16"]
    assert "--dev-queries-per-portion=8" not in overridden
    # -c is configured as two tokens, so dropping it must take its value with it.
    assert "-c" not in overridden and "{output}/gtalign-cache" not in overridden
    assert overridden[:5] == SEARCH_ARGS[:5]


def test_a_space_separated_value_is_not_taken_for_an_option_name() -> None:
    """Foldseek options take their value as the next token; "1" must not drop every configured 1."""
    assert _apply_overrides(["--gpu", "1", "--prefilter-mode", "1"], ["--alignment-mode", "1"], []) == [
        "--gpu", "1", "--prefilter-mode", "1", "--alignment-mode", "1"]
    assert _apply_overrides(["-s", "9.5", "-e", "10"], ["-s", "7.5"], []) == ["-e", "10", "-s", "7.5"]


def test_a_single_token_option_is_dropped_too() -> None:
    assert _apply_overrides(["-v", "-c=/tmp/cache", "--speed=9"], [], ["-c"]) == ["-v", "--speed=9"]


@pytest.mark.parametrize("value", ["-1e-3", "-2E+4"])
def test_negative_scientific_values_are_consumed_but_not_treated_as_options(value):
    assert _apply_overrides(["--score", value, "--walk"], [], ["--score"]) == ["--walk"]
    assert _apply_overrides(["--score", value], ["--other", value], []) == [
        "--score", value, "--other", value]


def test_dropping_a_flag_preserves_the_next_option():
    assert _apply_overrides(["--clean", "--walk", "--KMAX", "2000"], [], ["--clean"]) == [
        "--walk", "--KMAX", "2000"]
    assert _apply_overrides(["--offset", "-1", "--walk"], [], ["--offset"]) == ["--walk"]


def test_a_target_names_the_row_by_its_basename() -> None:
    """The same options against two databases are two rows; a run without --target keeps its name."""
    plain = adapter(overrides=["--max-seqs=20000"])
    ours = adapter(overrides=["--max-seqs=20000"], target="/srv/db/spikein-sclu")
    theirs = adapter(overrides=["--max-seqs=20000"], target="/srv/db/spikein-fsclu")
    assert plain.name == "foldseek-gpu-max-seqs-20000"
    assert ours.name == "foldseek-gpu-max-seqs-20000-target-spikein-sclu"
    assert theirs.name == "foldseek-gpu-max-seqs-20000-target-spikein-fsclu"


# --------------------------------------------------------------------------- the tool's environment

def test_env_sets_and_unsets_by_name() -> None:
    arguments = parser().parse_args([
        "run", "--algorithm", "sgseek", "--dataset", "scop140",
        "--env", "SGSEEK_PACKED_SEARCH=1", "--env=SGSEEK_NO_PACKED", "--env", "X=a=b",
    ])
    assert env_overrides(arguments.env) == {"SGSEEK_PACKED_SEARCH": "1", "SGSEEK_NO_PACKED": None, "X": "a=b"}
    assert env_overrides(["X=1", "X"]) == {"X": None}  # the last copy wins, as for --arg
    for bad in ("", "=1", "1X=2", "A B=1"):
        with pytest.raises(ValueError):
            env_overrides([bad])


def test_an_unset_variable_does_not_reach_the_tool(tmp_path: Path, monkeypatch) -> None:
    """The configured section sets SGSEEK_NO_PACKED; --env SGSEEK_NO_PACKED must remove it, and one the harness
    inherited too."""
    from benchmark.core import run_command
    monkeypatch.setenv("INHERITED", "yes")
    result = run_command(["/bin/sh", "-c", 'echo "${INHERITED-unset} ${CONFIGURED-unset} ${ADDED-unset}"'],
                         tmp_path / "run", env={"INHERITED": None, "CONFIGURED": None, "ADDED": "1"},
                         monitor_gpu=False)
    assert result.status == "ok"
    assert (tmp_path / "run" / "stdout.txt").read_text() == "unset unset 1\n"
    recorded = json.loads((tmp_path / "run" / "execution.json").read_text())["environment_overrides"]
    assert recorded == {"INHERITED": None, "CONFIGURED": None, "ADDED": "1"}


def test_env_names_the_row() -> None:
    named = adapter(overrides=["env-SGSEEK_PACKED_SEARCH=1", "env-no-SGSEEK_NO_PACKED"])
    assert named.name == "foldseek-gpu-env-SGSEEK-PACKED-SEARCH-1-env-no-SGSEEK-NO-PACKED"


def test_foldseek_tmp_moves_under_benchmark_foldseek_tmp(tmp_path: Path, monkeypatch) -> None:
    """Outputs on a noexec /dev/shm: the tmp, where Foldseek executes its workflow script, goes elsewhere."""
    tool = adapter()
    tool.query_db, tool.target_db = "q", "t"
    item = batch(tmp_path, tmp_path / "targets")
    monkeypatch.delenv("BENCHMARK_FOLDSEEK_TMP", raising=False)
    command = tool.command(item, tmp_path / "case")
    assert command[command.index("--tmp") + 1] == str(tmp_path / "case" / "tmp")
    monkeypatch.setenv("BENCHMARK_FOLDSEEK_TMP", str(tmp_path / "exec"))
    (tmp_path / "exec").mkdir()
    moved = Path(tool.command(item, tmp_path / "case")[command.index("--tmp") + 1])
    assert moved.parent == tmp_path / "exec" and moved.is_dir() and moved.name.startswith("foldseek-")
    assert tool.name == "foldseek-gpu"   # not part of the row's name


# --------------------------------------------------------------------------- query subset

def test_the_subset_is_the_first_files_by_name(tmp_path: Path) -> None:
    item = batch(tmp_path, tmp_path / "targets", query_count=5)
    subset = _query_subset(item, 2, tmp_path / "first")
    assert sorted(path.name for path in subset.query_dir.iterdir()) == ["q000.pdb", "q001.pdb"]
    assert all(path.is_symlink() for path in subset.query_dir.iterdir())
    # the record's per-query arithmetic reads this count, so it follows the subset
    assert subset.metadata["query_count"] == 2 and item.metadata["query_count"] == 5


def test_the_subset_is_rebuilt_idempotently_and_bounded(tmp_path: Path) -> None:
    item = batch(tmp_path, tmp_path / "targets", query_count=5)
    _query_subset(item, 3, tmp_path / "first")
    assert len(list(_query_subset(item, 3, tmp_path / "first").query_dir.iterdir())) == 3
    with pytest.raises(ValueError):
        _query_subset(item, 6, tmp_path / "other")


def test_the_measurement_and_the_counts_survive_a_failing_evaluator(tmp_path: Path) -> None:
    class Counting(Adapter):
        name, variant, config = "foldseek-gpu", "cpu", {"adapter": "foldseek"}

        def __init__(self):
            pass

        def prepare_search(self, item, directory):
            pass

        def command(self, item, directory):
            return ["/bin/true"]

        def parse(self, item, directory):
            return {"normalized_hits": str(directory / "none.tsv"),
                    "query_outputs": 16, "accepted_targets": 73772}

    class Rejecting:
        @staticmethod
        def evaluate(item, metrics, artifact_dir, algorithm):
            raise ValueError("SCOP140 hit has unknown IDs")

    result, metrics = _run_one(
        Counting(), batch(tmp_path, "/db/afdb_swissprot", query_count=16), tmp_path / "case",
        dataset_adapter=Rejecting, timeout=60, sample_interval=100, environment={})

    assert result.status == "failed" and "unknown IDs" in result.failure_reason
    recorded = json.loads((tmp_path / "case" / "batch.json").read_text())
    assert recorded["query_outputs"] == 16 and recorded["accepted_targets"] == 73772
    assert recorded["expected_query_count"] == 16 and recorded["expected_target_count"] == 99
    assert recorded["target_dir"] == "/db/afdb_swissprot" and recorded["argv"] == ["/bin/true"]
    # the tool's own process wall, inside the harness's
    assert 0 < recorded["process_seconds"] <= recorded["wall_seconds"]
    # the counts left the metrics for the run log; no count reaches a record field
    assert set(metrics) == {"normalized_hits"}


# --------------------------------------------------------------------------- target override

def foldseek_db(prefix: Path, lengths: list[int]) -> Path:
    """The four files IsFoldseekDB requires, with one entry per length."""
    prefix.parent.mkdir(parents=True, exist_ok=True)
    offset = 0
    with (prefix.parent / (prefix.name + "_ca.index")).open("w") as index:
        for key, length in enumerate(lengths):
            index.write(f"{key}\t{offset}\t{length}\n")
            offset += length
    (prefix.parent / (prefix.name + ".lookup")).write_text(
        "".join(f"{key}\tp{key:02d}.pdb\t0\n" for key in range(len(lengths))))
    (prefix.parent / (prefix.name + ".index")).write_text(
        "".join(f"{key}\t0\t1\n" for key in range(len(lengths))))
    prefix.write_text("")
    (prefix.parent / (prefix.name + "_ca")).write_text("")
    return prefix


def test_target_override_uses_shards_own_membership_without_resolving_prefix(tmp_path):
    full = foldseek_db(tmp_path / "db" / "full", [100, 200, 300, 400])
    shard = tmp_path / "shard"
    shard.symlink_to(full)
    Path(str(shard) + "_ca.index").write_text("0\t0\t100\n2\t300\t300\n")
    item = batch(tmp_path, full, target_count=15211)
    changed = _target_override(item, shard)
    assert changed.target_dir == shard
    assert changed.metadata == {"query_count": 4, "target_count": 2}
    assert item.metadata["target_count"] == 15211


def test_target_override_counts_only_structure_files_in_directory(tmp_path):
    targets = tmp_path / "targets"
    targets.mkdir()
    for name in ("a.pdb", "b.cif", "c.ent", "d.pdb.gz", "README.txt"):
        (targets / name).touch()
    (targets / "subdir.pdb").mkdir()
    item = batch(tmp_path, tmp_path / "original", target_count=15211)
    changed = _target_override(item, targets)
    assert changed.metadata["target_count"] == 4
    assert changed.metadata["query_count"] == item.metadata["query_count"]


def test_a_query_slice_is_a_contiguous_part_of_the_sorted_query_files(tmp_path) -> None:
    from dataclasses import dataclass, field
    from benchmark.__main__ import _query_subset
    queries = tmp_path / "q"
    queries.mkdir()
    for i in range(10):
        (queries / f"q{i}.pdb").write_text("")

    @dataclass(frozen=True)
    class Item:
        query_dir: Path
        metadata: dict = field(default_factory=dict)
    parts = [sorted(p.name for p in _query_subset(Item(queries), 0, tmp_path / f"s{k}", (k, 3)).query_dir.iterdir())
             for k in range(3)]
    assert [len(p) for p in parts] == [3, 3, 4] and sorted(sum(parts, [])) == sorted(f"q{i}.pdb" for i in range(10))
    assert parser().parse_args(["run", "--algorithm", "sgseek-gpu", "--dataset", "scop140",
                                "--queries-slice", "2/8"]).queries_slice == "2/8"
