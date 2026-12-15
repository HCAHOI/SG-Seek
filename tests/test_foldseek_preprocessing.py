"""Foldseek target assets are shared; query construction belongs to each search."""
from pathlib import Path
import json
import sys

import pytest

from algorithms import SearchBatch
from algorithms.foldseek.adapter import FoldseekAdapter
from algorithms.foldseek import run

ROOT = Path(__file__).resolve().parents[1]


def test_target_assets_reused_across_cpu_and_gpu_searches(tmp_path, monkeypatch):
    calls = []

    def stage(self, arguments, directory, name):
        calls.append((name, arguments))
        prefix = arguments[-1] if name != "createindex" else arguments[1]
        if name == "createindex":
            Path(prefix + ".idx").write_text("cpu index")
        else:
            Path(prefix + ".dbtype").touch()
            Path(prefix + ".lookup").write_text("0\tt\t0\n")

    monkeypatch.setattr(FoldseekAdapter, "_stage", stage)

    def adapter(variant):
        return FoldseekAdapter("foldseek-" + variant, {
            "adapter": "foldseek", "variant": variant, "version": "test",
            "workloads": ["search"], "executable": "foldseek", "cpu_threads": 2,
        }, ROOT)

    raw = SearchBatch(tmp_path / "queries", tmp_path / "structures", {})
    gpu = adapter("gpu")
    assert gpu.build_index(raw, tmp_path / "gpu-first")
    assert [name for name, _ in calls] == ["createdb", "makepaddedseqdb"]
    prefix = tmp_path / "gpu-first/target"
    assert not Path(str(prefix) + ".idx").exists()

    shared = SearchBatch(raw.query_dir, prefix, {})
    calls.clear()
    cpu = adapter("cpu")
    assert cpu.build_index(shared, tmp_path / "cpu")
    assert [name for name, _ in calls] == ["createindex"]
    assert cpu.target_db == str(prefix)

    calls.clear()
    for variant in ("cpu", "gpu", "gpu"):
        reused = adapter(variant)
        assert not reused.build_index(shared, tmp_path / (variant + "-reuse"))
        assert reused.target_db == str(prefix) + ("-gpu" if variant == "gpu" else "")
        assert reused.target_count == 1
    assert calls == []
    assert Path(str(prefix) + ".idx").read_text() == "cpu index"

    reused.prepare_search(shared, tmp_path / "query-run")
    assert [(name, args[1]) for name, args in calls] == [("createdb", str(raw.query_dir))]


def test_cluster_search_database_is_padded_with_its_members(tmp_path, monkeypatch):
    calls = []

    def stage(self, arguments, directory, name):
        calls.append(arguments)
        Path(arguments[2] + ".dbtype").touch()

    monkeypatch.setattr(FoldseekAdapter, "_stage", stage)
    gpu = FoldseekAdapter("foldseek-gpu", {
        "adapter": "foldseek", "variant": "gpu", "version": "test",
        "workloads": ["search"], "executable": "foldseek", "cpu_threads": 2,
    }, ROOT)
    for name, suffixes, extra in (("plain", (), []), ("dbclu", ("_seq.dbtype", "_clu.dbtype"), ["--cluster-search", "1"])):
        db = tmp_path / name / name
        db.parent.mkdir()
        for suffix in (".dbtype", ".lookup", *suffixes):
            Path(str(db) + suffix).write_text("0\tt\t0\n" if suffix == ".lookup" else "")
        calls.clear()
        gpu.build_index(SearchBatch(tmp_path / "queries", db, {}), tmp_path / ("run-" + name))
        assert calls == [["makepaddedseqdb", str(db), str(db) + "-gpu", *extra]]
        assert gpu.target_db == str(db) + "-gpu"


def test_memory_index_leaves_the_kmer_index_to_the_search(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(FoldseekAdapter, "_stage",
                        lambda self, arguments, directory, name: calls.append(name))
    prefix = tmp_path / "target"
    Path(str(prefix) + ".dbtype").touch()
    Path(str(prefix) + ".lookup").write_text("0\tt\t0\n")
    adapter = FoldseekAdapter("foldseek-cpu-memindex", {
        "adapter": "foldseek", "variant": "cpu", "index": "memory", "version": "test",
        "workloads": ["search"], "executable": "foldseek", "cpu_threads": 2}, ROOT)
    assert not adapter.build_index(SearchBatch(tmp_path / "queries", prefix, {}), tmp_path / "run")
    assert calls == []
    assert adapter.target_db == str(prefix)
    assert not Path(str(prefix) + ".idx").exists()


@pytest.mark.parametrize("arguments,expected", [([], 30), (["--threads", "4"], 4),
                                                (["--threads=4"], 4)])
def test_search_thread_override_is_not_duplicated(arguments, expected):
    assert run.search_arguments(["-s", "9.5", *arguments], 30) == [
        "--threads", str(expected), "-s", "9.5"]


@pytest.mark.parametrize("arguments", [["--threads", "31"], ["--threads=0"],
                                       ["--threads", "-1"], ["--threads"],
                                       ["--threads=4", "--threads", "5"]])
def test_search_thread_override_rejects_invalid_budget(arguments):
    with pytest.raises(ValueError, match="Foldseek --threads"):
        run.search_arguments(arguments, 30)


def test_standalone_keeps_independent_search_and_convert_timings(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["foldseek.run", "--executable", "/bin/true",
        "--variant", "cpu", "--output", str(tmp_path / "hits.tsv"), "--tmp", str(tmp_path / "tmp"),
        "--threads", "30", "--query-db", "query", "--target-db", "target", "--", "--threads", "4"])
    run.main()
    for name in ("foldseek-search", "foldseek-convertalis"):
        measured = json.loads((tmp_path / name / "execution.json").read_text())
        assert measured["status"] == "ok"
        assert measured["runtime_seconds"] >= 0
        assert measured["command"].count("--threads") == 1


def test_sequence_control_never_reuses_structural_padding(tmp_path, monkeypatch):
    db = tmp_path / "target"
    Path(str(db) + ".dbtype").touch()
    Path(str(db) + ".lookup").write_text("0\tt\t0\n")
    Path(str(db) + "-gpu.dbtype").write_text("structural padding")
    calls = []
    monkeypatch.setattr(FoldseekAdapter, "_stage", lambda self, args, directory, name: calls.append(args))
    adapter = FoldseekAdapter("sequence-gpu", {
        "variant": "gpu", "version": "test", "executable": "foldseek", "cpu_threads": 2,
        "sequence_only": True, "workloads": ["search"]}, ROOT)
    batch = SearchBatch(tmp_path / "queries", db, {})
    assert adapter.build_index(batch, tmp_path / "build")
    assert adapter.target_db == str(db) + "-aa-gpu"
    assert calls[0][:3] == ["base:makepaddedseqdb", str(db), str(db) + "-aa-gpu"]
    assert "aa:blosum62.out,nucl:nucleotide.out" in calls[0]
    assert Path(str(db) + "-gpu.dbtype").read_text() == "structural padding"


def test_sequence_control_uses_aa_primitives_and_rejects_structural_args(tmp_path, monkeypatch):
    argv = ["foldseek.run", "--executable", "/bin/true", "--sequence-only",
            "--variant", "gpu", "--output", str(tmp_path / "hits.tsv"), "--tmp", str(tmp_path / "tmp"),
            "--threads", "2", "--query-db", "query", "--target-db", "target", "--"]
    monkeypatch.setattr(sys, "argv", argv + ["--max-seqs", "2000", "-e", "0.001"])
    run.main()
    commands = [json.loads((tmp_path / name / "execution.json").read_text())["command"]
                for name in ("aa-prefilter", "aa-align", "aa-convertalis")]
    assert [cmd[1] for cmd in commands] == ["ungappedprefilter", "align", "base:convertalis"]
    assert all("aa:blosum62.out,nucl:nucleotide.out" in cmd for cmd in commands)
    assert commands[1][commands[1].index("-e") + 1] == "0.001"
    monkeypatch.setattr(sys, "argv", argv + ["--alignment-type", "2"])
    with pytest.raises(SystemExit):
        run.main()
