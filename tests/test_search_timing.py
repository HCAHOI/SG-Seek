"""Search time covers preparation and the tool process."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from algorithms import ADAPTERS, Adapter, SearchBatch, make_adapter
from algorithms import base
from benchmark import __main__ as harness, table
from benchmark.config import load_config
from benchmark.core import CommandResult

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = load_config(ROOT / "configs/algorithms.toml")


def test_all_search_presets_have_the_expected_build_boundary(tmp_path):
    seen = set()
    for name, config in CONFIGS.items():
        if "search" not in config.get("workloads", ()):
            continue
        if name == "sgseek":  # its index options come from configs/indexes.toml (run --index)
            from benchmark.__main__ import _apply_overrides, index_overrides
            config = {**config, "args": {"search": _apply_overrides(
                config["args"]["search"], index_overrides("scop140")[1], [])}}
        adapter = make_adapter(name, {**config, "cpu_threads": 1}, ROOT)
        seen.add(config["adapter"])
        assert type(adapter).build_index is not Adapter.build_index, name
    assert seen == set(ADAPTERS)


def test_repeats_reuse_build_and_reports_count_it_once(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(base, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(harness, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(harness, "CpuMemoryMonitor", lambda *args: SimpleNamespace(
        peak_mb=0, start=lambda: None, stop=lambda: None, join=lambda: None))

    class Timed(Adapter):
        def build_index(self, item, directory):
            clock[0] += 100
            return True

        def prepare_search(self, item, directory):
            clock[0] += 2

        def parse(self, item, directory):
            clock[0] += 3
            return self.write_hits([("q", "t", 0.9)], directory)

    def execute(command, directory, **kwargs):
        clock[0] += 5
        return CommandResult(command, 0, "ok", None, 5, 0, None,
                             directory / "stdout", directory / "stderr", directory)

    def evaluate(item, metrics, directory, name):
        clock[0] += 11
        return metrics

    monkeypatch.setattr(harness, "run_command", execute)
    adapter = Timed("test", {"adapter": "test", "variant": "cpu", "version": "test",
                            "workloads": ["search"], "executable": "/bin/true", "cpu_threads": 1}, ROOT)
    item = SearchBatch(tmp_path, tmp_path, {"query_count": 1})
    records = []
    for repeat in (-1, 0, 1):
        result, metrics = harness._run_one(adapter, item, tmp_path / str(repeat),
            dataset_adapter=SimpleNamespace(evaluate=evaluate), timeout=30,
            sample_interval=100, environment={})
        assert result.runtime_seconds == 7
        batch = json.loads((tmp_path / str(repeat) / "batch.json").read_text())
        assert batch["wall_seconds"] == 10
        assert batch["preparation_seconds"] + batch["process_seconds"] == 7
        assert result.index_build_seconds == 100
        if repeat >= 0:
            record = harness._record(run_id="test", adapter=adapter, workload="search", dataset="test",
                item=item, repeat=repeat, result=result, metrics=metrics)
            records.append(json.loads(record.to_json()))
    assert clock[0] == 100 + 3 * 21
    assert records[0]["index_build_artifact"] == records[1]["index_build_artifact"]
    (tmp_path / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    summary = harness.summarize_records(records)["test/test"]
    assert summary["index_build_seconds"] == 100
    assert summary["batch_seconds_mean"] == 7
    rendered = table.rows(tmp_path, ROOT)["test/test"]
    assert rendered["Index build (s)"] == "100"
    assert rendered["E2E (s)"] == "7.0"
    records[1]["timing_scope"] = "search_e2e_v1"
    records[1]["runtime_seconds"] = 10
    assert harness.summarize_records(records)["test/test"]["batch_seconds_mean"] == 7

    records[1]["timing_scope"] = "command"
    records[1]["raw_artifact"] = str(tmp_path / "missing")
    with pytest.raises(ValueError, match="timing scopes"):
        harness.summarize_records(records)
