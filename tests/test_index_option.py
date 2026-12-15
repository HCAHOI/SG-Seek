"""`benchmark run --index` (configs/indexes.toml) gives [sgseek] its target and the options that read the index."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from benchmark.__main__ import _apply_overrides, index_overrides  # noqa: E402
from benchmark.config import load_config  # noqa: E402


def test_every_index_expands_to_a_sgseek_adapter():
    from algorithms import make_adapter
    algorithms = load_config(ROOT / "configs/algorithms.toml")
    indexes = load_config(ROOT / "configs/indexes.toml")
    for name, index in indexes.items():
        target, adds = index_overrides(name)
        assert target == index["target"]
        args = _apply_overrides(algorithms["sgseek"]["args"]["search"], adds, [])
        adapter = make_adapter("sgseek", {**algorithms["sgseek"], "cpu_threads": 4, "args": {"search": args}}, ROOT)
        assert adapter.walk == f"{index['graph']}:{index['budget']}:{index['width']}"
        assert adapter.segment[0] == index["entry_index"] and adapter.letter_scan_tracks


def test_a_budget_after_the_name_replaces_the_walk_budget():
    graph = load_config(ROOT / "configs/indexes.toml")["ted-g3d-5m"]["graph"]
    _, adds = index_overrides("ted-g3d-5m:8000")
    assert [a for a in adds if a.startswith("--graph-walk=")] == [f"--graph-walk={graph}:8000:8"]
