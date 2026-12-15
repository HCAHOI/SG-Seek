"""Runs the native check for the graph walk's per-query state (method/sgseek/src/polish/GraphWalk.h).

The walk is header-only, so the check compiles with a plain C++ compiler and needs neither CUDA nor a built sgseek:
the default walk against a verbatim copy of today's, the scored walk's count, draw and push-time pool
(tests/native/graph_walk_check.cpp). It is skipped where no compiler is available.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).parent / "native/graph_walk_check.cpp"


@pytest.mark.skipif(shutil.which("g++") is None, reason="no C++ compiler")
def test_graph_walk_default_and_scored(tmp_path: Path) -> None:
    binary = tmp_path / "graph_walk_check"
    build = subprocess.run(
        ["g++", "-std=c++17", "-O1", "-Wall", "-I", str(ROOT / "method/sgseek/src"), "-o", str(binary), str(SOURCE)],
        capture_output=True, text=True, check=False)
    assert build.returncode == 0, build.stderr[-3000:]
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
