"""Runs the native check for the streamed walk (method/sgseek/src/polish/WalkStream.h, sgseek --graph-walk-stream=1).

The scheduler and the pieces the device side adds (HitCollector::Drain and its finalisation counts, PairMask::Open and
ReplaceQuery, StartTransforms::ClearQuery) are header-only, so the check compiles with a plain C++ compiler: on random
graphs, items completed in a random order, every query's picks equal the walk with the round barrier's, by Pick and by
the scored walk's PickScored with a random key a candidate (tests/native/walk_stream_check.cpp). It is skipped where no
compiler is available.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).parent / "native/walk_stream_check.cpp"


@pytest.mark.skipif(shutil.which("g++") is None, reason="no C++ compiler")
def test_streamed_walk_picks_as_the_barrier_walk(tmp_path: Path) -> None:
    binary = tmp_path / "walk_stream_check"
    build = subprocess.run(
        ["g++", "-std=c++17", "-O1", "-Wall", "-pthread", "-I", str(ROOT / "method/sgseek/src"), "-o", str(binary),
         str(SOURCE)],
        capture_output=True, text=True, check=False)
    assert build.returncode == 0, build.stderr[-3000:]
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
