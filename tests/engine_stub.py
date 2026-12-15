"""The stub libsgseek.so (tests/native/stub_sgseek.c) for the dev box's tests: built with gcc into a build's stage
layout and fed by environment variables."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from algorithms.sgseek import engine  # noqa: E402

SOURCE = Path(__file__).resolve().parent / "native" / "stub_sgseek.c"


def build(directory: Path) -> Path:
    """The stub at <directory>/stage/lib/libsgseek.so, as a build installs it; returns its path."""
    if shutil.which("gcc") is None:
        pytest.skip("no C compiler")
    (directory / "stage" / "lib").mkdir(parents=True, exist_ok=True)
    library = directory / "stage" / "lib" / "libsgseek.so"
    built = subprocess.run(["gcc", "-shared", "-fPIC", "-O0", "-o", str(library), str(SOURCE), "-lpthread"],
                           capture_output=True, text=True, check=False)
    assert built.returncode == 0, built.stderr
    return library


def graded_table(clu: Path) -> Path:
    """The index's ranking edge table (<index>/clu/graded, algorithms.sgseek.index.graded_edges): one node, no edges."""
    out = clu / "graded"
    out.mkdir(parents=True, exist_ok=True)
    (out / "names.txt").write_text("a\n")
    np.save(out / "ptr.npy", np.zeros(2, np.int64))
    np.save(out / "dst.npy", np.zeros(0, np.int32))
    np.save(out / "w.npy", np.zeros(0, np.float32))
    return out


def tm_table(path: Path, tm: dict[tuple[int, int], tuple[float, float]]) -> Path:
    """$STUB_SGSEEK_TM: the TM-scores sgseek_align answers with."""
    rows = np.array([(q, t, a, b) for (q, t), (a, b) in tm.items()], dtype=engine.ROW)
    rows.tofile(path)
    return path
