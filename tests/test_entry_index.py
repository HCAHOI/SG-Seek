import ctypes
from pathlib import Path
import shutil
import subprocess
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.box
def test_sparse_letter_scores_equal_dense(tmp_path):
    lib = ROOT / "build/method/sgseek-gpu/stage/lib/libsgseek.so"
    if not lib.is_file() or not shutil.which("nvidia-smi"):
        pytest.skip("needs the compute box's library and GPU")
    assert ctypes.CDLL(str(lib)).sgseek_letter_candidates
    objects = list((ROOT / "build/method/sgseek-gpu").rglob("cuscan.o"))
    assert len(objects) == 1
    executable = tmp_path / "letter-check"
    subprocess.run(["nvcc", "-std=c++17", str(ROOT / "tests/native/letter_scan_check.cpp"),
                    "-I", str(ROOT / "method/sgseek/src"), str(objects[0]), "-o", str(executable)], check=True)
    subprocess.run([str(executable)], check=True)
