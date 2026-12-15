"""seq_align in held batches gives the same rows, byte for byte, as one call without the hold. Compute box only."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from benchmark.config import path

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "build/method/sgseek-gpu/stage/lib/libsgseek.so"
DB = str(path("workspace") / "db/scop")  # the SCOP15k Foldseek database


@pytest.mark.box
def test_held_batches_give_one_calls_rows():
    if not LIB.is_file() or not shutil.which("nvidia-smi") or not Path(DB + "_ca.index").is_file():
        pytest.skip("needs the compute box's library, a GPU and SCOP140's database")
    from algorithms.sgseek import engine
    keys = np.array([int(line.split()[0]) for line in Path(DB + ".index").read_text().splitlines()], np.int64)
    rng = np.random.default_rng(3)
    queries = np.sort(rng.choice(keys, 24, replace=False))
    # each query against 400 targets, many shared between queries
    pool = rng.choice(keys, 2000, replace=False)
    targets = np.concatenate([rng.choice(pool, 400, replace=False) for _ in queries])
    offsets = np.arange(len(queries) + 1, dtype=np.int64) * 400
    whole, _o, _r, _s = engine.seq_align(str(LIB), DB, DB, queries, offsets, targets, segcap=0, tmcover=0.5, runs=False,
                                         budget=64 << 20)
    engine.seq_align_hold(str(LIB), DB, DB)
    try:
        parts = []
        for q0, q1 in ((0, 5), (5, 17), (17, 24)):
            rows, _o, _r, _s = engine.seq_align(str(LIB), DB, DB, queries[q0:q1], offsets[q0:q1 + 1] - offsets[q0],
                                                targets[offsets[q0]:offsets[q1]], segcap=0, tmcover=0.5, runs=False,
                                                budget=8 << 20)
            parts.append(rows)
    finally:
        engine.seq_align_release(str(LIB))
    assert np.concatenate(parts).tobytes() == whole.tobytes()
    assert ((whole["status"] & engine.SEQ_NO_ALIGNMENT) == 0).sum() > 1000 and (whole["qtm"] > 0).any()
