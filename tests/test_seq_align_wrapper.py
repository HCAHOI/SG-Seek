"""engine.seq_align against the stub library (tests/native/stub_sgseek.c): the rows in the list's order and every
pair's runs, those beyond segcap from a second call of their own."""
from __future__ import annotations

import numpy as np
from engine_stub import build

from algorithms.sgseek import engine


def test_runs_beyond_segcap_come_from_a_second_call(tmp_path):
    library = build(tmp_path)
    lists = {3: [7, 1, 4], 9: [2, 9, 13, 5]}
    queries, offsets, targets = engine.csr(lists)
    rows, run_offsets, runs, seconds = engine.seq_align(library, "q", "t", queries, offsets, targets, segcap=2,
                                                        tmcover=0.5, dbresidues=123)
    assert rows["q"].tolist() == [3, 3, 3, 9, 9, 9, 9] and rows["t"].tolist() == targets.tolist()
    assert rows["score"].tolist() == [10 * t for t in targets.tolist()]
    assert np.diff(run_offsets).tolist() == [t % 5 for t in targets.tolist()]
    for k, t in enumerate(targets.tolist()):
        expected = [[j, j + t, j + 1] for j in range(t % 5)]
        assert runs[run_offsets[k]:run_offsets[k + 1]].tolist() == expected
    # 7, 4, 9, 13 hold more than two runs: aligned again in a second call; the rows keep the first call's
    assert rows["status"].tolist() == [1] * 7 and rows["qtm"].tolist() == [0.5] * 7
    assert rows["evalue"].tolist() == [123.0] * 7
    assert seconds == {"call": 1.0, "prepare": 0.5, "device": 0.25, "rows": 0.125}
    # the device budget reaches the call (0: none)
    assert rows["ttm"].tolist() == [0.0] * 7
    budgeted = engine.seq_align(library, "q", "t", queries, offsets, targets, segcap=2, budget=3 << 30)[0]
    assert budgeted["ttm"].tolist() == [float(3 << 30)] * 7


def test_segcap_zero_with_runs_takes_every_run_from_the_second_call(tmp_path):
    library = build(tmp_path)
    lists = {3: [7, 1, 4, 5], 9: [2, 9]}
    queries, offsets, targets = engine.csr(lists)
    rows, run_offsets, runs, _seconds = engine.seq_align(library, "q", "t", queries, offsets, targets, segcap=0,
                                                         tmcover=0.5, runs=True)
    assert np.diff(run_offsets).tolist() == [t % 5 for t in targets.tolist()]
    for k, t in enumerate(targets.tolist()):
        assert runs[run_offsets[k]:run_offsets[k + 1]].tolist() == [[j, j + t, j + 1] for j in range(t % 5)]
    assert rows["status"].tolist() == [1] * 6
