"""Check native session isolation, alignment, memory management and per-call scaling.

Requires the built library, a GPU, SGSEEK_SCOP and SGSEEK_SPIKEIN database prefixes.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from algorithms.sgseek import engine  # noqa: E402

LIB = ROOT / "build/method/sgseek-gpu/stage/lib/libsgseek.so"
SCOP, SPIKEIN = (os.environ.get(name) for name in ("SGSEEK_SCOP", "SGSEEK_SPIKEIN"))

pytestmark = [pytest.mark.box,
              pytest.mark.skipif(not LIB.is_file() or not SCOP, reason="the compute box's build and SGSEEK_SCOP")]


def lookup(db: str) -> dict[int, str]:
    return {int(f[0]): f[1] for f in (line.split("\t") for line in Path(db + ".lookup").read_text().splitlines())}


def build_argv(db: str) -> list[str]:
    """The index build's session's options (scan_cluster.session_options)."""
    from algorithms.sgseek.index import scan_cluster
    return scan_cluster.session_options(db)


def pairs(db: str, seed: int, queries: int, k: int) -> dict[int, list[int]]:
    """Random pairs of the database, no structure with itself: queries x k targets."""
    keys = np.array(sorted(lookup(db)), dtype=np.int64)
    rng = np.random.default_rng(seed)
    out = {}
    for q in rng.choice(keys, queries, replace=False).tolist():
        out[q] = [t for t in rng.choice(keys, k + 1, replace=False).tolist() if t != q][:k]
    return out


def test_two_lists_in_one_session_equal_a_session_each():
    """Calls kept apart: a second list's rows as a fresh session's, and a session closed and opened again (another
    argv, an option of no effect) in the process."""
    first = pairs(SCOP, 2, 100, 10)
    second = pairs(SCOP, 3, 400, 6)
    with engine.Session(LIB, build_argv(SCOP)) as session:
        a = session.align(*engine.csr(first))
        b = session.align(*engine.csr(second))
    with engine.Session(LIB, [*build_argv(SCOP), "--nhits=2000"]) as session:
        b_alone = session.align(*engine.csr(second))
    with engine.Session(LIB, build_argv(SCOP)) as session:
        a_alone = session.align(*engine.csr(first))
    assert len(a) and len(b)
    assert a.tobytes() == a_alone.tobytes() and b.tobytes() == b_alone.tobytes()


def test_one_session_at_a_time():
    with engine.Session(LIB, build_argv(SCOP)):
        with pytest.raises(RuntimeError, match="one at a time"):
            engine.Session(LIB, build_argv(SCOP))


def test_the_device_memory_is_read_per_call_and_given_back():
    """4 GB taken between two calls with the same list shrink the arena by 4 GB (no cap below the free memory: the
    reserve depends on the list, the same here); after a call the device's free memory is what it was before it."""
    import torch
    listed = engine.csr(pairs(SCOP, 4, 200, 10))
    with engine.Session(LIB, build_argv(SCOP)) as session:
        session.align(*listed)  # the first call loads the kernels into the context
        before = torch.cuda.mem_get_info()[0]
        session.align(*listed)
        after = torch.cuda.mem_get_info()[0]
        arena = session.report()["arena_mb"]
        taken = torch.empty(4 << 30, dtype=torch.uint8, device="cuda")
        session.align(*listed)
        smaller = session.report()["arena_mb"]
        del taken
        torch.cuda.empty_cache()
    assert abs(after - before) <= 64 << 20, (before, after)
    assert abs((arena - smaller) - 4096) <= 256, (arena, smaller)


def test_a_structure_with_itself_and_too_small_a_capacity_fail():
    import ctypes
    keys = sorted(lookup(SCOP))
    with engine.Session(LIB, build_argv(SCOP)) as session:
        with pytest.raises(RuntimeError, match="itself"):
            session.align(*engine.csr({keys[0]: [keys[1], keys[0]]}))
    with engine.Session(LIB, build_argv(SCOP)) as session:
        q, o, t = engine.csr(pairs(SCOP, 5, 20, 10))
        rows = np.empty(1, dtype=engine.ROW)
        p = engine._pointer
        n = session.lib.sgseek_align(session.handle, p(q), p(o), len(q), p(t), rows.ctypes.data_as(ctypes.c_void_p), 1)
        assert n == -1 and "capacity" in session.lib.sgseek_error(session.handle).decode()


def test_the_coarse_starts_handed_back_reproduce_its_rows():
    """align_record's rows are align's, and its starts given to align_from reproduce them exactly; with the
    identity as a second start a pair, each row is the better of the two rounds."""
    listed = engine.csr(pairs(SCOP, 11, 60, 12))
    with engine.Session(LIB, build_argv(SCOP)) as session:
        plain = session.align(*listed)
        rows, starts = session.align_record(*listed)
        given, slots = session.align_from(*listed, starts)
        identity = np.tile(np.array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], np.float32), (len(starts), 1))
        two, which = session.align_from(*listed, np.stack((starts, identity), 1))
        alone, _ = session.align_from(*listed, identity)
    order = ["q", "t"]
    assert len(rows) and plain.tobytes() == rows.tobytes()
    assert np.sort(given, order=order).tobytes() == np.sort(rows, order=order).tobytes() and not slots.any()
    best = {(q, t): (a, b) for q, t, a, b in np.sort(rows, order=order).tolist()}
    for q, t, a, b in alone.tolist():
        if max(a, b) > max(best.get((q, t), (-1, -1))):
            best[(q, t)] = (a, b)
    assert {(q, t): (a, b) for q, t, a, b in two.tolist()} == best and set(which.tolist()) <= {0, 1}


def test_the_coarse_tracks_reproduce_the_databases_3di():
    """3Di given as a track (the session's own 3Di matrix, Foldseek's composition bias, the line's amino-acid factor
    and gaps) is the coarse alignment on the database's 3Di: align_record's rows and starts byte for byte; the matrix split over
    two and three tracks of the same letters as well; tracks cleared, the database's again; a letter past its track's
    size refused."""
    import frame_seeds
    listed = engine.csr(pairs(SCOP, 13, 60, 12))
    keys, _names, cas, ss = frame_seeds.database_structures(SCOP)
    with engine.Session(LIB, build_argv(SCOP)) as session:
        rows, starts = session.align_record(*listed)
        line = session.coarse_matrices(frame_seeds.AA_LINE)
        tracks = frame_seeds.candidate_tracks("3di-tracks", None, cas, ss, line)
        got = []
        for sizes in ((21,), (76, 76), (76, 50, 30)):
            given = tracks if len(sizes) == 1 else frame_seeds.split_tracks(tracks, sizes)
            frame_seeds.set_tracks(session, keys, cas, given, line["gap_open"], line["gap_extend"])
            got.append(session.align_record(*listed))
        session.clear_coarse_tracks()
        again = session.align_record(*listed)
        bad = dict(tracks, letters=tracks["letters"].copy())
        bad["letters"][0, 0] = 21
        with pytest.raises(RuntimeError, match="letter 21"):
            frame_seeds.set_tracks(session, keys, cas, bad, line["gap_open"], line["gap_extend"])
    assert len(rows) and np.isfinite(starts).any()
    for r, s in [*got, again]:
        assert frame_seeds.same_rows(rows, r) and s.tobytes() == starts.tobytes()


def test_the_free_start_and_the_convergence_option():
    """align_free refines every listed pair from the superposition search; --convergence takes [1, 30], 1 the
    default's own rows."""
    listed = engine.csr(pairs(SCOP, 12, 30, 10))
    with engine.Session(LIB, build_argv(SCOP)) as session:
        free = session.align_free(*listed)
        plain = session.align(*listed)
    assert len(free) == len(listed[2]) and np.isfinite(free["tmq"]).all()
    with engine.Session(LIB, [*build_argv(SCOP), "--convergence=1"]) as session:
        assert session.align(*listed).tobytes() == plain.tobytes()
    with engine.Session(LIB, [x if x != "--convergence=1" else "--convergence=30" for x in build_argv(SCOP)]) as s30:
        deep = s30.align(*listed)
    assert len(deep) == len(plain)
    with pytest.raises(RuntimeError):
        engine.Session(LIB, [x if x != "--convergence=1" else "--convergence=31" for x in build_argv(SCOP)])


def test_a_call_costs_the_same_on_a_larger_database():
    """Per-call reads scale with the call's list, not the database: the same 100 queries and targets cost at most 1.2x
    a call on the 605k database what they cost on the 15k one (the second and third calls, the first one sets up)."""
    if not SPIKEIN:
        pytest.skip("SGSEEK_SPIKEIN names the 605k database")
    small = pairs(SCOP, 6, 100, 10)
    names = lookup(SCOP)
    large_keys = {name: key for key, name in lookup(SPIKEIN).items()}
    large = {large_keys[names[q]]: [large_keys[names[t]] for t in ts] for q, ts in small.items()}
    seconds = {}
    for db, listed in ((SCOP, small), (SPIKEIN, large)):
        with engine.Session(LIB, build_argv(db)) as session:
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                session.align(*engine.csr(listed))
                times.append(time.perf_counter() - t0)
        seconds[db] = min(times[1:])
    print(f"per call: 15k {seconds[SCOP]:.3f} s, 605k {seconds[SPIKEIN]:.3f} s")
    assert seconds[SPIKEIN] <= 1.2 * seconds[SCOP], seconds
