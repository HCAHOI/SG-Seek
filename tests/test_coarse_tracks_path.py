"""The tracks path's files: the build's letters keyed to the search's database, the record's resolution, and a
database without 3Di read by its amino acids' lengths."""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from algorithms.sgseek import coarse_letters  # noqa: E402
from algorithms.sgseek.index import alphabet_eval as ae  # noqa: E402


def write_db(prefix: Path, entries, ss: bool) -> None:
    """A Foldseek database of (name, length) entries: amino acids, CA as floats, lookup, and _ss when ss."""
    aa, ca, look, idx, cidx, sidx, sdata = b"", b"", "", "", "", "", b""
    for key, (name, n) in enumerate(entries):
        rec = b"A" * n + b"\n\0"
        idx += f"{key}\t{len(aa)}\t{len(rec)}\n"
        aa += rec
        coords = np.arange(3 * n, dtype=np.float32).tobytes() + b"\0"
        cidx += f"{key}\t{len(ca)}\t{len(coords)}\n"
        ca += coords
        sidx += f"{key}\t{len(sdata)}\t{len(rec)}\n"
        sdata += b"D" * n + b"\n\0"
        look += f"{key}\t{name}\t{key}\n"
    Path(str(prefix)).write_bytes(aa)
    Path(str(prefix) + ".index").write_text(idx)
    Path(str(prefix) + "_ca").write_bytes(ca)
    Path(str(prefix) + "_ca.index").write_text(cidx)
    Path(str(prefix) + ".lookup").write_text(look)
    if ss:
        Path(str(prefix) + "_ss").write_bytes(sdata)
        Path(str(prefix) + "_ss.index").write_text(sidx)


def test_read_structures_without_3di(tmp_path):
    entries = [("a", 5), ("b", 7)]
    write_db(tmp_path / "with", entries, True)
    write_db(tmp_path / "without", entries, False)
    with_ss = list(ae.read_structures(str(tmp_path / "with"), fast=True))
    without = list(ae.read_structures(str(tmp_path / "without"), fast=True))
    assert [x[:2] for x in with_ss] == [x[:2] for x in without]
    assert all(np.array_equal(x[2], y[2]) for x, y in zip(with_ss, without))
    assert all(y[3] is None for y in without) and [len(x[3]) for x in with_ss] == [5, 7]


def test_track_letters_and_targets(tmp_path):
    letters = {"keys": np.array([0, 1, 2]), "names": np.array(["a", "b", "c"]),
               "learned_a_tok": np.arange(9, dtype=np.uint8), "learned_a_len": np.array([2, 3, 4]),
               "learned_b_tok": np.arange(9, dtype=np.uint8)[::-1].copy(), "learned_b_len": np.array([2, 3, 4]),
               "learned_sizes": np.array([76, 76])}
    keys, offsets, flat = coarse_letters.track_letters(letters)
    assert offsets.tolist() == [0, 2, 5, 9] and flat.shape == (2, 9)
    # the search's database: representatives c, a under new keys; members a, b, c renamed (c 0, a 1, b 2)
    target = tmp_path / "x-sclu-gpu"
    (tmp_path / "x-sclu-gpu.lookup").write_text("0\tc\t2\n1\ta\t0\n")
    (tmp_path / "x-sclu-gpu_seq.lookup").write_text("0\tc\t2\n1\ta\t0\n2\tb\t1\n")
    (tmp_path / "coarse").mkdir()
    got = coarse_letters.targets_build(tmp_path, target, letters["names"], (keys, offsets, flat))
    assert got["entries"] == 3 and got["residues"] == 9
    k, o, f = coarse_letters.targets_of(tmp_path, target)
    assert k.tolist() == [0, 1, 2] and o.tolist() == [0, 4, 6, 9]
    assert f[0].tolist() == [5, 6, 7, 8, 0, 1, 2, 3, 4] and f[1].tolist() == [3, 2, 1, 0, 8, 7, 6, 5, 4]



def test_gather_entries_matches_one_gather(tmp_path):
    rng = np.random.default_rng(0)
    for n, chunk in ((1, 1), (7, 3), (200, 50), (200, 1 << 24)):
        lens0 = rng.integers(0, 40, n)
        offsets0 = np.zeros(n + 1, np.int64)
        np.cumsum(lens0, out=offsets0[1:])
        src = rng.integers(0, 255, (2, int(offsets0[-1])), dtype=np.uint8)
        at = rng.permutation(n)
        lens = offsets0[at + 1] - offsets0[at]
        offsets = np.zeros(n + 1, np.int64)
        np.cumsum(lens, out=offsets[1:])
        take = np.repeat(offsets0[at], lens) + (np.arange(int(offsets[-1])) - np.repeat(offsets[:-1], lens))
        want = np.ascontiguousarray(src[:, take])
        np.save(tmp_path / "want.npy", want)
        out = np.lib.format.open_memmap(tmp_path / "got.npy", mode="w+", dtype=src.dtype, shape=want.shape)
        coarse_letters.gather_entries(src, offsets0[at], lens, offsets, out, chunk=chunk)
        out.flush()
        del out
        assert (tmp_path / "got.npy").read_bytes() == (tmp_path / "want.npy").read_bytes()

def test_resolve_tracks_record(tmp_path):
    reps = tmp_path / "clu" / "reps"
    reps.mkdir(parents=True)
    (tmp_path / "coarse").mkdir()
    (tmp_path / "coarse" / "coarse.json").write_text(json.dumps({"letters": "tracks"}))
    assert coarse_letters.resolve("auto", reps) == "tracks"
    assert coarse_letters.resolve("tracks", reps) == "tracks"
    for other in ("learned", "3di"):
        with pytest.raises(ValueError):
            coarse_letters.resolve(other, reps)
    (tmp_path / "coarse" / "coarse.json").write_text(json.dumps({"letters": "learned_a"}))
    assert coarse_letters.resolve("auto", reps) == "learned"
    with pytest.raises(ValueError):
        coarse_letters.resolve("tracks", reps)
