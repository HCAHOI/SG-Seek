"""alphabet_eval.read_structures: filtering by name before decoding keeps the same entries, both CA record formats."""
import struct
import sys
from pathlib import Path

import numpy as np

from algorithms.sgseek.index import alphabet_eval as ae  # noqa: E402


def write_db(prefix: Path, rng):
    ca_data, ss_data, ca_index, ss_index, lookup = b"", b"", [], [], []
    for key, L in enumerate([1, 2, 5, 40, 3, 130, 7, 1, 64]):
        xyz = np.cumsum(rng.integers(-3800, 3800, size=(L, 3)), axis=0) + rng.integers(-10 ** 6, 10 ** 6, size=3)
        if key % 3 == 1:  # float32 records
            rec = (xyz.T / 1000.0).astype(np.float32).tobytes()
        else:  # start (int32) + int16 differences, per axis
            rec = b"".join(struct.pack("<i", int(xyz[0, a])) + np.diff(xyz[:, a]).astype("<i2").tobytes() for a in range(3))
        rec += b"\n\0" + (b"\0" if key % 4 == 2 else b"")  # some records of odd length: odd offsets after them
        ss = ("".join(rng.choice(list(ae.LETTERS), L)) + "\n").encode() + b"\0"
        ca_index.append(f"{key}\t{len(ca_data)}\t{len(rec)}\n")
        ss_index.append(f"{key}\t{len(ss_data)}\t{len(ss)}\n")
        lookup.append(f"{key}\tn{key}\t0\n")
        ca_data += rec
        ss_data += ss
    for suffix, text in (("_ca", ca_data), ("_ss", ss_data)):
        Path(str(prefix) + suffix).write_bytes(text)
    Path(str(prefix) + "_ca.index").write_text("".join(ca_index))
    Path(str(prefix) + "_ss.index").write_text("".join(ss_index))
    Path(str(prefix) + ".lookup").write_text("".join(lookup))


def test_filtered_reading_keeps_the_named_entries_only(tmp_path):
    prefix = tmp_path / "db"
    write_db(prefix, np.random.default_rng(4))
    every = {n: row for row in ae.read_structures(str(prefix)) for n in [row[1]]}
    kept = list(ae.read_structures(str(prefix), wanted={"n1", "n5", "n6"}, skip={"n5"}))
    assert [row[1] for row in kept] == ["n1", "n6"]
    assert all(np.array_equal(row[2], every[row[1]][2]) and row[3] == every[row[1]][3] for row in kept)
