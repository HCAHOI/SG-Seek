"""concat_foldseek_db: every entry read through OUT's index is the entry its part held."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from datasets.concat_foldseek_db import SUFFIXES, concat  # noqa: E402


def _db(prefix: Path, entries: dict[int, str]) -> dict[tuple[str, int], bytes]:
    """A Foldseek-shaped database: per suffix, NUL-terminated entries plus index; returns key -> bytes."""
    stored = {}
    for suffix in SUFFIXES:
        data, index = b"", []
        for key, name in entries.items():
            entry = f"{suffix or 'aa'}:{name}\n".encode() + b"\0"
            index.append(f"{key}\t{len(data)}\t{len(entry)}\n")
            stored[(suffix, key)] = entry
            data += entry
        Path(f"{prefix}{suffix}").write_bytes(data)
        Path(f"{prefix}{suffix}.index").write_text("".join(index))
        Path(f"{prefix}{suffix}.dbtype").write_bytes(b"\0\0\0\0")
    Path(f"{prefix}.lookup").write_text("".join(f"{k}\t{n}\t0\n" for k, n in entries.items()))
    return stored


def test_entries_survive_concatenation(tmp_path):
    big = _db(tmp_path / "afdb", {3: "AF-1", 7: "AF-2", 9: "AF-3"})
    small = _db(tmp_path / "scop", {0: "d1", 1: "d2"})
    out = tmp_path / "joined"
    concat(str(out), [str(tmp_path / "afdb"), str(tmp_path / "scop")])
    for suffix in SUFFIXES:
        data = Path(f"{out}{suffix}").read_bytes()
        read = {}
        for line in Path(f"{out}{suffix}.index").read_text().splitlines():
            key, offset, length = map(int, line.split("\t"))
            read[key] = data[offset:offset + length]
        assert read == {**{k: v for (s, k), v in big.items() if s == suffix},
                        **{k + 10: v for (s, k), v in small.items() if s == suffix}}
    assert Path(f"{out}.lookup").read_text().splitlines()[-1] == "11\td2\t0"
    with pytest.raises(SystemExit):
        concat(str(tmp_path / "again"), [str(tmp_path / "afdb"), str(tmp_path / "scop")])
