#!/usr/bin/env python3
"""Concatenate Foldseek databases by appending the later parts onto the first, in place."""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

SUFFIXES = ("", "_ss", "_h", "_ca")


def concat(out: str, parts: list[str]) -> None:
    first = parts[0]
    marker = Path(first + ".appended")
    if marker.exists():
        raise SystemExit(f"{first} already has parts appended ({marker.read_text().strip()})")
    for suffix in SUFFIXES:
        for part in parts:
            if not Path(part + suffix).is_file():
                raise SystemExit(f"{part}{suffix}: not a single data file")
        dbtypes = {Path(part + suffix + ".dbtype").read_bytes() for part in parts}
        if len(dbtypes) != 1:
            raise SystemExit(f"{suffix or 'main'}: the parts' dbtypes differ ({dbtypes})")
    shifts, shift = [], 0
    for part in parts:
        shifts.append(shift)
        shift += max(int(line.split("\t", 1)[0]) for line in open(part + ".index")) + 1
    marker.write_text(" ".join(parts[1:]) + "\n")
    for suffix in SUFFIXES:
        target = Path(first + suffix)
        bases = []
        for part in parts:
            bases.append(target.stat().st_size if part != first else 0)
            if part != first:
                expected = target.stat().st_size + Path(part + suffix).stat().st_size
                with open(target, "ab") as sink, open(part + suffix, "rb") as source:
                    shutil.copyfileobj(source, sink, 1 << 24)
                if target.stat().st_size != expected:
                    raise SystemExit(f"{target}: appended size {target.stat().st_size} != {expected}")
        with open(out + suffix + ".index", "w") as index:
            for part, key_shift, base in zip(parts, shifts, bases):
                for line in open(part + suffix + ".index"):
                    key, offset, length = line.split("\t")
                    index.write(f"{int(key) + key_shift}\t{int(offset) + base}\t{length}")
        os.symlink(target.resolve(), out + suffix)
        shutil.copy(first + suffix + ".dbtype", out + suffix + ".dbtype")
    with open(out + ".lookup", "w") as lookup:
        for part, key_shift in zip(parts, shifts):
            for line in open(part + ".lookup"):
                key, rest = line.split("\t", 1)
                lookup.write(f"{int(key) + key_shift}\t{rest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("parts", nargs="+")
    args = parser.parse_args()
    if len(args.parts) < 2:
        parser.error("give the first part and at least one more")
    concat(args.out, args.parts)
