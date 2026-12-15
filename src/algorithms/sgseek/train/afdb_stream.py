#!/usr/bin/env python3
"""A subset of Foldseek's AFDB50 database without its 159 GB on disk: the archive streamed twice from stdin (curl
..."""
from __future__ import annotations

import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np

SMALL = 4 << 30
CHUNK = 1 << 24


def read_index(path: Path):
    """(keys, offsets, lengths) of a Foldseek .index."""
    a = np.fromfile(path, dtype=np.int64, sep=" ").reshape(-1, 3)  # tabs and newlines are both whitespace here
    return a[:, 0], a[:, 1], a[:, 2]


def skip(f, n: int) -> None:
    while n > 0:
        got = f.read(min(n, CHUNK))
        if not got:
            raise EOFError("the stream ended inside a member")
        n -= len(got)


def indexes(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tar:
        for member in tar:
            name = Path(member.name).name
            rows.append(f"{member.name}\t{member.size}\t{'kept' if member.isfile() and member.size <= SMALL else 'skipped'}")
            print(rows[-1], flush=True)
            if member.isfile() and member.size <= SMALL:
                with tar.extractfile(member) as src, open(out / name, "wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
    (out / "members.tsv").write_text("\n".join(rows) + "\n")
    return 0


def subset(index_dir: Path, keys_path: Path, prefix: str) -> int:
    wanted = np.unique(np.fromfile(keys_path, dtype=np.int64, sep="\n"))
    keep = set(wanted.tolist())
    done = []
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tar:
        for member in tar:
            name = Path(member.name).name
            if member.isfile() and name == "afdb50.lookup":
                with tar.extractfile(member) as src, open(prefix + ".lookup", "wb") as dst:
                    for line in src:
                        if int(line.split(b"\t", 1)[0]) in keep:
                            dst.write(line)
                done.append(name)
                print(f"-- {member.name}: the chosen keys' lines into {prefix}.lookup", flush=True)
                continue
            index = index_dir / f"{name}.index"
            if not member.isfile() or name.endswith((".index", ".dbtype", ".lookup", ".source")) or not index.exists():
                print(f"-- passed {member.name} ({member.size} bytes)", flush=True)
                continue
            keys, offsets, lengths = read_index(index)
            pick = np.isin(keys, wanted)
            k, o, n = keys[pick], offsets[pick], lengths[pick]
            order = np.argsort(o, kind="stable")
            suffix = name[len("afdb50"):]
            out = Path(prefix + suffix)
            new = np.empty(len(k), dtype=np.int64)
            at = written = 0
            last = (-1, b"", -1)  # the previous record's offset, bytes and new offset: keys sharing a record share it
            with tar.extractfile(member) as src, open(out, "wb") as dst:
                for i in order.tolist():
                    if int(o[i]) == last[0] and int(n[i]) == len(last[1]):
                        new[i] = last[2]
                        continue
                    skip(src, int(o[i]) - at)
                    data = src.read(int(n[i]))
                    if len(data) != n[i]:
                        raise EOFError(f"{member.name}: short record for key {k[i]}")
                    dst.write(data)
                    new[i] = written
                    last = (int(o[i]), data, written)
                    written += len(data)
                    at = int(o[i]) + len(data)
            byk = np.argsort(k)
            with open(str(out) + ".index", "w") as f:
                f.writelines(f"{a}\t{b}\t{c}\n" for a, b, c in zip(k[byk].tolist(), new[byk].tolist(), n[byk].tolist()))
            shutil.copyfile(index_dir / f"{name}.dbtype", str(out) + ".dbtype")
            done.append(name)
            print(f"-- {member.name}: {len(k)} of {len(keys)} records, {written} bytes into {out}", flush=True)
    missing = {"afdb50", "afdb50_ss", "afdb50_ca", "afdb50_h", "afdb50.lookup"} - set(done)
    if missing:
        raise SystemExit(f"the stream had no data member for {sorted(missing)}")
    return 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["indexes"] and len(argv) == 2:
        return indexes(Path(argv[1]))
    if argv[:1] == ["subset"] and len(argv) == 4:
        return subset(Path(argv[1]), Path(argv[2]), argv[3])
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
