#!/usr/bin/env python3
"""Read structural database records and assemble cluster-search databases."""

from __future__ import annotations

import array
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from .retention import remove

SUFFIXES = ("", "_ss", "_h", "_ca")


def run(command: list[str]) -> None:
    if os.environ.get('SGSEEK_RETAIN_BUILD_ARTIFACTS')=='1' and len(command)>1 and command[1]=='rmdb':
        print('+ retained temporary database: '+command[2], file=sys.stderr, flush=True)
        return
    print("+", " ".join(command), file=sys.stderr, flush=True)
    subprocess.run(command, check=True)


def link(target: Path | str, path: Path | str) -> None:
    path = Path(path)
    if path.is_symlink() or path.exists():
        remove(path)
    path.symlink_to(os.path.abspath(target))


def has_3di(db: str) -> bool:
    return Path(db + "_ss.dbtype").is_file()


def suffixes(db: str) -> tuple[str, ...]:
    """The parts of db carried: every one of SUFFIXES, or all but _ss for a database without 3Di."""
    return SUFFIXES if has_3di(db) else tuple(s for s in SUFFIXES if s != "_ss")


def subdb(db: str, keys: str, out: str, lookup: str, foldseek: str) -> None:
    for suffix in suffixes(db):
        run([foldseek, "createsubdb", keys, db + suffix, out + suffix, "--subdb-mode", "1", "-v", "1"])
    link(lookup, out + ".lookup")


def lines(path: str, part: int = 1 << 24):
    """path's lines without their newline, read a part at a time."""
    with open(path) as handle:
        while block := handle.readlines(part):
            yield from (line[:-1] if line.endswith("\n") else line for line in block)


def mappings(order: str, lookup: str, m1: str, m2: str) -> np.ndarray:
    """renamedbkeys' two mapping files from makepaddedseqdb's order lookup (new key, name, old key) and the database's
    lookup: m1 each representative's old key to its new, m2 the same and then every other entry after them, numbered
    on; returns the new key by old key (-1: none). Written as they are read (keys are canonical integers)."""
    news, olds = array.array("q"), array.array("q")
    with open(m1, "w") as first:
        for line in lines(order):
            row = line.split("\t")
            first.write(f"{row[2]}\t{row[0]}\n")
            news.append(int(row[0]))
            olds.append(int(row[2]))
    news, olds = np.frombuffer(news, np.int64), np.frombuffer(olds, np.int64)
    new_of = np.full(int(olds.max(initial=-1)) + 1, -1, np.int64)
    new_of[olds] = news
    count = len(olds)
    with open(m2, "w") as second:
        with open(m1) as first:
            while block := first.read(1 << 24):
                second.write(block)
        for line in lines(lookup):
            key = line.split("\t", 1)[0]
            k = int(key)
            if k >= len(new_of) or new_of[k] < 0:
                second.write(f"{key}\t{count}\n")
                count += 1
    return new_of


def renamed_lookup(lookup: str, new_of: np.ndarray, out: str) -> None:
    """The padded database's lookup: the representatives' lookup rows under their new keys, by new key."""
    keys, text = array.array("q"), []
    for line in lines(lookup):
        cols = line.split("\t")
        k = int(cols[0])
        if k < len(new_of) and new_of[k] >= 0:
            keys.append(int(new_of[k]))
            text.append(f"\t{cols[1]}\t{cols[2]}\n")
    keys = np.frombuffer(keys, np.int64)
    order = np.argsort(keys, kind="stable")
    if len(keys) > 1 and not (np.diff(keys[order]) > 0).all():
        # a new key twice: sorted by the whole row as the rows were before
        order = sorted(range(len(keys)), key=lambda i: (int(keys[i]), f"{keys[i]}{text[i]}"))
    with open(out, "w") as handle:
        for at in range(0, len(order), 1 << 20):
            handle.write("".join(f"{keys[i]}{text[i]}" for i in order[at:at + (1 << 20)]))


def padded_without_3di(out: str, gpu: str, foldseek: str, threads: int) -> None:
    """makepaddeddb.sh's cluster branch for a database without 3Di"""
    tp, v = ["--threads", str(threads)], ["-v", "1"]
    scratch = gpu + "_tmp_aa"
    run([foldseek, "lndb", out + "_h", scratch + "_h", *v])
    run([foldseek, "lndb", out, scratch, *v])
    run([foldseek, "base:makepaddedseqdb", scratch, gpu + "_aa_order", *tp, *v])
    run([foldseek, "rmdb", scratch, *v])
    run([foldseek, "rmdb", scratch + "_h", *v])
    m1, m2 = gpu + "_aa.gpu_mapping1", gpu + "_aa.gpu_mapping2"
    new_of = mappings(gpu + "_aa_order.lookup", out + ".lookup", m1, m2)
    for part in ("", "_ca", "_h"):
        if Path(out + part + ".dbtype").is_file():
            run([foldseek, "renamedbkeys", m1, out + part, gpu + part, "--subdb-mode", "1", *tp])
    for part in ("", "_ca", "_h"):
        if part == "" or Path(out + "_seq" + part + ".dbtype").is_file():
            run([foldseek, "renamedbkeys", m2, out + "_seq" + part, gpu + "_seq" + part, "--subdb-mode", "1", *tp])
    if Path(out + "_clu.dbtype").is_file():
        run([foldseek, "filterdb", out + "_clu", gpu + "_clutmp", "--mapping-file", m2, *v, *tp])
        run([foldseek, "renamedbkeys", m1, gpu + "_clutmp", gpu + "_clu", "--subdb-mode", "0", *tp])
        run([foldseek, "rmdb", gpu + "_clutmp", *v])
    renamed_lookup(out + ".lookup", new_of, gpu + ".lookup")
    run([foldseek, "rmdb", gpu + "_aa_order", *v])
    run([foldseek, "rmdb", gpu + "_aa_order_h", *v])
    for path in (m1, m2, gpu + "_aa_order.lookup", gpu + "_aa_order.source"):
        remove(path)
    for part in ("", "_ca", "_h"):  # the branch's last step: the members' data files go, their renamed indexes stay
        remove(gpu + "_seq" + part)


def finalize(db: str, work: Path, out: str, foldseek: str, threads: int) -> None:
    subdb(db, str(work / "reps.keys"), out, str(work / "db.lookup"), foldseek)
    for suffix in suffixes(db):
        run([foldseek, "lndb", db + suffix, out + "_seq" + suffix, "-v", "1"])
    run([foldseek, "tsv2db", str(work / "clu.tsv"), out + "_clu", "--output-dbtype", "6", "-v", "1"])
    if has_3di(db):
        run([foldseek, "makepaddedseqdb", out, out + "-gpu", "--cluster-search", "1", "--threads", str(threads)])
    else:
        padded_without_3di(out, out + "-gpu", foldseek, threads)

    for suffix in suffixes(db):
        path = Path(out + "-gpu_seq" + suffix)
        if not path.exists() and not path.is_symlink():
            path.symlink_to(os.path.realpath(db + suffix))
