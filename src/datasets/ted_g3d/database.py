"""The stock Foldseek database of the cut domains: each domain's C-alpha trace exported as a CA-only PDB (8 tar shards),
then `foldseek createdb`, which rebuilds the backbone and computes 3Di per domain. Checked: every name and sequence equal
to the cut database; a deterministic sample of coordinates within 0.0011 A."""
import concurrent.futures
import hashlib
import io
import tarfile
import time
from functools import partial
from pathlib import Path

import numpy as np

from algorithms import structure_id
from algorithms.sgseek.index.alphabet_eval import read_structures
from . import common as c

AA3 = dict(zip("ARNDCQEGHILKMFPSTWYVBZXUO", ("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU",
                                              "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "ASX", "GLX",
                                              "UNK", "SEC", "PYL")))
SHARDS = 8


def shard(part, source, folder):
    dest = folder / f"domains-{part:02d}.tar"
    receipt = dest.with_suffix(".json")
    if receipt.exists():
        return c.read(receipt)
    assert not dest.exists(), "partial target tar retained; inspect before resuming " + str(dest)
    names = {int(r.split("\t")[0]): r.split("\t")[1] for r in Path(str(source) + ".lookup").read_text().splitlines()}
    wanted = {name for key, name in names.items() if key % SHARDS == part}
    offsets = {int(k): (int(o), int(n)) for k, o, n in (r.split() for r in Path(str(source) + ".index").read_text().splitlines())}
    count, max_rounding, began = 0, 0., time.monotonic()
    with tarfile.open(dest, "w") as tar, Path(source).open("rb") as aa:
        for key, name, coords, _ in read_structures(str(source), wanted=wanted, fast=True):
            offset, n = offsets[key]
            aa.seek(offset)
            seq = aa.read(n).rstrip(b"\0\n").decode()
            assert len(seq) == len(coords) and len(seq) < 10000 and np.isfinite(coords).all()
            max_rounding = max(max_rounding, float(np.max(abs(coords - np.round(coords, 3)))))
            text = "".join(f"ATOM  {i:5d}  CA  {AA3[res]} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00100.00           C\n"
                           for i, (res, (x, y, z)) in enumerate(zip(seq, coords), 1)) + "TER\nEND\n"
            data = text.encode()
            member = tarfile.TarInfo(name + ".pdb")
            member.size, member.mtime = len(data), 0
            tar.addfile(member, io.BytesIO(data))
            count += 1
    r = {"tar": str(dest), "domains": count, "max_coordinate_rounding_error": max_rounding, "seconds": time.monotonic() - began}
    c.save(receipt, r)
    return r


def sequences(prefix):
    names = {int(r.split("\t")[0]): structure_id(r.split("\t")[1]) for r in Path(str(prefix) + ".lookup").read_text().splitlines()}
    out = {}
    with Path(prefix).open("rb") as f:
        for line in Path(str(prefix) + ".index").read_text().splitlines():
            key, offset, n = map(int, line.split())
            f.seek(offset)
            out[names[key]] = f.read(n).rstrip(b"\0\n")
    return out


def validate(source, db):
    original, rebuilt = sequences(source), sequences(db)
    assert len(original) == len(rebuilt) == c.count(source) and original == rebuilt
    names = [r.split("\t")[1] for r in Path(str(source) + ".lookup").read_text().splitlines()]
    chosen = {n for n in names if hashlib.sha256(n.encode()).digest()[0] == 0}
    raw = {structure_id(name): xyz for _, name, xyz, _ in read_structures(str(source), wanted=chosen, fast=True)}
    wanted = {name for name in (r.split("\t")[1] for r in Path(str(db) + ".lookup").read_text().splitlines())
              if structure_id(name) in raw}
    maxerr, checked = 0., 0
    for _, name, xyz, _ in read_structures(str(db), wanted=wanted, fast=True):
        expected = raw[structure_id(name)]
        assert expected.shape == xyz.shape
        err = float(abs(expected - xyz).max())
        assert err <= .0011, (name, err)
        maxerr, checked = max(maxerr, err), checked + 1
    assert checked == len(raw)
    return {"targets": len(original), "geometry_sample": checked, "geometry_max_abs_error": maxerr}


def structures(out):
    """The domains as CA-only PDB files (out/structures), for the tools that read coordinate files."""
    dest = out / "structures"
    if (dest / ".complete").exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    for archive in sorted((out / "target-preparation").glob("domains-*.tar")):
        with tarfile.open(archive) as tar:
            for member in tar:
                if member.isfile() and not (dest / Path(member.name).name).exists():
                    (dest / Path(member.name).name).write_bytes(tar.extractfile(member).read())
    (dest / ".complete").touch()
    return dest


def build(source, out):
    """source: the cut-domain database; out: the work folder. Returns out/foldseek-database/targets."""
    stamp = out / "analysis/foldseek-target.json"
    db = out / "foldseek-database/targets"
    if stamp.exists():
        return db
    folder = out / "target-preparation"
    folder.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=SHARDS) as pool:
        shards = list(pool.map(partial(shard, source=source, folder=folder), range(SHARDS)))
    assert sum(r["domains"] for r in shards) == c.count(source)
    assert max(r["max_coordinate_rounding_error"] for r in shards) <= .00051
    db.parent.mkdir(exist_ok=True)
    if Path(str(db) + ".dbtype").exists():
        raise RuntimeError("partial Foldseek target retained: " + str(db))
    c.command([c.foldseek(), "createdb", *[s["tar"] for s in shards], db, "--threads", "16"], folder / "createdb",
              timeout=43200)
    c.save(stamp, {"database": str(db), "source_database": str(source), "shards": shards, "validation": validate(source, db)})
    return db
