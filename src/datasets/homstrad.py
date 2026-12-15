"""HOMSTRAD as GTalign's evaluation ships it (gtalign-evaluation homstrad.tar.bz2: 398 families, 2,120 structures,
HOMSTRAD's reference alignments): each family's first member against every other member, 1,722 pairs (GTalign's
protocol), the first against the last marked (Foldseek's)."""
from __future__ import annotations

import shutil
import tarfile
import urllib.request
from pathlib import Path

ARCHIVE = "https://github.com/minmarg/gtalign-evaluation/raw/main/homstrad.tar.bz2"
GAPS = ("-", "/")   # '/' marks a chain break in HOMSTRAD's .ali, not a residue


def read_ali(path: Path) -> list[tuple[str, str]]:
    """(member, aligned row) in the file's order (PIR: '>P1;name', a description line, the row ending in '*')."""
    members, lines = [], path.read_text().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(">"):
            members.append([line[4:].strip(), ""])
            i += 2   # the 'structure...' description line
            continue
        if members and not line.startswith("C;"):
            members[-1][1] += line.strip()
        i += 1
    for name, row in members:
        if not row.endswith("*"):
            raise ValueError(f"{path}: {name}'s row does not end in '*'")
    return [(name, row[:-1]) for name, row in members]


def reference_pairs(row1: str, row2: str) -> tuple[list[int], list[int]]:
    """0-based residue indices of the columns aligned in both rows (Foldseek's pairs_from_aln)."""
    i1 = i2 = 0
    q, t = [], []
    for a, b in zip(row1, row2, strict=True):
        if a not in GAPS and b not in GAPS:
            q.append(i1)
            t.append(i2)
        i1 += a not in GAPS
        i2 += b not in GAPS
    return q, t


def ca_residues(path: Path) -> int:
    """CA atoms of the ATOM records, altloc ' ' or 'A' (datasets.reference_free.read_ca's residues)."""
    with open(path) as handle:
        return sum(1 for line in handle if line.startswith("ATOM") and line[12:16] == " CA " and line[16] in " A")


def structure_name(family: str, member: str) -> str:
    """A member's structure name: one chain can belong to more than one family."""
    return f"{family}__{member}"


def download(directory: Path) -> Path:
    """directory/homstrad (one directory per family), from GTalign's evaluation repository."""
    families = directory / "homstrad"
    if not families.is_dir():
        archive = directory / "homstrad.tar.bz2"
        if not archive.is_file():
            urllib.request.urlretrieve(ARCHIVE, archive.with_suffix(".part"))
            archive.with_suffix(".part").rename(archive)
        with tarfile.open(archive) as source:
            source.extractall(directory, filter="data")
    return families


def build(families: Path, output: Path) -> dict:
    """output/structures (every member, <family>__<member>.pdb), output/queries (each family's first member) and
    output/pairs.tsv (family, query, target, first_last, the reference's aligned query and target residues)."""
    structures, queries = output / "structures", output / "queries"
    structures.mkdir(parents=True)
    queries.mkdir()
    rows, counted = [], 0
    for family in sorted(d.name for d in families.iterdir() if d.is_dir()):
        (ali,) = (families / family).glob("*.ali")   # one per family; mmob/'s is MMOB.ali
        members = read_ali(ali)
        for member, row in members:
            source = families / family / f"{member}.atm"
            residues = sum(c not in GAPS for c in row)
            if ca_residues(source) != residues:
                raise ValueError(f"{source}: {ca_residues(source)} CA residues, the reference row {residues}")
            shutil.copy2(source, structures / f"{structure_name(family, member)}.pdb")
            counted += 1
        first, first_row = members[0]
        shutil.copy2(structures / f"{structure_name(family, first)}.pdb", queries)
        for k, (member, row) in enumerate(members[1:], 1):
            q, t = reference_pairs(first_row, row)
            rows.append((family, structure_name(family, first), structure_name(family, member),
                         int(k == len(members) - 1), q, t))
    with open(output / "pairs.tsv", "w") as handle:
        handle.write("family\tquery\ttarget\tfirst_last\treference_query\treference_target\n")
        handle.writelines(f"{f}\t{q}\t{t}\t{fl}\t{','.join(map(str, rq))}\t{','.join(map(str, rt))}\n"
                          for f, q, t, fl, rq, rt in rows)
    return {"families": len({r[0] for r in rows}), "structures": counted, "pair_count": len(rows),
            "first_last_pairs": sum(r[3] for r in rows)}


def read_pairs(path: Path) -> list[dict]:
    out = []
    with open(path) as handle:
        next(handle)
        for line in handle:
            family, query, target, first_last, rq, rt = line.rstrip("\n").split("\t")
            out.append(dict(family=family, query=query, target=target, first_last=first_last == "1",
                            reference=(list(map(int, rq.split(","))) if rq else [],
                                       list(map(int, rt.split(","))) if rt else [])))
    return out
