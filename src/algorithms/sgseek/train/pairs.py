#!/usr/bin/env python3
"""Training and gate data for a learned per-residue alphabet, from AFDB50 alone.

    python -m algorithms.sgseek.train.pairs pools   --afdb <prefix> --exclude <lookup>... --pool N --holdout N --seed S --out <dir>
    python -m algorithms.sgseek.train.pairs clean   --out <dir> --labelled <db>... --exclude <lookup>...
    python -m algorithms.sgseek.train.pairs refill  --out <dir> --afdb <prefix> --labelled <db>... --exclude <lookup>... --size N
    python -m algorithms.sgseek.train.pairs truth   --out <dir> --queries N --targets N [--foldseek F]

pools: AFDB50 entries of no protein in the excluded databases, split into a training pool and a disjoint holdout pool.
clean: drops pool entries related to a test structure: a Foldseek hit in any labelled database at E <= 1e-3 or
TM >= 0.5 by either length (the pool entry is the query, so no test structure's hit list truncates them), or the same
protein (UniProt accession) as an entry of an excluded database.
refill: adds AFDB50 entries that pass clean to <dir>/pool-clean until it holds --size entries.
truth: holdout queries against holdout targets by exhaustive TM-align (min-TM >= 0.3), as truth.tsv.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from benchmark.config import path  # noqa: E402
FOLDSEEK = str(path("foldseek"))
SUFFIXES = ("", "_ca", "_ss", "_h")
COLUMNS = "query,target,qstart,qend,qlen,tstart,tend,tlen,cigar,alntmscore,qtmscore,ttmscore,fident,evalue,u,t"


def run(*argv) -> None:
    print("+", " ".join(map(str, argv)), flush=True)
    subprocess.run([str(a) for a in argv], check=True)


def subdb(foldseek: str, source: str, keys: np.ndarray, out: Path, lookup: str | None = None) -> None:
    """A linked subset database of source with these keys and a lookup of its own. createsubdb links the lookup to
    the source's: the link is removed first so that writing never truncates the source."""
    listing = out.with_suffix(".keys")
    np.savetxt(listing, np.sort(keys), fmt="%d")
    for s in SUFFIXES:
        run(foldseek, "createsubdb", listing, source + s, f"{out}{s}", "--subdb-mode", "1", "-v", "1")
    target = Path(f"{out}.lookup")
    if target.is_symlink() or target.exists():
        target.unlink()
    src_lookup = {}
    with open(lookup or source + ".lookup") as f:
        for line in f:
            k = int(line.split("\t", 1)[0])
            src_lookup[k] = line
    with open(target, "x") as f:
        for k in np.sort(keys).tolist():
            f.write(src_lookup[k])


def accession(name: str) -> str:
    """The UniProt accession of an AFDB entry or TED domain (AF-<accession>-F<n>-model_v<k>[_TED<m>])."""
    return name.split("-")[1] if name.startswith("AF-") else name


def accessions(lookups) -> set[str]:
    found: set[str] = set()
    for lookup in lookups:
        with open(lookup) as f:
            found.update(accession(line.split("\t", 2)[1]) for line in f)
    return found


def names(db: Path) -> dict[int, str]:
    with open(f"{db}.lookup") as f:
        return {int(k): n for k, n in (line.split("\t", 2)[:2] for line in f)}


def candidates(a, excluded: set[str]) -> np.ndarray:
    """AFDB50 keys of the database itself (its lookup also lists entries the database does not hold) whose protein
    is not excluded."""
    keys = []
    with open(a.afdb_lookup or a.afdb + ".lookup") as f:
        for line in f:
            k, name = line.split("\t", 2)[:2]
            if accession(name) not in excluded:
                keys.append(int(k))
    keys = np.array(keys, dtype=np.int64)
    held = np.fromfile(a.afdb + ".index", dtype=np.int64, sep=" ").reshape(-1, 3)[:, 0]
    return keys[np.isin(keys, held)]


def pools(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = candidates(a, accessions(a.exclude))
    print(f"AFDB50 entries outside the excluded proteins: {len(keys)}")
    pick = np.random.default_rng(a.seed).choice(len(keys), a.pool + a.holdout, replace=False)
    subdb(a.foldseek, a.afdb, keys[pick[:a.pool]], out / "pool", a.afdb_lookup)
    subdb(a.foldseek, a.afdb, keys[pick[a.pool:]], out / "holdout", a.afdb_lookup)


def tagged(labelled: str) -> str:
    """A test database's name with a hash of its path (test databases share names, e.g. "targets")."""
    return f"{Path(labelled).name}-{hashlib.md5(str(Path(labelled).resolve()).encode()).hexdigest()[:8]}"


def related(a, db: Path, labelled: str) -> set[str]:
    """Entries of db with a hit in labelled at E <= 1e-3 or TM >= 0.5 by either length: Foldseek's search at its
    default sensitivity, -e 10 so that the TM-score decides beyond the E-value. (Its GPU mode is slower here: many
    queries against small databases.)"""
    res = db.parent / f"related-{db.name}-{tagged(labelled)}"
    if not Path(f"{res}.m8").exists():
        run(a.foldseek, "search", db, labelled, res, db.parent / f"tmp-{res.name}", "-a", "-e", "10", "--max-seqs", "1000",
            "--threads", str(a.threads), "-v", "1")
        run(a.foldseek, "convertalis", db, labelled, res, f"{res}.m8.tmp", "--format-output",
            "query,target,evalue,qtmscore,ttmscore", "--threads", str(a.threads), "-v", "1")
        run(a.foldseek, "rmdb", res, "-v", "1")
        os.replace(f"{res}.m8.tmp", f"{res}.m8")
    hit = set()
    with open(f"{res}.m8") as f:
        for line in f:
            q, _t, e, qtm, ttm = line.rstrip("\n").split("\t")
            if float(e) <= 1e-3 or max(float(qtm), float(ttm)) >= 0.5:
                hit.add(q)
    return hit


def clean_db(a, db: Path) -> np.ndarray:
    """The keys of db's entries unrelated to any test structure (module docstring)."""
    entries = names(db)
    excluded = accessions(a.exclude)
    drop = {n for n in entries.values() if accession(n) in excluded}
    print(f"{db.name}: {len(entries)} entries, {len(drop)} of an excluded protein", flush=True)
    for labelled in a.labelled:
        hit = related(a, db, labelled)
        print(f"{db.name}: {len(hit)} related to {labelled}", flush=True)
        drop |= hit
    keep = np.array(sorted(k for k, n in entries.items() if n not in drop), dtype=np.int64)
    print(f"{db.name}: {len(keep)} kept", flush=True)
    return keep


def clean(a) -> None:
    out = Path(a.out)
    for pool in a.pools:
        subdb(a.foldseek, str(out / pool), clean_db(a, out / pool), out / f"{pool}-clean")


def refill(a) -> None:
    """Adds AFDB50 entries of proteins in neither the excluded databases nor <dir>/pool to pool-clean until it holds
    --size: a seeded order of them is cleaned in rounds of --candidates (refill1, refill2, ...), and the survivors
    are taken in that order."""
    out = Path(a.out)
    have = names(out / "pool-clean")
    need = a.size - len(have)
    if need <= 0:
        return
    keys = candidates(a, accessions(a.exclude) | {accession(n) for n in names(out / "pool").values()})
    order = keys[np.random.default_rng(a.seed).permutation(len(keys))]
    new: list[int] = []
    for r in range(len(order) // a.candidates + 1):
        if len(new) >= need:
            break
        batch = order[r * a.candidates:(r + 1) * a.candidates]
        name = out / f"refill{r + 1}"
        if not Path(f"{name}.dbtype").exists():
            subdb(a.foldseek, a.afdb, batch, name, a.afdb_lookup)
        kept = set(clean_db(a, name).tolist())
        new += [k for k in batch.tolist() if k in kept]
    new = new[:need]
    merged = np.array(sorted(set(have) | set(new)), dtype=np.int64)
    for s in SUFFIXES:   # pool-clean is replaced by the merged subset
        for ext in ("", ".index", ".dbtype"):
            Path(f"{out / 'pool-clean'}{s}{ext}").unlink(missing_ok=True)
    Path(f"{out / 'pool-clean'}.lookup").unlink()
    subdb(a.foldseek, a.afdb, merged, out / "pool-clean", a.afdb_lookup)
    print(f"pool-clean: {len(have)} + {len(new)} = {len(merged)}", flush=True)


def sample(db: Path, n: int, seed: int) -> np.ndarray:
    keys = np.loadtxt(f"{db}.keys", dtype=np.int64)
    return np.sort(np.random.default_rng(seed).choice(keys, min(n, len(keys)), replace=False))


def truth(a) -> None:
    out = Path(a.out)
    hold = out / "holdout-clean"
    targets = sample(hold, a.targets, a.seed)
    queries = targets[np.random.default_rng(a.seed + 1).choice(len(targets), a.queries, replace=False)]
    subdb(a.foldseek, str(hold), targets, out / "truth-targets")
    subdb(a.foldseek, str(hold), np.sort(queries), out / "truth-queries")
    res = out / "truth"
    run(a.foldseek, "search", out / "truth-queries", out / "truth-targets", res, out / "tmp", "-a", "--exhaustive-search", "1",
        "--alignment-type", "1", "-e", "inf", "--max-seqs", str(a.targets), "--threads", str(a.threads), "-v", "1")
    run(a.foldseek, "convertalis", out / "truth-queries", out / "truth-targets", res, out / "truth.all.tsv",
        "--format-output", COLUMNS, "--threads", str(a.threads), "-v", "1")
    kept = 0
    with open(out / "truth.all.tsv") as f, open(out / "truth.tsv", "w") as g:
        for line in f:
            r = line.split("\t")
            if r[0] != r[1] and min(float(r[10]), float(r[11])) >= 0.3:
                g.write(line)
                kept += 1
    print(f"truth pairs with min-TM >= 0.3: {kept}", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("pools", "clean", "refill", "truth"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True)
        s.add_argument("--foldseek", default=FOLDSEEK)
        s.add_argument("--threads", type=int, default=os.cpu_count())
        s.add_argument("--seed", type=int, default=20261015)
    sub.choices["pools"].add_argument("--afdb", required=True)
    sub.choices["pools"].add_argument("--afdb-lookup", help="the AFDB50 lookup to read in place of <afdb>.lookup")
    for name in ("pools", "clean", "refill"):
        sub.choices[name].add_argument("--exclude", nargs="+", default=[], help="lookups whose proteins are excluded")
    for name in ("clean", "refill"):
        sub.choices[name].add_argument("--labelled", nargs="+", required=True, help="the test structures' databases")
    sub.choices["refill"].add_argument("--afdb", required=True)
    sub.choices["refill"].add_argument("--afdb-lookup")
    sub.choices["refill"].add_argument("--size", type=int, required=True)
    sub.choices["refill"].add_argument("--candidates", type=int, default=150_000, help="entries cleaned per round")
    sub.choices["clean"].add_argument("--pools", nargs="+", default=["pool", "holdout"])
    sub.choices["pools"].add_argument("--pool", type=int, default=600_000)
    sub.choices["pools"].add_argument("--holdout", type=int, default=100_000)
    sub.choices["truth"].add_argument("--queries", type=int, default=1000)
    sub.choices["truth"].add_argument("--targets", type=int, default=20_000)
    a = p.parse_args(argv)
    {"pools": pools, "clean": clean, "refill": refill, "truth": truth}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
