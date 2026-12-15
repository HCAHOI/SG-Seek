"""SCOP domain classifications of the SCOP140 target chains (dir.cla), which the fold-disjoint query set reads.
python -m datasets.scop140.domains fetch-cla"""
from __future__ import annotations

import argparse
import urllib.request
from collections import defaultdict
from pathlib import Path

from benchmark.config import path

REPO = Path(__file__).resolve().parents[3]
SCOP = path("data", REPO) / "processed/scop140"
CLA_URL = "https://scop.berkeley.edu/downloads/parse/dir.cla.scope.2.08-stable.txt"
CLA = SCOP / "dir.cla.scope.2.08-stable.txt"


def fetch_cla(dest: Path = CLA) -> None:
    part = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(CLA_URL, part)
    part.rename(dest)


# pdb id -> [(sid, region, sccs)] from dir.cla ("d1a4ya1<TAB>1a4y<TAB>A:2-120,A:300-340<TAB>c.10.1.1<TAB>...").
def read_cla(path: Path = CLA, pdbs: set[str] | None = None) -> dict[str, list[tuple[str, str, str]]]:
    out: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            continue
        sid, pdb, region, sccs = line.split("\t")[:4]
        if pdbs is None or pdb in pdbs:
            out[pdb].append((sid, region, sccs))
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch-cla", help=f"download {CLA_URL} to {CLA}")
    p.parse_args(argv)
    fetch_cla()


if __name__ == "__main__":
    main()
