"""TM-Vec's inputs, the packs run.py's Pack reads (ids.npy, offsets.npy, aa-ascii.npy): a dataset's query and target
amino-acid sequences from its Foldseek databases, the queries' made with createdb from the query folder.

    python -m algorithms.tmvec.inputs DATASET OUT     # OUT/<DATASET>-queries, OUT/<DATASET>-targets
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

from benchmark.config import path
from datasets import manifest
from datasets.reference_free import structure_files
from datasets.scop140.adapter import _known_structure_id


def write(db: Path, out: Path, aliases: dict[str, str] | None = None) -> int:
    """A pack of the database's entries in its index order; names through the aliases when given."""
    names = dict(line.split("\t")[:2] for line in Path(str(db) + ".lookup").read_text().splitlines())
    ids, sequences = [], []
    with open(db, "rb") as data, open(str(db) + ".index") as index:
        for line in index:
            key, offset, size = line.split()
            data.seek(int(offset))
            sequences.append(np.frombuffer(data.read(int(size)).rstrip(b"\0\n"), np.uint8))
            name = names[key] if aliases is None else _known_structure_id(names[key], aliases)
            if name is None:
                raise ValueError(f"{db}: {names[key]} is not one of the dataset's structures")
            ids.append(name)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "aa-ascii.npy", np.concatenate(sequences))
    np.save(out / "offsets.npy", np.r_[0, np.cumsum([len(s) for s in sequences])].astype(np.int64))
    np.save(out / "ids.npy", np.asarray(ids, dtype=f"S{max(map(len, ids))}"))
    return len(ids)


def prepare(dataset: str, out: Path) -> None:
    meta = manifest.read(dataset)
    targets = write(Path(meta["target_dir"]), out / f"{dataset}-targets")
    db = out / f"{dataset}-query-db" / "queries"
    db.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(path("foldseek")), "createdb", meta["query_dir"], str(db), "-v", "1"], check=True,
                   stdout=subprocess.DEVNULL)
    aliases = meta.get("query_aliases") or {name: name for name in structure_files(Path(meta["query_dir"]))}
    queries = write(db, out / f"{dataset}-queries", aliases)
    if (queries, targets) != (meta["query_count"], meta["target_count"]):
        raise ValueError(f"{dataset}: packs of {queries} queries and {targets} targets, the dataset has "
                         f"{meta['query_count']} and {meta['target_count']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.dataset, args.out)


if __name__ == "__main__":
    main()
