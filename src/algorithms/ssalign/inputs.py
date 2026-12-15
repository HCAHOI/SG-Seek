"""SSAlign's target inputs.

    python -m algorithms.ssalign.inputs scop140 | cath34k | pdb20
    python -m algorithms.ssalign.inputs pairs DB TARGET_DIR OUT_DIR [--suffix .pdb] [--shards N]

The first form: the target structures, one directory per dataset under {paths.grid}/indexes/<dataset>/ssalign-inputs
(its encoder reads plain PDB files): the dataset's structure files (manifest structure_dir) of the entries its Foldseek
database holds, decompressed (PDB20's 8 non-protein files are not in the database).

pairs: the SaProt input of every target, the amino-acid and 3Di letter of each residue, read from the dataset's Foldseek
database instead of extracted again from each structure file (run.py --extract-only; the same Foldseek 3Di encoder).
OUT_DIR/pairs-<k>.jsonl, N contiguous slices of the targets sorted by file path, one line per target:
[TARGET_DIR/<name><suffix>, 3Di, combined], the form run.py --sequences reads; letters outside SaProt's vocabulary are
written as its unknown symbol, as run.py does for extracted pairs.
"""
import argparse
import gzip
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEQ_VOCAB = "ACDEFGHIKLMNPQRSTVWY#"   # SaProt's utils/constants.py foldseek_seq_vocab and foldseek_struc_vocab
STRUC_VOCAB = "pynwrqhgdlvtmfsaeikc#"
COUNT = {"scop140": 15211, "cath34k": 34103, "pdb20": 18793}


def target_dir(dataset):
    from benchmark.config import path
    return path("grid") / "indexes" / dataset / "ssalign-inputs"


def prepare(dataset):
    from algorithms import structure_id
    from datasets.manifest import read as read_manifest
    meta = read_manifest(dataset)
    keep = {structure_id(line.split("\t")[1]) for line in open(meta["target_dir"] + ".lookup")}
    files = {structure_id(p.name): p for p in Path(meta["structure_dir"]).iterdir() if p.is_file()}
    out = target_dir(dataset)
    out.mkdir(parents=True, exist_ok=True)

    def copy(p):
        dest = out / (p.name[:-3] if p.name.endswith(".gz") else p.name)
        if dest.exists():
            return
        tmp = dest.with_name(dest.name + ".tmp")
        with (gzip.open(p, "rb") if p.name.endswith(".gz") else open(p, "rb")) as f, open(tmp, "wb") as g:
            shutil.copyfileobj(f, g)
        tmp.replace(dest)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(copy, [files[k] for k in sorted(keep)]))
    assert len(keep) == COUNT[dataset] and len(list(out.iterdir())) == COUNT[dataset], (dataset, len(keep))
    return out


def records(db):
    """{key: record} of a Foldseek database file, the trailing newline and null removed."""
    out = {}
    with open(db, "rb") as data, open(str(db) + ".index") as index:
        for line in index:
            key, offset, size = line.split()
            data.seek(int(offset))
            out[key] = data.read(int(size)).rstrip(b"\0\n").decode()
    return out


def combined(aa, ss):
    if len(aa) != len(ss):
        raise ValueError("amino-acid and 3Di records differ in length")
    return "".join((a if a in SEQ_VOCAB else "#") + (s if s in STRUC_VOCAB else "#") for a, s in zip(aa.upper(), ss.lower()))


def pairs(db, targets, out, suffix=".pdb", shards=1):
    names = dict(line.split("\t")[:2] for line in Path(str(db) + ".lookup").read_text().splitlines())
    aa, ss = records(db), records(str(db) + "_ss")
    rows = sorted((str(Path(targets) / (names[k] + suffix)), ss[k].upper(), combined(aa[k], ss[k])) for k in names)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    size = -(-len(rows) // shards)
    for k in range(shards):
        tmp = out / f"pairs-{k:02d}.jsonl.tmp"
        with tmp.open("w") as handle:
            for row in rows[k * size:(k + 1) * size]:
                handle.write(json.dumps(list(row)) + "\n")
        tmp.replace(out / f"pairs-{k:02d}.jsonl")
    return len(rows)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "pairs":
        p = argparse.ArgumentParser()
        p.add_argument("db"), p.add_argument("targets"), p.add_argument("out")
        p.add_argument("--suffix", default=".pdb")
        p.add_argument("--shards", type=int, default=1)
        a = p.parse_args(sys.argv[2:])
        print(pairs(a.db, a.targets, a.out, a.suffix, a.shards))
    else:
        print(prepare(sys.argv[1]))
