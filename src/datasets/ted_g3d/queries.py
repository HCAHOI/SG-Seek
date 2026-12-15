"""The TED-G3D search manifest: the 550 CATH34k queries (one per superfamily, with their CATH codes) against the domain
database, the Gene3D truth of every target (blank: unlabelled) and the >= 95 % identity pairs."""
import csv
from pathlib import Path

from algorithms import structure_id
from benchmark.config import path
from datasets.manifest import read as read_manifest, write as write_manifest
from . import common as c


def cath_manifest():
    return read_manifest("cath34k")


def query_codes(m):
    return {r.split()[0]: tuple(r.split()[1].split(".")) for r in Path(m["scope_140_targets.list"]).read_text().splitlines()
            if r.strip()}


def write_truth(lookup, confirmed, dest):
    """One row per target in database order: domain, Gene3D superfamily (blank when unlabelled)."""
    labels = {}
    for files in confirmed:
        with Path(files).open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                assert r["domain"] not in labels
                labels[r["domain"]] = r["superfamily"]
    n, seen = 0, set()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Path(lookup).open() as f, dest.open("w") as out:
        out.write("domain\tsuperfamily\n")
        for line in f:
            domain = line.split("\t")[1]
            key = structure_id(domain)
            assert key not in seen
            seen.add(key)
            n += 1
            out.write(f"{domain}\t{labels.get(domain, '')}\n")
    return n, len(labels)


def manifest(name, target_db, truth, identity, version, structure_dir=None):
    m = cath_manifest()
    queries = query_codes(m)
    assert len(queries) == 550
    meta = {"query_dir": m["query_dir"], "target_dir": target_db, "query_count": 550,
            "target_count": c.count(target_db), "query_aliases": m["query_aliases"],
            "query_codes": {q: ".".join(code) for q, code in queries.items()}, "truth": truth,
            "identity_pairs": identity, "input_version": version}
    if structure_dir is not None:
        meta["structure_dir"] = structure_dir
    dest = path("data") / "processed" / name / "search.json"
    write_manifest(dest, meta)
    return dest


def build(confirmed, identity, target_db, structure_dir):
    truth = c.TED / "references/target-truth.tsv"
    n, labelled = write_truth(str(c.DOMAINS) + ".lookup", [confirmed], truth)
    c.save(c.TED / "analysis/truth-inventory.json", {"targets": n, "labelled": labelled, "unlabelled": n - labelled})
    return manifest("ted-g3d", target_db, truth, identity, "ted-gene3d-v1", structure_dir)
