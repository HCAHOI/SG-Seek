"""AFDB590k: 200 AFDB queries against the AFDB Swiss-Prot v6 structures (590,183), top 1,000 hits per query.

Targets: Foldseek's `Alphafold/Swiss-Prot` database (`foldseek databases`), written to {paths.data}/raw/databases/swissprot.
The 200 query structures are in the dataset's Zenodo archive (queries/), copied to queries/ of the raw directory
(configs/datasets.toml) to build the dataset here.
Quality is reference-free: TM-align rescores each method's top 1,000 hits; the reported metric is P@10.
"""
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from benchmark.config import path
from datasets.manifest import write

TARGETS = 590183


def swissprot():
    db = path("data") / "raw" / "databases" / "swissprot" / "afdb_swissprot"   # also the TED-G3D build's source
    if not Path(str(db) + ".dbtype").exists():
        db.parent.mkdir(parents=True, exist_ok=True)
        tmp = db.parent / "tmp"
        subprocess.run([str(path("foldseek")), "databases", "Alphafold/Swiss-Prot", str(db), str(tmp)], check=True)
        shutil.rmtree(tmp, ignore_errors=True)
    n = sum(1 for _ in open(str(db) + ".index"))
    if n != TARGETS:
        raise ValueError(f"{db}: {n} entries; the paper's AFDB Swiss-Prot v6 database has {TARGETS}")
    return db


def process(directory: Path, output: Path) -> Path:
    queries = directory / "queries"
    if not queries.is_dir():
        raise FileNotFoundError(f"{directory}: needs queries/ (from the Zenodo archive afdb590k-top1000.tar.zst)")
    db = swissprot()
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "query_dir": queries, "target_dir": db, "packed_structure_db": db,
        "query_count": sum(1 for p in queries.iterdir() if p.is_file()), "target_count": TARGETS,
        "TMalign": path("tmalign"), "hits_per_query": 1000, "prepared_at": datetime.now(timezone.utc).isoformat(),
    }
    return write(output / "search.json", manifest)
