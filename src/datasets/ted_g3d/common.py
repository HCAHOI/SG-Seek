"""Paths and small helpers shared by the TED-G3D build steps.

Work folders, under {paths.data}/raw: prepared/ (TED source table, domain map, AFDB targets), databases/ (Foldseek-format
structure databases), gene3d/ (Gene3D HMM library, tools and labels), ted-g3d/ (TED-G3D 1M), ted-g3d-5m/. The finished
datasets are data/processed/ted-g3d and ted-g3d-5m (their manifests).
Each step writes a receipt (JSON) and skips its work when the receipt exists, so the build can resume.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from benchmark.config import path
from benchmark.core import run_command

ROOT = Path(__file__).resolve().parents[3]
RAW = path("data") / "raw"
PREPARED = RAW / "prepared"
DATABASES = RAW / "databases"
GENE3D = RAW / "gene3d"
TED = RAW / "ted-g3d"
TED5M = RAW / "ted-g3d-5m"
SWISSPROT = DATABASES / "swissprot/afdb_swissprot"   # AFDB Swiss-Prot v6, Foldseek format (datasets.afdb590k)
DOMAINS = DATABASES / "ted-domains/targets"          # TED-G3D 1M domains (domains.cut_database)
TED_SOURCE = PREPARED / "ted/ted_365m.domain_summary.cath.globularity.taxid.tsv.gz"


def read(p):
    return json.loads(Path(p).read_text())


def save(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(x, indent=2, default=str) + "\n")
    tmp.replace(p)


def digest(p, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def log(s):
    print(time.strftime("%FT%TZ", time.gmtime()) + " " + s, flush=True)


def count(db):
    return sum(1 for _ in open(str(db) + ".index"))


def foldseek():
    return str(path("foldseek"))


def command(argv, folder, cwd=None, timeout=172800):
    """Run argv once into folder (execution.json, stdout.txt, stderr.txt); a finished folder is reused."""
    folder = Path(folder)
    if (folder / "execution.json").exists():
        old = read(folder / "execution.json")
        if old["status"] != "ok":
            raise RuntimeError(f"inspect the failed step before rerunning: {folder}")
        return old
    result = run_command(list(map(str, argv)), folder, cwd=cwd or ROOT, timeout_seconds=timeout, monitor_gpu=False)
    if result.status != "ok":
        raise RuntimeError(f"{folder}: {result.status} {result.failure_reason}")
    return read(folder / "execution.json")


def download(url, dest):
    """curl with resume; dest is kept only once complete."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".partial")
    subprocess.run(["curl", "-fL", "--retry", "20", "-C", "-", "-o", str(part), url], check=True)
    part.replace(dest)
    return dest


def python():
    return sys.executable
