"""What the analysis scripts (scripts/analysis, scripts/representations/inputs.py) share: locations, JSON records, logging, the
datasets' manifests and indexes, a GPU lock and the timing protocol (benchmark.timing) for the few timed analyses."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from benchmark.config import ROOT, load_config, path
from benchmark.timing import Timing, foreign_load, gpu_apps, own_busy, read, save  # noqa: F401

TREE = ROOT
W = path("workspace")
R = path("grid")                       # the measurement grid's outputs; analyses of its runs write beside them
FS = path("foldseek")
LIB = ROOT / "build/method/sgseek-gpu/stage/lib/libsgseek.so"
THREADS = os.cpu_count()
CPU_LOCK = W / "cpu.lock"
GEOMETRY = {"pdb20", "afdb590k-top1000"}
from benchmark.config import revision
REV = revision()


def log(message):
    print(time.strftime("%FT%TZ", time.gmtime()), message, flush=True)


def digest(p, kind="sha256"):
    h = hashlib.new(kind)
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset(ds):
    """The dataset's manifest (data/processed/<ds>/search.json), its paths absolute."""
    from datasets import manifest
    return manifest.read(ds)


def index_for(_p, ds=None):
    """The dataset's SG-Seek index directory (configs/indexes.toml); index_for(ds) or index_for(module, ds)."""
    ds = ds or _p
    return Path(load_config(ROOT / "configs/indexes.toml")[ds]["target"]).parent


def setup():
    """This module (older callers took setup()'s return value as their helper object)."""
    import benchmark.analysis as self
    return self


@contextlib.contextmanager
def device(index):
    """GPU `index` alone: its lock held, CUDA_VISIBLE_DEVICES set."""
    lock = W / f"gpu{index}.lock"
    with lock.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        old = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(index)
        try:
            yield
        finally:
            if old is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old


def exclusive():
    return Timing(R).exclusive()


def env():
    return Timing(R).env()


def timed(run_id, argv, **kwargs):
    return Timing(R).timed(run_id, argv, **kwargs)
