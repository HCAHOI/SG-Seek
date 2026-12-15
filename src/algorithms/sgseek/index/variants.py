"""The ablations' indexes (Table S8), beside the dataset's index under {paths.index}:

    singleton  <dataset>-singleton/   every entry its own representative (no TM-score clustering)
    3di        <dataset>-3di/         3Di and contact letters instead of the learned ones; the vectors still the encoder's
    progres    <dataset>-progres/     only segidx/: Progres vectors of the full index's representatives
    empty      <dataset>-empty/       graph.npz: the full index's nodes, no edge
    nc<N>      <dataset>-nc<N>/       N candidate representatives per structure from a 1000-long k-mer list (the
                                      index-cost sweep, Table S7; the index's own: 10 of 100)
    grid       <dataset>-grid/        superpositions refined on sgseek's fragment grids instead of the soft search
                                      (scan_cluster.REFINEMENT; its searches also with --soft-refinement=0)

`python -m benchmark index-build --variant VARIANT --dataset DATASET` builds one; singleton, 3di and progres run the
engine's index build, empty only rewrites the graph.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from benchmark.config import ROOT, load_config, path
from datasets import manifest

VARIANTS = ("singleton", "3di", "progres", "empty", "nc10", "nc20", "nc50", "nc100", "grid")
CANDIDATE_LIST = 1000
MODEL = ROOT / "models/one_encoder.pt"
PROGRES = "trained_models/v_0_2_0/trained_model.pt"
# Progres v0.2.0's trained model as its package downloads it (progres.download_data_if_required), the one file of the
# record the ablation reads
PROGRES_URL = "https://zenodo.org/records/18245422/files/trained_model.pt"
PROGRES_MD5 = "c490293eb8d0bb350e68a8229c6884da"


def index_dir(dataset: str) -> Path:
    """The dataset's own index (configs/indexes.toml: the directory of its target)."""
    return Path(load_config(ROOT / "configs/indexes.toml")[dataset]["target"]).parent


def out_dir(dataset: str, variant: str) -> Path:
    return path("index") / f"{dataset}-{variant}"


def target_db(dataset: str) -> str:
    meta = manifest.read(dataset)
    target = Path(meta["target_dir"])
    return str(target if target.is_absolute() else path("data") / "processed" / dataset / target)


def progres_weights() -> Path:
    """Progres's trained model under {paths.progres}, downloaded from PROGRES_URL on first use and checked by md5."""
    import hashlib
    import urllib.request
    dest = path("progres") / PROGRES
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        urllib.request.urlretrieve(PROGRES_URL, part)
        got = hashlib.md5(part.read_bytes()).hexdigest()
        if got != PROGRES_MD5:
            raise SystemExit(f"{PROGRES_URL}: md5 {got}, expected {PROGRES_MD5}")
        part.replace(dest)
    return dest


def model_without_vector_head(dest: Path) -> Path:
    """The encoder with its vector head removed, so that the segment index takes Progres's vectors."""
    if not dest.exists():
        import torch
        blob = torch.load(MODEL, map_location="cpu", weights_only=False)
        blob.pop("vector_head")
        dest.parent.mkdir(parents=True, exist_ok=True)
        torch.save(blob, dest)
    return dest


def build_options(dataset: str, variant: str) -> dict:
    """index-build's arguments for a variant built by the engine."""
    if variant == "singleton":
        return dict(db=target_db(dataset), cluster_tm=2.0)
    if variant.startswith("nc"):
        return dict(db=target_db(dataset), candidates=int(variant[2:]), candidate_list=CANDIDATE_LIST)   # > 1: no structure joins a representative
    if variant == "grid":
        return dict(db=target_db(dataset), refinement="grid")
    if variant == "3di":
        return dict(db=target_db(dataset), learned_letters="none", vector_model=str(MODEL), word_alphabet="3di")
    if variant == "progres":
        weights = progres_weights()
        if not Path(str(weights) + ".native/inv_freq.npy").exists():
            from algorithms.sgseek.index import export_progres_native
            export_progres_native.main([str(weights)])
        stripped = model_without_vector_head(path("index") / "models" / "one-encoder-no-vector-head.pt")
        return dict(db=target_db(dataset), segments_from=str(index_dir(dataset)), learned_letters=str(stripped),
                    weights=str(weights))
    raise ValueError(f"{variant}: not an engine-built variant")


# The empty graph: every node of the full index's graph, no edge, with the search cache (graph.beam) the walk reads.

def none_of(names) -> dict:
    return {"names": np.asarray(list(names)), "ptr": np.zeros(len(names) + 1, np.int64), "dst": np.zeros(0, np.int64),
            "w": np.zeros(0, np.float32)}


def node_keys(idx: Path, names) -> tuple[np.ndarray, Path]:
    """The nodes' keys in the padded database the search opens, checked against the full graph's cache."""
    from algorithms.sgseek.index import index_caches
    db = f"{idx.name}-sclu-gpu"
    beam_keys = idx / "graph.beam" / f"keys-{db}.npy"
    if not beam_keys.is_file():
        raise SystemExit(f"{beam_keys} is missing: the index has no search caches")
    saved = np.load(beam_keys)
    if (idx / f"{db}.lookup").is_file():
        by_name = index_caches.keys_of(str(idx / db))
        keys = np.array([by_name.get(str(n), -1) for n in names], dtype=np.int64)
        if not np.array_equal(keys, saved):
            raise SystemExit(f"{beam_keys} does not key graph.npz's nodes as {idx / db}.lookup does")
    else:
        keys = saved.astype(np.int64)
    return keys, beam_keys


def write_graph(out: Path, stem: str, graph: dict, keys: np.ndarray, beam_keys: Path) -> Path:
    """<stem>.npz and its cache <stem>.beam/ as index_caches writes graph.beam (ptr int64, dst int32, keys int64,
    aligned uint8)."""
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{stem}.npz", **graph)
    beam = out / f"{stem}.beam"
    beam.mkdir(exist_ok=True)
    np.save(beam / "ptr.npy", np.asarray(graph["ptr"]).astype(np.int64))
    np.save(beam / "dst.npy", np.asarray(graph["dst"]).astype(np.int32))
    np.save(beam / "aligned.npy", np.zeros(0, np.uint8))
    np.save(beam / beam_keys.name, keys.astype(np.int64))
    return out / f"{stem}.npz"


def empty_graph(dataset: str) -> Path:
    idx = index_dir(dataset)
    z = np.load(idx / "graph.npz")
    names = z["names"]
    keys, beam_keys = node_keys(idx, names)
    return write_graph(out_dir(dataset, "empty"), "graph", none_of(names), keys, beam_keys)
