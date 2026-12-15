#!/usr/bin/env python3
"""Encode segment vectors with product quantization and optional orthogonal rotation."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

SAMPLE, ITERS, OPQ_ROUNDS, ROWS = 1 << 18, 25, 8, 1 << 20


def stored(segidx: Path, at: int, to: int) -> np.ndarray:
    emb = np.load(segidx / "emb.npy", mmap_mode="r")
    v = np.asarray(emb[at:to], np.float32)
    if emb.dtype == np.int8:
        v *= np.load(segidx / "emb-scale.npy", mmap_mode="r")[at:to, None]
    return v


def kmeans(x: torch.Tensor, k: int, gen: torch.Generator) -> torch.Tensor:
    pick = torch.randperm(len(x), generator=gen)[:k] if len(x) >= k else torch.randint(len(x), (k,), generator=gen)
    c = x[pick.to(x.device)].clone()
    for _ in range(ITERS):
        a = torch.cdist(x, c).argmin(1)
        s = torch.zeros_like(c).index_add_(0, a, x)
        n = torch.bincount(a, minlength=k).float()
        empty = n == 0
        c = torch.where(empty[:, None], c, s / n.clamp(min=1)[:, None])
        if empty.any():  # an empty centroid takes a random point
            c[empty] = x[torch.randint(len(x), (int(empty.sum()),), generator=gen).to(x.device)]
    return c


def train(x: torch.Tensor, m: int, gen: torch.Generator) -> torch.Tensor:
    d = x.shape[1] // m
    return torch.stack([kmeans(x[:, i * d:(i + 1) * d].contiguous(), 256, gen) for i in range(m)])


def encode(x: torch.Tensor, books: torch.Tensor) -> torch.Tensor:
    m, _, d = books.shape
    return torch.stack([torch.cdist(x[:, i * d:(i + 1) * d], books[i]).argmin(1) for i in range(m)], 1)


def decode(codes: torch.Tensor, books: torch.Tensor) -> torch.Tensor:
    return torch.cat([books[i][codes[:, i]] for i in range(books.shape[0])], 1)


def build(segidx: Path, out: Path, m: int, opq: bool = False, model: Path | None = None, native: bool = False) -> dict:
    t0 = time.time()
    if out.resolve() == segidx.resolve():
        raise ValueError("PQ output must be a separate index copy")
    if native and opq:
        raise ValueError("native ADC currently supports unrotated PQ only")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = np.load(segidx / "emb.npy", mmap_mode="r").shape[0]
    emb = np.load(segidx / "emb.npy", mmap_mode="r")
    dim = emb.shape[1]
    if m < 1 or dim % m:
        raise ValueError("PQ subspaces must divide the vector dimension")
    rot = torch.eye(dim, device=dev)
    if model is not None:
        if (model / "pq-rotation.npy").exists() != opq:
            raise ValueError("saved rotation does not match the requested PQ/OPQ form")
        books = torch.from_numpy(np.load(model / "pq-books.npy")).to(dev)
        if books.shape != (m, 256, dim // m):
            raise ValueError("saved codebook dimensions differ")
        if opq:
            rot = torch.from_numpy(np.load(model / "pq-rotation.npy")).to(dev)
        trained = 0.0
    else:
        rng = np.random.default_rng(0)
        pick = np.sort(rng.choice(n, min(SAMPLE, n), replace=False))
        sample = np.asarray(emb[pick], np.float32)
        if emb.dtype == np.int8:
            sample *= np.load(segidx / "emb-scale.npy")[pick, None]
        x = torch.from_numpy(sample).to(dev)
        gen = torch.Generator().manual_seed(0)
        books = train(x, m, gen)
        for _ in range(OPQ_ROUNDS if opq else 0):
            y = decode(encode(x @ rot, books), books)
            u, _, vt = torch.linalg.svd(x.T @ y)
            rot = u @ vt
            books = train(x @ rot, m, gen)
        trained = time.time() - t0
    # Either the distortion probe's decoded half vectors, or actual byte codes for the native ADC engine.
    out.mkdir(parents=True, exist_ok=True)
    for name in ("emb.npy", "emb-scale.npy", "pq-codes.npy", "pq-books.npy", "pq-rotation.npy"):
        (out / name).unlink(missing_ok=True)
    dec = np.lib.format.open_memmap(out / ("pq-codes.npy" if native else "emb.npy"), mode="w+",
                                   dtype=np.uint8 if native else np.float16, shape=(n, m if native else dim))
    err = cos = 0.0
    for at in range(0, n, ROWS):
        v = torch.from_numpy(stored(segidx, at, min(n, at + ROWS))).to(dev)
        codes = encode(v @ rot, books)
        r = decode(codes, books) @ rot.T
        err += float(((r - v) ** 2).sum())
        cos += float(torch.nn.functional.cosine_similarity(r, v, dim=1).sum())
        dec[at:at + len(v)] = codes.byte().cpu().numpy() if native else r.half().cpu().numpy()
    dec.flush()
    del dec
    np.save(out / "pq-books.npy", books.cpu().numpy())
    if opq:
        np.save(out / "pq-rotation.npy", rot.cpu().numpy())
    return {"segments": n, "M": m, "opq": opq, "native": native, "model": str(model) if model else None,
            "code_bytes": n * m, "codebook_bytes": books.numel() * 4,
            "stored_bytes": int(emb.nbytes + (4 * n if emb.dtype == np.int8 else 0)),
            "mse": round(err / n, 6), "mean_cosine_to_stored": round(cos / n, 5),
            "train_seconds": round(trained, 1), "seconds": round(time.time() - t0, 1)}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("segidx", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("m", type=int)
    p.add_argument("--opq", action="store_true")
    p.add_argument("--native", action="store_true")
    p.add_argument("--model", type=Path)
    a = p.parse_args()
    print(json.dumps(build(a.segidx, a.out, a.m, a.opq, a.model, a.native)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
