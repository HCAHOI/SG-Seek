#!/usr/bin/env python3
"""Convert index layouts and activate native PQ64 while retaining update and rollback vectors."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from algorithms.sgseek.index import scan_cluster  # noqa: E402
from algorithms.sgseek.index.retention import remove, temporary_directory


def edges_step(index: Path, dry: bool) -> int:
    text, npy = index / "clu" / "edges.tsv", index / "clu" / "edges.npy"
    if not text.exists():
        return 0
    rows = scan_cluster.read_edges(text)
    records = scan_cluster.edge_records(rows)
    freed = text.stat().st_size - (records.nbytes + 128)
    print(f"edges: {len(rows)} rows, {text.stat().st_size} bytes of text -> about {records.nbytes + 128}", flush=True)
    if not dry:
        np.save(npy, records)
        if not np.array_equal(scan_cluster.read_edges(npy), rows):
            remove(npy)
            raise SystemExit(f"{npy} does not read back as {text}")
        remove(text)
    return freed


def graph_step(index: Path, dry: bool) -> int:
    parts = [p for p in (index / "graph-aligned-hop.npz", index / "graph-kmer-hop.npz") if p.exists()]
    if not parts:
        return 0
    kinds = index / "graph.beam" / "aligned.npy"
    if not kinds.exists() or len(np.load(kinds, mmap_mode="r")) != len(np.load(index / "graph.beam" / "dst.npy", mmap_mode="r")):
        raise SystemExit(f"{kinds} does not hold the edges' kinds: python -m algorithms.sgseek.index.edge_kinds first")
    freed = sum(p.stat().st_size for p in parts)
    print(f"graph parts: {', '.join(p.name for p in parts)}, {freed} bytes", flush=True)
    if not dry:
        for p in parts:
            remove(p)
    return freed


def letters_step(index: Path, dry: bool) -> int:
    reps = index / "clu" / "reps"
    files = sorted(reps.glob("learned_?_tok.npy"))
    if not files:
        return 0
    name = f"{index.name}-sclu-gpu"
    coarse = index / "coarse"
    if not (coarse / f"letters-{name}.npy").exists():
        print("scan letters: no coarse letters beside them, kept", flush=True)
        return 0
    tracks = [p.name[:-len("_tok.npy")] for p in files]
    rkeys = np.load(reps / f"keys-{name}.npy")
    ckeys = np.load(coarse / f"keys-{name}.npy")
    coff = np.load(coarse / f"offsets-{name}.npy")
    letters = np.load(coarse / f"letters-{name}.npy", mmap_mode="r")
    at = np.searchsorted(ckeys, rkeys)
    if (rkeys < 0).any() or (at >= len(ckeys)).any() or not np.array_equal(ckeys[np.minimum(at, len(ckeys) - 1)], rkeys):
        raise SystemExit("the coarse letters lack some of the scan's representative")
    for track in tracks:
        f = ord(track[-1]) - ord("a")
        tok, lens = np.load(reps / f"{track}_tok.npy", mmap_mode="r"), np.load(reps / f"{track}_len.npy")
        if not np.array_equal(coff[at + 1] - coff[at], lens):
            raise SystemExit(f"{track}: the representative's lengths differ from the coarse letters'")
        start = 0
        for i, n in enumerate(lens.tolist()):
            if not np.array_equal(tok[start:start + n], letters[f, coff[at[i]]:coff[at[i]] + n]):
                raise SystemExit(f"{track}: representative {int(rkeys[i])}'s letters differ from the coarse letters'")
            start += n
    gone = [reps / f"{t}_{x}.npy" for t in tracks for x in ("tok", "len")]
    freed = sum(p.stat().st_size for p in gone)
    print(f"scan letters: {', '.join(tracks)} equal to the coarse letters, {freed} bytes", flush=True)
    if not dry:
        for p in gone:
            remove(p)
    return freed


def int8_vectors(emb: np.ndarray, rows: int = 1 << 20) -> tuple[np.ndarray, np.ndarray]:
    """Each vector as int8 letters q and a scale s with q * s its float value to half a step: s = max |v| / 127, q
    = round(v / s) (a zero vector: s 1, q 0)."""
    q = np.empty(emb.shape, np.int8)
    s = np.empty(len(emb), np.float32)
    for at in range(0, len(emb), rows):
        v = np.asarray(emb[at:at + rows], np.float32)
        m = np.abs(v).max(1) / 127
        m[m == 0] = 1
        q[at:at + rows] = np.rint(v / m[:, None])
        s[at:at + rows] = m
    return q, s


def vectors_step(index: Path, dry: bool) -> int:
    path = index / "segidx" / "emb.npy"
    if not path.exists():
        return 0
    emb = np.load(path, mmap_mode="r")
    if emb.dtype == np.int8:
        return 0
    if emb.dtype != np.float16:
        raise SystemExit(f"{path} is {emb.dtype}, not float16")
    freed = emb.nbytes - (emb.size + 4 * len(emb))
    print(f"segment vectors: {len(emb)} float16 -> int8 with a scale, {freed} bytes", flush=True)
    if not dry:
        q, s = int8_vectors(emb)
        error = 0.0
        for at in range(0, len(emb), 1 << 20):
            error = max(error, float(np.abs(q[at:at + (1 << 20)] * s[at:at + (1 << 20), None]
                                            - np.asarray(emb[at:at + (1 << 20)], np.float32)).max()))
        print(f"segment vectors: largest error {error:.6f}", flush=True)
        del emb
        np.save(index / "segidx" / "emb-scale.npy", s)
        np.save(index / "segidx" / "emb.npy.tmp.npy", q)
        if os.environ.get('SGSEEK_RETAIN_BUILD_ARTIFACTS')=='1':remove(path)
        (index / "segidx" / "emb.npy.tmp.npy").replace(path)
    return freed


PQ_FILES = ("pq-codes.npy", "pq-books.npy", "pq-rotation.npy", "pq-build.json")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pq64_step(index: Path, dry: bool = False, source: Path | None = None) -> int:
    """Activate native PQ64; retain the int8 vectors for rollback and incremental merges."""
    seg = index / "segidx"
    if not (seg / "vector_head.bin").is_file():
        raise ValueError("native PQ64 requires the index's vector head")
    emb = np.load(seg / "emb.npy", mmap_mode="r")
    if emb.dtype != np.int8 or emb.ndim != 2 or emb.shape[1] != 128:
        raise ValueError("PQ64 activation requires the retained int8 [N,128] reference")
    n = len(emb)
    if source is not None:
        source = Path(source)
        for name in ("owner.npy", "names.npy", "start.npy", "end.npy", "encoder.bin", "vector_head.bin"):
            a, b = seg / name, source / name
            if not a.is_file() or not b.is_file() or (not a.samefile(b) and file_sha256(a) != file_sha256(b)):
                raise ValueError(f"candidate row/model mismatch: {name}")
    def validate(at):
        if (at / "pq-rotation.npy").exists():
            raise ValueError("the native path requires unrotated PQ64")
        codes = np.load(at / "pq-codes.npy", mmap_mode="r")
        books = np.load(at / "pq-books.npy")
        if codes.dtype != np.uint8 or codes.shape != (n, 64):
            raise ValueError("PQ64 code rows do not match the index")
        if books.dtype != np.float32 or books.shape != (64, 256, 2) or not np.isfinite(books).all():
            raise ValueError("invalid PQ64 codebooks")
    if (seg / "pq-codes.npy").exists():
        validate(seg)
        if source is not None and (file_sha256(seg / "pq-books.npy") != file_sha256(source / "pq-books.npy")
                                   or not (seg / "pq-codes.npy").samefile(source / "pq-codes.npy")):
            raise ValueError("an alternate PQ representation is already active")
        print(f"PQ64 already active: {seg}", flush=True)
        return 0
    if source is not None:
        validate(source)
    print(f"PQ64: {n} segments, {n * 64} code bytes; int8 retained for rollback/update", flush=True)
    if dry:
        return 0
    with temporary_directory(prefix=".pq64-", dir=seg.parent) as work:
        work = Path(work)
        info = {}
        if source is None:
            source = work / "encoded"
            encoder = Path(__file__).resolve().parents[1] / "product_quantization.py"
            info = json.loads(subprocess.check_output([sys.executable, str(encoder), str(seg), str(source),
                                                       "64", "--native"], text=True))
            validate(source)
        for name in ("pq-books.npy", "pq-codes.npy"):
            try:
                os.link((source / name).resolve(), work / name)
            except OSError:
                shutil.copyfile(source / name, work / name)
        info.update(representation="pq64", M=64, native=True, segments=n, code_bytes=n * 64,
                    codebook_sha256=file_sha256(work / "pq-books.npy"), int8_retained=True,
                    source=str(source) if source.parent != work else "trained from retained int8")
        record = seg / "build.json"
        original = record.read_text() if record.exists() else "{}"
        if not (seg / "build.int8.json").exists():
            (work / "build.int8.json").write_text(original)
            (work / "build.int8.json").replace(seg / "build.int8.json")
        report = json.loads(original)
        report["storage"] = info
        (work / "pq-build.json").write_text(json.dumps(info, indent=2) + "\n")
        (work / "build.json").write_text(json.dumps(report, indent=2) + "\n")
        # Codes are the native reader's activation marker; publish them last. Operate on offline build/migration
        # targets.
        for name in ("pq-books.npy", "pq-build.json", "build.json", "pq-codes.npy"):
            (work / name).replace(seg / name)
    validate(seg)
    return 0  # retained rollback files mean no claim of freed disk space


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("index")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--int8-vectors", action="store_true", help="also the segment vectors as int8 (lossy)")
    parser.add_argument("--pq64", action="store_true", help="activate native PQ64; retain int8 for rollback/update")
    parser.add_argument("--pq64-from", type=Path, help="reuse a validated candidate segidx without retraining")
    args = parser.parse_args(argv)
    index = Path(args.index)
    if args.pq64 or args.pq64_from:
        pq64_step(index, args.dry_run, args.pq64_from)
        return 0
    steps = (edges_step, graph_step, letters_step) + ((vectors_step,) if args.int8_vectors else ())
    freed = sum(step(index, args.dry_run) for step in steps)
    print(f"{'would free' if args.dry_run else 'freed'} {freed} bytes", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
