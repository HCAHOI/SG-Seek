#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import multiprocessing
import time
import fcntl
import heapq
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache, partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


@contextmanager
def _build_cpu_stage():
    # A queue may reserve a wider CPU phase only when no query timing process holds
    # the shared lock. The normal runner keeps its launch affinity/thread budget.
    lock_path = os.environ.get("SSALIGN_BUILD_CPU_LOCK")
    if not lock_path:
        yield
        return
    from threadpoolctl import threadpool_limits
    threads = int(os.environ["SSALIGN_BUILD_CPU_THREADS"])
    before = os.sched_getaffinity(0)
    with open(lock_path, "a") as lock:
        waiting = time.perf_counter()
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(json.dumps({"phase": "build_cpu_reservation", "wait_seconds": time.perf_counter() - waiting}), flush=True)
        try:
            os.sched_setaffinity(0, range(threads))
            with threadpool_limits(limits=threads):
                yield
        finally:
            os.sched_setaffinity(0, before)


def _encode_saprot(alphabet, text):
    # _saprot_sequences supplies exactly one AA/3Di pair per residue. The generic ESM
    # tokenizer instead scans the entire vocabulary repeatedly to rediscover these pairs.
    if len(text) % 2:
        raise ValueError("SaProt token input must contain complete AA/3Di pairs")
    return [alphabet.tok_to_idx[text[i:i + 2]] for i in range(0, len(text), 2)]


def _saprot_sequences(get_struc_seq, *args, **kwargs):
    from utils.constants import foldseek_seq_vocab, foldseek_struc_vocab

    parsed = get_struc_seq(*args, **kwargs)
    for chain, (sequence, structure, combined) in parsed.items():
        if len(combined) != 2 * len(sequence):
            raise ValueError("SaProt requires one amino-acid/3Di token per residue")
        # Use SaProt's unknown symbol for residues such as X/B/Z and unknown 3Di states.
        combined = "".join(
            char if char in (foldseek_seq_vocab if i % 2 == 0 else foldseek_struc_vocab) else "#"
            for i, char in enumerate(combined)
        )
        parsed[chain] = sequence, structure, combined
    return parsed


def _fix_upstream(upstream, cuda_device: str) -> None:
    upstream.get_struc_seq = partial(_saprot_sequences, upstream.get_struc_seq)
    # SSAlign 5fe2fb9 omits the GPU device argument and reads the score as "Score".
    upstream.generate_saprot_embeddings_gpu = partial(
        upstream.generate_saprot_embeddings_gpu, cuda_device=cuda_device
    )
    run_saligner = upstream.runSAligner
    upstream.runSAligner = lambda *args, **kwargs: run_saligner(*args, **kwargs).rename(
        columns={"saligner_score": "Score"}
    )


def _batch_embeddings(upstream, batch_size: int, *, workers: int = 1, batch_residues: int = 2048,
                      preloaded: dict | None = None) -> None:
    if min(batch_size, workers, batch_residues) <= 0:
        raise ValueError("batch_size, workers and batch_residues must be positive")
    # Reuse the same loaded model while bounding the padded GPU tensor size.
    native_load = upstream.load_esm_saprot

    @lru_cache(maxsize=1)
    def load_model(path):
        model, alphabet = native_load(path)
        alphabet.encode = partial(_encode_saprot, alphabet)
        return model, alphabet

    upstream.load_esm_saprot = load_model
    # 3Di/AA pairs extracted earlier (--sequences) are not extracted again.
    cached_sequences = dict(preloaded or {})

    def extract(path):
        # Foldseek runs as an independent single-threaded subprocess for each structure.
        parsed = upstream.get_struc_seq(upstream.FOLDSEEK_PATH, path, plddt_mask=False,
                                       process_id=threading.get_ident())
        if not parsed:
            raise ValueError(f"SSAlign extracted no 3Di sequence: {path}")
        _, structure, combined = next(iter(parsed.values()))
        return path, (structure, combined)

    def sequences(pdbs):
        missing = [path for path in dict.fromkeys(pdbs) if path not in cached_sequences]
        if missing:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                cached_sequences.update(pool.map(extract, missing))
        return {path: cached_sequences[path] for path in pdbs}

    upstream.generate_3di_sequences = sequences
    def generate(pdbs, cuda_device):
        embeddings = {}
        print(f"SSAlign: extracting 3Di for {len(pdbs)} structures", flush=True)
        sequence_data = upstream.generate_3di_sequences(pdbs)
        print(f"SSAlign: 3Di complete; embedding {len(pdbs)} structures", flush=True)
        ordered = sorted(pdbs, key=lambda path: len(sequence_data[path][0]))
        start = 0
        while start < len(ordered):
            end = min(start + batch_size, len(ordered))
            while end > start + 1 and len(sequence_data[ordered[end - 1]][0]) * (end - start) > batch_residues:
                end -= 1
            embeddings.update(upstream.generate_saprot_embeddings_gpu(
                ordered[start:end], cuda_device=cuda_device
            ))
            if end == len(ordered) or end // 500 != start // 500:
                print(f"SSAlign: embedded {end}/{len(ordered)}", flush=True)
            start = end
        return embeddings
    upstream.generate_saprot_embeddings = generate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the pinned SSAlign SCOP pipeline without editing it")
    parser.add_argument("--queries", default="")
    # Embedding targets and building the FAISS index is database construction, not search.
    parser.add_argument("--index-only", action="store_true")
    parser.add_argument("--targets", type=Path, help="the target structure files' directory")
    parser.add_argument("--out-dir")
    # The target build in parts, on more than one machine: the 3Di/AA extraction (CPU, needs the structure files),
    # the SaProt embedding (GPU, needs only the extracted pairs) and the whitening and index (CPU).
    parser.add_argument("--extract-only", action="store_true",
                        help="write the targets' 3Di/AA pairs to --sequences-out and stop")
    parser.add_argument("--sequences-out", type=Path)
    parser.add_argument("--shard", default="",
                        help="k/n: with --extract-only, the k-th of n contiguous slices of the sorted targets")
    parser.add_argument("--sequences", type=Path, action="append", default=[],
                        help="3Di/AA pairs written by --extract-only (repeatable); they are not extracted again")
    parser.add_argument("--embed-only", action="store_true",
                        help="embed the structures of --sequences into OUT/vectors.txt and stop")
    parser.add_argument("--whitening", choices=("upstream", "batched"), default="upstream",
                        help="batched: the mean and covariance summed over batches (minutes for a million targets) "
                             "instead of the upstream's update per vector")
    parser.add_argument("--vectors", type=Path, action="append", default=[],
                        help="vectors.txt of --embed-only runs (repeatable): the index is built from them")
    parser.add_argument("--prefilter-threshold", type=float, default=0.3)
    parser.add_argument("--prefilter-target", type=int, default=2000)
    parser.add_argument("--max-target", type=int, default=1000)
    parser.add_argument("--prefilter-mode", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--n-proc", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--batch-residues", type=int, default=2048,
                        help="maximum padded residues per multi-structure GPU batch")
    parser.add_argument("--cuda-device", default="cuda:0")
    args = parser.parse_args()

    started = time.perf_counter()
    def progress(phase):
        print(json.dumps({"phase": phase, "elapsed_seconds": time.perf_counter() - started}), flush=True)

    ssalign = Path(os.environ.get("SSALIGN_UPSTREAM", ROOT / "third_party" / "ssalign"))
    sys.path[:0] = [str(ssalign), str(ssalign / "SCOPe40")]

    import torch
    import numpy as np
    import faiss
    import SCOPe40_SSAlign as upstream
    from whitening.whitening_model import WhiteningModel

    if not args.extract_only and not torch.cuda.is_available():
        raise RuntimeError("SSAlign GPU adapter refuses the upstream CPU fallback")
    seed = int(os.getenv("BENCHMARK_RANDOM_SEED", "20260827"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    upstream.FOLDSEEK_PATH = str(Path(os.environ["SSALIGN_FOLDSEEK"]).resolve())
    upstream.SAPROT_MODEL_PATH = str(Path(os.environ["SSALIGN_MODEL"]).resolve())
    _fix_upstream(upstream, args.cuda_device)
    preloaded = {}
    for file in args.sequences:
        with file.open() as handle:
            for line in handle:
                path, structure, combined = json.loads(line)
                preloaded[path] = (structure, combined)
    _batch_embeddings(upstream, args.batch_size, workers=args.n_proc, batch_residues=args.batch_residues,
                      preloaded=preloaded)

    if args.extract_only:
        targets = sorted(str(path.resolve()) for path in args.targets.iterdir() if path.is_file())
        if args.shard:
            k, n = map(int, args.shard.split("/"))
            size = -(-len(targets) // n)
            targets = targets[k * size:(k + 1) * size]
        pairs = upstream.generate_3di_sequences(targets)
        tmp = args.sequences_out.with_name(args.sequences_out.name + ".tmp")
        with tmp.open("w") as handle:
            for path in targets:
                structure, combined = pairs[path]
                handle.write(json.dumps([path, structure, combined]) + "\n")
        tmp.replace(args.sequences_out)
        progress("extract_complete")
        return
    if args.embed_only:
        targets = sorted(preloaded)
        output = Path(args.out_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        progress("target_embedding_start")
        embeddings = upstream.generate_saprot_embeddings(targets, args.cuda_device)
        _write_raw(output / "vectors.txt", targets, embeddings, np)
        progress("target_embedding_complete")
        return

    # The upstream writer embeds the query argument in its output filename. Basenames avoid
    # accidental nested paths while symlinks preserve the original input without copying it.
    queries = [Path(value).resolve() for value in args.queries.split(",") if value]
    if not queries and not args.index_only:
        raise ValueError("--queries is required unless --index-only is given")
    output = Path(args.out_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    work = output / "SCOPe40"
    index_dir = output / "models" / "SSAlignDB" / "SCOPe40"
    index_dir.mkdir(parents=True)
    work.mkdir()
    index_name = f"SCOPe40_IndexFlatIP_{args.dim}_faiss.index"
    upstream.Scope40_id_seqs_file = str(index_dir / "ids-seqs.npz")
    upstream.Scope40_MU_FILENAME = str(index_dir / "mu.npy")
    upstream.Scope40_W_FILENAME = str(index_dir / "W.npy")
    if args.targets is not None:
        targets = sorted(str(path.resolve()) for path in args.targets.iterdir() if path.is_file())
    elif args.vectors:   # no structure files (AFDB590k): the targets are the vector files' entries
        targets = sorted({line.split(",", 1)[0] for file in args.vectors for line in file.open()})
    elif os.environ.get("SSALIGN_INDEX"):   # ... and in a search, the index's own entries
        targets = sorted(map(str, np.load(os.environ["SSALIGN_ID_SEQS"], allow_pickle=True)["ids"]))
    else:
        raise ValueError("--targets is required unless the index or its vectors name the targets")
    if len(targets) < 2:
        raise ValueError("SSAlign whitening requires at least two targets")
    if os.environ.get("SSALIGN_INDEX"):
        # Reuse a target index built by an earlier run instead of embedding every target again.
        for source, destination in [
            (os.environ["SSALIGN_INDEX"], index_dir / index_name),
            (os.environ["SSALIGN_ID_SEQS"], upstream.Scope40_id_seqs_file),
            (os.environ["SSALIGN_WHITENING_MU"], upstream.Scope40_MU_FILENAME),
            (os.environ["SSALIGN_WHITENING_W"], upstream.Scope40_W_FILENAME),
        ]:
            Path(destination).symlink_to(Path(source).resolve())
        ids = np.load(upstream.Scope40_id_seqs_file, allow_pickle=True)["ids"]
        if sorted(map(str, ids)) != sorted(Path(path).name for path in targets):
            raise ValueError("SSAlign cached index does not cover the requested targets")
        if not args.index_only:
            _run_queries(upstream, args, queries, targets, work, output)
        return
    raw = index_dir / "vectors.txt"
    if args.vectors:   # embedded in parts (--embed-only): their lines in the order of the sorted targets
        # Each part is written in path order, so the parts are merged line by line (a million targets' lines would
        # not fit in memory beside the whitening).
        def keyed(file):
            last = None
            with file.open() as handle:
                for line in handle:
                    path = line.split(",", 1)[0]
                    if last is not None and path <= last:
                        raise ValueError(f"SSAlign vector file not in path order: {file}")
                    last = path
                    yield path, line
        seqs, merged = {}, []
        with raw.open("w") as handle:
            for path, line in heapq.merge(*map(keyed, args.vectors), key=lambda item: item[0]):
                if seqs and path == merged[-1]:
                    raise ValueError(f"SSAlign target in more than one vector file: {path}")
                handle.write(line)
                seqs[path] = line.split(",", 2)[1]
                merged.append(path)
        if merged != targets:
            raise ValueError("SSAlign vector files do not cover exactly the targets")
        del merged
    else:
        progress("target_embedding_start")
        target_embeddings = upstream.generate_saprot_embeddings(targets, args.cuda_device)
        progress("target_embedding_complete")
        _write_raw(raw, targets, target_embeddings, np)
        seqs = {path: target_embeddings[path][0].lower() for path in targets}
        del target_embeddings
    progress("raw_vectors_written")
    with _build_cpu_stage():
        progress("whitening_start")
        if args.whitening == "batched":
            vectors = _whiten_batched(raw, len(targets), args.dim, upstream.Scope40_MU_FILENAME,
                                      upstream.Scope40_W_FILENAME, np)
        else:
            whitened = index_dir / "whitened.txt"
            WhiteningModel(2, 1000, upstream.Scope40_MU_FILENAME, upstream.Scope40_W_FILENAME).process_file_incremental(
                str(raw), str(whitened))
            # line by line into the float32 array (the same values as stacking every line and casting)
            vectors = np.empty((len(targets), args.dim), dtype=np.float32)
            with whitened.open() as handle:
                for i, line in enumerate(handle):
                    vectors[i] = np.asarray(json.loads(line.split(",", 1)[1])).reshape(-1)[:args.dim]   # a 1 x d row
            if i + 1 != len(targets):
                raise ValueError("SSAlign whitening wrote a different number of vectors")
        progress("whitening_complete")
        if not np.isfinite(vectors).all():
            raise ValueError("SSAlign whitening produced non-finite target vectors")
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(args.dim)
        index.add(vectors)
        faiss.write_index(index, str(index_dir / index_name))
        np.savez(upstream.Scope40_id_seqs_file, ids=np.array([Path(path).name for path in targets]),
                 seqs=np.array([seqs[path] for path in targets]))
    progress("index_complete")
    del seqs, vectors, index
    if args.index_only:
        return
    _run_queries(upstream, args, queries, targets, work, output)


def _raw_batches(raw, np, size=10000):
    """The raw vectors file as float64 arrays of up to size rows (the upstream's parse: the third field on, flattened)."""
    rows = []
    with open(raw) as handle:
        for line in handle:
            rows.append(np.asarray(json.loads(line.split(",", 2)[2]), dtype=np.float64).reshape(-1))
            if len(rows) == size:
                yield np.vstack(rows)
                rows = []
    if rows:
        yield np.vstack(rows)


def _whiten_batched(raw, count, dim, mu_file, w_file, np):
    """The upstream's whitening (WhiteningModel.process_file_incremental) with the mean and the population covariance
    summed over batches instead of updated one vector at a time (the same quantities up to rounding), then its SVD,
    W = U diag(1/sqrt(s)) and (x - mu) W. The whitened vectors go straight into the float32 array; the upstream's
    text round trip (str of each float, then json) returns the same values, so its whitened.txt is not written."""
    n, total, outer = 0, None, None
    for X in _raw_batches(raw, np):
        if total is None:
            total, outer = np.zeros(X.shape[1]), np.zeros((X.shape[1], X.shape[1]))
        n += len(X)
        total += X.sum(axis=0)
        outer += X.T @ X
    if n != count:
        raise ValueError("SSAlign raw vectors file holds a different number of vectors")
    mu = total / n
    sigma = outer / n - np.outer(mu, mu)
    u, s, _ = np.linalg.svd(sigma)
    W = np.dot(u, np.diag(1 / np.sqrt(s)))
    np.save(mu_file, mu)
    np.save(w_file, W)
    vectors = np.empty((count, dim), dtype=np.float32)
    start = 0
    for X in _raw_batches(raw, np):
        vectors[start:start + len(X)] = np.dot(X - mu, W)[:, :dim]
        start += len(X)
    return vectors


def _write_raw(raw, targets, embeddings, np) -> None:
    """The upstream's raw vector lines (path, lower-case 3Di, embedding) of the targets, in their order."""
    if set(embeddings) != set(targets):
        raise ValueError("SSAlign target embedding output is incomplete")
    tmp = raw.with_name(raw.name + ".tmp")
    with tmp.open("w") as handle:
        for path in targets:
            sequence, vector = embeddings[path]
            if not np.isfinite(vector).all():
                raise ValueError(f"SSAlign target embedding is non-finite: {path}")
            handle.write(f"{path},{sequence.lower()},{vector.tolist()}\n")
    tmp.replace(raw)


def _run_queries(upstream, args, queries, targets, work, output) -> None:
    names = []
    for query in queries:
        if query.name in names:
            raise ValueError(f"duplicate SSAlign query basename: {query.name}")
        (work / query.name).symlink_to(query)
        names.append(query.name)
    # Reuse one pool across queries; spawn keeps CUDA state out of CPU workers.
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with ProcessPoolExecutor(max_workers=args.n_proc, mp_context=multiprocessing.get_context("spawn")) as pool:
        @contextmanager
        def shared_pool(**kwargs):
            yield pool
        upstream.ProcessPoolExecutor = shared_pool
        previous = Path.cwd()
        os.chdir(work)
        try:
            upstream.runSSAlign_cmd(
                names,
                mode=1,
                prefilter_mode=args.prefilter_mode,
                prefilter_threshold=args.prefilter_threshold,
                prefilter_target=min(args.prefilter_target, len(targets)),
                cuda_device=args.cuda_device,
                max_target=args.max_target,
                out_dir=str(output),
                dim=args.dim,
                n_proc=args.n_proc,
            )
        finally:
            os.chdir(previous)
    (output / "complete.json").write_text(json.dumps({"query_count": len(queries), "target_count": len(targets)}))


if __name__ == "__main__":
    main()
