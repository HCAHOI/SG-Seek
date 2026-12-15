#!/usr/bin/env python3
"""Build or update a structural search index. Run with python -m algorithms.sgseek.index.build_index."""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
# the default structure letters model
LEARNED_LETTERS = ROOT / "models" / "one_encoder.pt"

try:
    from numpy._core.multiarray import _set_madvise_hugepage
except ImportError:  # numpy < 2
    from numpy.core.multiarray import _set_madvise_hugepage
# Disable huge-page advice to avoid transparent-huge-page compaction stalls.
_set_madvise_hugepage(False)

from algorithms.sgseek.index import afdb_cluster_db  # noqa: E402
from algorithms.sgseek.index import alphabet_eval as ae  # noqa: E402
from algorithms.sgseek.index import build_graph  # noqa: E402
from algorithms.sgseek.index import gpu_scan  # noqa: E402
from algorithms.sgseek.index import index_caches  # noqa: E402
from algorithms.sgseek.index import index_layout  # noqa: E402
from algorithms.sgseek.index import scan_cluster  # noqa: E402
from algorithms.sgseek.index import graded_edges  # noqa: E402
from algorithms.sgseek.index import sub_cluster  # noqa: E402

WORD_HITS = scan_cluster.WORD_HITS
# each letter set's tracks: 3Di and contact5d, or the learned letters' factors (the default model's two named here; a
# model's own, learned_a, learned_b, ..., as its letters give them: tracks_of)
ALPHABETS = {"learned": ["learned_a", "learned_b"], "3di": ["3di", "contact5d"]}
LETTER_SETS = tuple(ALPHABETS)


def in_set(name: str, letters: str) -> bool:
    """Whether a letters dict's array (<track>_tok, <track>_len, or the learned factors' learned_sizes and
    learned_partial) belongs to the letter set."""
    return name.startswith("learned_") if letters == "learned" else name.rsplit("_", 1)[0] in ALPHABETS[letters]


def tracks_of(arrays: dict, letters: str) -> list[str]:
    """The letter set's tracks in a letters dict, in order."""
    return sorted(k[:-4] for k in arrays if k.endswith("_tok") and in_set(k, letters))


def letters_of(arrays: dict, letters: str) -> dict:
    """The names, keys and one letter set's tracks of a letters dict."""
    return {k: v for k, v in arrays.items() if k in ("names", "keys") or in_set(k, letters)}


class Steps:
    """Each step's line: its name and start, then its seconds and the process's peak RSS so far."""

    def __init__(self):
        self.name, self.started = None, 0.0
        self.seconds: dict[str, float] = {}

    def __call__(self, name: str | None) -> None:
        if self.name:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
            self.seconds[self.name] = round(time.perf_counter() - self.started, 1)
            print(f"-- {self.name}: {time.perf_counter() - self.started:.1f} s, peak RSS {peak:.2f} GB", flush=True)
        if name:
            print(f"== {name} {datetime.now().astimezone().isoformat(timespec='seconds')}", flush=True)
        self.name, self.started = name, time.perf_counter()


def free_device() -> None:
    """The device memory a step's tensors held, given back."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def profiler(on: bool, call: str) -> None:
    """cudaProfilerStart or cudaProfilerStop (call) when on: the replay's bracket for nsys's capture range."""
    if not on:
        return
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        getattr(torch.cuda.cudart(), f"cudaProfiler{call}")()


def graph_stage(hierarchy, out, *, gpu_lock=None):
    """The graph in memory (build_graph.aligned_graph of the clustering's aligned pairs at TM >= 0.3), with elapsed
    substeps."""
    began = time.perf_counter()
    nodes = gpu_scan.rep_nodes_of(hierarchy["clu"], hierarchy["names"])
    nodes_seconds = time.perf_counter() - began
    t = time.perf_counter()
    with scan_cluster.gpu_locked(gpu_lock):
        aligned = gpu_scan.hop_graph_of(*gpu_scan.rep_pairs_of(hierarchy["edges"], nodes, device="cuda"), 0.3, device="cuda")
    hops_seconds = time.perf_counter() - t
    t = time.perf_counter()
    with scan_cluster.gpu_locked(gpu_lock):
        graph = build_graph.aligned_graph(aligned, device="cuda")
    csr_seconds = time.perf_counter() - t
    t = time.perf_counter()
    np.savez(out / "graph.npz", **graph)
    report = {"nodes_seconds": nodes_seconds, "hops_seconds": hops_seconds,
              "csr_seconds": csr_seconds, "write_seconds": time.perf_counter() - t,
              "wall_seconds": time.perf_counter() - began}
    (out / "graph-build.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return graph


# the tracks path's stacked letters during a build (removed at its end)
LETTERS_SCRATCH = lambda out: Path(out) / "letters.partial.npy"  # noqa: E731

# the earlier entries whose letters an update computes again to check the stored ones against
LETTER_CHECK = 1000


def copy_rows(dst: np.ndarray, dst_starts, src: np.ndarray, src_starts, lengths) -> None:
    """dst[:, dst_starts[i]:+lengths[i]] = src[:, src_starts[i]:+lengths[i]] for every i (src may be a memory map),
    as slice copies, one a run of entries that follow one another in both."""
    dst_starts, src_starts, lengths = (np.asarray(x, np.int64) for x in (dst_starts, src_starts, lengths))
    if not len(lengths):
        return
    joined = (dst_starts[1:] == dst_starts[:-1] + lengths[:-1]) & (src_starts[1:] == src_starts[:-1] + lengths[:-1])
    runs = np.flatnonzero(np.r_[True, ~joined])
    for d, s, n in zip(dst_starts[runs].tolist(), src_starts[runs].tolist(), np.add.reduceat(lengths, runs).tolist()):
        dst[:, d:d + n] = src[:, s:s + n]


def carried_letters(db: str, earlier: Path, model: str, library: str, report: dict,
                    names: dict[int, str] | None = None) -> dict | None:
    """An update's letters of every entry of db in gpu_scan.tokens' layout and order (the database's _ca.index)"""
    import tempfile

    from algorithms.sgseek.index import learned_letters

    from algorithms.sgseek import coarse_letters
    record = coarse_letters.record_of(earlier)
    target = earlier / f"{earlier.name}-sclu-gpu"
    if record is None or record.get("letters") != coarse_letters.TRACKS or \
            not (earlier / coarse_letters.DIR / f"letters-{target.name}.npy").is_file():
        report["computed_all"] = "the earlier index keeps no letters of every entry (coarse/letters-*)"
        return None
    with tempfile.TemporaryDirectory() as d:
        learned_letters.export_native(model, Path(d) / "model.bin")
        encoder = earlier / "clu" / "reps" / coarse_letters.ENCODER
        if not encoder.is_file() or encoder.read_bytes() != (Path(d) / "model.bin").read_bytes():
            report["computed_all"] = f"the earlier index's encoder ({encoder}) is not the model's"
            return None
    skeys, soffsets, sflat = coarse_letters.targets_of(earlier, target)
    members = str(target) + "_seq" if Path(str(target) + "_seq.lookup").is_file() else str(target)
    stored_name = ae.read_lookup(members + ".lookup")
    stored_row = {stored_name[k]: i for i, k in enumerate(skeys.tolist())}
    names = names if names is not None else ae.read_lookup(db + ".lookup")
    keys = read_table(db + "_ca.index", 3, np.int64)[:, 0]
    entry_names = [names.get(k, str(k)) for k in keys.tolist()]
    row = np.array([stored_row.get(n, -1) for n in entry_names], np.int64)
    fresh = row < 0
    kept = np.flatnonzero(~fresh)
    check = np.sort(np.random.default_rng(0).choice(kept, min(LETTER_CHECK, len(kept)), replace=False))
    wanted = {entry_names[i] for i in np.flatnonzero(fresh).tolist() + check.tolist()}
    part = gpu_scan.tokens(db, ALPHABETS["learned"], device="cuda", prefetch=True, fused=True, stats=report,
                           learned=model, library=library, wanted=wanted)
    tracks = tracks_of(part, "learned")
    pkeys, poffsets, pflat = coarse_letters.track_letters(part)
    if pflat.shape[0] != sflat.shape[0]:
        report["computed_all"] = f"the earlier index keeps {sflat.shape[0]} factors, the model gives {pflat.shape[0]}"
        return None
    prow = {k: i for i, k in enumerate(pkeys.tolist())}
    differ = [entry_names[i] for i in check.tolist()
              if not np.array_equal(pflat[:, poffsets[prow[int(keys[i])]]:poffsets[prow[int(keys[i])] + 1]],
                                    sflat[:, soffsets[row[i]]:soffsets[row[i] + 1]])]
    report.update(carried=len(kept), computed=int(fresh.sum()), checked=len(check), check_differ=len(differ))
    if differ:
        report["computed_all"] = f"{len(differ)} of {len(check)} entries' letters differ from the stored: {differ[:3]}"
        return None
    at = np.array([prow[k] for k in keys[fresh].tolist()], np.int64)
    lengths = np.zeros(len(keys), np.int64)
    lengths[fresh] = poffsets[at + 1] - poffsets[at]
    lengths[~fresh] = soffsets[row[~fresh] + 1] - soffsets[row[~fresh]]
    offsets = np.r_[0, np.cumsum(lengths)]
    flat = np.empty((sflat.shape[0], int(offsets[-1])), np.uint8)
    copy_rows(flat, offsets[:-1][~fresh], sflat, soffsets[row[~fresh]], lengths[~fresh])
    copy_rows(flat, offsets[:-1][fresh], pflat, poffsets[at], lengths[fresh])
    out = {"keys": keys, "names": np.array(entry_names)}
    out.update({k: v for k, v in part.items() if k in ("learned_sizes", "learned_partial")})
    for f, track in enumerate(tracks):
        out[f"{track}_len"] = lengths.copy()
        out[f"{track}_tok"] = flat[f]
    return out


SEGMENT_ROWS = ("start", "end")


def int8_rows(part: Path) -> tuple[np.ndarray, np.ndarray]:
    """A segment index's vectors as int8 and their scales: stored so, or made so from its float16 vectors."""
    emb = np.load(part / "emb.npy")
    if emb.dtype == np.int8:
        return emb, np.load(part / "emb-scale.npy")
    return index_layout.int8_vectors(emb)


def merge_segments(parts: list[Path], out: Path) -> list[str]:
    """One segment index at out from several over disjoint representative (an update's"""
    names = [np.load(p / "names.npy").tolist() for p in parts]
    merged = sorted(n for part in names for n in part)
    if len(set(merged)) != len(merged):
        raise SystemExit(f"the segment indexes {parts} share representatives")
    place = {n: i for i, n in enumerate(merged)}
    owner = np.concatenate([np.array([place[n] for n in part], np.int64)[np.load(p / "owner.npy")]
                            for p, part in zip(parts, names)])
    order = np.argsort(owner, kind="stable")
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "names.npy", np.array(merged))
    np.save(out / "owner.npy", owner[order].astype(np.int32))
    for name in SEGMENT_ROWS:
        rows = np.concatenate([np.load(p / f"{name}.npy") for p in parts])[order]
        np.save(out / f"{name}.npy", rows.astype(np.int32))
    vectors = [int8_rows(p) for p in parts]
    np.save(out / "emb.npy", np.concatenate([q for q, _ in vectors])[order])
    np.save(out / "emb-scale.npy", np.concatenate([s for _, s in vectors])[order])
    arrays = {f"{n}.npy" for n in ("names", "owner", "emb", "emb-scale", *SEGMENT_ROWS)} | {"build.json"}
    for p in parts:
        for f in sorted(p.iterdir()):
            # the search's key map (keys-<db>.npy) is made for the new database (index_caches)
            if f.name in arrays or f.name.startswith(("keys-", "pq-")) or f.name == "build.int8.json" or not f.is_file():
                continue
            if (out / f.name).is_file():
                if (out / f.name).read_bytes() != f.read_bytes():
                    raise SystemExit(f"{f} differs from the other segment index's: built with another model")
            else:
                (out / f.name).write_bytes(f.read_bytes())
    report = {"representatives": len(merged), "segments": len(owner),
              "parts": [json.loads((p / "build.json").read_text()) if (p / "build.json").is_file() else {"source": str(p)}
                        for p in parts]}
    (out / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    return merged


def read_table(path, columns: int, dtype) -> np.ndarray:
    """A tab-separated text file of numbers (an earlier index's clu.tsv, edges.tsv, sub level; a database's index)
    as rows of columns, parsed by numpy's C reader (np.fromfile's text mode is several times slower)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # an empty file
        return np.loadtxt(path, dtype=dtype, delimiter="\t", ndmin=2).reshape(-1, columns)


def key_map(old_names: dict[int, str], key_of: dict[str, int]) -> np.ndarray:
    """An earlier index's keys to this database's by name: new key = map[old key] (-1 where none)."""
    old = np.fromiter(old_names, np.int64, len(old_names))
    out = np.full(int(old.max(initial=-1)) + 1, -1, np.int64)
    out[old] = [key_of.get(n, -1) for n in old_names.values()]
    return out


def carried_sub_level(sub: np.ndarray, new_of: np.ndarray) -> dict[int, int]:
    """The sub-representative an update keeps"""
    return dict(zip(new_of[sub[:, 1]].tolist(), new_of[sub[:, 0]].tolist()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("db")
    parser.add_argument("out")
    parser.add_argument("library", help="the engine: its build's libsgseek.so")
    parser.add_argument("foldseek")
    parser.add_argument("weights", help="Progres's trained_model.pt (none: the model carries its vector head)")
    parser.add_argument("--segment-precision", choices=("fp32", "tf32", "bf16"), default="bf16",
                        help="segment inference (default bf16)")
    parser.add_argument("--segment-tokens", type=int, default=65536)
    parser.add_argument("--segment-format", choices=("auto", "pq64", "int8", "float"), default="auto",
                        help="storage: auto selects native PQ64 for a vector-head index, int8 for legacy Progres")
    parser.add_argument("--segments-from", help="build only segidx, using this existing tree's representative names")
    parser.add_argument("--graph-from", help="build only the graph, and its search cache, from this existing index's "
                        "clustering (see above)")
    parser.add_argument("--tokens-only", action="store_true", help="measure letters alone, saving their arrays for comparison")
    parser.add_argument("--segment-limit", type=int, help="deterministic name sample for capacity profiling only")
    parser.add_argument("--gpu-lock", help="a lock file held around the clustering's and the graph's GPU work, free between batches")
    parser.add_argument("--entrance-indexes", action="store_true", help="also persist the optional word entrance index")
    parser.add_argument("--batch", type=int, default=20000, help="the clustering's structures a batch")
    parser.add_argument("--word-kmax", type=int, help="the word hits' longest word, in the clustering "
                        "(scan_mates.default_kmax unless given: 5 joint letters)")
    parser.add_argument("--learned-letters", default=str(LEARNED_LETTERS),
                        help="the learned_letters.py model whose letters every stage uses; 'none' builds with 3Di and contact5d")
    parser.add_argument("--vector-model", help="a model carrying a vector head, independent of the letters; "
                        "use the same vector head when comparing different structural letters")
    for stage, what in (("scan", "the letter scan's letters and matrices"), ("cluster", "the clustering's words")):
        parser.add_argument(f"--{stage}-letters", choices=LETTER_SETS,
                            help=f"{what}: the learned letters (the default with them) or 3Di and contact5d")
    parser.add_argument("--word-alphabet", choices=("joint", "3di"), default="joint",
                        help="the clustering's word letters: joint 3Di x contact5d (default) or 3Di alone")
    parser.add_argument("--word-index", choices=scan_cluster.WORD_INDEXES, default="native",
                        help="the clustering's word index: the engine's (native, default) or torch's")
    parser.add_argument("--update", help="an earlier index over some of <db>'s entries, taken to all of them without a "
                        "rebuild (see above)")
    parser.add_argument("--join", choices=("tm", "words"), default="tm",
                        help="the clustering's join: tm (word-hit candidates checked by alignment) or words (no alignment, no graph edges)")
    parser.add_argument("--join-hits", type=int, default=2,
                        help="--join words: the least word hits in one band the first representative candidate needs to be joined")
    parser.add_argument("--refinement", choices=("grid", "soft"), default=scan_cluster.INDEX_REFINEMENT,
                        help="the build's superpositions (clustering, sub level): the search's soft refinement (default) "
                        "or sgseek's fragment grids (scan_cluster.REFINEMENT)")
    parser.add_argument("--candidates", type=int, default=10,
                        help="N_c: the candidate representatives each structure is superposed onto (the index-cost "
                        "sweep, Table S7)")
    parser.add_argument("--candidate-list", type=int, default=100,
                        help="the k-mer ranking's list the N_c candidates are taken from")
    parser.add_argument("--probe", help="the recall probe's structure keys (.npy): their k-mer ranks at their batch "
                        "and their superpositions onto every eligible representative")
    parser.add_argument("--probe-list", type=int, default=1000, help="the probe's k-mer list length")
    parser.add_argument("--probe-out", help="the probe's output (.npz)")
    parser.add_argument("--cluster-tm", type=float, default=0.5,
                        help="build-only minimum symmetric TM for joining a representative; >1 disables joining while retaining aligned graph edges")
    parser.add_argument("--batches", type=int,
                        help="replay: the clustering's first N batches alone, then stop (see above); not an index")
    parser.add_argument("--sclu-dir", help="write the cluster-search databases here and link them into <out> (see above)")
    parser.add_argument("--coarse-letters", choices=("3di", "learned"),
                        help="the coarse alignment's structure letters: the learned letters' track a with its matrix "
                        "and gaps 10 / 2 (the default with the learned letters) or 3Di (see above)")
    args = parser.parse_args(argv)
    if not np.isfinite(args.cluster_tm) or args.cluster_tm < 0:
        parser.error("--cluster-tm must be finite and nonnegative")
    args.learned_letters = None if args.learned_letters in (None, "", "none") else args.learned_letters
    # each stage's letters: the learned letters' unless it says 3di, 3Di and contact5d without them
    stages = ("scan_letters", "cluster_letters", "coarse_letters")
    # the coarse alignment reads the model's tracks where it carries them, its first factor where it can
    # (learned_letters.coarse_kind; coarse_reads: ll1n's form), else 3Di
    if args.learned_letters and not args.coarse_letters:
        from algorithms.sgseek.index import learned_letters
        args.coarse_letters = learned_letters.coarse_kind(args.learned_letters)
    for stage in stages:
        setattr(args, stage, getattr(args, stage) or ("learned" if args.learned_letters else "3di"))
    # the sets computed; a 3Di coarse alignment reads the database's own 3Di, its tracks are the learned set's
    letter_sets = sorted({"learned" if getattr(args, stage) == "tracks" else getattr(args, stage) for stage in stages
                          if stage != "coarse_letters" or args.coarse_letters != "3di"})
    if "learned" in letter_sets and not args.learned_letters:
        parser.error("a stage's learned letters need their model: not with --learned-letters none")
    args.learned_letters = args.learned_letters if "learned" in letter_sets else None
    word_hits = WORD_HITS if args.word_kmax is None else f"{WORD_HITS}:kmax{args.word_kmax}"
    word_hits += ":3di" if args.word_alphabet == "3di" else ""
    if args.learned_letters and args.word_alphabet != "joint":
        parser.error("the learned letters (the default) build with their own joint words: "
                     "--learned-letters none for 3Di and contact5d")
    if args.update and (args.segments_from or args.graph_from or args.tokens_only or args.batches is not None
                        or args.join != "tm"):
        parser.error("--update makes a whole index by the structural alignment join: not with an isolated stage, a replay or "
                     "--join words")
    cluster_hits = word_hits + (":learned" if args.cluster_letters == "learned" else "")
    if sum(bool(x) for x in (args.segments_from, args.graph_from, args.tokens_only)) > 1:
        parser.error("choose only one isolated build stage")
    if args.segment_tokens <= 0 or (args.segment_limit is not None and args.segment_limit <= 0):
        parser.error("segment tokens and limit must be positive")
    # the segment index's vectors: the model's vector head where it carries one (no Progres read), else Progres's
    vector_model = None
    if args.learned_letters or args.vector_model:
        from algorithms.sgseek.index import learned_letters
        candidate = args.vector_model or args.learned_letters
        if learned_letters.carries_vector_head(candidate):
            vector_model = candidate
        elif args.vector_model:
            parser.error("--vector-model must carry a vector head")
    if not vector_model and args.weights in ("", "none"):
        parser.error("the segment index needs Progres's weights unless the model carries a vector head")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sclu_dir = Path(args.sclu_dir).absolute() if args.sclu_dir else out
    sclu_dir.mkdir(parents=True, exist_ok=True)
    sclu = str(sclu_dir / f"{out.name}-sclu")  # named by the index, so two indexes in one run-id name different rows
    step = Steps()

    def segments(names, where="segidx"):
        from algorithms.sgseek import segment_index
        return segment_index.build(argparse.Namespace(
            db=args.db, out=str(out / where), min_domain=40, max_depth=0, weights=args.weights,
            precision=args.segment_precision, tokens=args.segment_tokens, vector_model=vector_model,
            library=args.library), names)

    def segment_storage():
        if args.segment_format != "float":
            index_layout.vectors_step(out, False)
        # Derived codes from an earlier build must never survive newly built or merged vector rows.
        for name in (*index_layout.PQ_FILES, "build.int8.json"):
            (out / "segidx" / name).unlink(missing_ok=True)
        if args.segment_format == "pq64" or (args.segment_format == "auto" and vector_model):
            free_device()
            index_layout.pq64_step(out)

    if args.segments_from:
        names = np.load(Path(args.segments_from) / "clu/reps/names.npy").astype(str)
        if args.segment_limit:
            names = np.random.default_rng(0).choice(names, min(len(names), args.segment_limit), replace=False)
        step("segment index")
        segment_names = segments(names.tolist())
        segment_storage()
        # the search's map from these segments to the source index's padded database (index_caches.make's segidx keys)
        source = Path(args.segments_from)
        target = str(source / f"{source.name}-sclu-gpu")
        keys = index_caches.keys_of(target)
        if missing := [n for n in segment_names if n not in keys][:3]:
            raise SystemExit(f"{target} lacks the segment index's representatives: {missing}")
        np.save(out / "segidx" / f"keys-{Path(target).name}.npy", np.array([keys[n] for n in segment_names], np.int64))
        step(None)
        return 0
    if args.segment_limit:
        parser.error("--segment-limit requires --segments-from")

    if args.graph_from:
        step("graph inputs (outside the graph stage)")
        index = Path(args.graph_from)
        clu = index / "clu"
        hierarchy = {"clu": np.fromfile(clu / "clu.tsv", dtype=np.int64, sep=" ").reshape(-1, 2),
                     "names": ae.read_lookup(str(clu / "db.lookup")),
                     "edges": scan_cluster.read_edges(scan_cluster.edges_of(clu))}
        step("graph")
        graph = graph_stage(hierarchy, out, gpu_lock=args.gpu_lock)
        step("search cache")
        index_caches.graph_cache(out / "graph.beam", str(index / f"{index.name}-sclu-gpu"), graph)
        step(None)
        return 0

    earlier = Path(args.update) if args.update else None
    if earlier:
        # an update: the earlier index's entries must all be in the database, under any keys
        db_lookup = ae.read_lookup(args.db + ".lookup")
        earlier_names = ae.read_lookup(str(earlier / "clu" / "db.lookup"))
        key_of = {n: k for k, n in db_lookup.items()}
        if missing := [n for n in earlier_names.values() if n not in key_of][:3]:
            raise SystemExit(f"{args.db} lacks entries of the earlier index {earlier}: {missing}")
        began = time.perf_counter()

    # the database clustering and the sub level are built over, and the coarse alignment's extra options or tracks
    db, coarse_args, coarse_tracks = args.db, [], None
    step("tokens")
    # every structure's letters of each set a stage reads, one dict; the report per set when there are two
    letters, token_report = {}, {}
    if earlier and letter_sets == ["learned"] and args.coarse_letters == "tracks":
        # an update: the earlier entries' letters as it keeps them, the new entries' computed
        letters = carried_letters(args.db, earlier, args.learned_letters, args.library, token_report, db_lookup) or {}
    elif earlier:
        token_report["computed_all"] = "the earlier index's letters are kept on the tracks path only"
    # the segment index's vectors from the letters' pass of the encoder when one model gives both (every entry's
    # segments; the representatives' taken at the segment index step)
    one_pass = bool(vector_model and args.learned_letters and not earlier and not args.tokens_only and args.batches is None
                    and Path(vector_model).resolve() == Path(args.learned_letters).resolve())
    for letter_set in letter_sets if not letters else ():
        report = token_report.setdefault(letter_set, {}) if len(letter_sets) > 1 else token_report
        learned = letter_set == "learned"
        part = gpu_scan.tokens(args.db, ALPHABETS[letter_set], device="cuda", prefetch=True, fused=True, stats=report,
                               learned=args.learned_letters if learned else None,
                               library=args.library,
                               vectors=dict(min_domain=40, max_depth=0, spill=out / "segment-vectors.partial")
                               if one_pass and learned else None)
        if letters and not np.array_equal(letters["keys"], part["keys"]):
            raise SystemExit("the two letter sets list the structures in different orders")
        letters.update(part)
        del part  # letters holds the arrays alone (the tracks path swaps them for views of one stacked array)
    passed = letters.pop("segments", None)
    entry_names = np.asarray(letters["names"]).astype(str) if passed else None
    if passed:
        token_report["segment_vectors"] = f"{len(passed['entry'])} segments' vectors from this pass of the encoder"
    (out / "tokens-build.json").write_text(json.dumps(token_report, indent=2) + "\n")
    print(json.dumps(token_report), flush=True)
    free_device()
    if args.tokens_only:
        step("save token arrays (outside the token stage)")
        gpu_scan.pack_arrays(letters, out / "tokens")
        step(None)
        return 0

    # the names as bytes for the rest of the build, a quarter of numpy's str (ASCII only; the representatives' come
    # back as str, scan_cluster.subset)
    try:
        letters["names"] = np.asarray(letters["names"]).astype(np.bytes_)
    except UnicodeEncodeError:
        pass

    if args.coarse_letters == "learned":
        # the database copy with learned_a in _ss, which the following steps build over
        from algorithms.sgseek import coarse_letters
        step("coarse letters")
        db, coarse = coarse_letters.build(args.db, out, letters, args.learned_letters)
        coarse_args = coarse_letters.foldseek_args(out, coarse)
        print(json.dumps(coarse), flush=True)
    elif args.coarse_letters == "tracks":
        # every structure's letters with the model's matrices and gaps, for the sessions over the database
        from algorithms.sgseek import coarse_letters
        step("coarse tracks")
        coarse = coarse_letters.tracks_build(out, args.learned_letters)
        keys, offsets, flat = coarse_letters.track_letters(letters)
        # the stacked tracks in a scratch file, mapped for the rest of the build (pages the system can reclaim, not
        # the build's own memory); the letters dict reads them instead of holding its own copies
        np.save(LETTERS_SCRATCH(out), flat)
        flat = np.load(LETTERS_SCRATCH(out), mmap_mode="r")
        for f, t in enumerate(sorted(k[:-4] for k in letters if k.endswith("_tok") and k.startswith("learned_"))):
            if np.asarray(letters[f"{t}_tok"]).dtype == flat.dtype:
                letters[f"{t}_tok"] = flat[f]
        coarse_tracks = {"keys": keys, "offsets": offsets, "letters": flat,
                         **coarse_letters.session_tracks(out, coarse)}
        coarse_names = np.asarray(letters["names"])
        print(json.dumps(coarse), flush=True)

    step("hierarchy")
    extend = None
    if earlier:
        # the earlier index's hierarchy, read as an input: its rows, its names by key and its edges
        clu = earlier / "clu"
        extend = {"clu": read_table(clu / "clu.tsv", 2, np.int64), "names": earlier_names, "source": str(clu),
                  "edges": scan_cluster.read_edges(scan_cluster.edges_of(clu))}
    replay = args.batches is not None
    profiler(replay, "Start")
    summary, hierarchy = scan_cluster.build_hierarchy(argparse.Namespace(
        db=db, work=str(out / "clu"), out=None if replay else sclu, library=args.library, foldseek=args.foldseek,
        coarse_args=coarse_args, coarse_tracks=coarse_tracks,
        tracks=",".join(f"{a}:1" for a in tracks_of(letters, args.cluster_letters)), batch=args.batch, list=args.candidate_list, k=args.candidates,
        tm=args.cluster_tm, refinement=args.refinement,
        threads=30, word_hits=cluster_hits,
        gpu_lock=args.gpu_lock, edges=str(out / "clu" / "edges.npy"), join=args.join, join_hits=args.join_hits,
        batches=args.batches, word_index=args.word_index, probe=args.probe, probe_list=args.probe_list,
        probe_out=args.probe_out), letters, extend)
    profiler(replay, "Stop")
    del letters
    if replay:
        print(f"-- replay: {len(summary['batches'])} batches, {summary['entries']} structures, "
              f"{summary['representatives']} representatives", flush=True)
        step(None)
        LETTERS_SCRATCH(out).unlink(missing_ok=True)
        print(f"== done {datetime.now().astimezone().isoformat(timespec='seconds')}", flush=True)
        return 0
    free_device()
    # the letter scan's letters on disk, with the matrices and encoder the search needs for learned letters or a
    # learned coarse alignment
    scan_arrays = letters_of(hierarchy["reps"], args.scan_letters)
    if coarse_tracks and args.scan_letters == "learned" and not args.entrance_indexes:
        scan_arrays = {k: v for k, v in scan_arrays.items() if not k.endswith(("_tok", "_len"))}
    reps = gpu_scan.pack_arrays(scan_arrays, out / "clu" / "reps")
    # the representatives' letters are on disk; the stages after read their names alone
    reps = {"names": reps["names"]}
    del scan_arrays, hierarchy["reps"]
    if {"learned", "tracks"} & {args.scan_letters, args.coarse_letters}:
        from algorithms.sgseek.index import learned_letters
        learned_letters.write_matrices(args.learned_letters, out / "clu" / "reps")
    if coarse_tracks:
        # every entry's letters keyed to the database the search opens (its padded cluster-search copy)
        from algorithms.sgseek import coarse_letters
        print("-- coarse target letters: " + json.dumps(coarse_letters.targets_build(
            out, sclu + "-gpu", coarse_names, (coarse_tracks["keys"], coarse_tracks["offsets"],
                                               coarse_tracks["letters"]))), flush=True)
    print(f"-- {summary['representatives']} representatives of {summary['entries']}", flush=True)

    if args.sclu_dir:
        for path in sorted(sclu_dir.glob(f"{out.name}-sclu*")):
            afdb_cluster_db.link(path, out / path.name)

    step("graph")
    # the clustering's aligned edges at TM >= 0.3
    graph = graph_stage(hierarchy, out, gpu_lock=args.gpu_lock)

    step("segment index")
    rep_names = np.asarray(reps["names"]).astype(str).tolist()
    if earlier:
        # an update: the new representative's built alone and merged with the earlier index's (each representative's
        # rows are its own)
        old_reps = {extend["names"][r] for r in np.unique(extend["clu"][:, 0]).tolist()}
        fresh = [n for n in rep_names if n not in old_reps]
        parts = [earlier / "segidx"]
        if fresh:
            segments(fresh, "segidx-new")
            parts.append(out / "segidx-new")
        segment_names = merge_segments(parts, out / "segidx")
        if fresh:
            import shutil
            shutil.rmtree(out / "segidx-new")
    elif passed:
        from algorithms.sgseek import segment_index
        segment_names = segment_index.from_pass(out / "segidx", vector_model, entry_names, passed, rep_names)
        passed["spill"].remove()
        del passed, entry_names
    else:
        segment_names = segments(rep_names)
    segment_storage()

    step("search caches")
    # the representative's keys in the padded database the search opens: the letter scan's map, the segment search's,
    # the graph as sgseek walks it (the search makes none)
    index_caches.make(out, np.asarray(reps["names"]).astype(str).tolist(), segment_names, graph)
    free_device()
    if args.entrance_indexes:
        from algorithms.sgseek.entry_index import build_words
        step("word entrance index")
        build_words(out / "clu/reps", out / "clu/reps/words")
        free_device()

    step("sub level")
    # the clustering's members re-clustered at sub_cluster.TAU (the search's default level), over the build's
    # database, whose keys are clu.tsv's
    carried = None
    if earlier:
        # an update: the earlier index's sub level, every earlier entry's kept
        carried = carried_sub_level(read_table(earlier / "clu" / f"sub{float(sub_cluster.TAU)!r}.tsv", 2, np.int64),
                                    key_map(earlier_names, key_of))
    stats = sub_cluster.level(out / "clu", hierarchy["clu"], hierarchy["names"],
                              sub_cluster.join_tm(hierarchy["clu"], hierarchy["edges"]), db, args.library,
                              gpu_lock=args.gpu_lock, coarse_args=coarse_args, coarse_tracks=coarse_tracks,
                              carried=carried, refinement=args.refinement)
    print(f"-- {stats['sub_representatives']} sub-representatives of {stats['members']} members, {stats['pairs']} structural alignments", flush=True)
    step("graded edges")
    # the ranking's edge table (sgseek --rank-graded), from the verified edges
    graded = graded_edges.write(out)
    print(f"-- graded edges: {graded['directed_edges']} directed over {graded['nodes']} nodes", flush=True)
    step(None)
    if earlier:
        carried_edges = summary["extend"].get("edges_carried", 0)
        update = {"source": str(earlier), "database": args.db, "wall_seconds": round(time.perf_counter() - began, 1),
                  "seconds": step.seconds,
                  "structures": {"carried": summary["extend"]["kept"], "new": summary["extend"]["inserted"]},
                  "representatives": {"carried": len(old_reps), "new": len(fresh)},
                  "forward": {"pairs": summary["pairs_verified"], "seconds": round(summary["verify_seconds"], 1)},
                  "backward": summary.get("backward"),
                  "edges": {"carried": carried_edges, "added": summary["edges"] - carried_edges},
                  "letters": token_report,
                  "segments": {"representatives": len(segment_names), "built": len(fresh)},
                  "sub_level": {k: stats[k] for k in ("carried_clusters", "appended_clusters", "made_clusters",
                                                      "pairs")}}
        (out / "update.json").write_text(json.dumps(update, indent=1) + "\n")
        print(json.dumps({k: v for k, v in update.items() if k != "letters"}), flush=True)
    LETTERS_SCRATCH(out).unlink(missing_ok=True)
    print(f"== done {datetime.now().astimezone().isoformat(timespec='seconds')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
