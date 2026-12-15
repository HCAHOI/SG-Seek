"""The paper's measurement grid (configs/grid.toml): every method at every setting on every dataset.

    python -m benchmark grid run [--methods M ...] [--datasets D ...] [--settings S ...] [--threads N] [--gpu G] [--no-wait]
                                 [--min-free-gb GB]
    python -m benchmark grid evaluate [...]
    python -m benchmark grid report
    python -m benchmark grid prebuild [--methods M ...] [--datasets D ...] [--threads N] [--gpu G]

run: the target builds a method needs (timed), then each cell as one timed `benchmark run` (benchmark.timing), its
search time read from preparation + process in the run's batch.json. A cell past the limit (build included) is OOT.
A method with profile = true is first projected from its first 5 % of queries, walking its settings from the slowest. A
setting that fits lets every cheaper one run. evaluate: each finished cell's accuracy (homology: mean per-query
F_max, from the dataset's evaluator, for SG-Seek at full precision by benchmark.fmax; geometry: summed qTM on PDB20, P@10 on AFDB590k (qTM >= 0.5 among each query's first ten hits)). report: one
summary.json of every cell, the builds and the standard settings. Outputs under {paths.grid}; runs in results/.
prebuild: the target builds of the `prebuilt` cells (configs/grid.toml), untimed, into the files prebuilt_paths names;
run skips such a cell while its build is missing.
"""
from __future__ import annotations

import argparse
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from benchmark.config import ROOT, load_config, path
from benchmark.timing import Timing, grid_search_seconds, read, save, search_seconds

GEOMETRY = ("pdb20", "afdb590k-top1000", "homstrad")
PROGRES = "trained_models/v_0_2_0/trained_model.pt"
MIN_FREE_GB = None   # grid run --min-free-gb: each cell's `benchmark run --min-free-gb` (none: configs/benchmark.toml's)


def config():
    return load_config(ROOT / "configs/grid.toml")


def out():
    return path("grid")


def manifest(dataset):
    from datasets import manifest as m
    return m.read(dataset)


def cells(cfg, methods=None, datasets=None, settings=None):
    """(key, dataset, setting) in the grid's order: datasets small to large, then methods, settings cheapest first."""
    for ds in cfg["datasets"]:
        if datasets and ds not in datasets:
            continue
        for key, m in cfg["methods"].items():
            if methods and key not in methods:
                continue
            if ds not in m.get("datasets", cfg["datasets"]):
                continue
            for s in m["settings"]:
                if str(s) in m.get("only", {}) and ds not in m["only"][str(s)]:
                    continue
                if settings and str(s) not in settings:
                    continue
                yield key, ds, s
    for ds, table in cfg.get("alignment", {}).items():   # alignment benchmarks: each listed method once
        if datasets and ds not in datasets:
            continue
        for key, cell in table.items():
            if (methods and key not in methods) or (settings and str(cell["setting"]) not in settings):
                continue
            yield key, ds, cell["setting"]


def run_id(key, ds, setting):
    return f"{key}-{ds}-{setting}"


# ---------------------------------------------------------------- targets

def foldseek_db(ds):
    target = Path(manifest(ds)["target_dir"])
    if Path(str(target) + ".dbtype").exists():
        return target
    return out() / "indexes" / ds / "fs-flat/targets"   # built from the structure files (build "fs-flat")


def structures(ds):
    """The dataset's structure files for tools that read coordinates (manifest structure_dir; None when it has none)."""
    meta = manifest(ds)
    d = meta.get("structure_dir")
    if not d and ds == "ted-g3d-5m":   # source-built manifests may omit the generator's shard directory
        shards = Path(meta["target_dir"]).parent.parent / "target-preparation"
        if any(shards.glob("domains-*.tar")):
            return shards
    return Path(d) if d else None


def structure_files(ds):
    """Unpacked structure files, for the tools that read one file per structure (GTalign, Reseek, TM-align, Dali). TED-G3D
    stores its targets as tar archives (structures/domains-*.tar, which Foldseek's createdb reads directly); these are
    unpacked once, untimed, into {paths.grid}/indexes/<dataset>/structure-files, as the paper's runs read unpacked
    files."""
    d = structures(ds)
    if d is None or not any(d.glob("*.tar")):
        return d
    o = out() / "indexes" / ds / "structure-files"
    done = o.with_name(o.name + ".done")
    if not done.exists():
        tmp = o.with_name(o.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for t in sorted(d.glob("*.tar")):
            subprocess.run(["tar", "-xf", str(t), "-C", str(tmp)], check=True)
        shutil.rmtree(o, ignore_errors=True)
        tmp.rename(o)
        with os.scandir(o) as entries:
            done.write_text(f"{sum(1 for _ in entries)} files from {d}\n")
    return o


def target(m, ds):
    kind = m.get("target")
    if kind == "foldseek":
        return foldseek_db(ds)
    if kind == "structures":
        return structure_files(ds)
    if kind == "fs-cluster":
        return out() / "indexes" / ds / "fs-cluster/search"
    if kind == "ssalign":
        from algorithms.ssalign.inputs import target_dir
        return target_dir(ds)
    raise ValueError(f"unknown target kind {kind}")


# ---------------------------------------------------------------- SG-Seek and its variants

def sgseek_args(ds, variant, budget):
    """(target, options) of SG-Seek's default configuration on the dataset's index, or of one ablation."""
    from algorithms.sgseek.index import variants
    index = load_config(ROOT / "configs/indexes.toml")[ds]
    tgt, reps, graph, seg = index["target"], index["scan_targets"], index["graph"], index["entry_index"]
    walk = f"{index['budget']}:{index['width']}"
    extra, bypass, entrance = [], True, "segment-search"
    if variant in ("singleton", "3di", "grid") or variant.startswith("nc"):
        other = variants.out_dir(ds, variant)
        tgt, reps, graph, seg = str(other / f"{other.name}-sclu"), f"{other}/clu/reps", f"{other}/graph.npz", f"{other}/segidx"
        if variant == "3di":
            extra.append("--letter-scan-tracks=3di:1")
        if variant == "grid":
            extra.append("--soft-refinement=0")   # the search's refinements on the fragment grids too
    elif variant == "no-graph":
        graph = str(variants.out_dir(ds, "empty") / "graph.npz")
    elif variant == "letters":
        seg, entrance = None, "letter-scan"
    elif variant == "progres":
        seg = str(variants.out_dir(ds, "progres") / "segidx")
        extra.append(f"--segment-weights={path('progres') / PROGRES}")
    elif variant == "no-bypass":
        bypass = False
    elif variant == "key":
        extra += ["--ranking=key", "--rank-key-c=0"]
    elif variant != "full":
        raise ValueError(f"unknown SG-Seek variant {variant}")
    opts = [f"--rep-letters={reps}", f"--entrance-size={budget}", f"--graph-walk={graph}:{walk}"]
    opts += [f"--segment-index={seg}"] if seg else []
    opts += [f"--entrance-source={entrance}"]
    if bypass:
        # the scan's token directory, made once outside the timed search, among the dataset's target builds (never
        # beside the dataset's own database)
        db = manifest(ds)["target_dir"]
        opts += [f"--sequence-bypass-target={out() / 'indexes' / ds / 'targets-aa-tok'}",
                 f"--sequence-bypass-geometry-target={db}",
                 "--sequence-bypass-prefilter=scan"]
    opts += ["--qtm-ranked-alignments"] if ds in GEOMETRY else []
    return tgt, opts + extra


# ---------------------------------------------------------------- commands

def ssalign_env(ds):
    s = path("ssalign")
    base = out() / "indexes" / ds / "ssalign/models/SSAlignDB/SCOPe40"
    return {"SSALIGN_PYTHON": str(s / "env/bin/python"), "SSALIGN_UPSTREAM": str(s / "upstream"),
            "SSALIGN_MODEL": str(s / "model/SaProt_650M_AF2.pt"), "SSALIGN_FOLDSEEK": str(path("foldseek")),
            "SSALIGN_INDEX": str(base / "SCOPe40_IndexFlatIP_512_faiss.index"), "SSALIGN_ID_SEQS": str(base / "ids-seqs.npz"),
            "SSALIGN_WHITENING_MU": str(base / "mu.npy"), "SSALIGN_WHITENING_W": str(base / "W.npy"),
            "PATH": str(s / "env/bin") + ":" + os.environ["PATH"]}


def prebuilt_paths(key, ds):
    """The files a prebuilt target build of the method must have under {paths.grid}/indexes/<dataset>."""
    d = out() / "indexes" / ds
    if key == "ssalign":
        base = d / "ssalign/models/SSAlignDB/SCOPe40"
        return [base / "SCOPe40_IndexFlatIP_512_faiss.index", base / "ids-seqs.npz", base / "mu.npy", base / "W.npy"]
    if key == "plmsearch":
        return [d / "plmsearch/embedding.pkl", d / "plmsearch/pfam_result.json"]
    if key == "tmvec":
        return [d / "tmvec/vectors.npy", d / "tmvec/ids.npy", d / f"tmvec-inputs/{ds}-targets/ids.npy",
                d / f"tmvec-inputs/{ds}-queries/ids.npy"]
    raise ValueError(f"no prebuilt target build for {key}")


def search_argv(cfg, key, ds, setting, threads, queries_first=None):
    """(argv, env, warm paths) of one cell's `benchmark run`."""
    m = cfg["methods"][key]
    rid = run_id(key, ds, setting) + (f"-profile{queries_first}" if queries_first else "")
    python, env = sys.executable, None
    warm_target = None
    if "variant" in m:
        algorithm = "sgseek"
        tgt, opts = sgseek_args(ds, m["variant"], setting)
        opts += list(m.get("args", []))
    else:
        algorithm = m.get("geometry", m["algorithm"]) if ds in GEOMETRY else m["algorithm"]
        # Reseek's 5M search reads the BCB; the Foldseek database supplies the target count.
        tgt = foldseek_db(ds) if key == "reseek" and ds == "ted-g3d-5m" else target(m, ds)
        opts = list(m.get("args", []))
        if "option" in m:
            option = m["option"] if isinstance(m["option"], list) else [m["option"]]
            opts += [o.format(setting=setting) for o in option]
        if key == "ssalign":
            opts.append(f"--max-target={max(int(setting), 1000)}")
            if ds in m.get("prebuilt", []):   # no copies of the structure files: the target names the database's
                tgt = foldseek_db(ds)         # entries, and the search reads the prebuilt index
            python, env = str(path("ssalign") / "harness/bin/python"), ssalign_env(ds)
        if key == "gtalign":
            speed, score = str(setting).split("-")
            opts += [f"--speed={speed[1:]}", f"--pre-score=0.{score[2:]}", "-c", str(out() / "indexes" / ds / "gtalign-cache")]
        if key == "reseek":
            database = out() / "indexes" / ds / "reseek/targets.bcb"
            opts.append(f"--db={database}")
            tgt = tgt or foldseek_db(ds)   # --target names the database structures
            if ds == "ted-g3d-5m":
                warm_target = database
        if key == "tmvec":
            packs = out() / "indexes" / ds / "tmvec-inputs"
            # no --query-cache: each cell encodes its queries in its own run directory, within the search time
            opts += [f"--target-pack={packs / (ds + '-targets')}", f"--query-pack={packs / (ds + '-queries')}",
                     f"--database={out() / 'indexes' / ds / 'tmvec'}"]
        if key == "plmsearch" and (out() / "indexes" / ds / "plmsearch" / "embedding.pkl").exists():
            opts.append(f"--index={out() / 'indexes' / ds / 'plmsearch'}")   # a prebuilt target index
        if key == "dali-hier":
            env = {"PATH": str(path("blast_env")) + ":" + os.environ["PATH"]}
    opts += cfg.get("alignment", {}).get(ds, {}).get(key, {}).get("args", [])
    argv = [python, "-m", "benchmark", "run", "--dataset", ds, "--algorithm", algorithm, "--run-id", rid,
            "--cpu-threads", str(threads), "--timeout", str(cfg["limit_seconds"] + 600), "--target", str(tgt)]
    if ds in GEOMETRY:
        argv.append("--no-eval")   # geometry evaluation is untimed work: `grid evaluate`
        argv += ["--max-hits-per-query", str(cfg["hits_per_query"][ds])]
    if queries_first:
        argv += ["--queries-first", str(queries_first)]
    if MIN_FREE_GB is not None:
        argv += ["--min-free-gb", str(MIN_FREE_GB)]
    argv += ["--arg=" + o for o in opts]
    return rid, argv, env, [manifest(ds)["query_dir"], str(warm_target or tgt)]


def bash(*steps):
    """One argv running the steps (argv lists) one after the other, stopping at the first that fails."""
    return ["bash", "-c", " && ".join(shlex.join(map(str, s)) for s in steps)]


def build_argv(name, ds, threads):
    """(output, argv, env) of a target build (timed separately from the searches)."""
    d = out() / "indexes" / ds
    fs, n = str(path("foldseek")), str(threads)
    if name == "fs-flat":
        o = d / "fs-flat"
        return o, bash(["mkdir", "-p", o], [fs, "createdb", structures(ds), o / "targets", "--threads", n],
                       [fs, "makepaddedseqdb", o / "targets", o / "targets-gpu", "--threads", n]), None
    if name == "fs-cluster":
        o, db = d / "fs-cluster", foldseek_db(ds)
        return o, bash(["mkdir", "-p", o],
                       [fs, "cluster", db, o / "clusters", o / "tmp-cluster", "-c", "0.9", "--threads", n, "--remove-tmp-files", "0"],
                       [fs, "createclusearchdb", db, o / "clusters", o / "search", "--threads", n],
                       [fs, "makepaddedseqdb", o / "search", str(o / "search") + "-gpu", "--cluster-search", "1", "--threads", n],
                       ["rm", "-rf", o / "tmp-cluster"]), None
    if name == "reseek":
        o, rs = d / "reseek", path("reseek")
        coords = structure_files(ds)
        if ds == "ted-g3d-5m":
            if coords is None or not coords.is_dir():
                raise FileNotFoundError("TED-G3D 5M Reseek needs the domain PDB shards in the dataset's structure_dir")
            n = "64"
        if coords is None:   # fallback for other datasets supplied only as a Foldseek database
            cal = [o / "targets.cal", o / "targets.fa", o / "targets.3di"]
            return o, bash(["mkdir", "-p", o],
                           [rs, "-convert_foldseekdb", foldseek_db(ds), "-cal", cal[0], "-fasta", cal[1], "-3di", cal[2],
                            "-log", o / "convert_foldseekdb.log"],
                           [rs, "-convert", cal[0], "-bcb", o / "targets.bcb", "-nochainchar", "-threads", n,
                            "-log", o / "convert.log"], ["rm", "-f", *cal]), None
        return o, bash(["mkdir", "-p", o], [rs, "-convert", coords, "-bcb", o / "targets.bcb",
                                            "-nochainchar", "-threads", n, "-log", o / "convert.log"]), None
    if name == "ssalign":
        from algorithms.ssalign.inputs import target_dir
        o = d / "ssalign"
        reuse = ("SSALIGN_INDEX", "SSALIGN_ID_SEQS", "SSALIGN_WHITENING_MU", "SSALIGN_WHITENING_W")   # the searches'
        env = {**{k: v for k, v in ssalign_env(ds).items() if k not in reuse}, "PYTHONPATH": str(ROOT / "src")}
        return o, [env["SSALIGN_PYTHON"], str(ROOT / "src/algorithms/ssalign/run.py"), "--index-only", "--targets",
                   str(target_dir(ds)), "--out-dir", str(o), "--prefilter-threshold", "0.3", "--prefilter-target", "2000",
                   "--max-target", "1000", "--dim", "512", "--n-proc", n, "--batch-size", "20", "--cuda-device",
                   "cuda:0", "--batch-residues", "8192"], env
    if name == "gtalign-cache":
        o = d / "gtalign-cache"
        alg = "gtalign-fn-geometry" if ds in GEOMETRY else "gtalign-fn-homology"
        return o, bash(["mkdir", "-p", o], [sys.executable, "-m", "benchmark", "run", "--dataset", ds, "--algorithm", alg,
                                            "--run-id", f"build-{ds}-gtalign-cache", "--cpu-threads", n, "--target",
                                            structure_files(ds), "--queries-first", "1", "--arg=--speed=9",
                                            "--arg=--pre-score=0.3", "--arg=-c", f"--arg={o}"]), None
    if name == "tmvec-inputs":
        o = d / "tmvec-inputs"
        return o, [sys.executable, "-m", "algorithms.tmvec.inputs", ds, str(o)], None
    raise ValueError(f"unknown build {name}")


# ---------------------------------------------------------------- prebuilt target builds

PART = 50000   # targets per part of a prebuilt build: each part one resumable step, as the paper's shards
SSALIGN_SUFFIX = {"afdb590k-top1000": ".cif"}   # the file suffix of the target names in SSAlign's index
SSALIGN_WHITENING = {"ted-g3d": "upstream"}     # the paper's TED-G3D 1M index; the others batched (run.py --whitening)
INDEX_KEYS = ("SSALIGN_INDEX", "SSALIGN_ID_SEQS", "SSALIGN_WHITENING_MU", "SSALIGN_WHITENING_W")


def prebuild_steps(key, ds, threads):
    """[(done, argv, env)]: the steps of a prebuilt target build into its prebuilt_paths, a step skipped when every
    path of its done list exists. The paper ran them in parts on more than one machine (untimed); here they run one
    after the other on this one, with the same parameters. A last step moves the result into place and removes the
    parts."""
    d, n = out() / "indexes" / ds, manifest(ds)["target_count"]
    parts, src = -(-n // PART), {"PYTHONPATH": str(ROOT / "src")}
    if key == "ssalign":   # SaProt inputs from the Foldseek database, their embeddings, then whitening and index
        w, tmp, final = d / "ssalign-parts", d / "ssalign.tmp", d / "ssalign"
        env = {**{k: v for k, v in ssalign_env(ds).items() if k not in INDEX_KEYS}, **src}
        py, run = env["SSALIGN_PYTHON"], ROOT / "src/algorithms/ssalign/run.py"
        names = structures(ds) or foldseek_db(ds).parent   # only the file names reach the index
        steps = [([w / f"pairs-{parts - 1:02d}.jsonl"],
                  [sys.executable, "-m", "algorithms.ssalign.inputs", "pairs", foldseek_db(ds), names, w,
                   "--suffix", SSALIGN_SUFFIX.get(ds, ".pdb"), "--shards", parts], src)]
        steps += [([w / f"emb-{k:02d}/vectors.txt"],
                   [py, run, "--embed-only", "--sequences", w / f"pairs-{k:02d}.jsonl", "--out-dir", w / f"emb-{k:02d}",
                    "--n-proc", 8, "--batch-size", 20, "--batch-residues", 8192, "--cuda-device", "cuda:0"], env)
                  for k in range(parts)]
        vectors = [x for k in range(parts) for x in ("--vectors", w / f"emb-{k:02d}/vectors.txt")]
        merge = [py, run, "--index-only", *vectors, "--out-dir", tmp, "--dim", 512, "--n-proc", 8,
                 "--whitening", SSALIGN_WHITENING.get(ds, "batched")]
        return steps + [(prebuilt_paths(key, ds), bash(["rm", "-rf", tmp], merge, ["rm", "-rf", final],
                                                         ["mv", tmp, final], ["rm", "-rf", w]), env)]
    if key == "tmvec":   # the packs, the target encodings in parts (run.py encode), merged in the pack's order
        w, inputs, final = d / "tmvec-parts", d / "tmvec-inputs", d / "tmvec"
        py, run = path("tmvec") / "env/bin/python", ROOT / "src/algorithms/tmvec/run.py"
        pack = inputs / f"{ds}-targets"
        steps = [(prebuilt_paths(key, ds)[2:],
                  bash(["rm", "-rf", f"{inputs}.tmp"], [sys.executable, "-m", "algorithms.tmvec.inputs", ds, f"{inputs}.tmp"],
                       ["rm", "-rf", inputs], ["mv", f"{inputs}.tmp", inputs]), src)]
        steps += [([w / f"shard-{k:03d}/encoding.json"],
                   [py, run, "encode", "--pack", pack, "--out", w / f"shard-{k:03d}", "--assets", path("tmvec") / "models",
                    "--positions", f"{k * PART}:{min((k + 1) * PART, n)}", "--threads", threads,
                    "--batch-residues", 16384], src)
                  for k in range(parts)]
        shards = [w / f"shard-{k:03d}" for k in range(parts)]
        return steps + [(prebuilt_paths(key, ds)[:2],
                         bash(["rm", "-rf", f"{final}.tmp"], [py, run, "merge", "--pack", pack, "--out", f"{final}.tmp", *shards],
                              ["rm", "-rf", final], ["mv", f"{final}.tmp", final], ["rm", "-rf", w]), src)]
    if key == "plmsearch":   # ESM-1b embeddings and PfamScan (run.py build)
        p, tmp, final = path("plmsearch"), d / "plmsearch.tmp", d / "plmsearch"
        build = [sys.executable, "-m", "algorithms.plmsearch.run", "build", "--targets", foldseek_db(ds), "--out", tmp,
                 "--repo", p / "repo", "--python", path("ssalign") / "env/bin/python", "--pfam-env", p / "pfam-env/bin",
                 "--pydeps", p / "pydeps", "--shards", threads]
        return [(prebuilt_paths(key, ds), bash(["rm", "-rf", tmp], build, ["rm", "-rf", final], ["mv", tmp, final]), src)]
    raise ValueError(f"no prebuilt target build for {key}")


def prebuild(key, ds, threads, gpu):
    """A prebuilt target build, untimed; nothing when its files are in place, and an interrupted one resumes at its
    first unfinished step."""
    if all(p.exists() for p in prebuilt_paths(key, ds)):
        print(f"{key} on {ds}: prebuilt target build in place", flush=True)
        return
    for done, argv, env in prebuild_steps(key, ds, threads):
        if all(Path(p).exists() for p in done):
            continue
        argv = [str(a) for a in argv]
        print(time.strftime("%FT%TZ", time.gmtime()), f"{key} on {ds}:", shlex.join(argv), flush=True)
        subprocess.run(argv, cwd=ROOT, check=True, env={**os.environ, **env, "CUDA_VISIBLE_DEVICES": gpu})
    print(f"{key} on {ds}: prebuilt target build done", flush=True)


# ---------------------------------------------------------------- run

class Grid:
    def __init__(self, threads, gpu, quiet, settings=None):
        self.cfg = config()
        self.settings = settings
        self.limit = self.cfg["limit_seconds"]
        self.threads = threads or os.cpu_count()
        self.timing = Timing(out(), self.threads, gpu, quiet)
        self.proj_path = out() / "projections.json"
        self.proj = read(self.proj_path) if self.proj_path.exists() else {"builds": {}, "cells": {}}

    def save_proj(self):
        save(self.proj_path, self.proj)

    def build(self, name, ds):
        key = f"{name}|{ds}"
        if self.proj["builds"].get(key, {}).get("status") == "ok":
            return self.proj["builds"][key]["seconds"]
        o, argv, env = build_argv(name, ds, self.threads)
        rid = f"build-{ds}-{name}"
        if key in self.proj["builds"]:   # a failed build is tried again, without its failed run's outputs
            shutil.rmtree(ROOT / "results" / rid, ignore_errors=True)
            shutil.rmtree(o, ignore_errors=True)
        row = self.timing.timed(rid, argv, kind="build", extra_env=env, timeout=self.limit + 600, output=o,
                                meta=dict(dataset=ds, build=name, output=str(o)))
        seconds = row["driver_wall_seconds"] if row["status"] == "ok" else math.inf
        if row["status"] == "ok" and Path(o).exists():
            row["output_bytes"] = sum(f.stat().st_size for f in Path(o).rglob("*") if f.is_file())
            save(out() / "rows" / f"{rid}.json", row)
        self.proj["builds"][key] = dict(seconds=seconds, status=row["status"], run_id=rid)
        self.save_proj()
        return seconds

    def search(self, key, ds, setting, queries_first=None):
        rid, argv, env, warm = search_argv(self.cfg, key, ds, setting, self.threads, queries_first)
        q = manifest(ds)["query_count"]
        timeout = self.limit * queries_first / q + 300 if queries_first else self.limit + 600
        row = self.timing.timed(rid, argv, extra_env=env, warm_paths=warm, timeout=timeout,
                                meta=dict(dataset=ds, key=key, setting=setting, profile=bool(queries_first),
                                          queries_first=queries_first))
        case = sorted((ROOT / "results" / rid).glob("raw/*/*/repeat-0/case-0000"))
        if case and (case[0] / "batch.json").is_file():
            batch = read(case[0] / "batch.json")
            seconds = search_seconds(batch)
            row["wall_seconds"] = batch["wall_seconds"]
            row["e2e_seconds"] = batch["wall_seconds"] if seconds is None else seconds
            row["case"] = str(case[0])
            save(out() / "rows" / f"{rid}.json", row)
        return row

    def profile_k(self, key, ds):
        q = manifest(ds)["query_count"]
        k = max(1, math.ceil(0.05 * q))
        return min(q, max(k, self.threads)) if key in ("tmalign", "dali") else k

    def method(self, key, ds):
        m = self.cfg["methods"][key]
        settings = [s for k, d, s in cells(self.cfg, [key], [ds], self.settings)]
        if not settings:
            return
        if m.get("target") == "structures" and structures(ds) is None and key != "reseek":   # Reseek: build_argv
            for s in settings:
                self.oot(key, ds, s, "no structure files of this database")
            return
        if ds in m.get("prebuilt", []):   # built beforehand outside the grid, not counted towards the limit
            missing = [str(x) for x in prebuilt_paths(key, ds) if not x.exists()]
            if missing:   # not run and not OOT: its build is made by `grid prebuild`
                self.timing.log(f"SKIP {key} on {ds}: prebuilt target build missing ({', '.join(missing)}); build it "
                                f"with: python -m benchmark grid prebuild --methods {key} --datasets {ds}")
                return
            build = 0.0
        elif m.get("profile") and ds in self.cfg.get("project_from", {}):
            fits = self.project_from(key, m, ds, self.cfg["project_from"][ds], settings)
            for s in settings:
                if s not in fits:
                    self.oot(key, ds, s, f"projected past the limit from {self.cfg['project_from'][ds]}")
            if not fits:
                return
            settings = fits
            build = self.build(m["build"], ds) if "build" in m else 0.0
        else:
            build = self.build(m["build"], ds) if "build" in m else 0.0
        if "target" in m and m["target"] == "foldseek" and not Path(str(foldseek_db(ds)) + ".dbtype").exists():
            build += self.build("fs-flat", ds)
        fits = set(settings)
        if build > self.limit:
            fits = set()
        elif m.get("profile"):
            fits = set()
            for s in reversed(settings):           # slowest first
                k = self.profile_k(key, ds)
                row = self.search(key, ds, s, queries_first=k)
                measured = grid_search_seconds(row) if row["status"] == "ok" else None
                seconds = measured * manifest(ds)["query_count"] / k if measured is not None else math.inf
                self.proj["cells"][run_id(key, ds, s)] = dict(build=build, search=seconds)
                self.save_proj()
                if build + seconds <= self.limit:
                    fits = set(settings[:settings.index(s) + 1])
                    break
        for s in settings:
            if s not in fits:
                self.oot(key, ds, s, "projected past the limit" if build <= self.limit else self.build_reason(m, ds))
                continue
            row = self.search(key, ds, s)
            if row["status"] == "timeout":
                self.oot(key, ds, s, "ran past the limit")

    def project_from(self, key, m, ds, src, settings):
        """The settings of a cell projected from a smaller dataset (configs/grid.toml project_from) that fit the limit:
        that dataset's build and search (measured, else projected) times the ratio of their target counts."""
        r = manifest(ds)["target_count"] / manifest(src)["target_count"]
        b = self.proj["builds"].get(f"{m['build']}|{src}", {}).get("seconds", 0.0) if "build" in m else 0.0
        fits = []
        for s in settings:
            rid = run_id(key, src, s)
            row = read(out() / "rows" / f"{rid}.json") if (out() / "rows" / f"{rid}.json").exists() else {}
            t = grid_search_seconds(row) if row.get("status") == "ok" else self.proj["cells"].get(rid, {}).get("search")
            if t is None:
                raise SystemExit(f"{key} on {ds} is projected from {src}: run its cells on {src} first")
            self.proj["cells"][run_id(key, ds, s)] = dict(build=b * r, search=t * r, projected_from=src, ratio=r)
            if (b + t) * r <= self.limit:
                fits.append(s)
        self.save_proj()
        return fits

    def build_reason(self, m, ds):
        status = self.proj["builds"].get(f"{m.get('build')}|{ds}", {}).get("status", "ok")
        return "the build alone exceeds the limit" if status in ("ok", "timeout") else f"the build failed ({status})"

    def oot(self, key, ds, setting, reason):
        rid = run_id(key, ds, setting)
        save(out() / "rows" / f"{rid}.json", dict(run_id=rid, status="OOT", dataset=ds, key=key, setting=setting,
                                                    reason=reason))
        self.timing.log(f"OOT {rid}: {reason}")


# ---------------------------------------------------------------- evaluate and report

def geometry_metrics(ds, case, algorithm):
    from datasets import ADAPTERS
    adapter = ADAPTERS[load_config(ROOT / "configs/datasets.toml")[ds]["adapter"]]
    item = adapter.load(path("data") / "processed" / ds / "search.json")[0]
    case = Path(case)
    metrics = {"alignments": str(case / "alignments.tsv")} if (case / "alignments.tsv").exists() else {}
    metrics = adapter.evaluate(item, metrics, case, algorithm)
    return {k: v for k, v in metrics.items() if not isinstance(v, (dict, list)) or k in ("primary", "per_query")}


def evaluate(methods=None, datasets=None, settings=None):
    cfg = config()
    for key, ds, s in cells(cfg, methods, datasets, settings):
        rid = run_id(key, ds, s)
        dest = out() / "quality" / f"{rid}.json"
        row_path = out() / "rows" / f"{rid}.json"
        if dest.exists() or not row_path.exists():
            continue
        row = read(row_path)
        if row.get("status") != "ok" or "case" not in row:
            continue
        if ds in GEOMETRY:
            metrics = geometry_metrics(ds, row["case"], key)
        else:   # every method: full-precision per-query F_max from its own final lists (benchmark.fmax)
            from benchmark import fmax
            metrics = dict(primary=fmax.means(ds, row["case"]), fields=list(fmax.LEVELS[ds]))
        save(dest, dict(run_id=rid, dataset=ds, key=key, setting=s, metrics=metrics))
        print(rid, metrics.get("primary"), flush=True)


def report():
    cfg = config()
    points = []
    for key, ds, s in cells(cfg):
        rid = run_id(key, ds, s)
        row = read(out() / "rows" / f"{rid}.json") if (out() / "rows" / f"{rid}.json").exists() else {"status": "not run"}
        point = dict(run_id=rid, dataset=ds, key=key, setting=s, status=row.get("status"),
                     e2e_seconds=grid_search_seconds(row), wall_seconds=row.get("wall_seconds", row.get("e2e_seconds")),
                     reason=row.get("reason"))
        q = out() / "quality" / f"{rid}.json"
        if q.exists():
            point["metrics"] = read(q)["metrics"]
        points.append(point)
    builds = {k: v for k, v in (read(out() / "projections.json")["builds"].items()
                                if (out() / "projections.json").exists() else [])}
    summary = dict(standard_settings={k: m["standard"] for k, m in cfg["methods"].items() if "standard" in m},
                   limit_seconds=cfg["limit_seconds"], points=points, builds=builds)
    save(out() / "summary.json", summary)
    print(out() / "summary.json")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m benchmark grid", description=__doc__.splitlines()[0])
    p.add_argument("stage", choices=("run", "evaluate", "report", "prebuild"))
    p.add_argument("--methods", nargs="*")
    p.add_argument("--datasets", nargs="*")
    p.add_argument("--settings", nargs="*", help="only these settings (as written in configs/grid.toml)")
    p.add_argument("--threads", type=int, help="CPU threads of every timed job or prebuild (default: all)")
    p.add_argument("--gpu", default="0")
    p.add_argument("--no-wait", action="store_true", help="do not wait for a quiet machine before each timed job")
    p.add_argument("--min-free-gb", type=float, help="each cell's floor of free space on the results filesystem "
                   "(benchmark run --min-free-gb; configs/benchmark.toml's by default)")
    a = p.parse_args(argv)
    if a.stage == "run":
        global MIN_FREE_GB
        MIN_FREE_GB = a.min_free_gb
        g = Grid(a.threads, a.gpu, not a.no_wait, a.settings)
        cfg = g.cfg
        for ds in [*cfg["datasets"], *cfg.get("alignment", {})]:
            if a.datasets and ds not in a.datasets:
                continue
            for key in cfg["methods"]:
                if not a.methods or key in a.methods:
                    g.method(key, ds)
    elif a.stage == "prebuild":
        cfg = config()
        for ds in cfg["datasets"]:
            for key, m in cfg["methods"].items():
                if ds in m.get("prebuilt", []) and (not a.methods or key in a.methods) and \
                        (not a.datasets or ds in a.datasets):
                    prebuild(key, ds, a.threads or os.cpu_count(), a.gpu)
    elif a.stage == "evaluate":
        evaluate(a.methods, a.datasets, a.settings)
    else:
        report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
