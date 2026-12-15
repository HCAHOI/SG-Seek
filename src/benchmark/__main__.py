"""Build algorithms, run benchmark cases and summarize their recorded results."""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import statistics
import sys
import time
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from algorithms import (
    Adapter,
    NoAlignmentError,
    PairCase,
    SearchBatch,
    UnsupportedInputError,
    make_adapter,
)
from algorithms.fanout import cores
from algorithms.base import structure_paths
from . import table
from .config import load_config, path as config_path
from .timing import SEARCH_TIMING_SCOPE, record_timing
from .core import (
    CanonicalRecord, CommandResult, CpuMemoryMonitor, _GpuMemoryMonitor,
    run_command,
)
from datasets import configured_adapters


ROOT = Path(__file__).resolve().parents[2]


def _write_environment(run_dir: Path) -> None:
    path = run_dir / "environment.json"
    if path.exists():
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "platform": platform.platform(),
        "machine": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "python": sys.version,
    }, indent=2) + "\n")


def command_build(args: argparse.Namespace) -> int:
    # Stop after a failed configure step instead of building an incomplete configuration.
    algorithms = load_config(ROOT / "configs" / "algorithms.toml")
    config = algorithms[args.algorithm]
    build_dir = ROOT / "results" / "_build" / args.algorithm
    configure = config.get("configure")
    if configure:
        # a configure step written as python/python3 runs under this interpreter, not whatever the PATH offers
        configure = [sys.executable if str(c) in ("python", "python3") else c for c in configure]
        result = run_command(
            configure, build_dir / "configure", cwd=ROOT, timeout_seconds=args.timeout
        )
        if result.status != "ok":
            print(result.failure_reason, file=sys.stderr)
            return 1
    if command := config.get("build"):
        command = [sys.executable if str(c) in ("python", "python3") else c for c in command]
        result = run_command(command, build_dir / "compile", cwd=ROOT, timeout_seconds=args.timeout, monitor_gpu=False)
        if result.status != "ok":
            print(result.failure_reason, file=sys.stderr)
            return 1
        print(result.artifact_dir)
    return 0


def command_entry_index(args: argparse.Namespace) -> int:
    from algorithms.sgseek.entry_index import build_words
    root = Path(args.index_root)
    run = ROOT / "results" / args.run_id
    if run.exists():
        raise FileExistsError(run)
    run.mkdir(parents=True)
    _write_environment(run)
    began = time.perf_counter()
    report = {"run_id": args.run_id, "argv": sys.argv, "index_root": str(root), "steps": {}}
    # Container PID namespaces can prevent per-process NVML attribution. Also record the device total, explicitly
    # scoped to the device; construction runs under the exclusive GPU lock on the compute box.
    class EntryGpuMonitor(_GpuMemoryMonitor):
        peak_device_mb = None

        def _sample(self):
            super()._sample()
            import pynvml
            try:
                used = sum(pynvml.nvmlDeviceGetMemoryInfo(h).used for h in self.handles) / 1024**2
                if self.handles:
                    self.peak_device_mb = max(self.peak_device_mb or 0.0, used)
            except pynvml.NVMLError as error:
                self.error = str(error)

    gpu = EntryGpuMonitor(os.getpgrp(), 0.2)
    cpu = CpuMemoryMonitor(0.2)
    gpu.start()
    cpu.start()
    try:
        if args.words:
            report["steps"]["words"] = build_words(root / "clu/reps", root / "clu/reps/words")
        if args.word_tracks:
            for alphabet in ("3di", "contact5d"):
                report["steps"][f"words_{alphabet}"] = build_words(root / "clu/reps", root / f"clu/reps/words-{alphabet}", alphabet)
    except BaseException as error:
        report["error"] = repr(error)
        raise
    finally:
        gpu.stop()
        cpu.stop()
        gpu.join()
        cpu.join()
        report.update(wall_seconds=time.perf_counter() - began, peak_gpu_memory_mb=gpu.peak_mb,
                      peak_device_gpu_memory_mb=gpu.peak_device_mb,
                      peak_cpu_memory_mb=cpu.peak_mb, gpu_monitor_error=gpu.error)
        (run / "entry-index.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0


def apply_variant(args: argparse.Namespace) -> bool:
    """Fill --db, --out and the build options of --variant; False when the variant needs no engine build (empty)."""
    from algorithms.sgseek.index import variants
    if not args.dataset:
        raise ValueError("--variant needs --dataset")
    if args.variant == "empty":
        print(variants.empty_graph(args.dataset), flush=True)
        return False
    for key, value in variants.build_options(args.dataset, args.variant).items():
        setattr(args, key, value)
    args.out = args.out or str(variants.out_dir(args.dataset, args.variant))
    return True


def command_index_build(args: argparse.Namespace) -> int:
    """Record a full index build or an isolated segment rebuild with the normal execution artifacts."""
    if getattr(args, "variant", None) and not apply_variant(args):
        return 0
    if not args.db or not args.out:
        raise ValueError("index-build needs --db and --out (or --variant and --dataset)")
    args.run_id = args.run_id or f"index-{Path(args.out).name}"
    run = ROOT / "results" / args.run_id
    out = Path(args.out).absolute()
    # Never follow an existing index symlink or overwrite a previous measurement
    if run.exists() or out.exists() or out.is_symlink():
        raise FileExistsError(run if run.exists() else out)
    _write_environment(run)
    library = getattr(args, "library", None) or "build/method/sgseek-gpu/stage/lib/libsgseek.so"
    command = [sys.executable, "-m", "algorithms.sgseek.index.build_index", args.db, str(out), str(ROOT / library),
               str(ROOT / "build/third_party/foldseek-gpu/stage/bin/foldseek"), args.weights,
               "--segment-precision", args.precision or "bf16",
               "--segment-tokens", str(args.tokens)]
    if args.segments_from:
        command += ["--segments-from", args.segments_from]
    if getattr(args, "segment_format", None):
        command += ["--segment-format", args.segment_format]
    if args.segment_limit:
        command += ["--segment-limit", str(args.segment_limit)]
    if args.graph_from:
        command += ["--graph-from", args.graph_from]
    if args.tokens_only:
        command += ["--tokens-only"]
    if getattr(args, "extend", None):
        command += ["--extend", args.extend]
    if getattr(args, "word_kmax", None):
        command += ["--word-kmax", str(args.word_kmax)]
    if getattr(args, "word_alphabet", None):
        command += ["--word-alphabet", args.word_alphabet]
    if getattr(args, "cluster_tm", None) is not None:
        command += ["--cluster-tm", str(args.cluster_tm)]
    if getattr(args, "candidates", None) is not None:
        command += ["--candidates", str(args.candidates), "--candidate-list", str(args.candidate_list)]
    if getattr(args, "refinement", None):
        command += ["--refinement", args.refinement]
    if getattr(args, "learned_letters", None):
        command += ["--learned-letters", args.learned_letters]
    if getattr(args, "vector_model", None):
        command += ["--vector-model", args.vector_model]
    if getattr(args, "coarse_letters", None):
        command += ["--coarse-letters", args.coarse_letters]
    for stage in ("scan", "cluster"):
        if getattr(args, f"{stage}_letters", None):
            command += [f"--{stage}-letters", getattr(args, f"{stage}_letters")]
    if getattr(args, "sclu_dir", None):
        command += ["--sclu-dir", str(Path(args.sclu_dir).absolute())]
    if args.batches is not None:
        if args.batches < 1 or args.segments_from or args.graph_from or args.tokens_only:
            raise ValueError("--batches requires a positive hierarchy replay without isolated stages")
        command += ["--batches", str(args.batches)]
    if args.nsys:
        # the replay's cudaProfilerStart/Stop bracket (build_index.py) is the capture range: the clustering alone
        if args.batches is None:
            raise ValueError("--nsys traces a hierarchy replay: --batches")
        command = [args.nsys_binary, "profile", "--trace=cuda,nvtx", "--capture-range=cudaProfilerApi",
                   "--capture-range-end=stop", "--sample=none", "--cpuctxsw=none", "--force-overwrite=false",
                   "--output", str(Path(args.nsys).absolute()), *command]
    result = run_command(command, run / "index-build", cwd=ROOT, timeout_seconds=args.timeout)
    if result.status == "ok" and out.is_dir():
        print(f"materialized {materialize(out)} links", flush=True)
    print(result.artifact_dir, flush=True)
    return 0 if result.status == "ok" else 1


def materialize(root: Path) -> int:
    """Every symlink under root (Foldseek's createsubdb, lndb and makepaddedseqdb link the dataset's database files
    into the index) replaced by a real file: the first link to a file by a copy, later links to the same file by
    hard links to that copy, so the index holds one copy of each and shares nothing with the dataset."""
    copies: dict[Path, Path] = {}
    links = sorted(p for p in root.rglob("*") if p.is_symlink())
    for p in links:
        target = p.resolve(strict=True)
        if not target.is_file():
            raise ValueError(f"{p} links a directory: {target}")
        tmp = p.with_name(p.name + ".materialize")
        tmp.unlink(missing_ok=True)
        if target in copies:
            os.link(copies[target], tmp)
        else:
            shutil.copyfile(target, tmp)
            copies[target] = p
        os.replace(tmp, p)  # replaces the link itself; its target is never opened for writing
    left = [p for p in root.rglob("*") if p.is_symlink()]
    assert not left, left[:3]
    return len(links)


def command_sub_level(args: argparse.Namespace) -> int:
    """Record the sub level of an existing index (python -m algorithms.sgseek.index.sub_cluster) written into a
    new directory, the index untouched."""
    run = ROOT / "results" / args.run_id
    out = Path(args.out).absolute()
    if run.exists() or out.exists() or out.is_symlink():
        raise FileExistsError(run if run.exists() else out)
    _write_environment(run)
    command = [sys.executable, "-m", "algorithms.sgseek.index.sub_cluster", args.index,
               str(ROOT / "build/method/sgseek-gpu/stage/lib/libsgseek.so"), "--into", str(out)]
    if args.db:
        command += ["--db", args.db]
    if args.no_keep_arena:
        command += ["--no-keep-arena"]
    result = run_command(command, run / "sub-level", cwd=ROOT, timeout_seconds=args.timeout)
    print(result.artifact_dir, flush=True)
    return 0 if result.status == "ok" else 1


def _record(
    *,
    run_id: str,
    adapter: Adapter,
    workload: str,
    dataset: str,
    item: PairCase | SearchBatch,
    repeat: int,
    result: CommandResult,
    metrics: dict[str, Any],
    batch_size: int | None = None,
) -> CanonicalRecord:

    return CanonicalRecord(
        run_id=run_id,
        algorithm=adapter.name,
        variant=adapter.variant,
        algorithm_version=adapter.version,
        workload=workload,
        dataset=dataset,
        query_id=item.query_id if isinstance(item, PairCase) else None,
        target_id=item.target_id if isinstance(item, PairCase) else None,
        query_count=item.metadata["query_count"] if isinstance(item, SearchBatch) else None,
        repeat=repeat,
        status=result.status,
        failure_reason=result.failure_reason,
        runtime_seconds=result.runtime_seconds,
        index_build_seconds=result.index_build_seconds,
        index_build_artifact=result.index_build_artifact,
        peak_cpu_memory_mb=result.peak_cpu_memory_mb,
        peak_gpu_memory_mb=result.peak_gpu_memory_mb,
        tm_score=metrics.get("tm_score"),
        rmsd_angstrom=metrics.get("rmsd_angstrom"),
        aligned_length=metrics.get("aligned_length"),
        reference_alignment_accuracy=metrics.get("reference_alignment_accuracy"),
        fmax=metrics.get("fmax"),
        raw_artifact=os.path.relpath(result.artifact_dir, ROOT),
        timing_scope="batch_amortized" if batch_size else SEARCH_TIMING_SCOPE,
        batch_size=batch_size,
        query_length=item.query_length if isinstance(item, PairCase) else None,
        target_length=item.target_length if isinstance(item, PairCase) else None,
    )


# Statuses whose quality metrics enter the summary means.
ALIGNED = {"ok", "no_alignment"}


def _run_one(adapter, item, artifact_dir: Path, *, dataset_adapter, timeout, sample_interval, environment):
    artifact_dir.mkdir(parents=True, exist_ok=False)
    if adapter.variant == "gpu":
        _GpuMemoryMonitor(0, sample_interval / 1000, environment.get("CUDA_VISIBLE_DEVICES"))
    adapter.config["timeout_seconds"] = timeout
    adapter.config["environment"] = environment
    adapter.ensure_index(item, artifact_dir / "index-build")
    monitor = CpuMemoryMonitor(sample_interval / 1000)
    monitor.start()
    start = time.perf_counter()
    try:
        adapter.prepare_search(item, artifact_dir)
        prepared = time.perf_counter()
        command = adapter.command(item, artifact_dir)
        # A tool option may be repeated and the last copy wins, so the exact argv is the only honest record of what
        # ran; run_command stores it, with the environment, in execution.json.
        print("argv: " + " ".join(command), flush=True)
        result = run_command(
            command, artifact_dir,
            cwd=ROOT,
            env=environment, timeout_seconds=timeout,
            gpu_sample_interval_ms=sample_interval,
            monitor_gpu=adapter.variant == "gpu",
        )
        process_seconds = result.runtime_seconds
        preparation_seconds = prepared - start
        metrics = _parse_output(adapter, item, result)
        wall_seconds = time.perf_counter() - start
        result.runtime_seconds = preparation_seconds + process_seconds
        result.index_build_seconds = adapter.index_build_seconds
        result.index_build_artifact = adapter.index_build_artifact
    finally:
        monitor.stop()
        monitor.join()
    result.peak_cpu_memory_mb = monitor.peak_mb
    try:
        result, metrics = _evaluate(adapter, item, result, dataset_adapter, metrics=metrics)
        if result.status in ALIGNED and not adapter.config.get("keep_raw", False):
            _remove_native_outputs(adapter, artifact_dir)
    finally:
        # The measurement outlives a failing evaluator, and carries the counts the parser saw.
        (artifact_dir / "batch.json").write_text(json.dumps({
            "wall_seconds": wall_seconds,
            "timing_scope": SEARCH_TIMING_SCOPE,
            "index_build_seconds": result.index_build_seconds,
            "index_build_artifact": result.index_build_artifact,
            "process_seconds": process_seconds,
            "preparation_seconds": preparation_seconds,
            "argv": command,
            "target_dir": str(item.target_dir),
            "query_outputs": metrics.pop("query_outputs", None),
            "expected_query_count": item.metadata.get("query_count"),
            "accepted_targets": metrics.pop("accepted_targets", None),
            "expected_target_count": item.metadata.get("target_count"),
        }, indent=2))
    return result, metrics


def _size(path: Path) -> int:
    if path.is_symlink() or path.is_file():
        return path.lstat().st_size
    return sum(p.lstat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())


# After a successful evaluation the tool's own outputs go (run --keep-raw keeps them); retention.json lists them.
def _remove_native_outputs(adapter, artifact_dir: Path) -> None:
    removed = []
    for path in adapter.native_outputs(artifact_dir):
        if not (path.exists() or path.is_symlink()):
            continue
        removed.append({"path": str(path.relative_to(artifact_dir)), "bytes": _size(path)})
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    if removed:
        (artifact_dir / "retention.json").write_text(json.dumps({"removed": removed}, indent=2))


# The results filesystem must keep min_free_gb free before a run starts (configs/benchmark.toml; --min-free-gb).
def _disk_check(directory: Path, min_free_gb: float) -> str | None:
    directory.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(directory).free / 2**30
    if free < min_free_gb:
        return f"{directory}: {free:.0f} GiB free, below the {min_free_gb:g} GiB floor (--min-free-gb)"
    return None


# A search batch parses its own artifact directory.
def _parse_output(adapter, item, result):
    metrics: dict[str, Any] = {}
    if result.status == "ok":
        try:
            metrics = adapter.parse(item, result.artifact_dir)
        except NoAlignmentError as error:
            # The tool ran and reported no alignment: score the pair as an empty alignment.
            result.status = "no_alignment"
            result.failure_reason = str(error)
            metrics = {"tm_score": 0.0, "aligned_length": 0, "residue_pairs": []}
        except UnsupportedInputError as error:
            result.status = "unsupported"
            result.failure_reason = str(error)
        except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
            # Missing output, incomplete fields and malformed numbers become parser_error.
            result.status = "failed"
            result.failure_reason = f"parser_error: {error}"
    return metrics


def _evaluate(adapter, item, result, dataset_adapter, *, metrics=None):
    if metrics is None:
        metrics = _parse_output(adapter, item, result)
    if result.status in ALIGNED:
        try:
            metrics = dataset_adapter.evaluate(item, metrics, result.artifact_dir, adapter.name)
        except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
            result.status = "failed"
            result.failure_reason = f"parser_error: {error}"
    return result, metrics


# --arg appends one option and --no-arg drops one, both by name.
def _apply_overrides(arguments: list[str], adds: list[str], drops: list[str]) -> list[str]:
    def is_option(argument: str) -> bool:
        if not argument.startswith("-"):
            return False
        try:
            float(argument)
        except ValueError:
            return True
        return False

    # An added token that does not start with a dash is the value of the option before it (Foldseek's
    # "--alignment-mode 1"), not an option to drop from the configured list.
    names = tuple(drops) + tuple(add.split("=", 1)[0] for add in adds if is_option(add))
    kept, skip = [], False
    for argument in arguments:
        if skip:  # Consume a value, but never the next option after a valueless flag.
            skip = False
            if not is_option(argument):
                continue
        if argument.split("=", 1)[0] in names:
            skip = "=" not in argument
            continue
        kept.append(argument)
    return kept + list(adds)


# --env NAME=VALUE sets a variable of the tool's environment and --env NAME unsets it, over the algorithm's configured
# section and the harness's own environment alike: None is an unset that run_command applies.
def env_overrides(specs: list[str]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for spec in specs:
        name, equals, value = spec.partition("=")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f"{spec!r} is not NAME or NAME=VALUE")
        out[name] = value if equals else None
    return out


def index_overrides(spec: str) -> tuple[str, list[str]]:
    """A search index of configs/indexes.toml as the run's target and [sgseek] options: NAME or NAME:BUDGET."""
    name, _, budget = spec.partition(":")
    index = load_config(ROOT / "configs" / "indexes.toml")[name]
    walk = f"{index['graph']}:{int(budget or index['budget'])}:{int(index['width'])}"
    # an index whose segment index carries its vector head has no entry_weights
    weights = [f"--segment-weights={index['entry_weights']}"] if "entry_weights" in index else []
    return str(index["target"]), [f"--rep-letters={index['scan_targets']}", f"--graph-walk={walk}",
                                  f"--segment-index={index['entry_index']}", *weights]


def _target_override(item: SearchBatch, target: Path) -> SearchBatch:
    # A shard can symlink the database data while its own index defines membership.
    index = Path(str(target) + "_ca.index")
    if index.is_file():
        with index.open() as handle:
            count = sum(bool(line.strip()) for line in handle)
    else:
        count = len(structure_paths(target))
    if not count:
        raise ValueError(f"no target structures in {target}")
    return replace(item, target_dir=target, metadata={**item.metadata, "target_count": count})


# The first N query files by name, as a directory of symlinks: the form the Q sweeps used, and the one every adapter
# already reads.
def _query_subset(item: SearchBatch, count: int, directory: Path, part: tuple[int, int] | None = None) -> SearchBatch:
    files = sorted(path for path in item.query_dir.iterdir() if path.is_file())
    if part is not None:
        k, n = part
        if not 0 <= k < n <= len(files):
            raise ValueError(f"--queries-slice {k}/{n} is outside the {len(files)} queries in {item.query_dir}")
        files = files[k * len(files) // n:(k + 1) * len(files) // n]
        count = len(files)
    if not 0 < count <= len(files):
        raise ValueError(f"--queries-first {count} is outside the {len(files)} queries in {item.query_dir}")
    directory.mkdir(parents=True, exist_ok=True)
    for path in files[:count]:
        if not (directory / path.name).is_symlink():
            (directory / path.name).symlink_to(path)
    return replace(item, query_dir=directory,
                   metadata={**item.metadata, "query_count": count})


class _NoEvaluation:
    """--no-eval: the hit table is written and kept, the dataset's evaluator is not applied."""

    @staticmethod
    def evaluate(item: SearchBatch, metrics: dict, artifact_dir: Path, algorithm: str) -> dict:
        metrics.pop("normalized_hits", None)
        return metrics


def command_run(args: argparse.Namespace) -> int:
    datasets = configured_adapters(ROOT)
    algorithms = load_config(ROOT / "configs" / "algorithms.toml")
    benchmark = load_config(ROOT / "configs" / "benchmark.toml")["run"]
    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            raise ValueError("--cpu-threads must be positive")
        benchmark["cpu_threads"] = args.cpu_threads
    benchmark["cpu_threads"] = cores(benchmark.get("cpu_threads"))
    selected = [name for name in datasets if datasets[name].workload == args.workload] if args.workload else [args.dataset]
    workload = args.workload or datasets[args.dataset].workload
    manifests = {
        name: config_path("data", ROOT) / "processed" / name / datasets[name].manifest_name
        for name in selected
    }
    missing = [name for name, path in manifests.items() if not path.is_file()]
    if missing:
        print("run python -m datasets.process_datasets for: " + ", ".join(missing), file=sys.stderr)
        return 2
    repeats = args.repeats if args.repeats is not None else int(benchmark["repeats"])
    timeout = args.timeout if args.timeout is not None else float(benchmark["timeout_seconds"])
    if repeats <= 0 or args.warmups < 0 or timeout <= 0:
        print("repeats and timeout must be positive; warmups must be non-negative", file=sys.stderr)
        return 2
    # Validate all manifests before preparing the algorithm.
    inputs: dict[str, list[PairCase] | list[SearchBatch]] = {}
    for dataset, manifest in manifests.items():
        try:
            inputs[dataset] = datasets[dataset].load(manifest)
            if not inputs[dataset]:
                raise ValueError("manifest contains no inputs")
        except (OSError, KeyError, TypeError, ValueError) as error:
            print(f"input loading failed for {dataset}: {error}", file=sys.stderr)
            return 2
    algorithm_config = {**algorithms[args.algorithm], "cpu_threads": int(benchmark["cpu_threads"])}
    if args.keep_raw:
        algorithm_config["keep_raw"] = True
    if args.max_hits_per_query is not None:
        if args.max_hits_per_query < 1:
            print("--max-hits-per-query must be positive", file=sys.stderr)
            return 2
        algorithm_config["max_hits_per_query"] = args.max_hits_per_query
    if args.index:
        try:
            target, adds = index_overrides(args.index)
        except (KeyError, ValueError) as error:
            print(f"--index {args.index}: {error}", file=sys.stderr)
            return 2
        args.target = args.target or target
        args.arg = [*adds, *args.arg]  # a later --arg of the same option wins
    if args.bin:
        # Measuring one build directory: the binary changes, the command line does not.
        algorithm_config["executable"] = args.bin
        algorithm_config["bin"] = args.bin  # and names the row (Adapter.override_suffix)
    if args.arg or args.no_arg:
        configured = algorithm_config.get("args", [])
        if isinstance(configured, dict) and workload in configured:
            algorithm_config["args"] = {
                **configured, workload: _apply_overrides(configured[workload], args.arg, args.no_arg)}
        elif isinstance(configured, list):
            algorithm_config["args"] = _apply_overrides(configured, args.arg, args.no_arg)
        # The adapter names its row after them (Adapter.override_suffix).
        algorithm_config["overrides"] = [*args.arg, *(f"--no-{name.lstrip('-')}" for name in args.no_arg)]
    try:
        environment_changes = env_overrides(args.env)
    except ValueError as error:
        print(f"--env: {error}", file=sys.stderr)
        return 2
    if environment_changes:
        # and they name the row, as --arg does
        algorithm_config["overrides"] = [*algorithm_config.get("overrides", []), *(
            f"env-{name}={value}" if value is not None else f"env-no-{name}" for name, value in environment_changes.items())]
    if args.max_hits_per_query is not None:
        algorithm_config["overrides"] = [*algorithm_config.get("overrides", []),
                                         f"max-hits-per-query-{args.max_hits_per_query}"]
    if args.target:
        algorithm_config["target"] = args.target  # and names the row (Adapter.override_suffix)
    adapter = make_adapter(args.algorithm, algorithm_config, ROOT)
    threads = str(benchmark["cpu_threads"])
    environment = {
        "OMP_NUM_THREADS": threads,
        "OPENBLAS_NUM_THREADS": threads,
        "MKL_NUM_THREADS": threads,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "BENCHMARK_CPU_THREADS": threads,
        "BENCHMARK_RANDOM_SEED": str(benchmark["random_seed"]),
    }
    gpus = [device for device in (args.gpus or os.getenv("CUDA_VISIBLE_DEVICES", "0")).split(",") if device]
    if adapter.variant == "gpu":
        if len(gpus) > 1:
            print("GPU runs require exactly one CUDA_VISIBLE_DEVICES entry", file=sys.stderr)
            return 2
        environment["CUDA_VISIBLE_DEVICES"] = gpus[0]
    environment.update({str(k): str(v) for k, v in algorithm_config.get("environment", {}).items()})
    environment.update(environment_changes)  # after the configured section, so a run's --env wins
    if args.queries_first and args.queries_slice:
        print("--queries-first and --queries-slice are exclusive", file=sys.stderr)
        return 2
    try:
        part = tuple(int(v) for v in args.queries_slice.split("/")) if args.queries_slice else None
        assert part is None or len(part) == 2
    except (ValueError, AssertionError):
        print("--queries-slice takes K/N", file=sys.stderr)
        return 2
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = ROOT / "results" / run_id
    floor = args.min_free_gb if args.min_free_gb is not None else float(benchmark.get("min_free_gb", 100))
    low = _disk_check(ROOT / "results", floor)
    if low:
        print(low, file=sys.stderr)
        return 2
    try:
        for dataset, items in inputs.items():
            # A Foldseek DB prefix is never resolved: the prefix's own _ca.index is the membership, and resolving a
            # shard's symlink would name the whole database instead.
            if args.target:
                items = [_target_override(item, Path(args.target)) for item in items]
            if args.queries_first:
                items = [_query_subset(item, args.queries_first, run_dir / f"queries-first-{args.queries_first}")
                         for item in items]
            if part:
                items = [_query_subset(item, 0, run_dir / f"queries-slice-{part[0]}-of-{part[1]}", part) for item in items]
            inputs[dataset] = items
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(f"{args.algorithm}: warmups={args.warmups}, repeats={repeats}", flush=True)
    for dataset, items in inputs.items():
        first = items[0]
        count = f"1 batch, {first.metadata['query_count']} queries" if isinstance(first, SearchBatch) else f"{len(items)} pairs"
        print(f"  {dataset}: {count}", flush=True)
    _write_environment(run_dir)
    try:
        adapter.prepare(workload)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        artifact = run_dir / "raw" / adapter.name / "prepare"
        artifact.mkdir(parents=True, exist_ok=True)
        (artifact / "error.txt").write_text(str(error) + "\n")
        print(f"preparation failed: {error}", file=sys.stderr)
        return 1

    record_path = run_dir / "records.jsonl"
    record_path.parent.mkdir(parents=True, exist_ok=True)
    failed = False
    # Keep one buffered handle for the whole run. Pairwise datasets can emit half a million records, so batching the
    # writes avoids one filesystem operation per JSON line.
    with record_path.open("a", buffering=1024 * 1024) as records:
        for dataset, items in inputs.items():
            dataset_adapter = _NoEvaluation if args.no_eval else datasets[dataset]
            search_adapters = [deepcopy(adapter) for _ in items] if workload == "search" else []
            # Negative indices identify warmups; measured repeats start at zero.
            for repeat in range(-args.warmups, repeats):
                stage = f"warmup-{repeat + args.warmups}" if repeat < 0 else f"repeat-{repeat}"
                directory = run_dir / "raw" / adapter.name / dataset / stage
                options = dict(dataset_adapter=dataset_adapter, timeout=timeout,
                               sample_interval=int(benchmark["gpu_memory_sample_interval_ms"]),
                               environment=environment)
                try:
                    outputs = ((item, *_run_one(search_adapters[index], item, directory / f"case-{index:04d}", **options), None)
                               for index, item in enumerate(items))
                    for item, result, metrics, batch_size in outputs:
                        if repeat >= 0:
                            failed |= result.status not in ALIGNED
                            record = _record(run_id=run_id, adapter=adapter, workload=workload, dataset=dataset,
                                             item=item, repeat=repeat, result=result, metrics=metrics,
                                             batch_size=batch_size)
                            records.write(record.to_json() + "\n")
                except (OSError, RuntimeError, ValueError) as error:
                    directory.mkdir(parents=True, exist_ok=True)
                    (directory / "error.txt").write_text(str(error) + "\n")
                    print(str(error), file=sys.stderr)
                    return 1
    print(record_path)
    # A run ID may collect several passes, so the summary is folded from the whole file.
    print(_write_summary(run_dir))
    return int(failed)


QUALITY_FIELDS = ("tm_score", "rmsd_angstrom", "aligned_length", "reference_alignment_accuracy", "fmax")


SUMMARY_FIELDS = (
    "records", "successful_records", "no_alignment_records",
    "runtime_seconds_total", "seconds_per_pair_or_query", "batch_seconds_mean", "batch_seconds_stdev",
    "index_build_seconds",
    "peak_cpu_memory_mb", "peak_gpu_memory_mb", *QUALITY_FIELDS, "failures",
)


# Running totals for one algorithm/dataset. Every summary field is a count, a sum, a maximum or a tally, so records
# fold in one at a time and none of them has to be kept.
def _fold(groups: dict, row: dict[str, Any], root: Path) -> None:
    seconds, scope = record_timing(row, root)
    group = groups.setdefault((row["algorithm"], row["dataset"]), {
        "records": 0, "ok": 0, "no_alignment": 0, "timed": True, "counted": True, "items": 0,
        "repeat_seconds": {}, "peak_cpu_memory_mb": None, "peak_gpu_memory_mb": None,
        "index_builds": {}, "index_known": True, "timing_scope": scope,
        "quality": {name: [0.0, 0] for name in QUALITY_FIELDS}, "failures": Counter(),
    })
    group["records"] += 1
    if group["timing_scope"] != scope:
        raise ValueError("cannot combine different timing scopes for one method/dataset")
    group["index_known"] &= row.get("index_build_seconds") is not None
    if row.get("index_build_seconds") is not None:
        group["index_builds"][row.get("index_build_artifact")] = row["index_build_seconds"]
    group["ok"] += row["status"] == "ok"
    group["no_alignment"] += row["status"] == "no_alignment"
    # Old command-per-pair pairwise timings are not comparable to batch timings and stay unreported.
    group["timed"] &= row["workload"] != "pairwise" or row.get("timing_scope") == "batch_amortized"
    group["repeat_seconds"][row["repeat"]] = (
        group["repeat_seconds"].get(row["repeat"], 0.0) + seconds)
    count = 1 if row["workload"] == "pairwise" else row.get("query_count")
    group["counted"] &= bool(count)
    group["items"] += count or 0
    for field in ("peak_cpu_memory_mb", "peak_gpu_memory_mb"):
        if row[field] is not None:
            group[field] = row[field] if group[field] is None else max(group[field], row[field])
    if row["status"] in ALIGNED:
        # Quality means cover aligned records only; runtime above covers every record.
        for name in QUALITY_FIELDS:
            if row.get(name) is not None:
                group["quality"][name][0] += float(row[name])
                group["quality"][name][1] += 1
    if row["status"] != "ok":
        group["failures"][row.get("failure_reason") or row["status"]] += 1


# Aggregate records per algorithm/dataset in one streaming pass over rows.
def summarize_records(rows, root: Path = ROOT) -> dict[str, dict[str, Any]]:
    groups: dict[tuple[str, str], dict] = {}
    for row in rows:
        _fold(groups, row, root)
    summary = {}
    for (algorithm, dataset), group in sorted(groups.items()):
        per_repeat = ([group["repeat_seconds"][repeat] for repeat in sorted(group["repeat_seconds"])]
                      if group["timed"] else [])
        timed_total = sum(per_repeat) if group["timed"] else None
        summary[f"{algorithm}/{dataset}"] = {
            "records": group["records"],
            "successful_records": group["ok"],
            "no_alignment_records": group["no_alignment"],
            "runtime_seconds_total": timed_total,
            "timing_scope": group["timing_scope"],
            "index_build_seconds": sum(group["index_builds"].values()) if group["index_known"] else None,
            "seconds_per_pair_or_query": (timed_total / group["items"]
                                          if group["timed"] and group["counted"] else None),
            "batch_seconds_mean": statistics.fmean(per_repeat) if per_repeat else None,
            "batch_seconds_stdev": statistics.stdev(per_repeat) if len(per_repeat) > 1 else None,
            "peak_cpu_memory_mb": group["peak_cpu_memory_mb"],
            "peak_gpu_memory_mb": group["peak_gpu_memory_mb"],
            # A running total drifts from statistics.fmean's exact sum around the 15th digit; these means are read to
            # a few significant figures, so plain addition is enough.
            **{name: (total / seen if seen else None)
               for name, (total, seen) in group["quality"].items()},
            "failures": dict(group["failures"].most_common(3)),
        }
    return summary


# Aggregate a run's records.jsonl line by line and write summary.json.
def _write_summary(run_dir: Path) -> Path:
    with (run_dir / "records.jsonl").open() as handle:
        summary = {"algorithms": summarize_records(json.loads(line) for line in handle if line.strip())}
    summary["table"] = table.rows(run_dir, ROOT)
    path = run_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return path


def command_summarize(args: argparse.Namespace) -> int:
    run_dir = ROOT / "results" / args.run_id
    print(_write_summary(run_dir))
    print(table.write(run_dir, ROOT))
    print(run_dir / "table.md", run_dir / "table.csv", sep="\n")
    return 0


def _search_batch(dataset: str) -> SearchBatch:
    return configured_adapters(ROOT)[dataset].load(config_path("data", ROOT) / "processed" / dataset / "search.json")[0]


def parser() -> argparse.ArgumentParser:

    top = argparse.ArgumentParser(prog="python -m benchmark")
    commands = top.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--algorithm", choices=tuple(load_config(ROOT / "configs" / "algorithms.toml")), required=True)
    build.add_argument("--timeout", type=float, default=1800)
    build.set_defaults(handler=command_build)

    index = commands.add_parser("index-build", help="measure an SG-Seek index build (hold the GPU lock externally)")
    index.add_argument("--run-id", help="default index-<out directory name>")
    index.add_argument("--db", help="the target database (a variant: the dataset's)")
    index.add_argument("--out", help="the index directory (a variant: {paths.index}/<dataset>-<variant>)")
    index.add_argument("--variant", choices=("singleton", "3di", "progres", "empty", "nc10", "nc20", "nc50", "nc100", "grid"),
                       help="an ablation's index of --dataset (algorithms.sgseek.index.variants)")
    index.add_argument("--dataset", help="with --variant: the dataset whose index the variant changes")
    index.add_argument("--weights", default="none",
                       help="Progres's weights for the segment index; none when --learned-letters carries its vector head")
    index.add_argument("--segments-from")
    index.add_argument("--segment-format", choices=("auto", "pq64", "int8", "float"),
                       help="segment storage; float keeps the engine's unquantized float16 vectors")
    index.add_argument("--vector-model", help="vector-head model independent of the structural letters")
    index.add_argument("--graph-from")
    index.add_argument("--tokens-only", action="store_true")
    index.add_argument("--batches", type=int, help="replay the first N hierarchy batches, without later build stages")
    index.add_argument("--extend", help="an earlier index whose clustering is carried onto this database by name")
    index.add_argument("--word-kmax", type=int, help="the word hits' longest word (build_index.py --word-kmax)")
    index.add_argument("--word-alphabet", choices=("joint", "3di"), help="the word hits' letters (build_index.py --word-alphabet)")
    index.add_argument("--refinement", choices=("grid", "soft"),
                       help="the build's superpositions: the search's soft refinement (default) or fragment grids")
    index.add_argument("--cluster-tm", type=float, help="build-only representative-join threshold; >1 retains every entry as a representative")
    index.add_argument("--learned-letters", help="a learned_letters.py model as the structural letters, 'none' for 3Di and contact5d "
                       "(build_index.py --learned-letters; models/one_encoder.pt by default)")
    index.add_argument("--coarse-letters",
                       help="the coarse alignment's structure letters: 3di or learned "
                       "(build_index.py --coarse-letters; 3di by default)")
    for stage in ("scan", "cluster"):
        index.add_argument(f"--{stage}-letters", choices=("3di", "learned"),
                           help=f"build_index.py --{stage}-letters (the --learned-letters choice by default)")
    index.add_argument("--sclu-dir", help="write the cluster-search databases here (exec-capable) and link them into --out")
    index.add_argument("--nsys", help="with --batches: an nsys trace of the replay's hierarchy at this path")
    index.add_argument("--nsys-binary", default="nsys")
    index.add_argument("--library", help="libsgseek.so under the repository (default the sgseek-gpu build's); "
                       "build/method/sgseek-gpu-counters/stage/lib/libsgseek.so for tile_dp's counters")
    index.add_argument("--segment-limit", type=int)
    index.add_argument("--precision", choices=("fp32", "tf32", "bf16"),
                       help="default bf16")
    index.add_argument("--tokens", type=int, default=65536)
    index.add_argument("--timeout", type=float, default=14400)
    index.set_defaults(handler=command_index_build)

    sub = commands.add_parser("sub-level", help="measure an existing index's sub level, written elsewhere (hold the GPU lock externally)")
    sub.add_argument("--run-id", required=True)
    sub.add_argument("--index", required=True)
    sub.add_argument("--out", required=True)
    sub.add_argument("--db")
    sub.add_argument("--no-keep-arena", action="store_true")
    sub.add_argument("--timeout", type=float, default=7200)
    sub.set_defaults(handler=command_sub_level)

    entry = commands.add_parser("entry-index", help="build optional persisted SG-Seek entrance indexes on an existing tree")
    entry.add_argument("--index-root", required=True)
    entry.add_argument("--run-id", required=True)
    entry.add_argument("--words", action="store_true")
    entry.add_argument("--word-tracks", action="store_true", help="build independent 3Di/contact5d adaptive word indexes")
    entry.set_defaults(handler=command_entry_index)

    run = commands.add_parser("run")
    run.add_argument("--algorithm", choices=tuple(load_config(ROOT / "configs" / "algorithms.toml")), required=True)
    selection = run.add_mutually_exclusive_group(required=True)
    selection.add_argument("--workload", choices=("search",))
    selection.add_argument("--dataset", choices=tuple(configured_adapters(ROOT)))
    run.add_argument("--run-id")
    run.add_argument("--repeats", type=int)
    run.add_argument("--warmups", type=int, default=0)
    # An explicit warmup runs the complete dataset; otherwise only measured repeats run.
    run.add_argument("--timeout", type=float)
    run.add_argument("--cpu-threads", type=int, help="CPU thread budget for this machine")
    # Search-workload overrides. Pass each with an attached value (--arg nhits=100): argparse reads a detached value
    # that starts with a dash as a missing argument.
    run.add_argument("--target", metavar="PATH",
                     help="reference set for this run: a structure directory or a Foldseek DB "
                          "prefix, in place of the dataset's own")
    run.add_argument("--index", metavar="NAME[:BUDGET]",
                     help="a search index of configs/indexes.toml; BUDGET overrides its walk budget")
    run.add_argument("--bin", metavar="PATH",
                     help="the executable to measure, in place of the algorithm's configured path")
    run.add_argument("--arg", action="append", default=[], metavar="OPTION",
                     help="append one tool option, e.g. --arg=--nhits=15211; repeatable, and it "
                          "replaces the configured copy of the same option")
    run.add_argument("--no-arg", action="append", default=[], metavar="NAME",
                     help="drop a configured tool option by name, e.g. --no-arg=-c")
    run.add_argument("--env", action="append", default=[], metavar="NAME[=VALUE]",
                     help="set a variable of the tool's environment (NAME=VALUE) or unset it (NAME), over the "
                          "algorithm's configured environment; repeatable, and it names the row")
    run.add_argument("--queries-first", type=int, metavar="N",
                     help="run the first N query files by name instead of the whole query set")
    run.add_argument("--queries-slice", metavar="K/N",
                     help="run the K-th (0-based) of N contiguous parts of the query files by name")
    run.add_argument("--gpus", metavar="LIST",
                     help="the CUDA device; defaults to CUDA_VISIBLE_DEVICES")
    run.add_argument("--keep-raw", action="store_true",
                     help="keep the tool's own outputs (Adapter.native_outputs) after the hit table is evaluated")
    run.add_argument("--max-hits-per-query", type=int,
                     help="keep each query's first N hits in the ranking order (names the row)")
    run.add_argument("--min-free-gb", type=float,
                     help="refuse to start below this much free space on results/ (default: benchmark.toml)")
    run.add_argument("--no-eval", action="store_true",
                     help="keep the hit table but skip the dataset's evaluator, which a reference "
                          "set the dataset does not describe has no Fmax for")
    run.set_defaults(handler=command_run)

    summarize = commands.add_parser("summarize")
    summarize.add_argument("--run-id", required=True)
    summarize.set_defaults(handler=command_summarize)

    return top


def main() -> None:
    if sys.argv[1:2] == ["grid"]:   # the measurement grid (benchmark.grid), its own options
        from benchmark import grid
        raise SystemExit(grid.main(sys.argv[2:]))
    args = parser().parse_args()
    raise SystemExit(args.handler(args))


if __name__ == "__main__":
    main()
