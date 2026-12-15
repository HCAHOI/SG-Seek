"""GTalign's PDB20 benchmark (Margelevicius 2024"""
from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from algorithms import SearchBatch

from . import hit_table, load, manifest_name, read_alignments, read_ca, structure_files, workload  # noqa: F401

TM = re.compile(r"^TM-score= *(\S+) \((?:if )?normalized by length of (?:Chain|Structure)_([12])", re.M)
STEP = 400   # the published curves' sampling (GetXYSum: every 400th rank)


def alignment_rows(qlen: int, tlen: int, qi: list[int], ti: list[int]) -> tuple[str, str]:
    """The -I alignment over every residue of both chains"""
    q, t = [], []
    q.append("-" * ti[0])
    t.append("X" * ti[0])
    q.append("X" * qi[0])
    t.append("-" * qi[0])
    pq, pt = qi[0], ti[0]
    for a, b in zip(qi, ti):
        if a > pq:
            q.append("X" * (a - pq))
            t.append("-" * (a - pq))
        if b > pt:
            q.append("-" * (b - pt))
            t.append("X" * (b - pt))
        q.append("X")
        t.append("X")
        pq, pt = a + 1, b + 1
    q.append("X" * (qlen - pq))
    t.append("-" * (qlen - pq))
    q.append("-" * (tlen - pt))
    t.append("X" * (tlen - pt))
    return "".join(q), "".join(t)


def alignment_fasta(qlen: int, tlen: int, qi: list[int], ti: list[int]) -> str:
    """alignment_rows as the CLI's -I file."""
    q, t = alignment_rows(qlen, tlen, qi, ti)
    return f">query\n{q}\n>target\n{t}\n"


def tmalign(binary: str, query: Path, target: Path, fasta: str) -> tuple[float, float]:
    out = subprocess.run([binary, str(query), str(target), "-I", "/dev/stdin", "-het", "0"], input=fasta,
                         capture_output=True, text=True, check=True).stdout
    scores = {chain: float(value) for value, chain in TM.findall(out)}
    if set(scores) != {"1", "2"}:
        raise ValueError(f"TMalign gave no TM-scores for {query.name} {target.name}: {out[-300:]}")
    return scores["1"], scores["2"]


BATCH_SOURCE = Path(__file__).with_name("tmalign_batch.cpp")
BATCH_FLAGS = ["-O3", "-ffast-math"]


def batch_binary(cli: str) -> Path:
    """tmalign_batch, built once from the CLI's TMalign.cpp (copied beside it by process_datasets) and
    tmalign_batch.cpp into {paths.workspace}/tools/tmalign-batch/<the two sources' hash>, never beside the dataset's
    files; rebuilt when either source is newer."""
    import hashlib
    from benchmark.config import path
    directory = Path(cli).parent
    source = directory / "TMalign.cpp"
    if not source.is_file():
        raise FileNotFoundError(f"{source}: the batch re-scoring builds from the CLI's source beside its binary")
    digest = hashlib.sha1(source.read_bytes() + BATCH_SOURCE.read_bytes()).hexdigest()[:12]
    out = path("workspace") / "tools" / "tmalign-batch" / digest
    out.mkdir(parents=True, exist_ok=True)
    binary = out / "tmalign_batch"
    with open(out / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        newest = max(source.stat().st_mtime, BATCH_SOURCE.stat().st_mtime)
        if not binary.is_file() or binary.stat().st_mtime < newest:
            subprocess.run(["g++", *BATCH_FLAGS, "-I", str(directory), str(BATCH_SOURCE), "-o", str(binary) + ".part",
                            "-lm"], check=True, capture_output=True, text=True)
            os.replace(str(binary) + ".part", binary)
    return binary


def all_cores() -> None:
    if os.environ.get('BENCHMARK_SCORE_KEEP_AFFINITY') == '1':
        return
    os.sched_setaffinity(0, range(os.cpu_count()))


def usable_cpus() -> int:
    """The cores the machine grants: the cgroup v2 CPU quota (cpu.max, quota / period) when one is set, else the
    visible CPU count. Workers beyond the quota are throttled, not run."""
    if os.environ.get('BENCHMARK_SCORE_KEEP_AFFINITY') == '1':
        return len(os.sched_getaffinity(0))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(1, min(os.cpu_count(), int(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return os.cpu_count()


def rescore_batched(tasks: list[tuple[Path, Path, str, str]], binary: Path, workers: int, scratch: Path):
    """(tm1, tm2) per task, in order: the tasks grouped by query into about 4 batches a worker, each batch one
    tmalign_batch process on any core."""
    order = sorted(range(len(tasks)), key=lambda i: (str(tasks[i][0]), str(tasks[i][1])))
    # Bound batches so a few long queries do not leave most scoring workers idle.
    size = max(1, min(256, -(-len(order) // (4 * workers))))
    chunks = [order[k:k + size] for k in range(0, len(order), size)]
    results: list[tuple[float, float] | None] = [None] * len(tasks)

    def run(k: int):
        path = scratch / f"tasks-{k}.tsv"
        path.write_text("".join(f"{tasks[i][0]}\t{tasks[i][1]}\t{tasks[i][2]}\t{tasks[i][3]}\n" for i in chunks[k]))
        out = subprocess.run([str(binary), str(path)], capture_output=True, text=True, check=True,
                             preexec_fn=all_cores).stdout.splitlines()
        if len(out) != len(chunks[k]):
            raise ValueError(f"tmalign_batch gave {len(out)} lines for {len(chunks[k])} tasks ({path})")
        for i, line in zip(chunks[k], out):
            a, b = line.split("\t")
            results[i] = (float(a), float(b))

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, range(len(chunks))))
    return results


def rescore(hits, queries: dict[str, Path], targets: dict[str, Path], binary: str, workers: int, scratch: Path,
            *, lengths: dict[str, int] | None = None, pinned_batch: str | None = None):
    """(query, target, score, tm1, tm2) per alignment, self-alignments dropped, and alignments of fewer than 3
    residue pairs, whose superposition TMalign -I refuses (it exits non-zero)"""
    hits = [h for h in hits if h[0] != h[1] and len(h[3]) >= 3]
    missing = {h[0] for h in hits if h[0] not in queries} | {h[1] for h in hits if h[1] not in targets}
    if missing:
        raise ValueError(f"{len(missing)} hit structures without a file, e.g. {sorted(missing)[:3]}")
    used = {h[0] for h in hits} | {h[1] for h in hits}
    if lengths is None:
        lengths = {name: len(read_ca(path)[0]) for name, path in {**queries, **targets}.items() if name in used}
    elif used - lengths.keys():
        raise ValueError('Missing supplied structure lengths')

    tasks = []
    for q, t, score, qi, ti in hits:
        if qi[-1] >= lengths[q] or ti[-1] >= lengths[t]:
            raise ValueError(f"{q} -> {t}: an alignment past the chains' {lengths[q]} / {lengths[t]} residues")
        tasks.append((queries[q], targets[t], *alignment_rows(lengths[q], lengths[t], qi, ti)))
    scores = rescore_batched(tasks, Path(pinned_batch) if pinned_batch else batch_binary(binary), workers, scratch)
    return [(q, t, score, *tm) for (q, t, score, _, _), tm in zip(hits, scores)]


def curve(rows: list[tuple], key, value, depth: int) -> dict:
    """Cumulative `value` over rows ranked by `key` descending (stable), as GetXYSum: the rank (1-based) of the
    last row with value >= 0.5 within the first `depth`, the sum over them, and the curve every STEP ranks."""
    ranked = sorted(rows, key=key, reverse=True)[:depth]
    total, last, count, points = 0.0, 0, 0, []
    for i, row in enumerate(ranked):
        if value(row) >= 0.5:
            last, count = i + 1, count + 1
        total += value(row)
        if i % STEP == 0 or i + 1 == len(ranked):
            points.append((i + 1, round(total, 4)))
    return {"depth": depth, "alignments": len(ranked), "last_rank_tm_ge_0.5": last, "count_tm_ge_0.5": count,
            "sum": round(total, 4), "curve": points}


def per_query(hits, depth: int | None):
    """Each query's first `depth` alignments by the tool's score (stable), GTalign's per-query cut (--nhits 4000)."""
    if depth is None:
        return hits
    kept, seen = [], {}
    for h in sorted(hits, key=lambda h: h[2], reverse=True):
        seen[h[0]] = seen.get(h[0], 0) + 1
        if seen[h[0]] <= depth:
            kept.append(h)
    return kept


def unconstrained(item: SearchBatch, artifact_dir: Path, workers: int) -> list[tuple]:
    """A tool without alignments (SSAlign): each query's first hits_per_query hits of its own ranking re-aligned by
    TM-align without -I, an upper bound on what its ranking holds. (query, target, score, tm1, tm2), ranked by score,
    ties in the tool's order."""
    import csv
    meta = item.metadata
    queries, targets = structure_files(item.query_dir), structure_files(Path(meta["structure_dir"]))
    grouped, serial = {}, 0
    with (artifact_dir / "ssalign_scores.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["query"] != r["target"]:
                grouped.setdefault(r["query"], []).append((r["query"], r["target"], float(r["SS_score"]), serial))
            serial += 1
    hits = [h for q in sorted(grouped) for h in grouped[q][:int(meta["hits_per_query"])]]
    binary = batch_binary(meta["TMalign"])
    chunks = [hits[i:i + 8] for i in range(0, len(hits), 8)]

    def run(k):
        task = artifact_dir / f"search-tasks-{k}.tsv"
        task.write_text("".join(f"{queries[q]}\t{targets[t]}\n" for q, t, _, _ in chunks[k]))
        out = subprocess.run([str(binary), "--search", str(task)], capture_output=True, text=True, check=True,
                             preexec_fn=all_cores).stdout.splitlines()
        task.unlink()
        return [(float(line.split("\t")[0]), float(line.split("\t")[1])) for line in out]
    with ThreadPoolExecutor(workers) as pool:
        scores = [v for part in pool.map(run, range(len(chunks))) for v in part]
    rows = sorted(zip(hits, scores), key=lambda x: (-x[0][2], x[0][3]))
    return [(q, t, s, a, b) for (q, t, s, _), (a, b) in rows]


def evaluate(item: SearchBatch, metrics: dict, artifact_dir: Path, algorithm: str) -> dict:
    meta = item.metadata
    if "alignments" not in metrics and (artifact_dir / "ssalign_scores.tsv").exists():
        rows = unconstrained(item, artifact_dir, usable_cpus())
        depth = meta["depths"]["querytm"]
        metrics["primary"] = round(sum(r[3] for r in rows[:depth]), 4)
        metrics["scorer"] = "TM-align without -I (upper bound)"
        (artifact_dir / "tmalign_scores.tsv").write_text("query\ttarget\tscore\ttm1\ttm2\n" + "".join(
            f"{q}\t{t}\t{s!r}\t{a}\t{b}\n" for q, t, s, a, b in rows))
        return metrics
    hits = read_alignments(hit_table(metrics))
    reported = len(hits)
    hits = per_query([h for h in hits if h[0] != h[1]], meta.get("hits_per_query"))
    under3 = sum(1 for h in hits if len(h[3]) < 3)
    from algorithms.sgseek.index.retention import temporary_directory
    with temporary_directory(prefix="tmalign-", dir=artifact_dir) as scratch:
        rows = rescore(hits, structure_files(item.query_dir), structure_files(Path(meta["structure_dir"])),
                       meta["TMalign"], min(meta.get('scoring_workers', usable_cpus()), usable_cpus()), Path(scratch),
                       pinned_batch=meta.get('TMalign_batch'))
    with (artifact_dir / "tmalign_scores.tsv").open("w") as handle:
        handle.write("query\ttarget\tscore\ttm1\ttm2\n")
        handle.writelines(f"{q}\t{t}\t{s!r}\t{a}\t{b}\n" for q, t, s, a, b in rows)
    tm1, best = (lambda r: r[3]), (lambda r: max(r[3], r[4]))
    depths = meta["depths"]
    report = {"algorithm": algorithm, "alignments_reported": reported, "hits_per_query": meta.get("hits_per_query"),
              "alignments": len(rows), "dropped_under_3_pairs": under3,
              "querytm": {"by_score": curve(rows, lambda r: r[2], tm1, depths["querytm"]),
                          "by_tm": curve(rows, tm1, tm1, depths["querytm"])},
              "besttm": {"by_score": curve(rows, lambda r: r[2], best, depths["besttm"]),
                         "by_tm": curve(rows, best, best, depths["besttm"])}}
    (artifact_dir / "tmalign_curves.json").write_text(json.dumps(report, indent=2) + "\n")
    metrics["primary"] = report["querytm"]["by_score"]["sum"]   # summed qTM of the first 30,000 alignments by score
    print(f"{algorithm}: {len(rows)} alignments; querytm last TM>=0.5 at {report['querytm']['by_score']['last_rank_tm_ge_0.5']}, "
          f"sum {report['querytm']['by_score']['sum']}; besttm last at {report['besttm']['by_score']['last_rank_tm_ge_0.5']}, "
          f"sum {report['besttm']['by_score']['sum']}", flush=True)
    return metrics
