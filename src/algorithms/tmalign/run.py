"""Exhaustive TM-align search: every query against every target, TMalign's own -dir2 batch mode, spread over worker
processes by (query, target chunk); writes one row per pair (query, target, TM1, TM2) and, with --alignments, each
pair's alignment as TMalign prints it (-outfmt 1).

    python -m algorithms.tmalign.run --tmalign TMalign --queries DIR --targets DIR --out DIR --workers N [--alignments]
"""
import argparse
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

CHUNK = 2000


def task(args):
    binary, query, targets, chunk_list, out, alignments = args
    fmt = "1" if alignments else "2"
    result = subprocess.run([binary, query, "-dir2", targets + "/", chunk_list, "-outfmt", fmt],
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"TMalign {query} {chunk_list}: exit {result.returncode}: {result.stderr[-500:]}")
    Path(out).write_text(result.stdout)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tmalign", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--targets", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--alignments", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir(exist_ok=True)
    targets = sorted(f.name for f in Path(a.targets).iterdir() if f.is_file())
    lists = []
    for i in range(0, len(targets), CHUNK):
        path = out / "chunks" / f"{i // CHUNK:05d}.list"
        path.write_text("\n".join(targets[i:i + CHUNK]) + "\n")
        lists.append(path)
    queries = sorted(f for f in Path(a.queries).iterdir() if f.is_file())
    jobs = [(a.tmalign, str(q), a.targets, str(c), str(out / "parts" / f"{qi:05d}-{ci:05d}.txt"), a.alignments)
            for qi, q in enumerate(queries) for ci, c in enumerate(lists)]
    with ProcessPoolExecutor(a.workers) as pool:
        for future in as_completed([pool.submit(task, j) for j in jobs]):
            future.result()
    (out / "complete").write_text(f"{len(queries)} queries x {len(targets)} targets, {len(jobs)} tasks\n")


if __name__ == "__main__":
    os.nice(0)
    main()
