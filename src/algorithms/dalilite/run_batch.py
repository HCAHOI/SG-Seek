#!/usr/bin/env python3
"""DaliLite's database search over a query list by independent serial dali.pl processes, one directory each (Dali
writes its working files and <query>.txt into the current directory)."""
from __future__ import annotations

import argparse
import queue
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FAILURES = ("ERROR running", "Segmentation fault", "STOP # ERROR:", "STOP: ", "BLAST job failed", "curl: (")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--dali", required=True)
    parser.add_argument("--query-list", type=Path, required=True)
    parser.add_argument("--db", required=True)
    parser.add_argument("--dat1", required=True)
    parser.add_argument("--dat2", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, required=True)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("--jobs must be positive")

    lines = [line for line in args.query_list.read_text().splitlines() if line.split()]
    lines.sort(key=lambda code: -(Path(args.dat1) / f"{code}.dat").stat().st_size)
    pending: queue.SimpleQueue[str] = queue.SimpleQueue()
    for line in lines:
        pending.put(line)
    jobs = min(args.jobs, len(lines))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    extra = args.args[1:] if args.args[:1] == ["--"] else args.args

    def run(index: int) -> int:
        work = args.output_dir / f"job-{index:03d}"
        work.mkdir()
        (work / "DAT1").symlink_to(Path(args.dat1).resolve(), target_is_directory=True)
        (work / "DAT2").symlink_to(Path(args.dat2).resolve(), target_is_directory=True)
        worst = 0
        while True:
            try:
                code = pending.get_nowait()
            except queue.Empty:
                return worst
            with (work / "queries.list").open("a") as listed:
                listed.write(code + "\n")
            (work / "query.list").write_text(code + "\n")
            command = [args.dali, "--query", "query.list", "--db", args.db, "--dat1", "./DAT1/", "--dat2", "./DAT2/",
                       *extra]
            with (work / "stdout.log").open("a") as stdout, (work / "stderr.log").open("a") as stderr:
                result = subprocess.run(command, cwd=work, stdout=stdout, stderr=stderr)
            errors = (work / "stderr.log").read_text(errors="replace")
            worst = max(worst, result.returncode or int(any(marker in errors for marker in FAILURES)))

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        codes = list(pool.map(run, range(jobs)))
    return max(codes, default=0)


if __name__ == "__main__":
    raise SystemExit(main())
