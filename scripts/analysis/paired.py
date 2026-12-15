"""Per-query F_max of runs of one dataset at full precision (benchmark.fmax), and each run minus the first with a paired
query bootstrap (10,000 draws, seed 0): the paired differences of Table S4 and of the text.

    python scripts/analysis/paired.py DATASET results/<run-id> [results/<run-id> ...] --out FILE
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmark import fmax as h


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dataset")
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    result = {"dataset": a.dataset, "levels": h.LEVELS[a.dataset], "runs": {}}
    base = None
    for run in a.runs:
        case = h.case_dir(run, a.dataset)
        queries, values = h.per_query(a.dataset, case)
        summary = json.loads((run / "summary.json").read_text())
        seconds = [v["batch_seconds_mean"] for k, v in summary["algorithms"].items() if k.endswith("/" + a.dataset)]
        row = {"case": str(case), "mean": [float(np.nanmean(values[:, k])) for k in range(values.shape[1])],
               "e2e_seconds": seconds[0] if seconds else None}
        if base is None:
            base = (queries, values)
        else:
            if queries != base[0]:
                raise SystemExit("query sets differ")
            row["minus_first"] = h.paired(values, base[1])
        result["runs"][run.name] = row
        star = lambda d: "*" if d[1] > 0 or d[2] < 0 else " "   # noqa: E731
        print(f"{run.name:28s} " + " ".join(f"{m:.4f}" for m in row["mean"]) + f" | e2e {row['e2e_seconds']}"
              + (" | " + " ".join(f"{d[0]:+.4f}{star(d)}" for d in row["minus_first"]) if "minus_first" in row else ""),
              flush=True)
    a.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
