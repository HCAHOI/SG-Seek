"""Sensitivity up to the first false positive (Foldseek's SCOPe measure) beside the native querywise F_max, for every
completed SCOP140 and CATH cell of the measurement grid. Untimed.

    python first_fp.py          (writes first-fp.json under the grid path)

Both read each run's ordered_querywise/<query> lists (the ranking the native evaluator read) and the benchmark's own
labels (combinetable, the query list), with the evaluator's classes: a level's true positives are that level's
matches only (fold: same fold, other superfamily; superfamily: same superfamily, other family; family: same family),
a false positive is a different fold, everything else is skipped. Per query and level, first-FP sensitivity is the
level's true positives ranked above the first false positive over the level's true targets; queries without true
targets are left out, as the evaluator leaves them out of F_max. F_max is recomputed the same way and checked
against fmax.txt, so the two measures differ only in how a ranking is scored.
"""
import json
from pathlib import Path

from benchmark import analysis as t
from benchmark.timing import grid_search_seconds

R = t.R
LEVELS = ("fold", "superfamily", "family")
SYMBOL = {"1": 0, "2": 1, "3": 2}


def labels(ds):
    from datasets import manifest
    meta = manifest.read(ds)
    table = {}
    counts = None
    for line in open(meta["combinetable.pdb70"]):
        fields = line.split()
        table[fields[0]] = fields[1]
        if counts is None:
            counts = [[0, 0, 0] for _ in fields[1]]
        for i, c in enumerate(fields[1]):
            if c in SYMBOL:
                counts[i][SYMBOL[c]] += 1
    index = {}
    for i, line in enumerate(open(meta["scope_140_targets.list"])):
        fields = line.split()
        index[fields[0]] = i
        if len(fields) > 2:
            index[fields[2]] = i
    return table, index, counts


def score_query(path, table, index, counts):
    i = index[path.name]
    true = counts[i]
    p, tp, fmax, first = [0, 0, 0], [0, 0, 0], [0.0, 0.0, 0.0], [None, None, None]
    for line in open(path):
        fields = line.split()
        if not fields or fields[0] not in table:
            continue
        r = table[fields[0]][index[fields[1]]]
        if r == ".":
            continue
        if r == "-":
            p = [x + 1 for x in p]
            first = [tp[k] if first[k] is None else first[k] for k in range(3)]
            continue
        k = SYMBOL[r]
        p[k] += 1
        tp[k] += 1
        if true[k]:
            pr, rc = tp[k] / p[k], tp[k] / true[k]
            fmax[k] = max(fmax[k], 2 * pr * rc / (pr + rc))
    first = [tp[k] if first[k] is None else first[k] for k in range(3)]
    return [(fmax[k], first[k] / true[k]) if true[k] else None for k in range(3)]


def native(case):
    """The evaluator's per-query F_max (two decimals), for the check."""
    out = {}
    for line in (Path(case) / "fmax.txt").read_text().splitlines():
        f = line.split("\t")
        if len(f) >= 23 and f[1]:
            out[f[1]] = [float(f[c]) if f[c] else None for c in (3, 10, 17)]
    return out


def main():
    cache, results = {}, {}
    for path in sorted((R / "rows").glob("*.json")):
        row = t.read(path)
        if path.stem != row.get("run_id") or row.get("status") != "ok" or row.get("profile") or row.get("kind", "search") != "search":
            continue
        if row.get("dataset") not in ("scop140", "cath34k") or not row.get("case"):
            continue
        case = Path(row["case"])
        if row["dataset"] not in cache:
            cache[row["dataset"]] = labels(row["dataset"])
        table, index, counts = cache[row["dataset"]]
        reference = native(case)
        per, worst = {}, 0.0
        for q in sorted((case / "ordered_querywise").iterdir()):
            per[q.name] = score_query(q, table, index, counts)
            for k in range(3):
                if per[q.name][k] is not None and reference.get(q.name, [None] * 3)[k] is not None:
                    worst = max(worst, abs(round(per[q.name][k][0] + 1e-12, 2) - reference[q.name][k]))
        means = {}
        for k, level in enumerate(LEVELS):
            v = [x[k] for x in per.values() if x[k] is not None]
            means[level] = dict(fmax=sum(a for a, _ in v) / len(v), first_fp=sum(b for _, b in v) / len(v), queries=len(v))
        results[row["run_id"]] = dict(dataset=row["dataset"], method=row.get("key"), setting=row["setting"],
                                      stats=row.get("stats"), e2e_seconds=grid_search_seconds(row), means=means,
                                      fmax_check_max_abs_difference=worst, per_query=per)
        print(row["run_id"], " ".join(f"{level[:2]} {m['fmax']:.3f}/{m['first_fp']:.3f}" for level, m in means.items()),
              f"check {worst:.3f}", flush=True)
    t.save(R / "first-fp.json", results)


if __name__ == "__main__":
    with t.exclusive():
        main()
