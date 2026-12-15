"""Marks of Tables S3 (F_max) and S4 (sensitivity up to the first false positive): per accuracy column, the method with
the highest printed value (bold) against those at the second highest (underlined), paired query bootstrap
(benchmark.fmax.paired: 10,000 draws, seed 0); * when every interval excludes zero. The standard-setting points of
Fig. 2 (figure_data.py's homology.csv), each scored from its grid cell's ranked lists through benchmark.fmax; TED-G3D:
the conservative label policy (the table's); first false positive: SCOP140 and CATH, by first_fp.py's rule.

    python scripts/analysis/best_vs_second.py results/figures/homology.csv OUT.json
"""
import csv, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from benchmark import fmax
from benchmark.config import path

DATASETS = ("scop140", "cath34k", "ted-g3d", "ted-g3d-5m")


def case_of(rid):
    """The ranked lists of grid cell rid (its row's case directory)."""
    return Path(json.load(open(path("grid") / "rows" / f"{rid}.json"))["case"])


def first_fp(sym, cells):
    """Per level: the level's positives ranked above the first false positive (a different fold or topology; with
    unknown labels counted as false, also an unlabelled target), over the level's positives."""
    out = []
    for k, total, unknown in cells:
        if not total:
            out.append(np.nan); continue
        stop = (sym == fmax.FP) | ((sym == fmax.UNKNOWN) if unknown else False)
        end = int(np.argmax(stop)) if stop.any() else len(sym)
        out.append(float((sym[:end] == k).sum()) / total)
    return out


def job(row):
    ds, rid = row["dataset"], row["run_id"]
    ted = ds.startswith("ted")
    lists, symbols, cells = (fmax.ted_inputs if ted else fmax.native_inputs)(ds, case_of(rid))
    qs = sorted(lists)
    fm = np.full((len(qs), 4 if ted else 3), np.nan); ff = np.full_like(fm, np.nan)
    for i, q in enumerate(qs):
        t, s = lists[q]; c = cells(q)
        if not t:
            fm[i] = ff[i] = [0.0 if n else np.nan for _k, n, _u in c]; continue
        o = np.argsort(-s, kind="stable"); sym = symbols(q, [t[j] for j in o])
        fm[i] = [np.nan if v is None else v for v in fmax.fmax(sym, c)]
        ff[i] = first_fp(sym, c)
    if ted:
        fm, ff = fm[:, 2:], None   # conservative topology, superfamily
    return ds, row["series"], qs, fm, ff


if __name__ == "__main__":
    rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["standard"] == "1"
            and r["dataset"] in DATASETS and r["series"] not in ("fsdeep", "fsclu-deep")]
    with Pool(4) as p:
        res = p.map(job, rows)
    out = {}
    for ds in DATASETS:
        R = {r[1]: r for r in res if r[0] == ds}
        if not R:
            continue
        qs = next(iter(R.values()))[2]
        assert all(r[2] == qs for r in R.values()), ds
        for measure, idx in (("fmax", 3), ("first_fp", 4)):
            if measure == "first_fp" and ds.startswith("ted"):
                continue
            for k in range(R[next(iter(R))][idx].shape[1]):
                means = {m: float(np.nanmean(r[idx][:, k])) for m, r in R.items()}
                printed = sorted({round(v, 3) for v in means.values()}, reverse=True)
                best = [m for m in means if round(means[m], 3) == printed[0]]
                second = [m for m in means if round(means[m], 3) == printed[1]]
                tests = {f"{b} - {s}": fmax.paired(R[b][idx][:, k:k + 1], R[s][idx][:, k:k + 1])[0]
                         for b in best for s in second} if len(best) == 1 else {}
                star = bool(tests) and all(lo > 0 or hi < 0 for _m, lo, hi, _n in tests.values())
                key = f"{ds} {measure} {k}"
                out[key] = dict(means={m: round(v, 4) for m, v in means.items()}, best=best, second=second,
                                tests=tests, star=star)
                print(key, "best", best, round(means[best[0]], 3), "second", second, round(means[second[0]], 3),
                      " ".join(f"{t}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]" for t, (m, lo, hi, n) in tests.items()),
                      "*" if star else "")
    json.dump(out, open(sys.argv[2], "w"), indent=1)
