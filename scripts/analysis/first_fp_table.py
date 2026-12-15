"""Table S5: first-FP sensitivity (first_fp.py's scoring) of SG-Seek's SCOP140 and CATH runs (sg-<d>-<B>), with paired
query bootstrap (10,000 draws, seed 0) against each standard-setting baseline: per-query values from first_fp.py's
first-fp.json, or, for rows it lacks, scored here from the row's ordered_querywise lists.
    python scripts/analysis/first_fp_table.py OUT.json"""
import json, sys, glob
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
from benchmark.config import path  # noqa: E402
import first_fp as f  # noqa: E402
T = ROOT / "results"
base = json.load(open(path("grid") / "first-fp.json"))
STD = {"scop140": ["fs-scop140-2000", "fsclu-scop140-2000", "gtalign-scop140-s9-p03",
                   "tmalign-scop140-exhaustive", "dali-scop140-exhaustive", "ssalign-scop140-2000",
                   "reseek-scop140-sensitive", "plmsearch-scop140-plmsearch", "tmvec-scop140-1000",
                   "dali-hier-scop140-hierarchical"],
       "cath34k": ["fs-cath34k-2000", "fsclu-cath34k-2000", "gtalign-cath34k-s9-p03",
                   "tmalign-cath34k-exhaustive", "ssalign-cath34k-2000", "reseek-cath34k-sensitive",
                   "plmsearch-cath34k-plmsearch", "tmvec-cath34k-1000"]}
ROWS = path("grid") / "rows"
out = {"runs": {}, "baselines": {}, "paired": {}}
rng_seed = 0
for d in ("scop140", "cath34k"):
    table, index, counts = f.labels(d)
    for b in (250, 500, 1000, 2000, 4000):
        rid = f"sg-{d}-{b}"
        case = Path(glob.glob(str(T / rid / f"raw/*/{d}/repeat-0/case-0000"))[0])
        ref = f.native(case)
        per, worst = {}, 0.0
        for q in sorted((case / "ordered_querywise").iterdir()):
            per[q.name] = f.score_query(q, table, index, counts)
            for k in range(3):
                if per[q.name][k] is not None and ref.get(q.name, [None] * 3)[k] is not None:
                    worst = max(worst, abs(round(per[q.name][k][0] + 1e-12, 2) - ref[q.name][k]))
        means = {}
        for k, lv in enumerate(f.LEVELS):
            v = [x[k] for x in per.values() if x[k] is not None]
            means[lv] = dict(fmax=sum(a for a, _ in v) / len(v), first_fp=sum(c for _, c in v) / len(v), queries=len(v))
        out["runs"][rid] = dict(dataset=d, means=means, fmax_check_max_abs_difference=worst, per_query=per)
        print(rid, " ".join(f"{lv[:2]} {m['fmax']:.3f}/{m['first_fp']:.3f}" for lv, m in means.items()), f"check {worst:.3f}", flush=True)
    sg = out["runs"][f"sg-{d}-1000"]["per_query"]
    for other in STD[d]:
        if other in base:
            op = base[other]["per_query"]
        else:
            case = Path(json.load(open(ROWS / f"{other}.json"))["case"])
            op = {q.name: f.score_query(q, table, index, counts) for q in sorted((case / "ordered_querywise").iterdir())}
        bm = {}
        for k, lv in enumerate(f.LEVELS):
            v = [x[k] for x in op.values() if x and x[k] is not None]
            bm[lv] = dict(fmax=sum(a for a, _ in v) / len(v), first_fp=sum(c for _, c in v) / len(v), queries=len(v))
        out["baselines"][other] = dict(dataset=d, source="first-fp.json" if other in base else "scored here", means=bm)
        res = []
        for k, lv in enumerate(f.LEVELS):
            qs = [q for q in sg if sg[q][k] is not None and op.get(q) and op[q][k] is not None]
            for j, name in ((0, "fmax"), (1, "first_fp")):
                diff = np.array([sg[q][k][j] - op[q][k][j] for q in qs])
                rng = np.random.default_rng(rng_seed)
                boots = diff[rng.integers(0, len(diff), (10000, len(diff)))].mean(1)
                res.append(dict(level=lv, metric=name, mean=float(diff.mean()), lo=float(np.percentile(boots, 2.5)),
                                hi=float(np.percentile(boots, 97.5)), queries=len(qs),
                                other_mean=float(np.mean([op[q][k][j] for q in qs]))))
        out["paired"][f"sg-{d}-1000 - {other}"] = res
        print(f"  vs {other}: " + "; ".join(f"{r['level'][:2]} {r['metric'][:2]} {r['mean']:+.3f}[{r['lo']:+.3f},{r['hi']:+.3f}] ({r['other_mean']:.3f})" for r in res), flush=True)
Path(sys.argv[1]).write_text(json.dumps(out) + "\n")
