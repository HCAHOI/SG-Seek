"""Component ablations (Table S8): each variant sg-<variant>-<dataset>-1000 and the full configuration
sg-<dataset>-1000, both at B = 1000. Means per configuration; the star marks a paired 95% interval of full minus variant
that excludes zero (paired query bootstrap, 10,000 draws, seed 0; benchmark.fmax.paired). Homology levels: SCOP140
fold / superfamily / family; TED-G3D 1M conservative topology / superfamily. Geometry: AFDB590k P@10 per query
(qTM >= 0.5 among the first ten hits) from the grid's evaluation ({paths.grid}/quality).
    python scripts/analysis/ablation_effects.py OUT.json"""
import glob, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
from benchmark.config import path  # noqa: E402
T = ROOT
from benchmark import fmax as h
cr = h

R = T / "results"
VARIANTS = {"singleton": "TM-score clustering (vs singleton)", "no-graph": "graph walk", "3di": "learned letters (vs 3Di)",
            "letters": "candidate selection (vectors vs letters)", "progres": "SG-Seek vectors (vs Progres)",
            "no-bypass": "AA bypass", "key": "homology ranking (Eq. 1-2 vs TM_avg)"}
COLUMNS = {"scop140": [0, 1, 2], "ted-g3d": [2, 3]}


def values(rid, d):
    q, v = cr.per_query(d, cr.case_dir(R / rid, d))
    return q, v[:, COLUMNS[d]]


out = {"levels": {"scop140": ["fold", "superfamily", "family"], "ted-g3d": ["topology (cons.)", "superfamily (cons.)"],
                  "afdb590k-top1000": ["P@10"]}, "rows": {}}
for d in ("scop140", "ted-g3d"):
    fq, full = values(f"sg-{d}-1000", d)
    for variant, label in VARIANTS.items():
        rid = f"sg-{variant}-{d}-1000"
        q, v = values(rid, d)
        assert q == fq
        row = dict(run_id=rid, component=label, variant_mean=np.nanmean(v, axis=0).tolist(),
                   full_mean=np.nanmean(full, axis=0).tolist(), same_B=h.paired(full, v))
        out["rows"][f"{d}/{variant}"] = row
        print(d, variant, [round(x, 4) for x in row["variant_mean"]], "full minus variant",
              [[round(x, 4) for x in m[:3]] for m in row["same_B"]], flush=True)


def recall(rid):
    return json.load(open(path("grid") / "quality" / f"{rid}.json"))["metrics"]["per_query"]


base = recall("sg-afdb590k-top1000-1000")
for variant in ("singleton", "no-graph", "3di", "letters", "progres", "no-bypass"):
    rid = f"sg-{variant}-afdb590k-top1000-1000"
    pq = recall(rid)
    qs = sorted(q for q in base if isinstance(base[q].get("p_at_10"), (int, float))
                and isinstance(pq.get(q, {}).get("p_at_10"), (int, float)))
    a = np.array([[base[q]["p_at_10"]] for q in qs])
    b = np.array([[pq[q]["p_at_10"]] for q in qs])
    out["rows"][f"afdb590k-top1000/{variant}"] = dict(run_id=rid, component=VARIANTS[variant], queries=len(qs),
        full_mean=float(a.mean()), variant_mean=float(b.mean()), same_B=h.paired(a, b))
    print("afdb", variant, round(float(a.mean()), 4), round(float(b.mean()), 4), [round(x, 4) for x in h.paired(a, b)[0][:3]], len(qs), flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
