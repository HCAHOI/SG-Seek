"""Collect the plotted values of Fig. 2, Fig. 3 and Fig. S1, for make_figures.py.

    python scripts/figures/figure_data.py [OUT_DIR] [--construction S7.json]     (OUT_DIR default results/figures)

Reads the grid's summary.json ({paths.grid}, `python -m benchmark grid report`): every method's sweep, SG-Seek at
B = 250..4000 among them. The grid supplies search time (preparation + process) in e2e_seconds. Writes homology.csv
and geometry.csv. With construction_cost.py's output (Table S7's commands), also nc-sweep.csv for Fig. S1: the
standard index at B = 250..4000 and each N_c index at B = 500, 1000 and 2000 (structural alignments per query,
end-to-end seconds, mean conservative topology and superfamily F_max), every value measured.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
from benchmark.config import path  # noqa: E402

ARGS = sys.argv[1:]
CONSTRUCTION = None
if "--construction" in ARGS:
    k = ARGS.index("--construction")
    CONSTRUCTION = Path(ARGS[k + 1])
    del ARGS[k:k + 2]
OUT = Path(ARGS[0]) if ARGS else ROOT / "results/figures"
HOMOLOGY = ("scop140", "cath34k", "ted-g3d", "ted-g3d-5m")
GEOMETRY = ("pdb20", "afdb590k-top1000")
RESEEK = {"fast": 0, "sensitive": 1, "verysensitive": 2}


def load(p):
    if not Path(p).is_file():
        print(f"missing {p}: its rows are left out")
        return None
    return json.loads(Path(p).read_text())


def levels(dataset, m):
    """Three plotted levels; TED-G3D has four values (optimistic pair, then conservative) and plots the conservative pair."""
    return m[2:] + [""] if dataset.startswith("ted-g3d") else m


def add(homology, geometry, dataset, series, setting, order, seconds, standard, run_id, m):
    row = dict(dataset=dataset, series=series, setting=setting, order=order, e2e_s=seconds, standard=int(standard), run_id=run_id)
    if dataset in HOMOLOGY:
        l1, l2, l3 = levels(dataset, list(m))
        homology.append(dict(row, level1=l1, level2=l2, level3=l3))
    elif dataset in GEOMETRY:
        geometry.append(dict(row, quality=m[0] if isinstance(m, list) else m))


homology, geometry = [], []
summary = load(path("grid") / "summary.json")
if summary:
    standard = summary["standard_settings"]
    for p in summary["points"]:
        if p["status"] != "ok" or "metrics" not in p or p["key"].startswith("sg-"):   # sg-<variant>: ablations
            continue
        order = RESEEK[p["setting"]] if p["key"] == "reseek" else p["e2e_seconds"] if p["key"] == "gtalign" else \
            p["setting"] if isinstance(p["setting"], int) else 0
        add(homology, geometry, p["dataset"], p["key"], p["setting"], order, p["e2e_seconds"],
            p["setting"] == standard.get(p["key"]), p["run_id"], p["metrics"]["primary"])

OUT.mkdir(parents=True, exist_ok=True)
for name, rows in (("homology.csv", homology), ("geometry.csv", geometry)):
    if rows:
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: (r["dataset"], r["series"], float(r["order"]))))
print(f"{len(homology)} homology and {len(geometry)} geometry points in {OUT}")

# Fig. S1: the N_c sweep against the standard index's B curve, from construction_cost.py's output
cost = load(CONSTRUCTION) if CONSTRUCTION else None
if cost:
    rows = [dict(index="standard", B=int(r["run_id"].rsplit("-", 1)[1]), alignments_per_query=r["alignments_per_query"],
                 e2e_s=r["e2e_seconds"], topology=r["mean"][0], superfamily=r["mean"][1])
            for r in cost["standard_curve"] if int(r["run_id"].rsplit("-", 1)[1]) >= 250]
    for nc, sweep in cost["sweep"].items():
        for b, s in sorted(sweep["searches"].items(), key=lambda kv: int(kv[0])):
            if isinstance(s, dict):
                rows.append(dict(index=f"nc{nc}", B=int(b), alignments_per_query=s["alignments_per_query"],
                                 e2e_s=s["e2e_seconds"], topology=s["mean"][0], superfamily=s["mean"][1]))
    with (OUT / "nc-sweep.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} N_c sweep points in {OUT / 'nc-sweep.csv'}")
