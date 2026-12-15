"""SG-Seek's stage losses on TED-G3D 1M (the text's "SG-Seek returned 40.5 % of the topology positives at or above its
F_max cutoff"): each query's topology-positive targets classed found (returned at or above the query's F_max cutoff),
ranked_low (returned below it) or not_returned. aligned_dropped is 0 for SG-Seek: its hits table returns every target it
aligned or nominated. Same cut_at and labels as stage_losses.py (Foldseek's row); reads the grid cell's
normalized_hits.tsv and ted-g3d.json; runs no search.

    python scripts/analysis/sg_stage_losses.py [--run sg-ted-g3d-1000] [--out sg-stage-losses.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_losses as s  # noqa: E402
from benchmark import analysis as v  # noqa: E402
from datasets import ted_g3d as ev  # noqa: E402

CLASSES = ("found", "ranked_low", "aligned_dropped", "not_returned")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="sg-ted-g3d-1000", help="grid run id of an SG-Seek cell on TED-G3D 1M")
    p.add_argument("--out", type=Path, default=Path("sg-stage-losses.json"))
    a = p.parse_args()
    case = Path(v.read(v.R / "rows" / f"{a.run}.json")["case"])
    meta, truth, names, index, groups, top = s.prepared()
    rankings = ev.ranked_hits(case / "normalized_hits.tsv", meta["query_aliases"], truth)
    quality = json.load(open(case / "ted-g3d.json"))
    per = {}
    for q in sorted(rankings):
        code = tuple(meta["query_codes"][q].split("."))
        r = rankings[q]
        pos = np.full(len(names), -1, np.int64)
        pos[np.array([index[n] for n in r], np.int64)] = np.arange(len(r))
        symbols = [ev.relationship(code, truth[n]) for n in r]
        same = groups.get(code[:4], np.zeros(0, np.int64))
        tp = np.setdiff1d(top.get(code[:3], np.zeros(0, np.int64)), same)
        assert len(tp) == quality["all"][q]["positives"]["topology"]
        per[q] = {}
        for policy in ("optimistic", "conservative"):
            value, cut = s.cut_at(symbols, len(tp), "1", policy == "conservative")
            official = quality["all"][q][policy]["topology"]
            assert (value is None and official is None) or abs(value - official) <= 1e-12, (q, policy, value, official)
            present = pos[tp] >= 0
            state = np.where(present, np.where(pos[tp] <= cut, 0, 1), 3)
            per[q][policy] = dict(positives=int(len(tp)), fmax=value,
                                  counts=dict(zip(CLASSES, map(int, np.bincount(state, minlength=4)))))
    summary = {}
    for policy in ("optimistic", "conservative"):
        rec = [per[q][policy] for q in per if per[q][policy]["positives"] > 0]
        total = sum(r["positives"] for r in rec)
        summary[policy] = dict(queries=len(rec), positives=total,
                               pooled={c: sum(r["counts"][c] for r in rec) / total for c in CLASSES},
                               per_query={c: float(np.mean([r["counts"][c] / r["positives"] for r in rec]))
                                          for c in CLASSES})
    a.out.write_text(json.dumps(dict(case=str(case), summary=summary, per_query=per), indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
