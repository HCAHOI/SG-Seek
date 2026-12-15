"""Table S7, Fig. S1 and Section S4.5: construction cost of the superposition graph on TED-G3D 1M (index-cost sweep,
projected costs and the fragment-grid refinement).

1. Sweep: each N_c index (index ted-g3d-ncN, 1000-long k-mer list): build seconds, superpositions, representatives,
   graph edges; searches at B = 500/1000/2000: structural alignments (compose pass 1 + pass 2 pairs dispatched),
   end-to-end seconds and F_max (conservative topology / superfamily); the standard index's searches at
   B = 250..4000 (sg-ted-g3d-B) likewise.
2. Cost: superpositions of a build that superposes every structure onto every eligible representative (the standard
   index's representatives and build order), and of an all-pairs graph, at the standard build's measured rate.
3. Grid refinement: the index built on sgseek's fragment grids (index ted-g3d-grid) and searched at B = 1000 with
   --soft-refinement=0: F_max, and its difference from the standard index at the same B (paired query bootstrap,
   10,000 draws, seed 0; benchmark.fmax.paired).

Reads the workspace of `benchmark grid run` (results/, {paths.index}, {paths.grid}).

    python scripts/analysis/construction_cost.py S7.json"""

import argparse
import json
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
from benchmark import fmax as h  # noqa: E402
from benchmark.config import path  # noqa: E402
from benchmark.timing import grid_search_seconds, read  # noqa: E402


class Layout:
    """Where a workspace keeps search results, indexes and grid rows. One workspace by default; --efficiency-dir and
    --standard-dir read a sweep and the standard curve from two task directories (tree/results, idx, grid)."""
    def __init__(self, d=None):
        self.results = Path(d) / "tree/results" if d else ROOT / "results"
        self.idx = Path(d) / "idx" if d else path("index")
        self.grid = Path(d) / "grid" if d else path("grid")
        self.cache = (Path(d) if d else path("grid")) / "cache"
        self.probe = (Path(d) if d else path("grid")) / "probe"


ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("out", type=Path)
ap.add_argument("--efficiency-dir")
ap.add_argument("--standard-dir")
opts = ap.parse_args()
EFF, STD, OUT = Layout(opts.efficiency_dir), Layout(opts.standard_dir), opts.out
D = "ted-g3d"
COLS = [2, 3]
LEVELS = ["topology (cons.)", "superfamily (cons.)"]
NC = [10, 20, 50, 100]
BUDGETS = [500, 1000, 2000]
DATA = path("data") / "processed" / D


def cached(res, rid):
    c = EFF.cache / f"{rid}.npz"
    return np.load(c) if res == EFF.results and c.exists() else None


def cost(res, rid):
    z = cached(res, rid)
    if z is not None:
        return int(z["alignments"])
    t = json.load(open(h.case_dir(res / rid, D) / "twostage.json"))
    return int((t.get("compose_pass1") or {}).get("pairs_dispatched") or 0) + int(t.get("pairs_dispatched") or 0)


def values(res, rid):
    z = cached(res, rid)
    if z is not None:
        return z["q"].tolist(), z["v"][:, COLS]
    q, v = h.per_query(D, h.case_dir(res / rid, D))
    return q, v[:, COLS]


def table(diff):
    return {lvl: dict(zip(("mean", "low", "high", "queries"), [round(x, 4) for x in m[:3]] + [m[3]]))
            for lvl, m in zip(LEVELS, diff)}


def e2e(grid, rid):
    p = grid / "rows" / f"{rid}.json"
    seconds = grid_search_seconds(read(p)) if p.exists() else None
    return round(seconds, 1) if seconds is not None else None


out = {"method": __doc__}
# the standard index's curve
std_res = STD.results
curve = [f"sg-{D}-{b}" for b in (250, 500, 1000, 2000, 4000)]
cq, cv, cc = None, [], []
for rid in curve:
    q, x = values(std_res, rid)
    cq = cq or q
    assert q == cq
    cv.append(x)
    cc.append(cost(std_res, rid))
out["standard_curve"] = [dict(run_id=r, alignments=c, alignments_per_query=round(c / len(cq), 1),
                              mean=[round(float(m), 4) for m in np.nanmean(x, 0)], e2e_seconds=e2e(STD.grid, r))
                         for r, c, x in zip(curve, cc, cv)]


def build_stats(idx, exec_dir):
    c = EFF.cache / f"index-{idx.name.rsplit('-', 1)[-1]}.json"
    if idx.parent == EFF.idx and c.exists():
        b = json.load(open(c))
        edges = b["graph_edges"]
    else:
        b = json.load(open(idx / "clu/build.json"))
        edges = int(len(np.load(idx / "graph.npz", allow_pickle=True)["dst"]))
    ex = json.load(open(exec_dir / "execution.json")) if (exec_dir / "execution.json").exists() else {}
    stdout = (exec_dir / "stdout.txt").read_text() if (exec_dir / "stdout.txt").exists() else ""
    stages = {m.group(1): float(m.group(2)) for m in re.finditer(r"^-- ([a-z ]+): ([0-9.]+) s", stdout, re.M)}
    return dict(representatives=b["representatives"], superpositions=b["pairs_verified"],
                superpositions_per_structure=round(b["pairs_verified"] / b["entries"], 2),
                superposition_seconds=round(b["verify_seconds"], 1), seed_seconds=round(b["seed_seconds"], 1),
                clustering_seconds=b["seconds"], graph_edges=edges,
                build_seconds=round(ex.get("runtime_seconds", float("nan")), 1), stages=stages, list=b["list"], k=b["k"])


out["standard_build"] = build_stats(STD.idx / D, STD.results / "index-ted-g3d/index-build")
res = EFF.results


def search(rid, b):
    """One search of a variant index, and its difference from the standard index at the same B."""
    q, x = values(res, rid)
    assert q == cq
    c = cost(res, rid)
    s = dict(run_id=rid, alignments=c, alignments_per_query=round(c / len(cq), 1), e2e_seconds=e2e(EFF.grid, rid),
             mean=[round(float(m), 4) for m in np.nanmean(x, 0)])
    s["minus_standard_same_B"] = table(h.paired(x, cv[curve.index(f"sg-{D}-{b}")]))
    return s


sweep = {}
res = EFF.results
for n in NC:
    v = f"nc{n}"
    row = build_stats(EFF.idx / f"{D}-{v}", res / f"index-{D}-{v}" / "index-build")
    row["searches"] = {}
    for b in BUDGETS:
        rid = f"sg-{v}-{D}-{b}"
        if not (res / rid).exists() and cached(res, rid) is None:
            row["searches"][b] = "missing"
            continue
        row["searches"][b] = search(rid, b)
    sweep[n] = row
out["sweep"] = sweep
# grid instead of soft refinement: the index built with --refinement grid and searched with --soft-refinement=0
if (EFF.cache / "sg-grid-ted-g3d-1000.npz").exists() or (res / "sg-grid-ted-g3d-1000").exists():
    g = build_stats(EFF.idx / f"{D}-grid", res / f"index-{D}-grid" / "index-build")
    g["searches"] = {1000: search(f"sg-grid-{D}-1000", 1000)}
    out["grid_refinement"] = g

# probe
P = EFF.probe
if (P / "probe.npz").exists():
    z = np.load(P / "probe.npz")
    nmax = 0
    names = {}
    for line in open(DATA / "db/targets.lookup"):
        k, name, _ = line.rstrip("\n").split("\t")
        names[name] = int(k)
        nmax = max(nmax, int(k))
    sf_id, topo_id = np.full(nmax + 1, -1, np.int64), np.full(nmax + 1, -1, np.int64)
    sf_codes, topo_codes = {}, {}
    for line in list(open(DATA / "truth.tsv"))[1:]:
        name, code = line.rstrip("\n").split("\t")
        if name in names and code:
            sf_id[names[name]] = sf_codes.setdefault(code, len(sf_codes))
            topo_id[names[name]] = topo_codes.setdefault(".".join(code.split(".")[:3]), len(topo_codes))
    q, t = z["q"].astype(np.int64), z["t"].astype(np.int64)
    tmin = np.minimum(z["tmq"], z["tmr"])
    # each pair's k-mer rank: its position in the structure's candidate list (1000 long, the build's filters)
    rq, rt = z["rank_q"].astype(np.int64), z["rank_t"].astype(np.int64)
    starts = np.flatnonzero(np.r_[True, rq[1:] != rq[:-1]])
    pos_in_list = np.arange(len(rq)) - np.repeat(starts, np.diff(np.r_[starts, len(rq)]))
    code_l = rq << 32 | rt
    o = np.argsort(code_l)
    code_l, pos_in_list = code_l[o], pos_in_list[o]
    code_p = q << 32 | t
    at = np.minimum(np.searchsorted(code_l, code_p), len(code_l) - 1)
    r = np.where(code_l[at] == code_p, pos_in_list[at], 10 ** 6)
    same_topo = (topo_id[q] >= 0) & (topo_id[q] == topo_id[t])
    same_sf = (sf_id[q] >= 0) & (sf_id[q] == sf_id[t])
    groups = {"random": np.load(P / "random.npy"), "query topology": np.load(P / "positives.npy")}
    probe = {"pairs": int(z["pairs"]), "seconds": round(float(z["seconds"]), 1),
             "sampled": int(len(z["sample"])), "groups": {}}
    # pairs sorted by structure, for the best join
    oq = np.lexsort((-tmin, q))
    first_of = np.flatnonzero(np.r_[True, q[oq][1:] != q[oq][:-1]])
    best = oq[first_of]  # each structure's highest TM_min pair
    best_q = q[best]
    for gname, keys in groups.items():
        m = np.isin(q, keys)
        gr = {}
        for sel_name, sel in (("all pairs", m), ("same topology", m & same_topo), ("same superfamily", m & same_sf)):
            gr[sel_name] = {}
            for tau in (0.3, 0.4, 0.5, 0.6):
                e = sel & (tmin >= tau)
                n = int(e.sum())
                gr[sel_name][f"TM_min>={tau}"] = dict(
                    pairs=n, per_structure=round(n / len(keys), 2),
                    **{f"recall_Nc{c}": round(float((r[e] < c).mean()), 4) if n else None for c in NC},
                    in_list_1000=round(float((r[e] < 1000).mean()), 4) if n else None)
        bm = np.isin(best_q, keys) & (tmin[best] >= 0.5)
        bj = {"structures": int(len(keys)), "with_a_representative_at_0.5": int(bm.sum())}
        bj.update({f"best_in_Nc{c}": round(float((r[best][bm] < c).mean()), 4) if bm.any() else None for c in NC})
        bj["best_in_list_1000"] = round(float((r[best][bm] < 1000).mean()), 4) if bm.any() else None
        # a structure with a representative at 0.5 that the build left as its own representative
        rep_of = dict(zip(z["sample"].tolist(), z["rep_of_q"].tolist()))
        own = np.array([rep_of[int(k)] == int(k) for k in best_q[bm]])
        bj["left_unjoined"] = round(float(own.mean()), 4) if bm.any() else None
        gr["best join"] = bj
        probe["groups"][gname] = gr
    out["probe"] = probe

# cost of the exhaustive variants: every structure superposed onto every representative before it in the build order
# and at most twice as long, counted over the representatives of a built index (the standard one; N_c = 100's, whose
# clustering is closer to what superposing onto every representative would give), and of an all-pairs graph; at the
# standard build's measured rate
sizes = {}
for line in open(DATA / "db/targets.index"):
    k, _, s_ = line.split()
    sizes[int(k)] = int(s_) - 2
keys = np.array(sorted(sizes), np.int64)
lengths = np.array([sizes[k] for k in keys.tolist()], np.int64)
order = np.lexsort((keys, -lengths))
pos = np.empty(len(order), np.int64)
pos[order] = np.arange(len(order))
row_of = {k: i for i, k in enumerate(keys.tolist())}
std = out["standard_build"]
rate = std["superpositions"] / std["superposition_seconds"]
N = len(keys)
out["cost"] = dict(structures=N, rate_per_second=round(rate),
                   standard=dict(superpositions=std["superpositions"], seconds=std["superposition_seconds"]),
                   all_pairs=dict(superpositions=N * (N - 1) // 2, gpu_days=round(N * (N - 1) / 2 / rate / 86400, 1)),
                   every_representative={})
for name, idx in (("standard", STD.idx / D), ("nc100", EFF.idx / f"{D}-nc100")):
    if not (idx / "clu/clu.tsv").exists():
        continue
    clu = np.loadtxt(idx / "clu/clu.tsv", dtype=np.int64)
    reps = np.unique(clu[:, 0])
    rr = np.array([row_of[k] for k in reps.tolist()])
    rep_pos = np.sort(pos[rr])
    rep_len_desc = np.sort(lengths[rr])[::-1]
    before = np.searchsorted(rep_pos, pos)
    too_long = np.searchsorted(-rep_len_desc, -2 * lengths, side="left")
    eligible = np.maximum(before - too_long, 0)
    out["cost"]["every_representative"][name] = dict(index=str(idx), representatives=len(reps),
                                                     superpositions=int(eligible.sum()),
                                                     per_structure=round(float(eligible.mean()), 1),
                                                     gpu_days=round(eligible.sum() / rate / 86400, 1))
# TED-G3D 5M alignments per query at the standard setting
for b in (1000,):
    rid = f"sg-{D}-5m-{b}"
    t = json.load(open(h.case_dir(std_res / rid, f"{D}-5m") / "twostage.json"))
    c = int((t.get("compose_pass1") or {}).get("pairs_dispatched") or 0) + int(t.get("pairs_dispatched") or 0)
    out[f"ted-g3d-5m_B{b}"] = dict(alignments=c, alignments_per_query=round(c / 550, 1))
OUT.write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: out[k] for k in out if k != "method"}, indent=1)[:6000])
