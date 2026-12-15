"""Per-query F_max of a run at full precision, from the run's own final lists, and paired query-bootstrap differences.

The native SCOP140/CATH evaluator prints each query's F_max to two decimals; this recomputes it with the same
recurrence (a level's P counts its own true positives and the false positives, and under TED-G3D's conservative
policy the unknown targets; other levels' positives do not enter) from the ordered lists the evaluator read
(ordered_querywise for SCOP140 / CATH, normalized_hits for TED-G3D). SG-Seek's points and every paired difference
of the paper use it.
"""
from __future__ import annotations

import glob
from collections import Counter
from pathlib import Path

import numpy as np

from algorithms import structure_id
from datasets.scop140.adapter import _known_structure_id
from datasets import manifest

LEVELS = {"scop140": ("fold", "superfamily", "family"), "cath34k": ("topology", "superfamily", "S35"),
          "ted-g3d": ("topology opt", "superfamily opt", "topology cons", "superfamily cons")}
LEVELS["ted-g3d-5m"] = LEVELS["ted-g3d"]
FP, UNKNOWN, SKIP = -1, -2, -3


def meta_of(dataset: str) -> dict:
    return manifest.read(dataset)


def case_dir(run: Path, dataset: str) -> Path:
    found = glob.glob(str(Path(run) / "raw" / "*" / dataset / "repeat-0" / "case-0000"))
    if len(found) != 1:
        raise SystemExit(f"{run}: {len(found)} cases")
    return Path(found[0])


def native_inputs(dataset: str, case: Path):
    meta = meta_of(dataset)
    symbol = {"1": 0, "2": 1, "3": 2, "-": FP, ".": SKIP}
    table, counts = {}, None
    for line in open(meta["combinetable.pdb70"]):
        f = line.split()
        table[f[0]] = f[1]
        if counts is None:
            counts = np.zeros((len(f[1]), 3), int)
        for i, ch in enumerate(f[1]):
            if ch in "123":
                counts[i, symbol[ch]] += 1
    column = {}
    for i, line in enumerate(open(meta["scope_140_targets.list"])):
        f = line.split()
        column[f[0]] = i
        if len(f) > 2:
            column[f[2]] = i
    lists = {}
    for p in sorted((case / "ordered_querywise").iterdir()):
        rows = [line.rstrip("\n").split("\t") for line in p.open() if line.strip()]
        lists[p.name] = ([r[0] for r in rows], np.array([float(r[2]) for r in rows]))

    def symbols(q, targets):
        i = column[q]
        return np.array([symbol[table[t][i]] if t in table else SKIP for t in targets], np.int8)

    def cells(q):   # (level symbol, total, count unknown)
        return [(k, int(counts[column[q], k]), False) for k in range(3)]
    return lists, symbols, cells


def ted_inputs(dataset: str, case: Path):
    from datasets import ted_g3d
    meta = meta_of(dataset)
    truth = ted_g3d.read_truth(meta["truth"])
    codes = {q: tuple(c.split(".")) for q, c in meta["query_codes"].items()}
    aliases = meta["query_aliases"]
    best: dict[str, dict[str, float]] = {q: {} for q in set(aliases.values())}
    with (case / "normalized_hits.tsv").open() as f:
        for line in f:
            x = line.rstrip("\n").split("\t")
            if len(x) < 3:
                continue
            q, t, s = _known_structure_id(x[0], aliases), structure_id(x[1]), float(x[2])
            held = best[q]
            if t not in held or s > held[t]:
                held[t] = s
    lists = {}
    for q, held in best.items():
        targets = sorted(held, key=held.get, reverse=True)
        lists[q] = (targets, np.array([held[t] for t in targets]))
    count = Counter(code for code in truth.values() if code is not None)
    topology, homology = Counter(), Counter()
    for code, n in count.items():
        topology[code[:3]] += n
        homology[code[:4]] += n
    code_of = {"1": 0, "2": 1, "-": FP, "?": UNKNOWN}

    def symbols(q, targets):
        return np.array([code_of[ted_g3d.relationship(codes[q], truth[t])] for t in targets], np.int8)

    def cells(q):
        code = codes[q]
        t, h = topology[code[:3]] - homology[code[:4]], homology[code[:4]]
        return [(0, t, False), (1, h, False), (0, t, True), (1, h, True)]
    return lists, symbols, cells


def fmax(sym: np.ndarray, cells) -> list[float | None]:
    out = []
    for k, total, unknown in cells:
        if not total:
            out.append(None)
            continue
        hit = sym == k
        if not hit.any():
            out.append(0.0)
            continue
        counted = hit | (sym == FP) | ((sym == UNKNOWN) if unknown else False)
        p, tp = np.cumsum(counted)[hit].astype(float), np.cumsum(hit)[hit].astype(float)
        precision, recall = tp / p, tp / total
        out.append(float((2 * precision * recall / (precision + recall)).max()))
    return out


def per_query(dataset: str, case: Path):
    """(queries, values): each query's F_max per level (NaN where the query has no positive at the level)."""
    lists, symbols, cells = (ted_inputs if dataset.startswith("ted-g3d") else native_inputs)(dataset, Path(case))
    queries = sorted(lists)
    out = np.full((len(queries), len(LEVELS[dataset])), np.nan)
    for qi, q in enumerate(queries):
        targets, score = lists[q]
        cell = cells(q)
        if not targets:
            out[qi] = [0.0 if total else np.nan for _k, total, _u in cell]
            continue
        order = np.argsort(-score, kind="stable")
        out[qi] = [np.nan if v is None else v for v in fmax(symbols(q, [targets[i] for i in order]), cell)]
    return queries, out


def means(dataset: str, case: Path) -> list[float]:
    _, values = per_query(dataset, case)
    return [float(np.nanmean(values[:, k])) for k in range(values.shape[1])]


def paired(a: np.ndarray, b: np.ndarray, resamples: int = 10_000):
    """Per level, mean of a - b over the queries both arms score, with the 95 % percentile interval of a paired
    query bootstrap (seed 0): [mean, low, high, queries]."""
    rng = np.random.default_rng(0)
    out = []
    for k in range(a.shape[1]):
        d = a[:, k] - b[:, k]
        d = d[~np.isnan(d)]
        resampled = d[rng.integers(0, len(d), (resamples, len(d)))].mean(axis=1)
        lo, hi = np.percentile(resampled, [2.5, 97.5])
        out.append([float(d.mean()), float(lo), float(hi), int(len(d))])
    return out
