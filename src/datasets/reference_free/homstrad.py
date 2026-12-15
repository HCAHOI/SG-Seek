"""HOMSTRAD alignment quality (datasets.homstrad): each family pair's alignment from the method's search, scored two
ways. Foldseek's (van Kempen 2024): sensitivity, the fraction of the reference alignment's residue pairs the alignment
has, and precision, the fraction of its residue pairs in the reference; a pair without an alignment counts 0
sensitivity and no precision. GTalign's (Margelevicius 2024): the alignment's TM-score by TM-align -I, normalised by
the query and by the target, best = the larger; 0 without an alignment. Over all 1,722 pairs and over the 398
first-last pairs."""
from __future__ import annotations

import json
from pathlib import Path

from algorithms import SearchBatch, structure_id
from datasets.homstrad import read_pairs

from . import hit_table, load, manifest_name, read_alignments, structure_files, workload  # noqa: F401
from .tmalign import rescore, usable_cpus


def overlap(qi: list[int], ti: list[int], reference: tuple[list[int], list[int]]) -> tuple[float, float]:
    """(sensitivity, precision) of an alignment's residue pairs against the reference's (homstrad_util.check_alignment)."""
    predicted, wanted = set(zip(qi, ti)), set(zip(*reference))
    common = len(predicted & wanted)
    return common / len(wanted), common / len(predicted)


def summarize(rows: list[dict]) -> dict:
    found = [r for r in rows if r["found"]]
    mean = lambda values: sum(values) / len(values) if values else None  # noqa: E731
    return {"pairs": len(rows), "found": len(found),
            "sensitivity": mean([r["sensitivity"] for r in rows]),
            "precision": mean([r["precision"] if r["found"] else 0.0 for r in rows]),   # no alignment = 0, as sensitivity
            "tm_query": mean([r["tm_query"] for r in rows]), "tm_target": mean([r["tm_target"] for r in rows]),
            "tm_best": mean([max(r["tm_query"], r["tm_target"]) for r in rows]),
            "tm_best_ge_0.5": sum(max(r["tm_query"], r["tm_target"]) >= 0.5 for r in rows)}


def score(pairs: list[dict], alignments: dict, files: dict, meta: dict, scratch: Path) -> list[dict]:
    """Per pair: found, sensitivity, precision and the TM-scores of the pair's alignment."""
    hits = [(p["query"], p["target"], 0.0, *alignments[(p["query"], p["target"])]) for p in pairs
            if (p["query"], p["target"]) in alignments]
    tms = {(q, t): (a, b) for q, t, _, a, b in rescore(hits, files, files, meta["TMalign"],
                                                       min(meta.get("scoring_workers", usable_cpus()), usable_cpus()),
                                                       scratch, pinned_batch=meta.get("TMalign_batch"))}
    rows = []
    for p in pairs:
        key = (p["query"], p["target"])
        row = dict(family=p["family"], query=p["query"], target=p["target"], first_last=p["first_last"],
                   found=key in alignments, sensitivity=0.0, precision=None, tm_query=0.0, tm_target=0.0)
        if key in alignments:
            row["sensitivity"], row["precision"] = overlap(*alignments[key], p["reference"])
            row["tm_query"], row["tm_target"] = tms.get(key, (0.0, 0.0))   # under 3 residue pairs: no superposition
        rows.append(row)
    return rows


def evaluate(item: SearchBatch, metrics: dict, artifact_dir: Path, algorithm: str) -> dict:
    meta = item.metadata
    pairs = read_pairs(Path(meta["pairs"]))
    for p in pairs:   # the names hits and structure files are keyed by
        p["query"], p["target"] = structure_id(p["query"]), structure_id(p["target"])
    wanted = {(p["query"], p["target"]) for p in pairs}
    best: dict[tuple[str, str], tuple[float, list[int], list[int]]] = {}
    reported = 0
    for q, t, s, qi, ti in read_alignments(hit_table(metrics)):
        reported += 1
        if (q, t) in wanted and ((q, t) not in best or s > best[(q, t)][0]):
            best[(q, t)] = (s, qi, ti)
    alignments = {k: (qi, ti) for k, (_, qi, ti) in best.items()}
    files = structure_files(Path(meta["structure_dir"]))
    from algorithms.sgseek.index.retention import temporary_directory
    with temporary_directory(prefix="homstrad-", dir=artifact_dir) as scratch:
        rows = score(pairs, alignments, files, meta, Path(scratch))
        reference = score(pairs, {(p["query"], p["target"]): p["reference"] for p in pairs}, files, meta, Path(scratch))
    with open(artifact_dir / "homstrad_pairs.tsv", "w") as handle:
        handle.write("family\tquery\ttarget\tfirst_last\tfound\tsensitivity\tprecision\ttm_query\ttm_target\t"
                     "reference_tm_query\treference_tm_target\n")
        for r, ref in zip(rows, reference):
            handle.write(f"{r['family']}\t{r['query']}\t{r['target']}\t{int(r['first_last'])}\t{int(r['found'])}\t"
                         f"{r['sensitivity']}\t{'' if r['precision'] is None else r['precision']}\t{r['tm_query']}\t"
                         f"{r['tm_target']}\t{ref['tm_query']}\t{ref['tm_target']}\n")
    report = {"algorithm": algorithm, "alignments_reported": reported,
              "all": summarize(rows), "first_last": summarize([r for r in rows if r["first_last"]]),
              "reference": {"all": summarize(reference), "first_last": summarize([r for r in reference if r["first_last"]])}}
    (artifact_dir / "homstrad.json").write_text(json.dumps(report, indent=2) + "\n")
    a, f = report["all"], report["first_last"]
    metrics["primary"] = [f["sensitivity"], f["precision"], a["tm_best"]]
    metrics["fields"] = ["sensitivity (first-last)", "precision (first-last)", "mean best TM (all pairs)"]
    metrics.update({f"all_{k}": v for k, v in a.items()})
    metrics.update({f"first_last_{k}": v for k, v in f.items()})
    print(f"{algorithm}: {a['found']}/{a['pairs']} pairs aligned; first-last sensitivity {f['sensitivity']:.3f} "
          f"precision {f['precision']:.3f}; all pairs sensitivity {a['sensitivity']:.3f} precision {a['precision']:.3f} "
          f"mean best TM {a['tm_best']:.4f}", flush=True)
    return metrics
