"""Independent Gene3D truth, with explicit handling of unlabelled targets."""
from __future__ import annotations

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

from algorithms import SearchBatch, structure_id
from datasets import manifest
from datasets.scop140.adapter import _known_structure_id

workload = "search"
manifest_name = "search.json"


def load(path: Path) -> list[SearchBatch]:
    row = manifest.read(path)
    return [SearchBatch(Path(row.pop("query_dir")), Path(row.pop("target_dir")), row)]


def querywise_fmax(symbols, total: int, symbol: str, conservative: bool) -> float | None:
    """The existing Perl recurrence: other positive levels do not enter P."""
    if not total:
        return None
    p = tp = 0
    best = 0.0
    for value in symbols:
        if value == symbol:
            p += 1
            tp += 1
            # Preserve the Perl evaluator's floating-point order too: it matters at .xx5 rounding boundaries.
            precision, recall = tp / p, tp / total
            best = max(best, 2 * precision * recall / (precision + recall))
        elif value == "-" or (value == "?" and conservative):
            p += 1
    return best


def relationship(query, target, native_s35=False):
    if target is None:
        return "?"
    if tuple(query[:4]) == tuple(target[:4]):
        return "3" if native_s35 and tuple(query[:5]) == tuple(target[:5]) else "2"
    if tuple(query[:3]) == tuple(target[:3]):
        return "1"
    return "-"


def read_truth(path):
    result = {}
    with Path(path).open() as source:
        for row in csv.DictReader(source, delimiter="\t"):
            key = structure_id(row["domain"])
            if key in result:
                raise ValueError(f"duplicate normalized target {key}")
            result[key] = tuple(row["superfamily"].split(".")) if row["superfamily"] else None
    return result


def ranked_hits(path, aliases, targets):
    hits = {q: {} for q in set(aliases.values())}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as source:
        for fields in csv.reader(source, delimiter="\t"):
            if len(fields) < 3:
                continue
            query = _known_structure_id(fields[0], aliases)
            target = structure_id(fields[1])
            if query is None or target not in targets:
                raise ValueError(f"unknown hit ID {fields[:2]}")
            score = float(fields[2])
            hits[query][target] = max(hits[query].get(target, float("-inf")), score)
    return {q: sorted(rows, key=rows.get, reverse=True) for q, rows in hits.items()}


def score_rankings(rankings, queries, truth, excluded=None, native_s35=False):
    excluded = excluded or {}
    counts = Counter(code for code in truth.values() if code is not None)
    by_topology = Counter()
    by_h = Counter()
    for code, n in counts.items():
        by_topology[code[:3]] += n
        by_h[code[:4]] += n
    labelled = sum(counts.values())
    per_query = {}
    for query, code in queries.items():
        removed = set(excluded.get(query, ()))
        same_h = by_h[code[:4]]
        same_s35 = counts[code[:5]] if native_s35 else 0
        totals = Counter({"1": by_topology[code[:3]]-same_h, "2": same_h-same_s35,
                          "3": same_s35, "-": labelled-by_topology[code[:3]]})
        for target in removed:
            totals[relationship(code, truth[target], native_s35)] -= 1
        ranking = [t for t in rankings.get(query, ()) if t not in removed]
        symbols = [relationship(code, truth[t], native_s35) for t in ranking]
        row = {"returned": len(ranking), "excluded_pairs": len(removed), "unlabelled": {}}
        for depth in (10, 100, 1000):
            n = min(depth, len(symbols)); unknown = symbols[:n].count("?")
            row["unlabelled"][str(depth)] = {"unknown": unknown, "returned": n, "missing_slots": depth-n, "fraction": unknown/n if n else None}
        for policy in ("optimistic", "conservative"):
            row[policy] = {name: querywise_fmax(symbols, totals[symbol], symbol, policy == "conservative") for name, symbol in (("topology", "1"), ("superfamily", "2"))}
        row["legacy_two_decimal"] = {policy: {level: float(f'{value:.2f}') if value is not None else None for level, value in row[policy].items()} for policy in ("optimistic", "conservative")}
        row["positives"] = {"topology": totals["1"], "superfamily": totals["2"]}
        per_query[query] = row
    return per_query


def evaluate(item: SearchBatch, metrics: dict, artifact_dir: Path, algorithm: str) -> dict:
    path = metrics.pop("normalized_hits", None)
    if not path:
        return metrics
    truth = read_truth(item.metadata["truth"])
    rankings = ranked_hits(path, item.metadata["query_aliases"], truth)
    queries = {q: tuple(code.split(".")) for q, code in item.metadata["query_codes"].items()}
    pairs = json.loads(Path(item.metadata["identity_pairs"]).read_text())["pairs"] if item.metadata.get("identity_pairs") else {}
    result = {"source_hits": str(path), "source_truth": item.metadata["truth"], "all": score_rankings(rankings, queries, truth), "exclude_identity95": score_rankings(rankings, queries, truth, pairs)}
    (artifact_dir / "ted-g3d.json").write_text(json.dumps(result, indent=2)+"\n")
    values = [r["conservative"]["superfamily"] for r in result["all"].values() if r["conservative"]["superfamily"] is not None]
    metrics["fmax"] = sum(values)/len(values) if values else None
    return metrics
