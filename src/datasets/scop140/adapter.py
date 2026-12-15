from __future__ import annotations

import csv
import gzip
import subprocess
from pathlib import Path

from algorithms import SearchBatch, structure_id
from datasets import manifest

workload = "search"
manifest_name = "search.json"


def load(path: Path) -> list[SearchBatch]:

    row = manifest.read(path)
    if row.get("input_version") != "rcsb-first-model-v1":
        raise ValueError("SCOP140 inputs require rebuilding from complete PDB chains; run python -m datasets.process_datasets --dataset scop140")
    if type(row["query_count"]) is not int or row["query_count"] <= 0:
        raise ValueError("query_count must be a positive integer")
    return [SearchBatch(Path(row.pop("query_dir")), Path(row.pop("target_dir")), row)]


def _known_structure_id(value: str, aliases: dict[str, str]) -> str | None:
    # Accept only known aliases; callers report unknown structure IDs.
    identifier = structure_id(value)
    while identifier:
        if identifier in aliases:
            return aliases[identifier]
        identifier, separator, _ = identifier.rpartition("_")
        if not separator:
            break
    return None


# Keep the highest score per pair and pass descending hits to the dataset evaluator.
def _evaluate_search(
    normalized_hits: Path,
    adapter_name: str,
    batch: SearchBatch,
    artifact_dir: Path,
    by_truth: bool = False,
    depth: int | None = None,
) -> float:
    ordered = artifact_dir / "ordered_querywise"
    ordered.mkdir()
    hits, outside = _read_hits(normalized_hits, batch, depth)
    # Evaluate each query in its own file against its own relevant targets. Pooling also tests whether scores are
    # comparable across queries.
    per_query: dict[str, list[tuple[str, str, float]]] = {}
    # Empty rankings still contribute zero Fmax. Use the requested directory so subsets do not accidentally include
    # the other queries retained in the manifest's aliases.
    for path in batch.query_dir.iterdir():
        if not path.is_file():
            continue
        query = _known_structure_id(path.name, batch.metadata["query_aliases"])
        if query is None:
            raise ValueError(f"SCOP140 input has an unknown query ID: {path.name}")
        per_query[query] = []
    for (target, query), score in hits.items():
        per_query.setdefault(query, []).append((target, query, score))
    order = _truth_order(batch) if by_truth else (lambda row: row[2])
    for query, rows in per_query.items():
        rows.sort(key=order, reverse=True)
        with (ordered / query).open("w", newline="") as handle:
            csv.writer(handle, delimiter="\t").writerows(rows)

    evaluation = subprocess.run(
        [
            "perl",
            batch.metadata["evaluate_ordered_lists.pl"],
            str(ordered),
            batch.metadata["combinetable.pdb70"],
            batch.metadata["scope_140_targets.list"],
            "querywise",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=artifact_dir,
    )
    text = evaluation.stdout + "\n" + evaluation.stderr
    if outside:
        # Not a row the parsers read (they take the 23-column lines), but the number a reader of a spike-in run needs
        # beside the Fmax it explains.
        text = f"# hits outside the target list, not evaluated: {outside}\n" + text
    (artifact_dir / "fmax.txt").write_text(text)
    if evaluation.returncode:
        raise ValueError(f"SCOP140 evaluator exited with {evaluation.returncode}")
    return parse_fmax(text)


# The hit table as (target, query) -> best score, keyed by the names the evaluator knows.
def _read_hits(normalized_hits: Path, batch: SearchBatch, depth: int | None = None) -> tuple[dict[tuple[str, str], float], int]:
    hits: dict[tuple[str, str], float] = {}
    outside = 0
    query_aliases = batch.metadata["query_aliases"]
    target_aliases = batch.metadata["target_aliases"]
    opener = gzip.open if str(normalized_hits).endswith(".gz") else open
    with opener(normalized_hits, "rt") as handle:
        rows = csv.reader(handle, delimiter="\t")
        if depth is not None:
            # Depth-matched: each query's list cut to its best `depth` targets by its own score, every target counted
            # (the ones outside the benchmark's list too), before anything is dropped -- the cut a reader of the list
            # sees.
            best: dict[str, dict[str, float]] = {}
            for fields in rows:
                if len(fields) >= 3:
                    mine = best.setdefault(fields[0], {})
                    mine[fields[1]] = max(mine.get(fields[1], float("-inf")), float(fields[2]))
            rows = [[q, t, x] for q, ts in best.items()
                    for t, x in sorted(ts.items(), key=lambda kv: (-kv[1], kv[0]))[:depth]]

        for fields in rows:
            if len(fields) >= 3:
                query = _known_structure_id(fields[0], query_aliases)
                if query is None:
                    raise ValueError(f"SCOP140 hit has an unknown query ID: {fields[0]}")
                target = _known_structure_id(fields[1], target_aliases)
                if target is None:
                    outside += 1
                    continue
                key = (target, query)
                # The Perl evaluator expects target/query order; keep the best duplicate score.
                hits[key] = max(hits.get(key, float("-inf")), float(fields[2]))
    return hits, outside


# Prefer explicit Fmax labels; otherwise read the family metric from the evaluator total row.
QUERYWISE_FMAX_COLUMNS = {"fold": 3, "superfamily": 10, "family": 17}


def querywise_rows(text: str) -> list[list[str]]:
    return [fields for line in text.splitlines()
            if len(fields := line.split("\t")) == 23 and fields[0] != "total"]


def mean_fmax(text: str, level: str = "family") -> float:
    column = QUERYWISE_FMAX_COLUMNS[level]
    values = [float(fields[column]) for fields in querywise_rows(text) if fields[column]]
    if not values:
        raise ValueError("SCOP140 evaluator output has no per-query Fmax")
    return sum(values) / len(values)


def parse_fmax(text: str) -> float:
    return mean_fmax(text)


# The ceiling of a candidate set: its hits ordered by their labels, family before superfamily before fold before the
# rest, ties by the tool's score.
def _truth_order(batch: SearchBatch):
    index: dict[str, int] = {}
    for position, line in enumerate(Path(batch.metadata["scope_140_targets.list"]).read_text().splitlines()):
        fields = line.split()
        if len(fields) >= 3:
            index[fields[0]] = index[fields[2]] = position
    labels: dict[str, str] = {}
    for line in Path(batch.metadata["combinetable.pdb70"]).read_text().splitlines():
        fields = line.split()
        if len(fields) >= 2:
            labels[fields[0]] = fields[1]
    truth = {"3": 3, "2": 2, "1": 1}

    def order(row: tuple[str, str, float]) -> tuple[int, float]:
        target, query, score = row
        label = labels.get(target, "")[index[query]:index[query] + 1] if query in index else ""
        return truth.get(label, 0), score
    return order


def evaluate(item: SearchBatch, metrics: dict, artifact_dir: Path, algorithm: str) -> dict:
    hits = metrics.pop("normalized_hits", None)
    by_truth = bool(metrics.pop("rank_by_truth", False))
    if hits:
        metrics["fmax"] = _evaluate_search(Path(hits), algorithm, item, artifact_dir, by_truth)
    return metrics
