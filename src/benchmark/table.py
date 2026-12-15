"""Summarize recorded benchmark accuracy and timings by method and dataset."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .config import ROOT
from .timing import SEARCH_TIMING_SCOPE, record_timing


PAIRWISE_COLUMNS = ("Method", "Dataset", "Valid", "TM-score ↑", "RMSD (Å) ↓", "RefAcc ↑",
                    "Time / pair (ms) ↓", "E2E (s)", "Index build (s)")
SEARCH_COLUMNS = ("Method", "Dataset", "Valid", "Fmax fold ↑", "Fmax superfamily ↑",
                  "Fmax family ↑", "Time / query (ms) ↓", "E2E (s)", "Index build (s)")


# "neoalign": the method's code name before 2026-11-16, which older run directories carry
DISPLAY = {
    "sgseek": "SG-Seek", "neoalign": "SG-Seek", "tmindex": "TM-index", "foldseek-gpu": "Foldseek",
}

MISSING = "-"


def _duration(seconds: float | None) -> str:
    # Seconds throughout, so two rows of the same column are compared without converting units.
    if seconds is None:
        return MISSING
    return f"{seconds:.1f}" if seconds < 100 else f"{seconds:,.0f}"


def _milliseconds(seconds: float | None, count: int) -> str:
    # Plain decimal milliseconds: the fastest rows are microseconds per pair and the slowest are tens of milliseconds,
    # and exponents in a column nobody can scan defeat the point of the table.
    if seconds is None or not count:
        return MISSING
    ms = seconds * 1000 / count
    digits = 4 if ms < 0.01 else 3 if ms < 0.1 else 2 if ms < 10 else 1
    return f"{ms:.{digits}f}"


def _percent(valid: int | None, total: int) -> str:
    if valid is None or not total:
        return MISSING
    return f"{100 * valid / total:.0f}%"


def _mean(total: float, count: int, digits: int = 4) -> str:
    return f"{total / count:.{digits}f}" if count else MISSING


# The evaluator prints one tab-separated row per result file
FMAX_COLUMNS = {"fold": 3, "superfamily": 10, "family": 17}


def fmax_levels(text: str) -> dict[str, str]:
    rows = [fields for line in text.splitlines()
            if len(fields := line.split("\t")) == 23 and fields[0] != "total"]
    if not rows:
        return {}
    levels = {}
    for level, column in FMAX_COLUMNS.items():
        scored = [fields for fields in rows if fields[column]]
        if not scored:
            levels[level] = MISSING
            continue
        mean = sum(float(fields[column]) for fields in scored) / len(scored)
        levels[level] = f"{mean:.2f}"
    return levels


# Queries that came back with at least one hit, from the table the adapter wrote for the evaluator.
def answered_queries(path: Path) -> int | None:
    if not path.is_file():
        return None
    queries = set()
    with path.open() as handle:
        for line in handle:
            fields = line.split("\t", 1)
            if fields[0]:
                queries.add(fields[0])
    return len(queries)


class _Group:
    def __init__(self, row: dict[str, Any], scope: str | None):
        self.algorithm = row["algorithm"]
        self.dataset = row["dataset"]
        self.workload = row["workload"]
        self.artifact = row["raw_artifact"]
        self.records = 0
        self.valid = 0
        self.query_count = row.get("query_count")
        self.quality = {name: [0.0, 0] for name in
                        ("tm_score", "rmsd_angstrom", "reference_alignment_accuracy")}
        self.seconds: dict[int, float] = {}
        self.timed = True
        self.timing_scope = scope
        self.index_builds = {}
        self.index_known = True

    def add(self, row: dict[str, Any], seconds: float, scope: str | None) -> None:
        if self.timing_scope != scope:
            raise ValueError("cannot combine different timing scopes for one method/dataset")
        self.index_known &= row.get("index_build_seconds") is not None
        if row.get("index_build_seconds") is not None:
            self.index_builds[row.get("index_build_artifact")] = row["index_build_seconds"]
        self.records += 1
        self.valid += row["status"] == "ok"
        # Pairwise timings before the native-batch runs were per command and are not walls.
        self.timed &= row["workload"] != "pairwise" or row.get("timing_scope") == "batch_amortized"
        self.seconds[row["repeat"]] = self.seconds.get(row["repeat"], 0.0) + seconds
        if row["status"] == "ok":
            for name, total in self.quality.items():
                if row.get(name) is not None:
                    total[0] += float(row[name])
                    total[1] += 1

    @property
    def total(self) -> int:
        return self.query_count if self.workload == "search" else self.records

    @property
    def wall(self) -> float | None:
        # One number per repeat; a run of several repeats reports their mean.
        return sum(self.seconds.values()) / len(self.seconds) if self.timed and self.seconds else None

    # batch.json sits in the record's own artifact directory for a search, and one level up for a pairwise batch,
    # whose records point at the native batch they came from.
    def artifacts(self, root: Path) -> dict[str, Any]:
        directory = root / self.artifact
        facts: dict[str, Any] = {}
        for path in (directory / "twostage.json", directory / "fanout.json",
                     directory.parent / "batch.json", directory / "batch.json"):
            if path.is_file():
                facts.update(json.loads(path.read_text()))
        return facts


def _row(group: _Group, root: Path) -> dict[str, str]:
    # A group with no successful record has no wall to report: a failed tool's time is not a result.
    wall = group.wall if group.valid else None
    directory = root / group.artifact
    per_item = _milliseconds(wall, group.total)
    row = {
        "Method": DISPLAY.get(group.algorithm, group.algorithm),
        "Dataset": group.dataset,
        "E2E (s)": _duration(wall),
        "Index build (s)": _duration(sum(group.index_builds.values()) if group.index_known else None),
    }
    if group.workload == "search":
        answered = answered_queries(directory / "normalized_hits.tsv")
        row["Valid"] = _percent(answered, group.total)
        levels = fmax_levels((directory / "fmax.txt").read_text(errors="replace")
                             if (directory / "fmax.txt").is_file() else "")
        for level in FMAX_COLUMNS:
            row[f"Fmax {level} ↑"] = levels.get(level, MISSING)
        row["Time / query (ms) ↓"] = per_item
    else:
        row["Valid"] = _percent(group.valid, group.total)
        row["TM-score ↑"] = _mean(*group.quality["tm_score"])
        row["RMSD (Å) ↓"] = _mean(*group.quality["rmsd_angstrom"], digits=2)
        row["RefAcc ↑"] = _mean(*group.quality["reference_alignment_accuracy"])
        row["Time / pair (ms) ↓"] = per_item
    return row


# What a tool was told to run in parallel, from the argv the run recorded. A sharded run stores one argv per shard, so
# the options are looked for in the flattened list.
THREAD_OPTIONS = ("--threads", "--cpu-threads", "--n-proc")


def _threads(argv: list) -> str | None:
    flat = [item for entry in argv for item in ([entry] if isinstance(entry, str) else entry)]
    for index, argument in enumerate(flat):
        name, _, value = argument.partition("=")
        if name in THREAD_OPTIONS:
            return value or (flat[index + 1] if index + 1 < len(flat) else None)
    return None


# Process and stage timings describe the search time.
def _footnote(group: _Group, root: Path) -> str:
    facts = group.artifacts(root)
    parts = []
    if group.workload == "search" and group.timing_scope != SEARCH_TIMING_SCOPE:
        parts.append("historical timing (preparation/process split unavailable)")
    if "process_seconds" in facts:
        parts.append(f"tool process {facts['process_seconds']:.1f} s")
    if "workers" in facts:
        items = facts.get("items", facts.get("native_batches"))
        parts.append(f"{items} work item{'' if items == 1 else 's'} on "
                     f"{facts['workers']} process{'' if facts['workers'] == 1 else 'es'}")
    if threads := _threads(facts.get("argv") or facts.get("commands") or []):
        parts.append(f"{threads} threads")
    # CTalign stages overlap, including in old records that incorrectly subtracted them.
    if "ctalign_argv" in facts:
        parts.append("overlapping stages; host scopes are not additive")
        parts.append(f"{facts.get('pairs_reported', '?')} pairs reported")
    elif "foldseek_seconds" in facts:
        parts.append(f"Foldseek {facts['foldseek_seconds']:.1f} s")
        if "ctalign_seconds" in facts:
            parts.append(f"sgseek {facts['ctalign_seconds']:.1f} s, "
                         f"{facts.get('pairs_reported', '?')} of {facts.get('pairs_requested', '?')} pairs reported")
        else:
            parts.append("no sgseek")
    return f"{DISPLAY.get(group.algorithm, group.algorithm)} / {group.dataset}: " + (
        ", ".join(parts) if parts else "no batch.json beside the records")


def collect(run_dir: Path, root: Path = ROOT) -> list[_Group]:
    groups: dict[tuple[str, str], _Group] = {}
    with (run_dir / "records.jsonl").open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            key = (record["algorithm"], record["dataset"])
            seconds, scope = record_timing(record, root)
            groups.setdefault(key, _Group(record, scope)).add(record, seconds, scope)
    return [groups[key] for key in sorted(groups)]


def render(columns: tuple[str, ...], rows: list[dict[str, str]]) -> str:
    if not rows:
        return ""
    widths = [max(len(column), *(len(row[column]) for row in rows)) for column in columns]
    lines = ["| " + " | ".join(column.ljust(width) for column, width in zip(columns, widths)) + " |",
             "| " + " | ".join("-" * width for width in widths) + " |"]
    lines += ["| " + " | ".join(row[column].ljust(width) for column, width in zip(columns, widths)) + " |"
              for row in rows]
    return "\n".join(lines)


# One row per (method, dataset), keyed as summary.json keys its groups, for a summary that carries the table's own
# columns rather than a second set of definitions.
def rows(run_dir: Path, root: Path) -> dict[str, dict[str, str]]:
    return {f"{group.algorithm}/{group.dataset}": {
        "workload": group.workload, **_row(group, root), "footnote": _footnote(group, root)}
        for group in collect(run_dir, root)}


# Both tables, their footnotes, and the same rows as table.csv beside them.
def write(run_dir: Path, root: Path) -> str:
    groups = collect(run_dir, root)
    sections, everything = [], []
    for workload, columns, title in (("pairwise", PAIRWISE_COLUMNS, "Pairwise alignment"),
                                     ("search", SEARCH_COLUMNS, "Database search")):
        selected = [group for group in groups if group.workload == workload]
        if not selected:
            continue
        table_rows = [_row(group, root) for group in selected]
        everything += [{"workload": workload, **row} for row in table_rows]
        sections.append(f"## {title}\n\n{render(columns, table_rows)}\n\nFootnotes.\n"
                        + "\n".join(_footnote(group, root) for group in selected))
    text = (f"# {run_dir.name}\n\n" + "\n\n".join(sections)
            + "\n\nSearch E2E is preparation plus tool process time, through the tool's own results. "
            "Output conversion is outside search time. "
            "Database/index construction is separate and counted once across repeats. "
            "Index build 0 means no construction in this run; supplied indexes have unmeasured prior build cost. "
            "Missing historical build measurements are shown as -. See README.md#search-timing-protocol.\n")
    (run_dir / "table.md").write_text(text)
    with (run_dir / "table.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, restval=MISSING,
            fieldnames=["workload", *dict.fromkeys(PAIRWISE_COLUMNS + SEARCH_COLUMNS)])
        writer.writeheader()
        writer.writerows(everything)
    return text
