from __future__ import annotations

import csv
import io
import json
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


class NoAlignmentError(ValueError):
    pass


class UnsupportedInputError(ValueError):
    pass


# Two equally sized alignment rows from FASTA-style text; headers and blank lines are dropped.
def alignment_rows(text: str, source: str = "alignment") -> tuple[str, str]:
    rows = [line.strip() for line in text.splitlines() if line.strip() and not line.startswith(">")]
    if len(rows) != 2 or len(rows[0]) != len(rows[1]):
        raise ValueError(f"expected two equally sized alignment rows in {source}")
    return rows[0], rows[1]


_STRUCTURE_SUFFIXES = {".pdb", ".ent", ".cif", ".gz"}
_MODEL_SUFFIX = re.compile(r"_MODEL_\d+_[A-Za-z0-9]+$", re.IGNORECASE)


def structure_id(value: str) -> str:
    # A plain name (no separator, not "." or "..") is its own Path(...).name, and its suffix and stem are pathlib's:
    # the text from the last dot when that dot is neither first nor last.
    name = value if "/" not in value and value not in ("", ".", "..") else Path(value).name
    while True:
        dot = name.rfind(".")
        if not (0 < dot < len(name) - 1 and name[dot:].lower() in _STRUCTURE_SUFFIXES):
            break
        name = name[:dot]
    return _MODEL_SUFFIX.sub("", name.replace("-", ""))


def structure_paths(directory: Path) -> dict[str, Path]:
    paths = {}
    for path in directory.iterdir():
        if not path.is_file() or path.suffix.lower() not in {".pdb", ".ent", ".cif", ".gz"}:
            continue
        key = structure_id(path.name)
        if key in paths:
            raise ValueError(f"ambiguous structure ID {key} in {directory}")
        paths[key] = path.absolute()
    return paths


@dataclass(frozen=True, slots=True)
class PairCase:
    query_id: str
    target_id: str
    query_path: Path
    target_path: Path
    reference_alignment: Path | None = None
    query_length: int | None = None
    target_length: int | None = None


@dataclass(frozen=True, slots=True)
class SearchBatch:
    query_dir: Path
    target_dir: Path
    metadata: Mapping[str, Any]


def _basename_values(token: str) -> str:
    option, sep, value = token.partition("=")
    if not sep or "/" not in value:
        return token
    return option + sep + " ".join(Path(part).name if "/" in part else part for part in value.split())


class Adapter:
    def __init__(self, name: str, config: Mapping[str, Any], root: Path):
        self.config = config
        self.name = name + self.override_suffix()
        self.root = root
        self.variant = str(config["variant"])
        self.version = str(config["version"])
        self.workloads = set(config["workloads"])

    # The --arg/--no-arg overrides a run applied (config["overrides"], recorded by the harness) as a name suffix, so
    # two configurations never share a row name, a raw directory or a summary row
    def override_suffix(self, named: tuple[str, ...] = ()) -> str:
        tokens = [token for token in self.config.get("overrides", ()) if token.split("=", 1)[0] not in named]
        # A value that is a path names its last component: the directories are the box's, and a name with several of
        # them outgrows the filesystem's 255 bytes.
        tokens = [_basename_values(token) for token in tokens]
        if target := self.config.get("target"):
            tokens.append("target-" + Path(target).name)
        if binary := self.config.get("bin"):
            parts = Path(binary).parts
            under = [part for part in parts[parts.index("build") + 1:-1] if part not in ("method", "third_party")] \
                if "build" in parts[:-1] else []
            tokens.append("bin-" + (under[0] if under else Path(binary).parent.name))
        text = re.sub(r"[^A-Za-z0-9.]+", "-", "-".join(tokens)).strip("-")
        return f"-{text}" if text else ""

    @property
    def executable(self) -> str:
        configured = str(self.config["executable"])
        candidate = self.root / configured
        return str(candidate) if candidate.exists() else configured

    def prepare(self, workload: str) -> None:
        if workload not in self.workloads:
            raise ValueError(f"{self.name} does not support {workload}")
        if not Path(self.executable).exists() and not shutil.which(self.executable):
            raise FileNotFoundError(f"executable not found for {self.name}: {self.executable}")

    # The tool's own output files, removed once the hit table is parsed and evaluated (run --keep-raw keeps them):
    # every number is read from normalized_hits.tsv, alignments.tsv and the JSON records beside them.
    def native_outputs(self, artifact_dir: Path) -> list[Path]:
        return []

    def arguments(self, item: PairCase | SearchBatch, artifact_dir: Path) -> list[str]:
        workload = "pairwise" if isinstance(item, PairCase) else "search"
        arguments = self.config.get("args", [])
        if isinstance(arguments, Mapping):
            if workload not in arguments:
                raise ValueError(f"args has no {workload} list")
            arguments = arguments[workload]
        if not isinstance(arguments, list) or any(not isinstance(arg, str) for arg in arguments):
            raise ValueError("args must be a list of strings or a table of workload lists")
        values = {
            "root": str(self.root), "output": str(artifact_dir),
            "query": str(item.query_path if isinstance(item, PairCase) else item.query_dir),
            "target": str(item.target_path if isinstance(item, PairCase) else item.target_dir),
            "cpu_threads": self.config["cpu_threads"], "variant": self.variant,
        }
        if isinstance(item, SearchBatch) and "target_count" in item.metadata:
            values["target_count"] = item.metadata["target_count"]
        try:
            return [arg.format_map(values) for arg in arguments]
        except KeyError as error:
            raise ValueError(f"Unknown args placeholder: {error.args[0]}") from error

    def command(self, item: PairCase | SearchBatch, artifact_dir: Path) -> list[str]:
        return [self.executable, *self.arguments(item, artifact_dir)]

    def parse(self, item: PairCase | SearchBatch, artifact_dir: Path) -> dict[str, Any]:
        return {}

    def prepare_search(self, item: SearchBatch, directory: Path) -> None:
        pass

    def build_index(self, item: SearchBatch, directory: Path) -> bool:
        """Build reusable target-only assets; return whether construction was needed."""
        return False

    def ensure_index(self, item: SearchBatch, directory: Path) -> None:
        # One adapter handles one target at a time. Repeats (including warmups) reuse its index.
        if getattr(self, "_index_target", None) == item.target_dir:
            return
        directory.mkdir(parents=True, exist_ok=False)
        start = time.perf_counter()
        try:
            built = self.build_index(item, directory)
        except Exception as error:
            (directory / "index-build.json").write_text(json.dumps({
                "status": "failed", "elapsed_seconds": time.perf_counter() - start,
                "error": str(error)}, indent=2))
            raise
        self.index_build_seconds = time.perf_counter() - start if built else 0.0
        self.index_build_artifact = str(directory)
        self._index_target = item.target_dir
        (directory / "index-build.json").write_text(json.dumps({
            "status": "ok", "index_build_seconds": self.index_build_seconds,
            "target_dir": str(item.target_dir), "built": built}, indent=2))

    # A row is (query, target, score); columns after the score are recorded and the dataset's evaluator ignores them.
    # The sort is stable, so rows pre-sorted on a further column keep that order inside a tie on the score.
    # max_per_query keeps each query's first rows in that order (run --max-hits-per-query); None keeps every row.
    @staticmethod
    def write_hits(rows: list[tuple], artifact_dir: Path, max_per_query: int | None = None) -> dict[str, str]:
        rows.sort(key=lambda row: row[2], reverse=True)
        if max_per_query is not None:
            kept: dict[str, int] = {}
            capped = []
            for row in rows:
                if kept.get(row[0], 0) < max_per_query:
                    kept[row[0]] = kept.get(row[0], 0) + 1
                    capped.append(row)
            rows[:] = capped
        path = artifact_dir / "normalized_hits.tsv"
        with path.open("w", newline="") as handle:
            csv.writer(handle, delimiter="\t").writerows(rows)
        return {"normalized_hits": str(path)}
