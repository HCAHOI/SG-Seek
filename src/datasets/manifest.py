"""The manifest of a processed dataset, data/processed/<name>/search.json.

A manifest names no machine location, so a dataset directory can be moved or downloaded as it is: a path inside the
data directory is stored relative to the manifest's directory, and any other path as {paths.NAME}/... of
configs/paths.toml (e.g. the TM-align binary {paths.tmalign}). read() returns
every path field absolute; manifests written with absolute paths read unchanged.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from benchmark.config import expand, locations, path

PATH_FIELDS = ("query_dir", "target_dir", "structure_dir", "pairs", "packed_structure_db", "truth", "identity_pairs", "TMalign",
               "TMalign_batch", "evaluate_ordered_lists.pl", "combinetable.pdb70", "scope_140_targets.list",
               "pdb70_and_scope.list")


def file_of(dataset: str | Path) -> Path:
    """The manifest file of a dataset name, or the file itself."""
    p = Path(dataset)
    return p if p.suffix == ".json" else path("data") / "processed" / str(dataset) / "search.json"


def portable(value: str | Path, directory: Path) -> str:
    """VALUE as the manifest in DIRECTORY stores it: relative inside the data directory, {paths.NAME}/... elsewhere."""
    p = Path(os.path.abspath(os.path.expanduser(str(value))))
    if not Path(str(value)).is_absolute() and not str(value).startswith("~"):
        return str(value)
    data = Path(os.path.abspath(path("data")))
    if p == data or data in p.parents:
        return os.path.relpath(p, os.path.abspath(directory))
    roots = sorted(((name, Path(os.path.abspath(root))) for name, root in locations().items() if name != "data"),
                   key=lambda kv: -len(str(kv[1])))
    for name, root in roots:
        if p == root or root in p.parents:
            rest = p.relative_to(root)
            return f"{{paths.{name}}}" + ("" if str(rest) == "." else f"/{rest}")
    raise ValueError(f"{value}: outside the data directory and every configs/paths.toml location")


def write(file: Path, record: dict) -> Path:
    """Write RECORD as the manifest FILE, its path fields made portable."""
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    out = {k: (portable(v, file.parent) if k in PATH_FIELDS and isinstance(v, (str, Path)) else v)
           for k, v in record.items()}
    file.write_text(json.dumps(out, indent=2) + "\n")
    return file


def read(dataset: str | Path) -> dict:
    """The manifest of DATASET (a name or a search.json), its path fields absolute."""
    file = file_of(dataset)
    meta = json.loads(file.read_text())
    for key in PATH_FIELDS:
        if isinstance(meta.get(key), str):
            value = os.path.expanduser(expand(meta[key]))
            meta[key] = value if os.path.isabs(value) else os.path.normpath(file.parent / value)
    return meta
