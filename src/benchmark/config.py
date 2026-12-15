"""The configuration files under configs/: TOML whose strings may name a machine path as `{paths.NAME}`.

configs/paths.toml's [paths] table holds every machine-specific location. A value may itself name another as
{paths.NAME}, may start with ~ for the home directory, and is relative to the repository root unless absolute. The
environment variable SGSEEK_PATH_<NAME> (NAME in upper case) replaces the value of NAME, or adds NAME.
"""
from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]


def revision() -> str:
    """The code's commit: git's HEAD in a clone, REVISION (filled in by git archive) in an unpacked archive."""
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        rev = (ROOT / "REVISION").read_text().strip() if (ROOT / "REVISION").exists() else ""
        return rev if rev and not rev.startswith("$") else "unknown"
ENV_PREFIX = "SGSEEK_PATH_"
PLACEHOLDER = re.compile(r"\{paths\.([A-Za-z0-9_]+)\}")


def _resolver(configs: Path) -> Callable[[str], str]:
    """NAME -> its value in <configs>/paths.toml (or the environment), placeholders and ~ expanded, as written
    otherwise (a relative value stays relative to the repository root)."""
    source = configs / "paths.toml"
    raw: dict[str, str] = {}
    if source.is_file():
        with source.open("rb") as handle:
            raw = {name: str(value) for name, value in tomllib.load(handle).get("paths", {}).items()}
    for key, value in os.environ.items():
        if key.startswith(ENV_PREFIX):
            name = key[len(ENV_PREFIX):].lower()
            raw[next((n for n in raw if n.upper() == name.upper()), name)] = value
    resolved: dict[str, str] = {}

    def value(name: str, seen: tuple[str, ...] = ()) -> str:
        if name in resolved:
            return resolved[name]
        if name in seen:
            raise ValueError(f"{source}: {{paths.{name}}} refers to itself through {' -> '.join(seen)}")
        if name not in raw:
            raise KeyError(f"{{paths.{name}}}: no key '{name}' in {source} and no {ENV_PREFIX}{name.upper()}")
        text = PLACEHOLDER.sub(lambda m: value(m.group(1), (*seen, name)), raw[name])
        resolved[name] = os.path.expanduser(text)
        return resolved[name]

    return value


def load_config(path: Path | str) -> dict[str, Any]:
    """A TOML file of configs/ with every {paths.NAME} in its strings replaced from paths.toml beside it."""
    path = Path(path)
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    value = _resolver(path.parent)

    def expand(item: Any) -> Any:
        if isinstance(item, str):
            return PLACEHOLDER.sub(lambda m: value(m.group(1)), item)
        if isinstance(item, list):
            return [expand(x) for x in item]
        if isinstance(item, dict):
            return {key: expand(x) for key, x in item.items()}
        return item

    return expand(data)


def path(name: str, root: Path | None = None) -> Path:
    """The machine path NAME of <root>/configs/paths.toml (root: this repository), absolute."""
    root = ROOT if root is None else Path(root)
    found = Path(_resolver(root / "configs")(name))
    return found if found.is_absolute() else root / found


def locations(root: Path | None = None) -> dict[str, Path]:
    """Every key of configs/paths.toml (and SGSEEK_PATH_<NAME>), as its absolute path."""
    root = ROOT if root is None else Path(root)
    source = root / "configs" / "paths.toml"
    names = list(tomllib.loads(source.read_text()).get("paths", {})) if source.is_file() else []
    names += [k[len(ENV_PREFIX):].lower() for k in os.environ if k.startswith(ENV_PREFIX)]
    return {name: path(name, root) for name in dict.fromkeys(names)}


def expand(text: str, root: Path | None = None) -> str:
    """TEXT with every {paths.NAME} replaced by that location's absolute path."""
    return PLACEHOLDER.sub(lambda m: str(path(m.group(1), root)), text)
