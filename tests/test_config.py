"""benchmark.config: {paths.NAME} in a config's strings comes from paths.toml beside it, SGSEEK_PATH_<NAME> overrides."""
from pathlib import Path

import pytest

from benchmark.config import load_config, path

ROOT = Path(__file__).resolve().parents[1]


def tree(tmp_path: Path) -> Path:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/paths.toml").write_text(
        '[paths]\nworkspace = "/w"\ntools = "{paths.workspace}/tools"\ndata = "data"\nhome = "~/x"\n')
    (tmp_path / "configs/algorithms.toml").write_text(
        '[a]\nexecutable = "{paths.tools}/bin/a"\nargs = ["-c", "{paths.workspace}/cache", "{cpu_threads}", 3]\n'
        '[a.more]\nsearch = ["--db={paths.data}/db"]\n')
    return tmp_path


def test_placeholders_expand_through_nested_keys_and_leave_other_braces(tmp_path, monkeypatch):
    monkeypatch.delenv("SGSEEK_PATH_WORKSPACE", raising=False)
    config = load_config(tree(tmp_path) / "configs/algorithms.toml")
    assert config == {"a": {"executable": "/w/tools/bin/a", "args": ["-c", "/w/cache", "{cpu_threads}", 3],
                            "more": {"search": ["--db=data/db"]}}}


def test_path_is_absolute_relative_to_the_root_and_expands_home(tmp_path, monkeypatch):
    monkeypatch.delenv("SGSEEK_PATH_DATA", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "h"))
    root = tree(tmp_path)
    assert path("data", root) == root / "data"
    assert path("tools", root) == Path("/w/tools")
    assert path("home", root) == tmp_path / "h/x"


def test_the_environment_overrides_a_key_and_what_names_it(tmp_path, monkeypatch):
    root = tree(tmp_path)
    monkeypatch.setenv("SGSEEK_PATH_WORKSPACE", "/scratch")
    monkeypatch.setenv("SGSEEK_PATH_EXTRA", "{paths.tools}/extra")
    assert load_config(root / "configs/algorithms.toml")["a"]["executable"] == "/scratch/tools/bin/a"
    assert path("extra", root) == Path("/scratch/tools/extra")


def test_an_unknown_key_or_a_cycle_is_an_error(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/paths.toml").write_text('[paths]\na = "{paths.b}"\nb = "{paths.a}"\n')
    (tmp_path / "configs/x.toml").write_text('k = "{paths.missing}"\n')
    with pytest.raises(KeyError):
        load_config(tmp_path / "configs/x.toml")
    with pytest.raises(ValueError):
        path("a", tmp_path)


def test_a_configs_tree_without_paths_toml_loads_when_it_names_no_path(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/x.toml").write_text('[s]\nk = "v"\n')
    assert load_config(tmp_path / "configs/x.toml") == {"s": {"k": "v"}}


def test_the_repository_configs_name_only_keys_paths_toml_has():
    for name in ("algorithms", "benchmark", "datasets", "indexes"):
        load_config(ROOT / "configs" / f"{name}.toml")
