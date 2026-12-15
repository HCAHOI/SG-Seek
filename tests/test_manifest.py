"""Dataset manifests carry no machine location: data-directory paths relative, other configured locations as
{paths.NAME}; read() restores absolute paths, and absolute manifests read unchanged."""
import json

from datasets import manifest


def test_paths_are_stored_portable_and_read_back(tmp_path, monkeypatch):
    data, db = tmp_path / "data", tmp_path / "ws" / "databases"
    monkeypatch.setenv("SGSEEK_PATH_DATA", str(data))
    monkeypatch.setenv("SGSEEK_PATH_WORKSPACE", str(tmp_path / "ws"))
    out = data / "processed" / "toy"
    file = manifest.write(out / "search.json", {
        "query_dir": out / "queries", "target_dir": db / "swissprot" / "afdb_swissprot",
        "combinetable.pdb70": data / "processed" / "other" / "evaluation" / "combinetable.pdb70",
        "query_count": 3, "input_version": "v1"})
    stored = json.loads(file.read_text())
    assert stored["query_dir"] == "queries"
    assert stored["target_dir"] == "{paths.workspace}/databases/swissprot/afdb_swissprot"
    assert stored["combinetable.pdb70"] == "../other/evaluation/combinetable.pdb70"
    assert stored["input_version"] == "v1" and stored["query_count"] == 3
    meta = manifest.read("toy")
    assert meta["query_dir"] == str(out / "queries")
    assert meta["target_dir"] == str(db / "swissprot" / "afdb_swissprot")
    assert meta["combinetable.pdb70"] == str(data / "processed" / "other" / "evaluation" / "combinetable.pdb70")


def test_an_unconfigured_absolute_path_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("SGSEEK_PATH_DATA", str(tmp_path / "data"))
    try:
        manifest.write(tmp_path / "data" / "processed" / "x" / "search.json", {"query_dir": "/nowhere/q"})
    except ValueError as e:
        assert "/nowhere/q" in str(e)
    else:
        raise AssertionError("an absolute path outside every configured location was written")


def test_an_absolute_manifest_reads_unchanged(tmp_path):
    file = tmp_path / "search.json"
    file.write_text(json.dumps({"query_dir": "/abs/q", "target_dir": "/abs/t", "query_count": 1}))
    meta = manifest.read(file)
    assert meta["query_dir"] == "/abs/q" and meta["target_dir"] == "/abs/t"
