"""compact_database must never write through the links Foldseek's createsubdb leaves behind (2026-11-17: it truncated
five source databases' lookups that way)."""
import os
import shutil
from pathlib import Path

from datasets import zenodo


def fake_createsubdb(cmd, **_):
    """createsubdb --subdb-mode 0 as Foldseek does it: copied entries, and a lookup (and source) linked to the source's."""
    keys, src, dst = cmd[2], cmd[3], cmd[4]
    wanted = set(Path(keys).read_text().split())
    rows = [r for r in Path(f"{src}.index").read_text().splitlines() if r.split("\t")[0] in wanted]
    Path(f"{dst}.index").write_text("".join(r + "\n" for r in rows))
    shutil.copyfile(src, dst)
    shutil.copyfile(f"{src}.dbtype", f"{dst}.dbtype")
    if not src.endswith(("_ca", "_h", "_ss")):
        for ext in (".lookup", ".source", "_mapping", "_taxonomy"):
            if os.path.exists(f"{src}{ext}") and not os.path.lexists(f"{dst}{ext}"):
                os.symlink(f"{src}{ext}", f"{dst}{ext}")


def test_compact_database_keeps_the_source_lookup(tmp_path, monkeypatch):
    src = tmp_path / "lib" / "targets"
    src.parent.mkdir()
    lookup = "0\ta\t0\n1\tb\t1\n2\tc\t2\n"
    for suffix in ("", "_h"):
        Path(f"{src}{suffix}").write_bytes(b"x\n\0" * 3)
        Path(f"{src}{suffix}.dbtype").write_bytes(b"\0\0\0\0")
        Path(f"{src}{suffix}.index").write_text("0\t0\t3\n2\t6\t3\n")
    Path(f"{src}.lookup").write_text(lookup)
    Path(f"{src}.source").write_text("0\ta\n1\tb\n2\tc\n")
    Path(f"{src}_mapping").write_text("0\t9606\n")
    Path(f"{src}_taxonomy").write_text("taxonomy")
    monkeypatch.setattr(zenodo.subprocess, "run", fake_createsubdb)
    monkeypatch.setattr(zenodo, "path", lambda name: name)
    dest = tmp_path / "out" / "targets"
    dest.parent.mkdir()

    zenodo.compact_database(src, dest)

    assert Path(f"{src}.lookup").read_text() == lookup
    assert not os.path.islink(f"{dest}.lookup") and not os.path.islink(f"{dest}.source")
    assert not os.path.lexists(f"{dest}_mapping") and not os.path.lexists(f"{dest}_taxonomy")
    assert Path(f"{dest}.lookup").read_text() == "0\ta\t0\n2\tc\t2\n"
    assert Path(f"{dest}.source").read_text() == "0\ta\n1\tb\n2\tc\n"


def test_a_self_contained_dataset_directory(tmp_path):
    root = tmp_path / "ted-pairs"
    root.mkdir()
    (root / "scored-pairs.tsv").write_text("group\tquery\ttarget\n")
    (root / "search.json").write_text('{"pairs": "scored-pairs.tsv"}')
    assert zenodo.self_contained(root)
    (root / "search.json").write_text('{"pairs": "/elsewhere/scored-pairs.tsv"}')
    assert not zenodo.self_contained(root)
    (root / "search.json").write_text('{"pairs": "scored-pairs.tsv"}')
    (root / "link").symlink_to(root / "scored-pairs.tsv")
    assert not zenodo.self_contained(root)


def test_a_self_contained_archive_leaves_out_tm_align(tmp_path, monkeypatch):
    import subprocess
    root = tmp_path / "data/processed/homstrad"
    (root / "evaluation").mkdir(parents=True)
    (root / "queries").mkdir()
    (root / "queries/q1.pdb").write_text("ATOM\n")
    (root / "evaluation/TMalign").write_text("binary")
    (root / "evaluation/TMalign.cpp").write_text("source")
    (root / "evaluation/evaluate_ordered_lists.pl").write_text("perl")
    (root / "search.json").write_text('{"query_dir": "queries", "TMalign": "evaluation/TMalign"}')
    monkeypatch.setattr(zenodo, "path", lambda name: tmp_path / "data")
    (tmp_path / "out").mkdir()
    archive = zenodo.pack("homstrad", tmp_path / "out", {})
    names = subprocess.run(["tar", "-tf", str(archive), "--use-compress-program", "zstd -d --long=27"],
                           capture_output=True, text=True, check=True).stdout.split()
    assert "./queries/q1.pdb" in names and "./evaluation/evaluate_ordered_lists.pl" in names
    assert not [n for n in names if "TMalign" in n]

    (root / "evaluation/evaluate_ordered_lists.pl").unlink()
    archive.unlink()
    archive = zenodo.pack("homstrad", tmp_path / "out", {})
    names = subprocess.run(["tar", "-tf", str(archive), "--use-compress-program", "zstd -d --long=27"],
                           capture_output=True, text=True, check=True).stdout.split()
    assert "./queries/q1.pdb" in names and not [n for n in names if "evaluation" in n]   # fetch creates it
