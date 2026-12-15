"""The measurement grid (configs/grid.toml, benchmark.grid): its cells, a cell's benchmark run and the report."""
from __future__ import annotations

import json

from benchmark import grid


def test_grid_config_has_every_method_and_standard_settings():
    cfg = grid.config()
    assert cfg["limit_seconds"] == 28800
    for key, m in cfg["methods"].items():
        assert m["settings"], key
        if "standard" in m:
            assert m["standard"] in m["settings"], key
        assert ("variant" in m) != ("algorithm" in m), key
    assert {"sg", "fs", "fsclu", "reseek", "ssalign", "gtalign", "tmalign", "dali",
            "dali-hier", "plmsearch", "tmvec"} <= set(cfg["methods"])


def test_cells_follow_datasets_and_restrictions():
    cfg = grid.config()
    cells = list(grid.cells(cfg))
    assert ("sg", "scop140", 1000) in cells and ("sg", "ted-g3d-5m", 4000) in cells
    assert ("ssalign", "ted-g3d", 2000) in cells and ("ssalign", "ted-g3d-5m", 2000) in cells
    assert ("dali-hier", "cath34k", "hierarchical") not in cells
    assert ("tmvec", "pdb20", 10000) not in cells and ("tmvec", "scop140", 10000) in cells
    assert len({grid.run_id(*c) for c in cells}) == len(cells)


def test_a_foldseek_cell_runs_benchmark_run_on_the_foldseek_database(monkeypatch, tmp_path):
    db = tmp_path / "db/targets"
    db.parent.mkdir()
    (tmp_path / "db/targets.dbtype").write_text("")
    monkeypatch.setattr(grid, "manifest", lambda ds: {"query_dir": "/q", "target_dir": str(db), "query_count": 140})
    rid, argv, env, warm = grid.search_argv(grid.config(), "fs", "scop140", 2000, 16)
    assert rid == "fs-scop140-2000" and env is None
    assert argv[argv.index("--algorithm") + 1] == "foldseek-gpu" and argv[argv.index("--target") + 1] == str(db)
    i = argv.index("--arg=--max-seqs")
    assert argv[i + 1] == "--arg=2000" and "--no-eval" not in argv
    rid, argv, _, _ = grid.search_argv(grid.config(), "fs", "pdb20", 2000, 16, queries_first=10)
    assert rid == "fs-pdb20-2000-profile10" and "--no-eval" in argv
    assert argv[argv.index("--algorithm") + 1] == "foldseek-gpu-aln"
    assert argv[argv.index("--max-hits-per-query") + 1] == "4001" and argv[argv.index("--queries-first") + 1] == "10"


def test_reseek_without_structure_files_converts_the_foldseek_database(monkeypatch, tmp_path):
    db = tmp_path / "db/targets"
    db.parent.mkdir()
    (tmp_path / "db/targets.dbtype").write_text("")
    monkeypatch.setattr(grid, "out", lambda: tmp_path)
    monkeypatch.setattr(grid, "manifest", lambda ds: {"query_dir": "/q", "target_dir": str(db), "query_count": 550})
    o, argv, _ = grid.build_argv("reseek", "ted-g3d", 16)
    script = argv[-1]
    assert "-convert_foldseekdb " + str(db) in script and "targets.cal -bcb" in script and "rm -f" in script
    rid, argv, _, _ = grid.search_argv(grid.config(), "reseek", "ted-g3d", "sensitive", 16)
    assert argv[argv.index("--target") + 1] == str(db)
    assert "--arg=--db=" + str(o / "targets.bcb") in argv


def test_report_collects_rows_and_quality(monkeypatch, tmp_path):
    monkeypatch.setattr(grid, "out", lambda: tmp_path)
    (tmp_path / "rows").mkdir()
    (tmp_path / "quality").mkdir()
    case = tmp_path / "case"
    case.mkdir()
    (case / "batch.json").write_text(json.dumps({"preparation_seconds": 2, "process_seconds": 3, "wall_seconds": 10}))
    (tmp_path / "rows/fs-scop140-2000.json").write_text(json.dumps(
        {"status": "ok", "e2e_seconds": 10, "case": str(case)}))
    (tmp_path / "quality/fs-scop140-2000.json").write_text(json.dumps({"metrics": {"primary": [0.2, 0.6, 0.9]}}))
    (tmp_path / "rows/tmalign-ted-g3d-exhaustive.json").write_text(json.dumps({"status": "OOT", "reason": "x"}))
    grid.report()
    summary = json.loads((tmp_path / "summary.json").read_text())
    points = {p["run_id"]: p for p in summary["points"]}
    assert points["fs-scop140-2000"]["metrics"]["primary"] == [0.2, 0.6, 0.9]
    assert points["fs-scop140-2000"]["e2e_seconds"] == 5
    assert points["fs-scop140-2000"]["wall_seconds"] == 10
    assert points["tmalign-ted-g3d-exhaustive"]["status"] == "OOT"
    assert summary["standard_settings"]["fs"] == 2000


def test_a_prebuilt_plmsearch_index_is_passed_to_the_search(monkeypatch, tmp_path):
    monkeypatch.setattr(grid, "out", lambda: tmp_path)
    monkeypatch.setattr(grid, "manifest", lambda ds: {"query_dir": "/q", "target_dir": str(tmp_path / "db"), "query_count": 550})
    monkeypatch.setattr(grid, "foldseek_db", lambda ds: tmp_path / "db")
    index = tmp_path / "indexes/ted-g3d/plmsearch"
    index.mkdir(parents=True)
    _, argv, _, _ = grid.search_argv(grid.config(), "plmsearch", "ted-g3d", "plmsearch", 16)
    assert not any(a.startswith("--arg=--index=") for a in argv)
    (index / "embedding.pkl").write_text("")
    _, argv, _, _ = grid.search_argv(grid.config(), "plmsearch", "ted-g3d", "plmsearch", 16)
    assert f"--arg=--index={index}" in argv
    assert [x.name for x in grid.prebuilt_paths("plmsearch", "ted-g3d")] == ["embedding.pkl", "pfam_result.json"]


def test_a_prebuilt_ssalign_index_is_searched_against_the_foldseek_database(monkeypatch, tmp_path):
    db = tmp_path / "db/targets"
    monkeypatch.setattr(grid, "out", lambda: tmp_path)
    monkeypatch.setattr(grid, "manifest", lambda ds: {"query_dir": "/q", "target_dir": str(db), "query_count": 550})
    monkeypatch.setattr(grid, "foldseek_db", lambda ds: db)
    _, argv, env, _ = grid.search_argv(grid.config(), "ssalign", "ted-g3d", 2000, 16)
    assert argv[argv.index("--target") + 1] == str(db)
    assert env["SSALIGN_INDEX"].startswith(str(tmp_path / "indexes/ted-g3d/ssalign"))


def _prebuilt_grid(monkeypatch, tmp_path, count):
    db = tmp_path / "db/targets"
    monkeypatch.setattr(grid, "out", lambda: tmp_path)
    monkeypatch.setattr(grid, "manifest", lambda ds: {"query_dir": "/q", "target_dir": str(db), "query_count": 550,
                                                      "target_count": count})
    monkeypatch.setattr(grid, "foldseek_db", lambda ds: db)
    monkeypatch.setattr(grid, "structures", lambda ds: None)
    return db


def test_a_missing_prebuilt_build_skips_its_cells_without_oot(monkeypatch, tmp_path, capsys):
    _prebuilt_grid(monkeypatch, tmp_path, 1007630)
    searched = []
    g = grid.Grid(4, "0", False)
    monkeypatch.setattr(g, "search", lambda *a, **k: searched.append(a) or {"status": "ok"})
    g.method("ssalign", "ted-g3d")
    line = capsys.readouterr().out
    assert "SKIP ssalign on ted-g3d" in line and "SCOPe40_IndexFlatIP_512_faiss.index" in line
    assert "python -m benchmark grid prebuild --methods ssalign --datasets ted-g3d" in line
    assert not searched and not (tmp_path / "rows").exists()
    for p in grid.prebuilt_paths("ssalign", "ted-g3d"):   # in place: every setting is searched
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")
    g.method("ssalign", "ted-g3d")
    assert [a[2] for a in searched] == [500, 1000, 2000, 4000, 8000]


def test_ssalign_prebuild_embeds_in_parts_then_whitens_into_the_prebuilt_paths(monkeypatch, tmp_path):
    db = _prebuilt_grid(monkeypatch, tmp_path, 1007630)
    steps = grid.prebuild_steps("ssalign", "ted-g3d", 64)
    assert len(steps) == 1 + 21 + 1   # pairs, 21 parts of at most 50,000 targets, index
    done, argv, env = steps[0]
    assert argv[argv.index("pairs") + 1] == db and argv[argv.index("--shards") + 1] == 21
    assert argv[argv.index("--suffix") + 1] == ".pdb" and done == [tmp_path / "indexes/ted-g3d/ssalign-parts/pairs-20.jsonl"]
    done, argv, env = steps[1]
    assert "--embed-only" in argv and argv[argv.index("--batch-size") + 1] == 20
    assert argv[argv.index("--batch-residues") + 1] == 8192 and "SSALIGN_INDEX" not in env
    done, argv, env = steps[-1]
    assert done == grid.prebuilt_paths("ssalign", "ted-g3d")
    script = argv[-1]
    assert script.count("--vectors") == 21 and "--whitening upstream" in script
    assert "mv " + str(tmp_path / "indexes/ted-g3d/ssalign.tmp") + " " + str(tmp_path / "indexes/ted-g3d/ssalign") in script
    _prebuilt_grid(monkeypatch, tmp_path, 590183)
    steps = grid.prebuild_steps("ssalign", "afdb590k-top1000", 64)
    assert steps[0][1][steps[0][1].index("--suffix") + 1] == ".cif" and len(steps) == 1 + 12 + 1
    assert "--whitening batched" in steps[-1][1][-1]


def test_tmvec_prebuild_encodes_position_ranges_and_merges(monkeypatch, tmp_path):
    _prebuilt_grid(monkeypatch, tmp_path, 120000)
    steps = grid.prebuild_steps("tmvec", "ted-g3d-5m", 16)
    assert steps[0][0] == grid.prebuilt_paths("tmvec", "ted-g3d-5m")[2:] and "algorithms.tmvec.inputs" in steps[0][1][-1]
    ranges = [argv[argv.index("--positions") + 1] for _, argv, _ in steps[1:-1]]
    assert ranges == ["0:50000", "50000:100000", "100000:120000"]
    assert all(argv[argv.index("--batch-residues") + 1] == 16384 for _, argv, _ in steps[1:-1])
    assert steps[-1][0] == grid.prebuilt_paths("tmvec", "ted-g3d-5m")[:2] and " merge " in steps[-1][1][-1]


def test_prebuild_resumes_at_its_first_unfinished_step_and_skips_a_finished_build(monkeypatch, tmp_path):
    _prebuilt_grid(monkeypatch, tmp_path, 1007630)
    ran = []
    monkeypatch.setattr(grid.subprocess, "run", lambda argv, **k: ran.append((argv, k["env"]["CUDA_VISIBLE_DEVICES"])))
    steps = grid.prebuild_steps("plmsearch", "ted-g3d", 8)
    assert len(steps) == 1 and "--shards 8" in steps[0][1][-1]
    grid.prebuild("plmsearch", "ted-g3d", 8, "1")
    assert len(ran) == 1 and ran[0][1] == "1"
    for p in grid.prebuilt_paths("plmsearch", "ted-g3d"):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")
    grid.prebuild("plmsearch", "ted-g3d", 8, "1")
    assert len(ran) == 1
    w = tmp_path / "indexes/ted-g3d/ssalign-parts"
    w.mkdir(parents=True)
    (w / "pairs-20.jsonl").write_text("")
    (w / "emb-00").mkdir()
    (w / "emb-00/vectors.txt").write_text("")
    ran.clear()
    grid.prebuild("ssalign", "ted-g3d", 8, "0")
    assert len(ran) == 20 + 1 and "--sequences" in ran[0][0] and ran[0][0][ran[0][0].index("--sequences") + 1].endswith("pairs-01.jsonl")


def test_tmvec_encode_positions_take_a_range_or_a_file(tmp_path):
    import numpy as np
    from algorithms.tmvec.run import positions
    assert positions(None) is None and positions("5:8").tolist() == [5, 6, 7]
    np.save(tmp_path / "p.npy", np.array([3, 1]))
    assert positions(str(tmp_path / "p.npy")).tolist() == [3, 1]


def test_packed_structures_are_unpacked_once_for_tools_that_read_files(monkeypatch, tmp_path):
    import tarfile
    src = tmp_path / "data/structures"
    src.mkdir(parents=True)
    domains = [f"d{i}.pdb" for i in range(8)]
    for i, name in enumerate(domains):
        f = tmp_path / name
        f.write_text("ATOM\n")
        with tarfile.open(src / f"domains-{i:02d}.tar", "w") as t:
            t.add(f, arcname=f.name)
    db = tmp_path / "db/targets"
    db.parent.mkdir()
    (tmp_path / "db/targets.dbtype").write_text("")
    monkeypatch.setattr(grid, "out", lambda: tmp_path / "grid")
    monkeypatch.setattr(grid, "manifest", lambda ds: {"query_dir": "/q", "target_dir": str(db), "query_count": 550,
                                                      "structure_dir": str(src)})
    o = grid.structure_files("ted-g3d")
    assert o == tmp_path / "grid/indexes/ted-g3d/structure-files"
    assert sorted(p.name for p in o.iterdir()) == domains
    assert grid.structure_files("ted-g3d") == o and (o.parent / "structure-files.done").exists()
    _, argv, _ = grid.build_argv("reseek", "ted-g3d", 16)
    assert "-convert " + str(o) + " " in argv[-1]
    _, argv, _ = grid.build_argv("reseek", "ted-g3d-5m", 64)
    five_m = tmp_path / "grid/indexes/ted-g3d-5m/structure-files"
    assert sorted(p.name for p in five_m.iterdir()) == domains
    assert f"-convert {five_m} -bcb " in argv[-1]
    assert "-nochainchar -threads 64 " in argv[-1] and "tar " not in argv[-1]
    _, argv, _, warm = grid.search_argv(grid.config(), "reseek", "ted-g3d-5m", "sensitive", 64)
    assert argv[argv.index("--target") + 1] == str(db)
    assert warm[-1].endswith("reseek/targets.bcb")
    _, argv, _ = grid.build_argv("fs-flat", "ted-g3d", 16)     # Foldseek reads the archives themselves
    assert "createdb " + str(src) + " " in argv[-1]

    (tmp_path / "target-preparation").symlink_to(src, target_is_directory=True)
    monkeypatch.setattr(grid, "manifest", lambda ds: {"target_dir": str(db)})
    assert grid.structure_files("ted-g3d-5m") == five_m


def test_ted_5m_structure_tools_are_projected_from_ted_1m(monkeypatch, tmp_path):
    counts = {"ted-g3d": 1007630, "ted-g3d-5m": 5000000}
    monkeypatch.setattr(grid, "out", lambda: tmp_path)
    monkeypatch.setattr(grid, "manifest", lambda ds: {"query_dir": "/q", "target_dir": "/db", "query_count": 550,
                                                      "target_count": counts[ds], "structure_dir": "/s"})
    (tmp_path / "rows").mkdir()
    (tmp_path / "rows/tmalign-ted-g3d-exhaustive.json").write_text(json.dumps({"status": "OOT"}))
    g = grid.Grid(4, "0", False)
    g.proj["cells"]["tmalign-ted-g3d-exhaustive"] = {"build": 0.0, "search": 90000.0}
    searched = []
    monkeypatch.setattr(g, "search", lambda *a, **k: searched.append(a) or {"status": "ok"})
    g.method("tmalign", "ted-g3d-5m")
    row = json.loads((tmp_path / "rows/tmalign-ted-g3d-5m-exhaustive.json").read_text())
    assert row["status"] == "OOT" and row["reason"] == "projected past the limit from ted-g3d" and not searched
    cell = g.proj["cells"]["tmalign-ted-g3d-5m-exhaustive"]
    assert cell["projected_from"] == "ted-g3d" and abs(cell["search"] - 90000.0 * 5000000 / 1007630) < 1e-6
