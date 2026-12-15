"""sgseek's options: the two configured lines, the search's session ([sgseek] in configs/algorithms.toml, through
src/algorithms/sgseek/run.py) and the index build's (python -m algorithms.sgseek.index.scan_cluster), made here by the drivers themselves
with sgseek (the stub libsgseek.so) and the GPU work faked. The tests read them through the build (sgseek_open in
libsgseek.so through ctypes: each line parsed, the accepted and refused values, stopped at the first requirement
after the values, --foldseek-args) and run where it is built: the compute box, after each build.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from benchmark.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def search_command(tmp_path, monkeypatch) -> list[str]:
    """The search's sgseek session's options, as run.py opens it (on the stub libsgseek.so) from the configured
    [sgseek] arguments with the index a recorded run gave them: the letters, the graph, the segment index and their
    caches."""
    import types
    import numpy as np
    import algorithms.sgseek
    import engine_stub
    from algorithms.sgseek import run
    from algorithms.sgseek.adapter import DRIVER_OPTIONS
    configured = load_config(ROOT / "configs/algorithms.toml")["sgseek"]["args"]["search"]
    driver = [a for a in configured if a.partition("=")[0] in DRIVER_OPTIONS]
    sgseek_args = [a for a in configured if a.partition("=")[0] not in DRIVER_OPTIONS]
    # a one-query Foldseek database (each part's records, the lookup)
    for part, record in {"": "MKV", "_ss": "mkv", "_ca": "c" * 36, "_h": "d1abca_"}.items():
        body = record.encode() + b"\n\0"
        Path(f"{tmp_path / 'qdb'}{part}").write_bytes(body)
        Path(f"{tmp_path / 'qdb'}{part}.index").write_text(f"0\t0\t{len(body)}\n")
        Path(f"{tmp_path / 'qdb'}{part}.dbtype").write_bytes(part.encode() or b"aa")
    Path(f"{tmp_path / 'qdb'}.lookup").write_text("0\td1abca_\t0\n")
    # the index's caches (python -m algorithms.sgseek.index.index_caches) for the target database tdb
    for directory, names in (("reps", ("keys-tdb.npy",)), ("idx", ("keys-tdb.npy",)),
                             ("graph.beam", ("ptr.npy", "dst.npy", "keys-tdb.npy"))):
        (tmp_path / directory).mkdir()
        for name in names:
            np.save(tmp_path / directory / name, np.zeros(1, np.int64))
    np.save(tmp_path / "graph.beam" / "aligned.npy", np.zeros(1, np.uint8))  # the graph key's edge kinds
    (tmp_path / "sub0.8-names.tsv").write_text("a\tb\n")  # the sub level beside the letters (<index>/clu/reps)
    engine_stub.graded_table(tmp_path)  # the ranking's edge table (<index>/clu/graded)
    # Progres's weights exported for sgseek's segment search (the configured engine, native)
    (tmp_path / "w" / "model.pt.native").mkdir(parents=True)
    np.save(tmp_path / "w" / "model.pt.native" / "inv_freq.npy", np.zeros(32, np.float32))

    def search_list(query_db, index, k, weights, entrance, keys, precision="fp32"):
        entrance(np.zeros(0, np.int64), np.zeros(1, np.int64), np.zeros(0, np.int64))
        return ""
    fake = types.SimpleNamespace(search_list=search_list)
    monkeypatch.setitem(sys.modules, "algorithms.sgseek.segment_index", fake)
    monkeypatch.setattr(algorithms.sgseek, "segment_index", fake, raising=False)
    executable = engine_stub.build(tmp_path / "build")
    argv_log = tmp_path / "argv.log"
    monkeypatch.setenv("STUB_SGSEEK_ARGV", str(argv_log))
    monkeypatch.setenv("STUB_SGSEEK_REPORT", json.dumps({
        "queries_delivered": 1, "round1_pairs_dispatched": 0, "round2_pairs_dispatched": 0, "union_added": 0,
        "nominated": {"pairs": 0, "queries": 0, "most": 0}, "hits_rows": 0,
        "walk": {"rounds": [], "picks": 0, "keyless": 0, "nominated_pairs": 0, "rows": 0, "phase_seconds": {}},
        "ledgers": [{"name": "host ledger", "seconds": {}}]}))
    index = [f"--rep-letters={tmp_path / 'reps'}", f"--graph-walk={tmp_path / 'graph.npz'}:1000:8",
             f"--segment-index={tmp_path / 'idx'}", f"--segment-weights={tmp_path / 'w' / 'model.pt'}"]
    argv = ["run", "--foldseek", "/bin/true", "--library", str(executable), "--query-db", str(tmp_path / "qdb"),
            "--target-db", str(tmp_path / "tdb"), "--output", str(tmp_path / "out"),
            "--threads", "2"]
    for option in [*driver, *index]:
        key, eq, value = option.partition("=")
        argv += [key, value] if eq else [key]
    monkeypatch.setattr(sys, "argv", [*argv, "--", *sgseek_args])
    run.main()
    return argv_log.read_text().splitlines()[0].split("\t")


def index_command(tmp_path, monkeypatch) -> list[str]:
    """The index build's sgseek session's options, as scan_cluster.build_hierarchy opens it."""
    from algorithms.sgseek.index import scan_cluster
    return scan_cluster.session_options("/w/db")


@pytest.fixture
def lines(tmp_path, monkeypatch):
    (tmp_path / "search").mkdir()
    return {"search": search_command(tmp_path / "search", monkeypatch), "index": index_command(tmp_path, monkeypatch)}


def library():
    """libsgseek.so as configured ([sgseek]'s executable), loaded; skipped where it is not built."""
    import ctypes
    configured = load_config(ROOT / "configs/algorithms.toml")["sgseek"]["executable"]
    lib = ROOT / configured
    if not lib.is_file():
        pytest.skip("libsgseek.so is built on the compute box (benchmark build --algorithm sgseek-gpu)")
    loaded = ctypes.CDLL(str(lib))
    loaded.sgseek_open.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    loaded.sgseek_open.restype = ctypes.c_void_p
    return loaded


def open_session(lib, argv: list[str]):
    """sgseek_open on argv: the session's handle, or None when the options were refused."""
    import ctypes
    argv = ["sgseek", *argv]
    return lib.sgseek_open(len(argv), (ctypes.c_char_p * (len(argv) + 1))(*[a.encode() for a in argv], None))


def test_the_library_parses_both_lines_and_stops_at_help(lines, capfd):
    """sgseek_open parses each configured line's options and stops at -h (the usage on the standard output, no
    session); an unknown option is refused."""
    lib = library()
    for line, command in lines.items():
        assert open_session(lib, [*command, "-h"]) is None, line
        assert "--hits-table" in capfd.readouterr().out
    assert open_session(lib, ["--no-such-option"]) is None
    assert "Unrecognized" in capfd.readouterr().err


AFTER_THE_OPTIONS = "Option --foldseek-args is required"


def refusal(capfd, *options: str) -> str:
    """sgseek_open's refusal of the placeholder databases with these options: what it printed."""
    assert open_session(library(), ["--qrs=placeholder", "--rfs=placeholder", *options]) is None
    out = capfd.readouterr()
    return out.out + out.err


@pytest.mark.parametrize("value", ["auto", "1", "16", "144"])
def test_dev_queries_per_portion_takes_auto_or_a_number(capfd, value):
    # a number pins the pairset's size, for the runs compared pair by pair (the stop rule's pinned arms)
    assert AFTER_THE_OPTIONS in refusal(capfd, f"--dev-queries-per-portion={value}")


@pytest.mark.parametrize("value", ["0", "-3", "many"])
def test_dev_queries_per_portion_rejects_anything_else(capfd, value):
    out = refusal(capfd, f"--dev-queries-per-portion={value}")
    assert AFTER_THE_OPTIONS not in out and "--dev-queries-per-portion" in out


@pytest.mark.parametrize("option", ["--pre-score", "--pre-similarity"])
def test_pre_screening_takes_0_only(capfd, option):
    assert AFTER_THE_OPTIONS in refusal(capfd, f"{option}=0")
    out = refusal(capfd, f"{option}=0.4")
    assert AFTER_THE_OPTIONS not in out and f"Option {option} takes 0 only." in out


@pytest.mark.parametrize("option", ["--qrs=a,b", "--rfs=a,b"])
def test_queries_and_references_are_one_database_each(capfd, option):
    out = refusal(capfd, option)
    assert AFTER_THE_OPTIONS not in out and "--qrs and --rfs take one Foldseek database each." in out


def test_the_path_form_of_the_entrance_union_is_refused(capfd):
    out = refusal(capfd, "--foldseek-args=-s 9", "--entrance-union=/w/list.tsv:500")
    assert "--entrance-union" in out


def test_graph_walk_scored_takes_graph_with_the_walk(capfd):
    assert AFTER_THE_OPTIONS in refusal(capfd, "--graph-walk=/w/g.beam:1000:8", "--graph-walk-scored=graph")


@pytest.mark.parametrize("value", ["foo", "segment", "scan", "both", "graph:all", "both:all", "all", "Graph"])
def test_graph_walk_scored_refuses_any_other_value(capfd, value):
    out = refusal(capfd, "--graph-walk=/w/g.beam:1000:8", f"--graph-walk-scored={value}")
    assert AFTER_THE_OPTIONS not in out and "--graph-walk-scored" in out


def test_graph_walk_scored_is_the_walk_s(capfd):
    out = refusal(capfd, "--graph-walk-scored=graph")
    assert AFTER_THE_OPTIONS not in out and "--graph-walk-scored is the graph walk's" in out


@pytest.mark.parametrize("options", [["--graph-walk-stream=1"], ["--graph-walk-stream=0"],
                                     ["--graph-walk-stream=1", "--graph-walk-scored=graph"],
                                     ["--graph-walk-stream=0", "--graph-walk-scored=graph"]])
def test_graph_walk_stream_takes_0_or_1_with_the_walk_scored_or_not(capfd, options):
    assert AFTER_THE_OPTIONS in refusal(capfd, "--graph-walk=/w/g.beam:1000:8", *options)


@pytest.mark.parametrize("options", [["--graph-walk-stream=1"], ["--graph-walk=/w/g.beam:1000:8", "--graph-walk-stream=2"]])
def test_graph_walk_stream_refuses_another_value_or_no_walk(capfd, options):
    out = refusal(capfd, *options)
    assert AFTER_THE_OPTIONS not in out and "--graph-walk-stream" in out
