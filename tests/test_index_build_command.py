"""Index measurements retain execution artifacts and refuse to overwrite source indexes."""
import types
from pathlib import Path

import pytest

from benchmark import __main__ as cli


def test_segment_build_is_recorded_and_existing_destination_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    commands = []

    def run(command, directory, **kwargs):
        commands.append(command)
        assert (tmp_path / "results/check/environment.json").is_file()
        assert directory == tmp_path / "results/check/index-build"
        return types.SimpleNamespace(artifact_dir=str(directory), status="ok")

    monkeypatch.setattr(cli, "run_command", run)
    args = types.SimpleNamespace(run_id="check", db="db", out=str(tmp_path / "new"), weights="w.pt",
                                 segments_from="original", segment_limit=32, precision="bf16", tokens=131072,
                                 timeout=60, graph_from=None, tokens_only=False,
                                 batches=None, nsys=None)
    assert cli.command_index_build(args) == 0
    assert commands[0][-4:] == ["--segments-from", "original", "--segment-limit", "32"]
    assert commands[0][commands[0].index("--segment-precision") + 1] == "bf16"
    with pytest.raises(FileExistsError):
        cli.command_index_build(args)
    args.run_id = "other"
    Path(args.out).symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        cli.command_index_build(args)
    assert len(commands) == 1


def test_sub_level_is_recorded_into_a_new_directory_with_either_arena(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    commands = []

    def run(command, directory, **kwargs):
        commands.append(command)
        assert (directory.parent / "environment.json").is_file()
        return types.SimpleNamespace(artifact_dir=str(directory), status="ok")

    monkeypatch.setattr(cli, "run_command", run)
    args = types.SimpleNamespace(run_id="kept", index="idx", out=str(tmp_path / "kept"), db=None,
                                 no_keep_arena=False, timeout=60)
    assert cli.command_sub_level(args) == 0
    assert commands[0][1:3] == ["-m", "algorithms.sgseek.index.sub_cluster"]
    assert commands[0][3] == "idx" and commands[0][-2:] == ["--into", str(tmp_path / "kept")]
    with pytest.raises(FileExistsError):
        cli.command_sub_level(args)
    args = types.SimpleNamespace(run_id="each", index="idx", out=str(tmp_path / "each"), db="db",
                                 no_keep_arena=True, timeout=60)
    assert cli.command_sub_level(args) == 0
    assert commands[1][-3:] == ["--db", "db", "--no-keep-arena"]


def test_hierarchy_replay_reaches_builder_and_nsys_wraps_it(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    commands = []
    monkeypatch.setattr(cli, "run_command", lambda command, directory, **kwargs:
                        (commands.append(command) or types.SimpleNamespace(artifact_dir=str(directory), status="ok")))
    args = types.SimpleNamespace(run_id="replay", db="db", out=str(tmp_path / "new"), weights="unused",
                                 segments_from=None, segment_limit=None, precision=None, tokens=65536,
                                 timeout=60, graph_from=None, tokens_only=False,
                                 batches=1, nsys=None)
    assert cli.command_index_build(args) == 0
    assert commands[0][-2:] == ["--batches", "1"]
    args.run_id, args.out, args.nsys, args.nsys_binary = "traced", str(tmp_path / "traced"), "trace", "/opt/nsys"
    assert cli.command_index_build(args) == 0
    assert commands[1][:2] == ["/opt/nsys", "profile"] and "--capture-range=cudaProfilerApi" in commands[1]
    assert commands[1][commands[1].index("--output") + 1] == str(Path("trace").absolute())
    assert commands[1][-2:] == ["--batches", "1"]
    args.run_id, args.out, args.batches = "unbounded", str(tmp_path / "unbounded"), None
    with pytest.raises(ValueError):
        cli.command_index_build(args)


def test_index_build_takes_another_library(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    commands = []
    monkeypatch.setattr(cli, "run_command", lambda command, directory, **kwargs:
                        (commands.append(command) or types.SimpleNamespace(artifact_dir=str(directory), status="ok")))
    args = types.SimpleNamespace(run_id="counted", db="db", out=str(tmp_path / "new"), weights="unused",
                                 segments_from=None, segment_limit=None, precision=None, tokens=65536,
                                 timeout=60, graph_from=None, tokens_only=False,
                                 batches=1, nsys=None,
                                 library="build/method/sgseek-gpu-counters/stage/lib/libsgseek.so")
    assert cli.command_index_build(args) == 0
    assert commands[0][1:3] == ["-m", "algorithms.sgseek.index.build_index"]
    assert commands[0][5] == str(tmp_path / "build/method/sgseek-gpu-counters/stage/lib/libsgseek.so")


def test_index_build_carries_an_earlier_clustering(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    commands = []
    monkeypatch.setattr(cli, "run_command", lambda command, directory, **kwargs:
                        (commands.append(command) or types.SimpleNamespace(artifact_dir=str(directory), status="ok")))
    args = types.SimpleNamespace(run_id="cath", db="db", out=str(tmp_path / "new"), weights="w.pt",
                                 segments_from=None, segment_limit=None, precision=None, tokens=65536,
                                 timeout=60, graph_from=None, tokens_only=False,
                                 batches=None, nsys=None, extend="/idx/scop")
    assert cli.command_index_build(args) == 0
    assert commands[0][commands[0].index("--extend") + 1] == "/idx/scop"




def test_segment_storage_choice_reaches_builder(tmp_path, monkeypatch):
    monkeypatch.setattr(cli,'ROOT',tmp_path)
    commands=[]
    monkeypatch.setattr(cli,'run_command',lambda cmd,directory,**kw:
                        (commands.append(cmd) or types.SimpleNamespace(artifact_dir=str(directory),status='ok')))
    args=types.SimpleNamespace(run_id='float',db='db',out=str(tmp_path/'new'),weights='none',segments_from='original',
                              segment_format='float',segment_limit=None,precision=None,tokens=65536,timeout=60,
                              graph_from=None,tokens_only=False,batches=None,nsys=None)
    assert cli.command_index_build(args)==0
    assert commands[0][commands[0].index('--segment-format')+1]=='float'


def test_independent_vector_head_reaches_builder_with_3di_letters(tmp_path, monkeypatch):
    parser=cli.parser()
    monkeypatch.setattr(cli, 'ROOT', tmp_path)
    commands=[]
    monkeypatch.setattr(cli, 'run_command', lambda command, directory, **kw:
                        (commands.append(command) or types.SimpleNamespace(artifact_dir=str(directory), status='ok')))
    args=parser.parse_args(['index-build','--run-id','pure3di','--db','db','--out',str(tmp_path/'new'),
                                 '--learned-letters','none','--vector-model','original.pt','--word-alphabet','3di'])
    assert cli.command_index_build(args)==0
    command=commands[0]
    assert command[command.index('--vector-model')+1]=='original.pt'
    assert command[command.index('--learned-letters')+1]=='none'
    assert command[command.index('--word-alphabet')+1]=='3di'


def test_materialize_replaces_links_and_leaves_their_targets(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "targets").write_bytes(b"abc")
    (data / "targets_h").write_bytes(b"h")
    out = tmp_path / "idx"
    (out / "clu").mkdir(parents=True)
    (out / "clu/db.lookup").write_text("0\tx\t0\n")
    for name, target in (("i-sclu", data / "targets"), ("i-sclu_seq", data / "targets"), ("i-sclu-gpu_h", data / "targets_h"),
                         ("i-sclu.lookup", out / "clu/db.lookup")):
        (out / name).symlink_to(target)
    assert cli.materialize(out) == 4
    assert not any(p.is_symlink() for p in out.rglob("*"))
    assert (out / "i-sclu").read_bytes() == b"abc" and (out / "i-sclu").stat().st_ino == (out / "i-sclu_seq").stat().st_ino
    assert (out / "i-sclu.lookup").read_text() == "0\tx\t0\n"
    for f in data.iterdir():
        assert f.stat().st_nlink == 1
    (out / "i-sclu").write_bytes(b"changed")
    assert (data / "targets").read_bytes() == b"abc"
