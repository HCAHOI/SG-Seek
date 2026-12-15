import os
import shutil
from pathlib import Path

import pytest

from algorithms import SearchBatch
from algorithms.reseek.adapter import ReseekAdapter, cigar
from datasets.reference_free import read_alignments

ROOT = Path(__file__).resolve().parents[1]


def adapter(**config):
    return ReseekAdapter("reseek", {"variant": "cpu", "version": "v3.01", "workloads": ["search"],
                                    "executable": os.environ.get("RESEEK", "/bin/true"), "cpu_threads": 4,
                                    "args": ["--mode", "sensitive", "--stats", "superfamily"], **config}, ROOT)


def test_cigar_drops_the_query_clip_and_checks_the_ends():
    assert cigar("2S9M1D5M7I", 3, 23, 45, 59) == "9M1D5M7I"
    with pytest.raises(ValueError):
        cigar("2S9M1D5M7I", 3, 24, 45, 59)
    with pytest.raises(ValueError):
        cigar("3M2X", 1, 3, 1, 3)


def test_command_takes_mode_overrides(tmp_path):
    a = adapter(overrides=["--mode=fast"])
    a.config["args"] = ["--stats", "superfamily", "--mode=fast"]
    a.database = tmp_path / "db.bcb"
    command = a.command(SearchBatch(tmp_path / "q", tmp_path / "db.bcb", {}), tmp_path / "out")
    assert command[1:3] == ["-m", "algorithms.reseek.run"] and command[-2:] == ["superfamily", "--mode=fast"]


def test_prebuilt_database_skips_the_build(tmp_path):
    a = adapter()
    a.config["args"] = ["--mode", "sensitive", f"--db={tmp_path / 'db.bcb'}"]
    assert not a.build_index(SearchBatch(tmp_path, tmp_path / "structures", {}), tmp_path / "index")
    assert a.database == tmp_path / "db.bcb"


def write_hits(out, lines):
    (out / "reseek").mkdir(parents=True)
    (out / "reseek" / "hits.tsv").write_text("".join("\t".join(map(str, f)) + "\n" for f in lines))


def test_parse_ranks_by_pvalue_then_statistic_and_writes_alignments(tmp_path):
    write_hits(tmp_path, [
        ("q1", "a", 1, 4, 1, 4, 10, 12, 0.01, 5.0, "4M"),
        ("q1", "b", 2, 5, 3, 5, 10, 8, 1e-5, 9.0, "1S2M1I1M"),
        ("q1", "c", 1, 3, 1, 3, 10, 9, 1e-5, 11.0, "3M"),
        ("q2", "a", 1, 2, 1, 3, 7, 12, 0.5, 1.0, "1M1D1M"),
    ])
    metrics = adapter(alignments=True, max_alignments=2).parse(SearchBatch(tmp_path, tmp_path, {}), tmp_path)
    hits = [line.split("\t")[:2] for line in Path(metrics["normalized_hits"]).read_text().splitlines()]
    assert hits == [["q1", "c"], ["q1", "b"], ["q1", "a"], ["q2", "a"]]
    rows = read_alignments(Path(metrics["alignments"]))
    assert [(q, t) for q, t, *_ in rows] == [("q1", "c"), ("q1", "b"), ("q2", "a")]
    assert rows[1][3:] == ([1, 2, 4], [2, 3, 4]) and rows[2][3:] == ([0, 1], [0, 2])
    assert (tmp_path / "reseek_lengths.tsv").read_text().splitlines()[0] == "a\t12"
    assert metrics["query_outputs"] == 2


@pytest.mark.skipif(not os.environ.get("RESEEK"), reason="set RESEEK to the v3.01 binary")
def test_real_binary_on_a_few_structures(tmp_path):
    source = ROOT / "data/raw/tmalign200/pdb"
    if not source.is_dir():
        pytest.skip("data/raw/tmalign200 is absent")
    q, t = tmp_path / "q", tmp_path / "t"
    q.mkdir()
    t.mkdir()
    for name in sorted(p.name for p in source.iterdir())[:30] + ["1ad1A.pdb", "1aho_.pdb"]:
        shutil.copy(source / name, t / name)
    for name in ("1ad1A.pdb", "1aho_.pdb"):
        shutil.copy(source / name, q / ("d" + name.replace(".pdb", ".ent")))
    a = adapter(alignments=True, max_alignments=10)
    item = SearchBatch(q, t, {})
    assert a.build_index(item, tmp_path / "index")
    import subprocess
    subprocess.run(a.command(item, tmp_path / "out"), check=True, cwd=ROOT / "src")
    metrics = a.parse(item, tmp_path / "out")
    rows = read_alignments(Path(metrics["alignments"]))
    assert ("d1ad1A", "1ad1A") in {(q, t) for q, t, *_ in rows}
    lengths = dict(line.split("\t") for line in (tmp_path / "out/reseek_lengths.tsv").read_text().splitlines())
    assert all(qi[-1] < int(lengths[q]) and ti[-1] < int(lengths[t]) for q, t, _, qi, ti in rows)
