"""SG-Seek's driver and adapter: the pair list sgseek reads, the ranking key, the row naming,
the one-process nomination and the segment search's union. Synthetic files only; neither tool runs.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from algorithms import SearchBatch, make_adapter
from algorithms.sgseek.adapter import STRETCH
from benchmark.__main__ import _apply_overrides
from datasets.scop140 import adapter as scop140

ROOT = Path(__file__).resolve().parents[1]
TRUE = shutil.which("true")
CONFIG = {
    "adapter": "sgseek", "variant": "gpu", "version": "test", "workloads": ["search"],
    "executable": TRUE, "foldseek": TRUE, "cpu_threads": 4,
    "foldseek_args": ["-s", "9.5", "--max-seqs", "2000"],
    "args": {"search": ["--entrance-size=100", "-v", "--speed=9"]},
}


def _batch(tmp_path: Path, **metadata) -> SearchBatch:
    return SearchBatch(tmp_path / "q", tmp_path / "t", {"query_count": 1, "target_count": 3, **metadata})


def _rows(path: str) -> list[list[str]]:
    return [line.split("\t") for line in Path(path).read_text().splitlines()]


def _query_db(prefix: Path, entries: list[tuple[str, str]]) -> str:
    """A Foldseek query database of (name, sequence) entries in key order: the sequence store, _ss, _ca and _h with
    their .index and .dbtype, the .lookup and .source, each record ending in a newline and a null as createdb's do."""
    parts = {"": lambda n, s: s, "_ss": lambda n, s: s.lower(), "_ca": lambda n, s: "c" * 12 * len(s), "_h": lambda n, s: n}
    for part, record in parts.items():
        data, index = b"", []
        for key, (name, seq) in enumerate(entries):
            body = record(name, seq).encode() + b"\n\0"
            index.append(f"{key}\t{len(data)}\t{len(body)}\n")
            data += body
        Path(f"{prefix}{part}").write_bytes(data)
        Path(f"{prefix}{part}.index").write_text("".join(index))
        Path(f"{prefix}{part}.dbtype").write_bytes(part.encode() or b"aa")
    Path(f"{prefix}.lookup").write_text("".join(f"{key}\t{name}\t0\n" for key, (name, _) in enumerate(entries)))
    Path(f"{prefix}.source").write_text("0\tqueries\n")
    return str(prefix)


def test_overrides_name_the_row_and_everything_else_is_sgseek(tmp_path):
    arguments = _apply_overrides(CONFIG["args"]["search"], ["--entrance-size=300"], [])
    adapter = make_adapter("sgseek", {**CONFIG, "args": {"search": arguments}}, ROOT)
    assert adapter.name == "sgseek-n300-compose-start-free-oneprocess-tm0.3"
    assert adapter.sgseek_args == ["-v", "--speed=9"]
    adapter.foldseek.query_db, adapter.foldseek.target_db = "/a/q", "/a/t"
    command = adapter.command(_batch(tmp_path), tmp_path / "case")
    assert command[command.index("--entrance-size") + 1] == "300"
    assert not {"--rank", "--compose-start", "--compose-inproc", "--letter-scan-inproc"} & set(command)
    assert command[command.index("--foldseek-args") + 1] == "-s 9.5 --max-seqs 2000"
    assert command[command.index("--") + 1:] == ["-v", "--speed=9"]
    swept = make_adapter("sgseek", {**CONFIG, "args": {"search": [
        "--entrance-size=100", "--foldseek-args=-s 7.5 --max-seqs 300"]}}, ROOT)
    assert swept.foldseek_args == ["-s", "7.5", "--max-seqs", "300"] and swept.sgseek_args == []
    # a path-valued override names its last component only, so the row's directory stays under
    # the filesystem's name limit
    pathed = make_adapter("sgseek", {**CONFIG, "overrides": [
        "--rescore-tokens=/srv/scan/t15k-e", "--rescore-keys=/srv/scan/t15k-e/keys-scop-gpu.npy",
        "--rescore-tracks=3di:1,aa:1,contact5d:1"], "args": {"search": arguments}}, ROOT)
    assert pathed.name == ("sgseek-n300-compose-start-free-oneprocess-tm0.3-rescore-tokens-t15k-e-rescore-keys-keys-scop-gpu.npy"
                           "-rescore-tracks-3di-1-aa-1-contact5d-1")
    from algorithms import fit_row_name
    long = make_adapter("sgseek", {**CONFIG, "overrides": [
        "--foldseek-args=-s 9.5 -e 1e10 --max-seqs 2000 --alignment-type 2 --alignment-mode 1 --gpu 1 --prefilter-mode 1",
        "--letter-scan-tracks=3di:1,contact5d:1", "--rep-letters=/w/scan/t15k-e", "--coarse-refine",
        "--rescore-tokens=/w/scan/t15k-e", "--rescore-keys=/w/scan/t15k-e/keys-scop-gpu.npy",
        "--rescore-tracks=3di:1,aa:1,contact5d:2"], "bin": "build/method/sgseek-gpu-coarse/stage/bin/sgseek",
        "args": {"search": arguments}}, ROOT)
    assert len(long.name.encode()) <= 200 and long.name.endswith("-rescore-tracks-3di-1-aa-1-contact5d-2-bin-sgseek-gpu-coarse")
    assert long.name.startswith("sgseek-n300-compose-start-free-oneprocess-tm0.3-foldseek-args-s-9.5-e-1e10-")
    assert fit_row_name("short") == "short" and fit_row_name(long.name) == long.name
    with pytest.raises(ValueError):
        make_adapter("sgseek", {**CONFIG, "args": {"search": ["-v"]}}, ROOT)


def _table(query: str, hits: list[tuple[str, float, float, int, int]], c: float = STRETCH) -> str:
    # sgseek's hits table (HitsTable.h): query, target, the rank key TM_avg - c * columns / reference length, TM_avg,
    # the columns, the reference length, by the key descending, csv.writer's "\r\n"
    rows = [(query, target, (tmq + tmr) / 2 - c * columns / length, (tmq + tmr) / 2, columns, length)
            for target, tmq, tmr, columns, length in hits]
    return "".join("\t".join(map(str, row)) + "\r\n" for row in sorted(rows, key=lambda row: row[2], reverse=True))


def test_the_adapter_takes_sgseeks_hits_table_and_counts_the_run_queries(tmp_path):
    case = tmp_path / "case"
    case.mkdir()
    (case / "twostage.json").write_text(json.dumps({"pairs_requested": 2, "queries": 3, "pairs_reported": 2}))
    # equal average TM; the padded alignment spans 130 columns of a 100-residue reference
    table = _table("d1a4ya_", [("padded", 0.5, 0.5, 130, 100), ("compact", 0.48, 0.52, 100, 100)])
    (case / "normalized_hits.tsv").write_text(table, newline="")
    batch = _batch(tmp_path)

    stretch = make_adapter("sgseek", {**CONFIG, "args": {"search": ["--entrance-size=100"]}}, ROOT)
    metrics = stretch.parse(batch, case)
    # sgseek wrote it where the evaluator reads it, as it is
    assert metrics["normalized_hits"] == str(case / "normalized_hits.tsv")
    assert Path(metrics["normalized_hits"]).read_bytes() == table.encode()
    assert [row[1] for row in _rows(metrics["normalized_hits"])] == ["compact", "padded"]
    # every query run.py passed, those without hits too
    assert metrics["query_outputs"] == 3

    # a run without the table (a crash, or a sgseek that wrote none) is no result
    (case / "normalized_hits.tsv").unlink()
    with pytest.raises(ValueError):
        stretch.parse(batch, case)


def test_search_timer_reports_tool_time_alongside_wall_with_tm_stretch_ranking(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from algorithms import base
    from benchmark import __main__ as harness
    from benchmark.core import CommandResult

    clock = [0.0]
    monkeypatch.setattr(harness, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(base, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(harness, "CpuMemoryMonitor", lambda *args: SimpleNamespace(
        peak_mb=0.0, start=lambda: None, stop=lambda: None, join=lambda: None))
    adapter = make_adapter("sgseek", {**CONFIG, "variant": "cpu", "args": {"search": [
        "--entrance-size=100"]}}, ROOT)

    def build_index(item, directory):
        clock[0] += 100.0
        return True

    def prepare(item, directory):
        clock[0] += 2.0
        adapter.foldseek.query_db, adapter.foldseek.target_db = "query-db", "target-db"

    def execute(command, directory, **kwargs):
        clock[0] += 5.0
        (directory / "twostage.json").write_text(json.dumps({"pairs_requested": 2, "queries": 1, "pairs_reported": 2}))
        (directory / "normalized_hits.tsv").write_text(_table("q", [
            ("padded", 0.5, 0.5, 130, 100), ("compact", 0.48, 0.52, 100, 100)]), newline="")
        return CommandResult(command, 0, "ok", None, 5.0, 0.0, None,
                             directory / "stdout.txt", directory / "stderr.txt", directory)

    original_parse = adapter.parse

    def rank(item, directory):
        clock[0] += 3.0
        return original_parse(item, directory)

    def evaluate(item, metrics, directory, algorithm):
        assert [row[1] for row in _rows(metrics["normalized_hits"])] == ["compact", "padded"]
        clock[0] += 11.0
        return metrics

    monkeypatch.setattr(adapter, "prepare_search", prepare)
    monkeypatch.setattr(adapter, "build_index", build_index)
    monkeypatch.setattr(adapter, "parse", rank)
    monkeypatch.setattr(harness, "run_command", execute)
    result, _ = harness._run_one(adapter, _batch(tmp_path), tmp_path / "measured",
                                 dataset_adapter=SimpleNamespace(evaluate=evaluate), timeout=60,
                                 sample_interval=100, environment={})
    assert result.status == "ok"
    assert result.runtime_seconds == 7.0  # query preparation + process
    batch = json.loads((tmp_path / "measured/batch.json").read_text())
    assert batch["wall_seconds"] == 10.0 and batch["process_seconds"] == 5.0
    assert batch["index_build_seconds"] == 100.0
    assert clock[0] == 121.0  # 100 target-only + 10 query workflow + 11 evaluator


def test_the_oracle_order_puts_every_label_before_the_rest_and_ties_by_score(tmp_path):
    (tmp_path / "list").write_text("q001A\ta.1.1.1\td1abca_\n")
    (tmp_path / "table").write_text("fam\t3\nsf\t2\nfold\t1\nno\t-\nskip\t.\n")
    order = scop140._truth_order(SearchBatch(tmp_path, tmp_path, {
        "scope_140_targets.list": str(tmp_path / "list"), "combinetable.pdb70": str(tmp_path / "table")}))
    rows = [("no", "d1abca_", 0.9), ("fold", "d1abca_", 0.1), ("sf", "d1abca_", 0.2),
            ("fam", "d1abca_", 0.05), ("skip", "d1abca_", 0.95), ("fam", "unknown", 0.99)]
    assert [(target, query) for target, query, _ in sorted(rows, key=order, reverse=True)] == [
        ("fam", "d1abca_"), ("sf", "d1abca_"), ("fold", "d1abca_"),
        ("fam", "unknown"), ("skip", "d1abca_"), ("no", "d1abca_")]


def test_foldseek_tm_ranks_by_the_tm_score_the_tool_puts_in_the_evalue_column(tmp_path):
    adapter = make_adapter("foldseek-tm", {
        "adapter": "foldseek", "variant": "cpu", "version": "test", "workloads": ["search"],
        "executable": "foldseek", "cpu_threads": 1, "rank": "tmalign", "args": {"search": []}}, ROOT)
    (tmp_path / "q").mkdir()
    (tmp_path / "q" / "q1.pdb").write_text("ATOM\n")
    batch = SearchBatch(tmp_path / "q", tmp_path / "t", {"query_count": 1, "target_count": 3})
    case = tmp_path / "case"
    case.mkdir()
    (case / "foldseek.tsv.complete.json").write_text(json.dumps({"query_count": 1, "target_count": 3}))
    (case / "foldseek.tsv").write_text("q1.pdb\tlow.pdb\t100\t0.31\t31\nq1.pdb\thigh.pdb\t100\t0.82\t82\nq1.pdb\tmid.pdb\t100\t0.55\t55\n")
    rows = _rows(adapter.parse(batch, case)["normalized_hits"])
    assert [(row[1], float(row[2])) for row in rows] == [("high", 0.82), ("mid", 0.55), ("low", 0.31)]


def test_a_prebuilt_target_database_is_searched_as_it_is(tmp_path):
    """A spike-in or a shard: a Foldseek prefix as --target skips createdb and keeps its own size."""
    adapter = make_adapter("foldseek-cpu", {
        "adapter": "foldseek", "variant": "cpu", "version": "test", "workloads": ["search"],
        "executable": TRUE, "cpu_threads": 1, "args": {"search": []}}, ROOT)
    (tmp_path / "q").mkdir()
    (tmp_path / "q" / "q1.pdb").write_text("ATOM\n")
    prefix = tmp_path / "db" / "spikein"
    prefix.parent.mkdir()
    Path(str(prefix) + ".dbtype").write_bytes(b"\x00")
    Path(str(prefix) + ".lookup").write_text("0\t101mA\t0\n1\tAF-P1-F1\t0\n2\tAF-P2-F1\t0\n")
    batch = SearchBatch(tmp_path / "q", prefix, {"query_count": 1, "target_count": 1})
    case = tmp_path / "case"
    case.mkdir()
    Path(str(case / "foldseek.tsv.query") + ".lookup").write_text("0\tq1\t0\n")  # what createdb writes
    adapter.ensure_index(batch, tmp_path / "index-build")
    adapter.prepare_search(batch, case)
    assert adapter.target_db == str(prefix) and not adapter.built_target
    # no createdb for the target; its prefilter index is built once, beside it, when it is missing
    assert sorted(path.name for path in case.iterdir() if path.name.startswith("prepare-")) == [
        "prepare-createdb-foldseek.tsv.query"]
    assert (tmp_path / "index-build/prepare-createindex-tmp-index").is_dir()
    Path(str(prefix) + ".idx").write_bytes(b"\x00")
    case2 = tmp_path / "case2"
    case2.mkdir()
    Path(str(case2 / "foldseek.tsv.query") + ".lookup").write_text("0\tq1\t0\n")
    adapter.ensure_index(batch, tmp_path / "unused-index-build")
    assert not (tmp_path / "unused-index-build").exists()
    adapter.prepare_search(batch, case2)
    assert [path.name for path in case2.iterdir() if path.name.startswith("prepare-")] == ["prepare-createdb-foldseek.tsv.query"]
    # the GPU variant pads a prebuilt database once as well, and reuses the copy it finds
    gpu = make_adapter("foldseek-gpu", {
        "adapter": "foldseek", "variant": "gpu", "version": "test", "workloads": ["search"],
        "executable": TRUE, "cpu_threads": 1, "args": {"search": []}}, ROOT)
    gpu.ensure_index(batch, tmp_path / "gpu-index-build")
    assert (tmp_path / "gpu-index-build/prepare-makepaddedseqdb-spikein-gpu").is_dir()
    for case_name, expected in (("case3", ["prepare-createdb-foldseek.tsv.query"]),
                                ("case4", ["prepare-createdb-foldseek.tsv.query"])):
        case_dir = tmp_path / case_name
        case_dir.mkdir()
        Path(str(case_dir / "foldseek.tsv.query") + ".lookup").write_text("0\tq1\t0\n")
        gpu.prepare_search(batch, case_dir)
        assert sorted(path.name for path in case_dir.iterdir() if path.name.startswith("prepare-")) == expected
        assert gpu.target_db == str(prefix) + "-gpu"
        Path(str(prefix) + "-gpu.dbtype").write_bytes(b"\x00")   # what makepaddedseqdb leaves behind
    assert json.loads((case / "foldseek.tsv.complete.json").read_text()) == {"query_count": 1, "target_count": 3}
    (case / "foldseek.tsv").write_text("q1\t101mA\t100\t1e-5\t80\nq1\tAF-P1-F1\t100\t2e-5\t70\n")
    metrics = adapter.parse(batch, case)   # three targets against the dataset's one: the database's own size
    assert metrics["accepted_targets"] == 3
    assert [row[1] for row in _rows(metrics["normalized_hits"])] == ["101mA", "AFP1F1"]


def test_hits_outside_the_target_list_are_dropped_and_counted(tmp_path):
    hits = tmp_path / "hits.tsv"
    hits.write_text("q001A\t101mA\t0.9\nq001A\tAF-P12345-F1\t0.8\nq001A\t101mA\t0.7\n")
    batch = SearchBatch(tmp_path, tmp_path, {
        "query_aliases": {"q001A": "d1grja1"}, "target_aliases": {"101mA": "101mA"}})
    assert scop140._read_hits(hits, batch) == ({("101mA", "d1grja1"): 0.9}, 1)
    hits.write_text("stranger\t101mA\t0.9\n")
    with pytest.raises(ValueError):
        scop140._read_hits(hits, batch)


def test_a_depth_cut_counts_the_targets_outside_the_list_before_dropping_them(tmp_path):
    hits = tmp_path / "hits.tsv"
    # the outside target outranks 102lA: at depth 2 the list is 101mA and the outsider, so 102lA is cut
    hits.write_text("q001A\t101mA\t0.9\nq001A\tAF-P12345-F1\t0.8\nq001A\t102lA\t0.7\nq001A\t101mA\t0.5\n")
    batch = SearchBatch(tmp_path, tmp_path, {
        "query_aliases": {"q001A": "d1grja1"}, "target_aliases": {"101mA": "101mA", "102lA": "102lA"}})
    assert scop140._read_hits(hits, batch, depth=2) == ({("101mA", "d1grja1"): 0.9}, 1)
    assert scop140._read_hits(hits, batch, depth=3)[0] == {("101mA", "d1grja1"): 0.9, ("102lA", "d1grja1"): 0.7}
    assert scop140._read_hits(hits, batch)[0] == scop140._read_hits(hits, batch, depth=3)[0]


def test_an_override_names_its_own_row_and_raw_directory_and_no_override_keeps_the_name(tmp_path, monkeypatch):
    from benchmark import __main__ as harness
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/algorithms.toml").write_text(
        '[foldseek-gpu]\nadapter = "foldseek"\nvariant = "gpu"\nversion = "t"\nworkloads = ["search"]\n'
        'executable = "/nonexistent/foldseek"\nargs = {search = ["--gpu", "1"]}\n')
    (tmp_path / "configs/benchmark.toml").write_text(
        "[run]\ncpu_threads = 1\nrepeats = 1\ntimeout_seconds = 10\nrandom_seed = 0\n")
    (tmp_path / "configs/datasets.toml").write_text('[scop140]\nadapter = "scop140"\n')
    (tmp_path / "configs/paths.toml").write_text('[paths]\ndata = "data"\n')
    (tmp_path / "data/processed/scop140").mkdir(parents=True)
    (tmp_path / "data/processed/scop140/search.json").write_text(json.dumps({
        "input_version": "rcsb-first-model-v1", "query_count": 1, "query_dir": "q", "target_dir": "t"}))
    monkeypatch.setattr(harness, "ROOT", tmp_path)
    monkeypatch.setattr(harness, "cores", lambda configured: configured)
    runs = [[], ["--arg=--db-load-mode", "--arg=2"], ["--no-arg=--gpu"],
            ["--bin", "build/method/sgseek-gpu-preopen/stage/bin/sgseek"], ["--bin", "/srv/sgseek-head/sgseek"]]
    for extra in runs:
        # the executable is missing, so each run stops at preparation and leaves raw/<row>/prepare
        arguments = harness.parser().parse_args(["run", "--algorithm", "foldseek-gpu", "--dataset", "scop140",
                                                 "--run-id", "r", "--cpu-threads", "1", "--gpus", "0",
                                                 "--min-free-gb", "0", *extra])
        assert harness.command_run(arguments) == 1
    assert sorted(path.name for path in (tmp_path / "results/r/raw").iterdir()) == [
        "foldseek-gpu", "foldseek-gpu-bin-sgseek-gpu-preopen", "foldseek-gpu-bin-sgseek-head",
        "foldseek-gpu-db-load-mode-2", "foldseek-gpu-no-gpu"]
    # the SG-Seek rows keep the options they already name themselves by out of the suffix
    overrides = ["--entrance-size=300", "--speed=5", "--foldseek-args=-s 7.5"]
    adapter = make_adapter("sgseek", {**CONFIG, "overrides": overrides, "args": {"search": _apply_overrides(
        CONFIG["args"]["search"], overrides, [])}}, ROOT)
    assert adapter.name == "sgseek-n300-compose-start-free-oneprocess-tm0.3-speed-5-foldseek-args-s-7.5"


@pytest.mark.skipif(shutil.which("g++") is None, reason="no C++ compiler")
def test_nomination_ranks_representatives_by_tm_stretch_and_takes_whole_clusters_until_n(tmp_path):
    # the nomination's ranking and expansion (HitCollector.h), header-only: built without CUDA
    source = tmp_path / "check.cpp"
    source.write_text(r"""
#include "libgenp/gproc/HitCollector.h"
#include <cstdio>
HitCollector& ReplicaHitCollector() { static HitCollector hits; return hits; }
int main() {
    HITS.Activate();
    // q1: r1 (0.5 + 0.5)/2 - 0.125 * 100/100 = 0.375 before r2 0.4 - 0.125 * 50/100 = 0.3375;
    // r3's TM is higher but its alignment stretches over four reference lengths
    HITS.Add("q1", {"r2", 0.40f, 0.40f, 0.40f, 45, 5, 100});
    HITS.Add("q1", {"r1", 0.50f, 0.50f, 0.50f, 90, 10, 100});
    HITS.Add("q1", {"r3", 0.90f, 0.10f, 0.90f, 300, 100, 100});
    HITS.Add("q2", {"r2", 0.3f, 0.3f, 0.3f, 10, 0, 100});
    auto hits = HITS.Take();
    int bad = HITS.Active();
    std::unordered_map<std::string, unsigned long long> keys{{"r1", 1}, {"r2", 2}, {"r3", 3}};
    std::map<unsigned long long, std::vector<unsigned int>> clu{{1, {11, 1, 12}}, {2, {2, 21}}, {3, {3}}};
    auto membersof = [&](unsigned long long k, std::vector<unsigned int>& into) {
        auto it = clu.find(k); if(it == clu.end()) return false; into = it->second; return true; };
    auto nameof = [](unsigned long long k) { return "m" + std::to_string(k); };
    std::vector<std::tuple<std::string,std::string,unsigned long long>> pairs;
    size_t most = 0; std::string why;
    // N = 4: q1 takes r1's cluster, representative first (3), then r2's (5); r3 is never reached
    bad += !Nominate(hits, 4, 0.125, keys, membersof, nameof, pairs, &most, &why);
    std::vector<std::string> got;
    for(auto& p: pairs) got.push_back(std::get<0>(p) + ":" + std::get<1>(p) + ":" + std::to_string(std::get<2>(p)));
    bad += got != std::vector<std::string>{"q1:m1:1", "q1:m11:11", "q1:m12:12", "q1:m2:2", "q1:m21:21", "q2:m2:2", "q2:m21:21"};
    bad += most != 5;
    // over four threads: the same pairs in the same order
    {   std::vector<std::tuple<std::string,std::string,unsigned long long>> threaded;
        size_t most4 = 0;
        bad += !Nominate(hits, 4, 0.125, keys, membersof, nameof, threaded, &most4, &why, -1.0, 4) || threaded != pairs || most4 != 5;
    }
    // N = 3: r1's whole cluster and no more
    pairs.clear();
    bad += !Nominate(hits, 3, 0.125, keys, membersof, nameof, pairs, &most, &why) || pairs.size() != 5 || most != 3;
    // c = 0: r3 and r1 tie at TM avg 0.5 and the finalizer's score breaks it
    pairs.clear();
    bad += !Nominate(hits, 1, 0.0, keys, membersof, nameof, pairs, &most, &why) || std::get<1>(pairs[0]) != "m3";
    // --nominate-tm 0.45: every representative at TM avg >= 0.45 whole, no count: q1's r1 (0.5) and r3
    // (0.5), not r2 (0.4); q2 none. r3 ranks below r1 by the stretch yet is taken: the set is the TM's
    pairs.clear();
    bad += !Nominate(hits, (size_t)-1, 0.125, keys, membersof, nameof, pairs, &most, &why, 0.45) || pairs.size() != 4 || most != 4
        || std::get<1>(pairs[3]) != "m3";
    // a representative round 1's mask has no key for is refused
    keys.erase("r1"); pairs.clear();
    bad += Nominate(hits, 4, 0.125, keys, membersof, nameof, pairs, &most, &why) || why.find("r1") == std::string::npos;
    why.clear(); pairs.clear();
    bad += Nominate(hits, 4, 0.125, keys, membersof, nameof, pairs, &most, &why, -1.0, 4) || why.find("r1") == std::string::npos;
    // --nominate-tm's cap: the host's available bytes over (queries x bytes per pair)
    bad += NominateCap(3ull * 10 * NOMINATE_PAIR_BYTES, 3) != 10 || NominateCap(1ull << 40, 0) != 0 || NominateCap(4095, 1) != 0;
    // TM at four decimals, as every recorded key read it
    bad += JsonTM(0.123449f) != 0.1234 || JsonTM(0.5f) != 0.5;
    printf("%d\n", bad);
    return bad != 0;
}
""")
    binary = tmp_path / "check"
    build = subprocess.run(["g++", "-std=c++17", "-O1", "-pthread", "-I", str(ROOT / "method/sgseek/src"), "-o", str(binary), str(source)],
                           capture_output=True, text=True, check=False)
    assert build.returncode == 0, build.stderr[-3000:]
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr


# A call's report as the stub libsgseek.so returns it (tests/native/stub_sgseek.c adds the call, its argv and the
# entrance it was handed): round 1's host ledger, the counts, the nomination, the walk, the hits table's rows.
REPORT = {"queries_delivered": 2, "round1_pairs_dispatched": 70, "round2_pairs_dispatched": 5, "union_added": 3,
          "nominated": {"pairs": 5, "queries": 1, "most": 5, "cap": 9, "at_cap": 0},
          "walk": {"rounds": [{"queries": 1, "picks": 4, "seeds_seconds": 0.1, "search_seconds": 0.2}], "picks": 4,
                   "largest_round": 4, "keyless": 0, "nominated_pairs": 2, "rows": 7,
                   "phase_seconds": {"first_pass": 1.0, "rounds": 0.3, "seeds": 0.1, "search": 0.2, "nomination": 0.1,
                                     "output": 0.0}},
          "hits_rows": 7, "ledgers": [{"name": "host ledger", "seconds": {"main-shared-scan": 0.7, "stage1-scan": 1.5}}]}


def _search(tmp_path: Path, monkeypatch, *driver: str) -> list[str]:
    """run.py's argv for the search on the stub library, with the index's caches (python -m algorithms.sgseek.index.index_caches's names) and a
    segment index that carries its vector head (sgseek's segment search; driver arguments override it)."""
    import numpy as np
    import engine_stub
    executable = engine_stub.build(tmp_path / "build")
    _query_db(tmp_path / "qdb", [("d1b", "MKVLA"), ("d1a", "MKV")])
    reps, segidx, beam = tmp_path / "reps", tmp_path / "segidx", tmp_path / "g.beam"
    for directory, names in ((reps, ("keys-tdb.npy",)), (segidx, ("keys-tdb.npy",)), (beam, ("ptr.npy", "dst.npy", "keys-tdb.npy"))):
        directory.mkdir()
        for name in names:
            np.save(directory / name, np.zeros(1, np.int64))
    np.save(beam / "aligned.npy", np.zeros(1, np.uint8))  # the graph's edge kinds: the configured walk's key reads them
    (segidx / "vector_head.bin").write_bytes(b"\0")
    # the sub level beside the representatives' letters (<index>/clu/reps): the default nomination reads it
    (tmp_path / "sub0.8-names.tsv").write_text("a\tb\n")
    engine_stub.graded_table(tmp_path)  # the ranking's edge table beside them (<index>/clu/graded)

    monkeypatch.setenv("STUB_SGSEEK_REPORT", json.dumps(REPORT))
    monkeypatch.setenv("STUB_SGSEEK_HITS", str(tmp_path / "hits.src"))
    (tmp_path / "hits.src").write_text("q\tt\t0.5\t0.5\t10\t20\r\n", newline="")
    return ["run", "--foldseek", TRUE, "--library", str(executable), "--query-db", str(tmp_path / "qdb"),
            "--target-db", str(tmp_path / "tdb"), "--output", str(tmp_path / "out"), "--threads", "2",
            "--entrance-size", "1000", "--letter-scan-tracks", "3di:1", "--rep-letters", str(reps),
            "--segment-index", str(segidx), "--segment-search-top", "500",
            "--graph-walk", f"{tmp_path / 'g.npz'}:1000:8", "--graph-walk-late-nomination", "--graph-walk-inproc",
            *driver, "--", "--coarse-refine"]


def test_the_search_runs_in_one_session_its_record_the_report(tmp_path, monkeypatch):
    """The search in this process: one session on the configured line (the query database as it is, the caches the
    index holds), the record from the call's report under the keys it has always had, the hits table written where the
    evaluator reads it."""
    from algorithms.sgseek import run
    monkeypatch.setattr(sys, "argv", _search(tmp_path, monkeypatch))
    run.main()
    record = json.loads((tmp_path / "out" / "twostage.json").read_text())
    command = record["ctalign_argv"]
    # the queries: the given database, which sgseek orders itself; the default budget, the coefficient to the last digit
    assert f"--qrs={tmp_path / 'qdb'}" in command and not any(o.startswith("--foldseek-queries") for o in command)
    assert "--nominate-tm=0.3" in command and "--rank-key-c=0.0" in command
    # the default ranking: the contact-shell region graded through the index's table
    assert "--rank-region-tm=2" in command and f"--rank-graded={tmp_path / 'graded'}" in command
    assert [option for option in command if option.startswith("--nalns")] == ["--nalns=1"]
    assert f"--graph-walk={tmp_path / 'g.beam'}:1000:8" in command and "--entrance-union=500" in command
    assert f"--hits-table={tmp_path / 'out' / 'normalized_hits.tsv'}" in command
    assert not any(o.startswith(("--foldseek-tmp", "--ready-fd")) for o in command)
    assert (tmp_path / "out" / "normalized_hits.tsv").read_bytes() == (tmp_path / "hits.src").read_bytes()
    # the report's numbers under the record's keys
    assert record["compose_pass1"] == {"pairs_requested": None, "pairs_dispatched": 70}
    assert record["queries_delivered"] == 2 and record["stage1_scan_seconds"] == 1.5 and record["stage1_score_seconds"] is None
    assert record["shared_scan_seconds"] == 0.7 and record["entry_union_added"] == 3
    assert (record["nominate_tm"], record["compose_members"], record["pairs_requested"]) == (0.3, 5, 5)
    assert record["pairs_dispatched"] == 5 and record["compose_most"] == 5 and record["compose_queries"] == 1
    assert record["beam_rounds"] == REPORT["walk"]["rounds"] and record["beam_picks"] == 4 and record["beam_rows"] == 7
    assert record["beam_phase_seconds"] == REPORT["walk"]["phase_seconds"] and record["pairs_reported"] == 7
    assert record["segment_vectors"] == "vector head" and record["ctalign_returncode"] == 0
    # the dynamic budget: the threshold passed and recorded
    monkeypatch.setattr(sys, "argv", [*_search(tmp_path / "b", monkeypatch), "--nominate-tm=0.5"])
    run.main()
    record = json.loads((tmp_path / "b" / "out" / "twostage.json").read_text())
    assert [o for o in record["ctalign_argv"] if o.startswith("--nominate-tm=")] == ["--nominate-tm=0.5"]
    assert record["nominate_tm"] == 0.5
    # a refitted coefficient reaches sgseek to the last digit
    monkeypatch.setattr(sys, "argv", _search(tmp_path / "c", monkeypatch, "--rank-key-c", "0.1034"))
    run.main()
    record = json.loads((tmp_path / "c" / "out" / "twostage.json").read_text())
    assert "--rank-key-c=0.1034" in record["ctalign_argv"]
    # --ranking=key: the rank key alone (c = STRETCH unless given), no region or graded table
    for directory, given, c in (("k", (), run.STRETCH), ("k0", ("--rank-key-c", "0"), 0.0)):
        monkeypatch.setattr(sys, "argv", _search(tmp_path / directory, monkeypatch, "--ranking", "key", *given))
        run.main()
        command = json.loads((tmp_path / directory / "out" / "twostage.json").read_text())["ctalign_argv"]
        assert f"--rank-key-c={c!r}" in command
        assert not any(o.startswith(("--rank-region-tm", "--rank-graded")) for o in command)
    # --ranking=default without the index's graded table stops the run
    argv = _search(tmp_path / "g", monkeypatch)
    (tmp_path / "g" / "graded" / "ptr.npy").unlink()
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        run.main()
    # a missing cache fails the run, naming it
    argv = _search(tmp_path / "d", monkeypatch)
    (tmp_path / "d" / "g.beam" / "ptr.npy").unlink()
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="ptr.npy"):
        run.main()
    # the representatives aligned from the coarse alignment only
    monkeypatch.setattr(sys, "argv", [a for a in _search(tmp_path / "e", monkeypatch) if a != "--coarse-refine"])
    with pytest.raises(SystemExit):
        run.main()


def test_the_streamed_walk_is_passed_by_default(tmp_path, monkeypatch):
    """The walk's rounds per query reach sgseek by default (run.WALK_STREAM, --graph-walk-stream=1), the scored walk's
    too; =0 passes nothing (the rounds together, the search as before it)."""
    from algorithms.sgseek import run
    for directory, driver, want in (("on", [], ["--graph-walk-stream=1"]), ("one", ["--graph-walk-stream=1"], ["--graph-walk-stream=1"]),
                                    ("off", ["--graph-walk-stream=0"], []),
                                    ("scored", ["--graph-walk-scored", "graph"], ["--graph-walk-stream=1"]),
                                    ("scored1", ["--graph-walk-scored", "graph", "--graph-walk-stream=1"], ["--graph-walk-stream=1"]),
                                    ("scored0", ["--graph-walk-scored", "graph", "--graph-walk-stream=0"], []),
                                    ("plain0", ["--graph-walk-scored", "none", "--graph-walk-stream=0"], [])):
        monkeypatch.setattr(sys, "argv", _search(tmp_path / directory, monkeypatch, *driver))
        run.main()
        record = json.loads((tmp_path / directory / "out" / "twostage.json").read_text())
        assert [o for o in record["ctalign_argv"] if o.startswith("--graph-walk-stream")] == want


def test_the_scored_walk_is_passed(tmp_path, monkeypatch):
    """--graph-walk-scored reaches sgseek, graph by default (run.WALK_SCORED), none passing nothing; graph needs the
    graph's edge kinds; the walk report's scored fields reach the record; any other key is refused."""
    import numpy as np
    from algorithms.sgseek import run
    report = {**REPORT, "walk": {**REPORT["walk"], "scored": "graph", "pool_left": 9}}
    for value, want in ((None, "graph"), ("none", None), ("graph", "graph")):
        directory = tmp_path / (value or "default")
        argv = _search(directory, monkeypatch, *(["--graph-walk-scored", value] if value else []))
        if want == "graph":  # the graph's edge kinds, a cache of the index (python -m algorithms.sgseek.index.edge_kinds)
            (directory / "g.beam" / "aligned.npy").unlink()
            monkeypatch.setattr(sys, "argv", argv)
            with pytest.raises(SystemExit, match="aligned.npy"):
                run.main()
            np.save(directory / "g.beam" / "aligned.npy", np.zeros(1, np.uint8))
        monkeypatch.setenv("STUB_SGSEEK_REPORT", json.dumps(report))
        monkeypatch.setattr(sys, "argv", argv)
        run.main()
        record = json.loads((directory / "out" / "twostage.json").read_text())
        passed = [o for o in record["ctalign_argv"] if o.startswith("--graph-walk-scored")]
        assert passed == ([f"--graph-walk-scored={want}"] if want else []), value
        assert record["beam_scored"] == "graph" and record["beam_pool_left"] == 9
        assert "beam_unscored_nodes" not in record and "beam_unscored_queries" not in record
    for value in ("segment", "scan", "both", "graph:all"):
        monkeypatch.setattr(sys, "argv", _search(tmp_path / value.replace(":", "-"), monkeypatch, "--graph-walk-scored", value))
        with pytest.raises(SystemExit):
            run.main()


def test_progres_weights_pass_sgseek_the_index_and_the_exported_weights(tmp_path, monkeypatch):
    """A segment index without its vector head: sgseek makes the segment search's list (--segment-index with the
    index's keys, the weights exported beside --segment-weights, the list's depth); without the export the run stops
    naming the script that writes it."""
    import numpy as np
    from algorithms.sgseek import run
    weights = tmp_path / "w" / "model.pt"
    argv = _search(tmp_path, monkeypatch, "--segment-weights", str(weights))
    (tmp_path / "segidx" / "vector_head.bin").unlink()
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="export_progres_native"):
        run.main()
    (tmp_path / "w" / "model.pt.native").mkdir(parents=True)
    np.save(tmp_path / "w" / "model.pt.native" / "inv_freq.npy", np.zeros(32, np.float32))
    run.main()
    record = json.loads((tmp_path / "out" / "twostage.json").read_text())
    command = record["ctalign_argv"]
    assert f"--segment-index={tmp_path / 'segidx'}" in command
    assert f"--segment-keys={tmp_path / 'segidx' / 'keys-tdb.npy'}" in command
    assert f"--segment-weights={tmp_path / 'w' / 'model.pt.native'}" in command and "--segment-top=500" in command
    assert "segment_vectors" not in record and record["ctalign_returncode"] == 0


def test_the_bypass_runs_beside_the_search_within_its_device_spare(tmp_path, monkeypatch):
    """The sequence bypass runs on a thread after the session opens (--device-spare: the AA database's bytes and buffers, or
    the correspondence's budget if more, which its engine calls get), joined before the engine's evidence merge, which
    takes the pairs it held; --sequence-bypass-overlap=0 runs it on the main thread in the open session before the
    search, with the same spare and budget."""
    import os
    import threading
    from algorithms.sgseek import run, sequence_bypass, sequence_correspondence
    seen, merged = [], []

    def search(library, query, target, output, prefilter="marv"):
        assert prefilter == "marv"
        output.mkdir()
        opened = Path(os.environ["STUB_SGSEEK_ARGV"]).exists()
        seen.append(("search", threading.current_thread() is threading.main_thread(), opened))
        return {"search_seconds": 0.0}

    def prepare(a):
        seen.append(("prepare", a.budget))
        a.evidence_rows.append("pairs")
        return {"seconds": 0.0}

    def engine_merge(args, session, output, record, started):  # the stub has no hits table to merge into
        merged.append(record["sequence_bypass"].pop("evidence_rows"))
    monkeypatch.setattr(sequence_bypass, "search", search)
    monkeypatch.setattr(sequence_correspondence, "prepare", prepare)
    monkeypatch.setattr(run, "engine_merge", engine_merge)
    monkeypatch.setenv("STUB_SGSEEK_ARGV", str(tmp_path / "opens"))
    aa = tmp_path / "aa"
    aa.write_bytes(b"\0" * (3 << 20))
    (tmp_path / "aa.index").write_bytes(b"\0" * (1 << 20))
    bypass = ("--sequence-bypass-target", str(aa), "--sequence-bypass-geometry-target", str(tmp_path / "tdb"))
    monkeypatch.setattr(sys, "argv", _search(tmp_path, monkeypatch, *bypass))
    monkeypatch.setattr(run, "BYPASS_ALIGN_BUDGET_MB", 2)
    run.main()
    record = json.loads((tmp_path / "out" / "twostage.json").read_text())
    spare = 4 + 1 + run.BYPASS_PREFILTER_BUFFERS_MB
    assert f"--device-spare={spare}" in record["ctalign_argv"]
    assert seen == [("search", False, True), ("prepare", spare << 20)]
    assert record["sequence_bypass"]["overlap"] is True and merged == [["pairs"]]
    assert (tmp_path / "out" / "normalized_hits.tsv").read_bytes() == (tmp_path / "hits.src").read_bytes()
    # the correspondence's budget when it is the larger
    monkeypatch.setattr(run, "BYPASS_ALIGN_BUDGET_MB", 4096)
    assert run.bypass_device_spare(str(aa)) == 4096
    # before the search, as it ran before
    seen.clear()
    monkeypatch.setattr(sys, "argv", _search(tmp_path / "s", monkeypatch, *bypass, "--sequence-bypass-overlap", "0"))
    monkeypatch.setenv("STUB_SGSEEK_ARGV", str(tmp_path / "s" / "opens"))
    (tmp_path / "s").mkdir(exist_ok=True)
    run.main()
    record = json.loads((tmp_path / "s" / "out" / "twostage.json").read_text())
    assert "--device-spare=4096" in record["ctalign_argv"]
    assert seen == [("search", True, True), ("prepare", 4096 << 20)] and record["sequence_bypass"]["overlap"] is False


def test_sequence_bypass_is_optional_driver_option(tmp_path):
    config = {**CONFIG, 'args': {'search': [*CONFIG['args']['search'], '--sequence-bypass-target=/db/aa',
                                            '--sequence-bypass-geometry-target=/db/structure',
                                            '--sequence-bypass-prefilter=marv']}}
    adapter = make_adapter('sgseek', config, ROOT)
    assert '-sequence-bypass-geometry' in adapter.name and '-aascan' not in adapter.name
    assert not any('sequence-bypass' in x for x in adapter.sgseek_args)
    adapter.foldseek.query_db, adapter.foldseek.target_db = '/a/q', '/a/t'
    command = adapter.command(_batch(tmp_path), tmp_path / 'case')
    assert command[command.index('--sequence-bypass-target') + 1] == '/db/aa'
    assert command[command.index('--sequence-bypass-geometry-target') + 1] == '/db/structure'
    assert '--sequence-bypass-overlap' not in command  # run.py's default: beside the search
    # the scan prefilter by default: the token directory beside the structure database
    scan = make_adapter('sgseek', {**config, 'args': {'search': config['args']['search'][:-1]}}, ROOT)
    assert scan.name == adapter.name.replace('-sequence-bypass-geometry', '-sequence-bypass-geometry-aascan', 1)
    assert scan.sequence_bypass_target == '/db/structure-aa-tok'
    # the bypass before the search: its own row, the option passed to run.py
    config['args']['search'].append('--sequence-bypass-overlap=0')
    serial = make_adapter('sgseek', config, ROOT)
    assert serial.name == adapter.name.replace('-sequence-bypass-geometry', '-sequence-bypass-geometry-serial', 1)
    serial.foldseek.query_db, serial.foldseek.target_db = '/a/q', '/a/t'
    command = serial.command(_batch(tmp_path), tmp_path / 'case')
    assert command[command.index('--sequence-bypass-overlap') + 1] == '0'


def test_bypass_geometry_target_and_bypass_target_go_together(tmp_path):
    arguments = [*CONFIG['args']['search'], '--sequence-bypass-geometry-target=/db/structure']
    with pytest.raises(ValueError, match='go together'):
        make_adapter('sgseek', {**CONFIG, 'args': {'search': arguments}}, ROOT)
    with pytest.raises(ValueError, match='go together'):
        make_adapter('sgseek', {**CONFIG, 'args': {'search': [*CONFIG['args']['search'],
                                                                '--sequence-bypass-target=/db/aa']}}, ROOT)
    adapter = make_adapter('sgseek', {**CONFIG, 'args': {'search': [*arguments, '--sequence-bypass-target=/db/aa']}}, ROOT)
    assert '-sequence-bypass-geometry' in adapter.name
    assert not any('sequence-bypass' in x for x in adapter.sgseek_args)


def test_qtm_ranked_alignments_reaches_sgseek_and_names_the_row(tmp_path, monkeypatch):
    """--qtm-ranked-alignments: a driver option naming the row, passed to run.py, which passes sgseek
    --alignments-table beside the hits table; the parse names alignments.tsv and fails without it. With the sequence bypass it
    takes the engine path."""
    plain = make_adapter("sgseek", CONFIG, ROOT)
    config = {**CONFIG, "args": {"search": [*CONFIG["args"]["search"], "--qtm-ranked-alignments"]}}
    adapter = make_adapter("sgseek", config, ROOT)
    assert adapter.name == plain.name + "-qtm-ranked-alignments" and "--qtm-ranked-alignments" not in adapter.sgseek_args
    adapter.foldseek.query_db, adapter.foldseek.target_db = "/a/q", "/a/t"
    command = adapter.command(_batch(tmp_path), tmp_path / "case")
    assert "--qtm-ranked-alignments" in command[:command.index("--")]
    case = tmp_path / "case"
    case.mkdir()
    (case / "twostage.json").write_text(json.dumps({"queries": 1}))
    (case / "normalized_hits.tsv").write_text("q\tt\t0.5\t0.5\t10\t20\r\n", newline="")
    with pytest.raises(ValueError, match="alignments"):
        adapter.parse(_batch(tmp_path), case)
    (case / "alignments.tsv").write_text("q\tt\t0.5\t1\t1\t10M\n")
    assert adapter.parse(_batch(tmp_path), case)["alignments"] == str(case / "alignments.tsv")
    assert "alignments" not in plain.parse(_batch(tmp_path), case)

    from algorithms.sgseek import run
    monkeypatch.setattr(sys, "argv", _search(tmp_path / "s", monkeypatch, "--qtm-ranked-alignments"))
    run.main()
    command = json.loads((tmp_path / "s" / "out" / "twostage.json").read_text())["ctalign_argv"]
    assert f"--alignments-table={tmp_path / 's' / 'out' / 'alignments.tsv'}" in command
    monkeypatch.setattr(sys, "argv", _search(tmp_path / "n", monkeypatch))
    run.main()
    command = json.loads((tmp_path / "n" / "out" / "twostage.json").read_text())["ctalign_argv"]
    assert not any(option.startswith("--alignments-table") for option in command)
    monkeypatch.setattr(sys, "argv", _search(tmp_path / "r", monkeypatch, "--qtm-ranked-alignments",
                                             "--sequence-bypass-target", "/db/aa"))
    with pytest.raises(SystemExit):
        run.main()
