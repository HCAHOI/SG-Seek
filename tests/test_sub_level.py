"""The index's second level (python -m algorithms.sgseek.index.sub_cluster) and the search's nomination over it (run.py --nominate-level,
sgseek --nominate-level, HitCollector.h's SubLevel and InheritRows)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from algorithms import SearchBatch  # noqa: E402
from test_sgseek import REPORT, _search  # noqa: E402


def test_join_tm_is_the_join_s_min_tm():
    from algorithms.sgseek.index import sub_cluster
    clu = np.array([[0, 0], [0, 3], [0, 5], [2, 2], [2, 4]], dtype=np.int64)
    # 3 joined 0 at min 0.6; 5 at 0.9; 4's join row missing (only an unjoined one); 3's unjoined row to 2 not counted
    edges = np.array([[3, 0, 0.7, 0.6, 1], [5, 0, 0.9, 0.95, 1], [4, 2, 0.8, 0.8, 0], [3, 2, 0.99, 0.99, 0]])
    assert sub_cluster.join_tm(clu, edges) == pytest.approx({3: 0.6, 5: 0.9})
    # the edges file's records give the same
    from algorithms.sgseek.index import scan_cluster
    assert sub_cluster.join_tm(clu, scan_cluster.edge_records(edges)) == sub_cluster.join_tm(clu, edges)


def test_sub_cluster_greedy_in_length_order_with_at_most_k_candidates():
    from algorithms.sgseek.index import sub_cluster
    # cluster 0: members 1..6; cluster 10: member 11; cluster 20 alone
    clu = np.array([[0, 0], [0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6], [10, 10], [10, 11], [20, 20]], np.int64)
    lengths = np.zeros(21, np.int64)
    lengths[[0, 1, 2, 3, 4, 5, 6, 10, 11, 20]] = [100, 99, 98, 97, 96, 95, 94, 50, 49, 30]
    # 1 joins 0 by its join TM (0.85 >= 0.8); 2 (0.6) starts a subcluster representative; 3 (0.62) joins 2; 4 (0.3) starts another;
    # 5 has no join TM: aligned against the representative too, and joins 0; 6 (0.61): candidates 2 then 4 (k 2), joins none
    join = {1: 0.85, 2: 0.6, 3: 0.62, 4: 0.3, 6: 0.61, 11: 0.5}
    good = {(3, 2): (0.9, 0.85), (5, 0): (0.81, 0.95), (6, 2): (0.79, 0.99), (6, 4): (0.95, 0.95)}
    calls: list[dict[int, list[int]]] = []

    def align(pairs):
        calls.append({m: list(c) for m, c in pairs.items()})
        return {(m, s): good.get((m, s), (0.2, 0.2)) for m, cs in pairs.items() for s in cs}
    sub_of, stats = sub_cluster.sub_cluster(clu, join, lengths, 0.8, 2, align)
    # 6 joins 4 at 0.95: the higher min-TM of the two
    assert sub_of == {0: 0, 10: 10, 20: 20, 1: 0, 2: 2, 3: 2, 4: 4, 5: 0, 6: 4, 11: 11}
    # round 0: 2 and 11 have no candidate (no subcluster representative yet): none aligned; round 1: 3 against 2; round 2: 4 against 2;
    # round 3: 5 against 0 and the nearer of 2, 4 by join TM (none known for 5: by length, 4); round 4: 6 against 2, 4
    assert calls == [{3: [2]}, {4: [2]}, {5: [0, 4]}, {6: [2, 4]}]
    assert stats["pairs"] == 6 and stats["rounds"] == 5 and stats["sub_representatives"] == 3
    assert stats["joined_by_the_join_tm"] == 1 and stats["without_join_tm"] == 1 and stats["members"] == 7
    assert stats["inheriting"] == 4
    rows = sub_cluster.rows_of(clu, sub_of)
    assert rows[:3].tolist() == [[0, 0], [0, 1], [2, 2]] and len(rows) == len(clu)


def test_sub_cluster_candidates_are_the_nearest_join_tm():
    from algorithms.sgseek.index import sub_cluster
    # five subcluster representatives at join TMs 0.1 .. 0.5 (each below the next's reach), then a member at 0.42: k = 2 gives 0.4 and 0.5
    clu = np.array([[0, 0]] + [[0, m] for m in range(1, 7)], np.int64)
    lengths = np.array([100, 99, 98, 97, 96, 95, 94], np.int64)
    join = {1: 0.1, 2: 0.2, 3: 0.3, 4: 0.4, 5: 0.5, 6: 0.42}
    seen = []
    sub_cluster.sub_cluster(clu, join, lengths, 0.8, 2, lambda pairs: seen.append(pairs) or {})
    assert seen[-1] == {6: [4, 5]}


def test_an_update_places_only_the_new_members_after_the_kept_ones():
    from algorithms.sgseek.index import sub_cluster
    # cluster 0: kept 2 (a subcluster representative), 3 (with the representative), 4 (under 2); new 1, longer than every kept member, and 5.
    # cluster 10: kept 11 (a subcluster representative), nothing new. cluster 20: a new representative and its new member 21
    clu = np.array([[0, 0], [0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [10, 10], [10, 11], [20, 20], [20, 21]], np.int64)
    lengths = np.zeros(22, np.int64)
    lengths[[0, 1, 2, 3, 4, 5, 10, 11, 20, 21]] = [100, 95, 90, 80, 70, 60, 50, 49, 30, 29]
    join = {1: 0.61, 2: 0.6, 3: 0.85, 4: 0.62, 5: 0.3, 11: 0.5, 21: 0.5}
    placed = {0: 0, 2: 2, 3: 0, 4: 2, 10: 10, 11: 11}
    good = {(1, 2): (0.9, 0.85)}
    calls: list[dict[int, list[int]]] = []

    def align(pairs):
        calls.append({m: list(c) for m, c in pairs.items()})
        return {(m, s): good.get((m, s), (0.2, 0.2)) for m, cs in pairs.items() for s in cs}
    sub_of, stats = sub_cluster.sub_cluster(clu, join, lengths, 0.8, 2, align, placed=placed)
    # the kept rows as they were; 1 is placed against the kept subcluster representative 2 (a build from scratch would have visited it
    # first, with no subcluster representative yet) and joins it; 5 against 2 too, joins none; 21 has no candidate
    assert sub_of == {0: 0, 1: 2, 2: 2, 3: 0, 4: 2, 5: 5, 10: 10, 11: 11, 20: 20, 21: 21}
    assert calls == [{1: [2]}, {5: [2]}]
    assert stats["placed"] == 4 and stats["members"] == 7 and stats["pairs"] == 2
    # the subcluster representatives: kept 2 and 11, new 5 and 21
    assert stats["sub_representatives"] == 4 and stats["inheriting"] == 3
    # with nothing placed it is the level itself
    assert sub_cluster.sub_cluster(clu, join, lengths, 0.8, 2, align, placed={})[0] == \
        sub_cluster.sub_cluster(clu, join, lengths, 0.8, 2, align)[0]


def test_the_level_is_passed_with_the_index_s_file_and_recorded(tmp_path, monkeypatch):
    from algorithms.sgseek import run
    level = {"first_aligned": 3, "first_inherited": 4, "first_missing": 0, "late_aligned": 2, "late_inherited": 1,
             "late_missing": 0}
    # the default (run.NOMINATE_LEVEL): the index's file beside the representatives' letters (<index>/clu/reps), which _search writes
    argv = _search(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setenv("STUB_SGSEEK_REPORT", json.dumps({**REPORT, "sub_level": level}))
    run.main()
    record = json.loads((tmp_path / "out" / "twostage.json").read_text())
    assert [o for o in record["ctalign_argv"] if o.startswith("--nominate-level")] == \
        [f"--nominate-level=sub:{tmp_path / 'sub0.8-names.tsv'}"]
    assert record["sub_level"] == level
    # members (the off switch): nothing passed, nothing recorded
    monkeypatch.setattr(sys, "argv", _search(tmp_path / "off", monkeypatch, "--nominate-level", "members"))
    monkeypatch.setenv("STUB_SGSEEK_REPORT", json.dumps(REPORT))
    run.main()
    record = json.loads((tmp_path / "off" / "out" / "twostage.json").read_text())
    assert not [o for o in record["ctalign_argv"] if o.startswith("--nominate-level")] and "sub_level" not in record
    # without the file the run fails naming it; another value is refused
    monkeypatch.setattr(sys, "argv", _search(tmp_path / "none", monkeypatch, "--nominate-level", "sub:0.7"))
    with pytest.raises(SystemExit, match="lacks the sub level at 0.7"):
        run.main()
    for value in ("sub", "sub:0", "sub:x", "leaves"):
        monkeypatch.setattr(sys, "argv", _search(tmp_path / f"bad-{value.replace(':', '-')}", monkeypatch, "--nominate-level", value))
        with pytest.raises(SystemExit):
            run.main()


@pytest.mark.skipif(shutil.which("g++") is None, reason="no C++ compiler")
def test_the_nomination_aligns_the_sub_representatives_and_the_members_inherit_their_rows(tmp_path):
    source = tmp_path / "check.cpp"
    source.write_text(r"""
#include "libgenp/gproc/HitCollector.h"
#include <cstdio>
int main() {
    int bad = 0;
    std::map<std::string, std::vector<CollectedHit>> hits;
    hits["q1"] = {{"m1", 0.6f, 0.6f, 0.6f, 90, 10, 100}, {"m2", 0.4f, 0.4f, 0.4f, 45, 5, 100}};
    hits["q2"] = {{"m2", 0.5f, 0.5f, 0.5f, 10, 0, 100}};
    std::unordered_map<std::string, unsigned long long> keys{{"m1", 1}, {"m2", 2}};
    std::map<unsigned long long, std::vector<unsigned int>> clu{{1, {1, 11, 12, 13, 14}}, {2, {2, 21}}};
    auto membersof = [&](unsigned long long k, std::vector<unsigned int>& into) {
        auto it = clu.find(k); if(it == clu.end()) return false; into = it->second; return true; };
    auto nameof = [](unsigned long long k) { return "m" + std::to_string(k); };
    // cluster 1: m11 inherits the representative's row, m12 is a subcluster representative, m13 inherits m12's; m14's subcluster representative m99 is not of the
    // cluster, so it is aligned; cluster 2: m21 inherits m2's
    SubLevel sub;
    sub.on = true;
    sub.of = {{"m11", "m1"}, {"m12", "m12"}, {"m13", "m12"}, {"m14", "m99"}, {"m21", "m2"}};
    std::vector<std::tuple<std::string,std::string,unsigned long long>> pairs;
    std::vector<InheritedMember> inherited;
    size_t most = 0; std::string why;
    bad += !Nominate(hits, (size_t)-1, 0.0, keys, membersof, nameof, pairs, &most, &why, 0.3, 4, &sub, &inherited);
    std::vector<std::string> got, left;
    for(auto& p: pairs) got.push_back(std::get<0>(p) + ":" + std::get<1>(p));
    for(auto& m: inherited) left.push_back(m.query + ":" + m.member + "<" + m.from + "/" + m.representative->reference);
    bad += got != std::vector<std::string>{"q1:m1", "q1:m12", "q1:m14", "q1:m2", "q2:m2"};
    bad += left != std::vector<std::string>{"q1:m11<m1/m1", "q1:m13<m12/m1", "q1:m21<m2/m2", "q2:m21<m2/m2"};
    bad += most != 4;
    // each inherited member's key in the members' database (--alignments-table aligns it for its own alignment)
    std::vector<unsigned long long> leftkeys;
    for(auto& m: inherited) leftkeys.push_back(m.key);
    bad += leftkeys != std::vector<unsigned long long>{11, 13, 21, 21};
    // the rows: the subcluster representative's aligned row under the member's name; q1's m2 not aligned in this nomination's rows, so
    // m21 takes its representative's nominating row (its subcluster representative is the representative); q2's m2 aligned
    std::map<std::string, std::vector<CollectedHit>> aligned;
    aligned["q1"] = {{"m1", 0.7f, 0.7f, 0.7f, 95, 0, 100}, {"m12", 0.8f, 0.6f, 0.8f, 70, 3, 80}};
    aligned["q2"] = {{"m2", 0.55f, 0.5f, 0.55f, 12, 1, 90}};
    std::map<std::string, std::vector<CollectedHit>> rows;
    const size_t missing = InheritRows(inherited, aligned, rows);
    bad += missing != 0 || rows["q1"].size() != 3 || rows["q2"].size() != 1;
    const CollectedHit& m13 = rows["q1"][1];
    bad += m13.reference != "m13" || m13.tmq != 0.8f || m13.tmr != 0.6f || m13.naligned != 70 || m13.length != 80;
    bad += rows["q1"][0].reference != "m11" || rows["q1"][0].tmq != 0.7f;
    bad += rows["q1"][2].reference != "m21" || rows["q1"][2].tmq != 0.4f;
    bad += rows["q2"][0].reference != "m21" || rows["q2"][0].tmq != 0.55f;
    // every inherited row is marked as one; an aligned row is not
    for(const auto& q: rows) for(const CollectedHit& hit: q.second) bad += !hit.inherited;
    for(const auto& q: aligned) for(const CollectedHit& hit: q.second) bad += hit.inherited;
    // over several threads: the same rows in the same order
    std::map<std::string, std::vector<CollectedHit>> threaded;
    bad += InheritRows(inherited, aligned, threaded, 4) != missing || threaded.size() != rows.size();
    for(const auto& q: rows) {
        const std::vector<CollectedHit>& t = threaded[q.first];
        bad += t.size() != q.second.size();
        for(size_t i = 0; i < std::min(t.size(), q.second.size()); i++)
            bad += t[i].reference != q.second[i].reference || t[i].tmq != q.second[i].tmq || !t[i].inherited;
    }
    // a subcluster representative without a row and not the representative: the member has none
    std::vector<InheritedMember> lone{{"q2", "m13", "m12", &hits["q2"][0]}};
    std::map<std::string, std::vector<CollectedHit>> none;
    bad += InheritRows(lone, aligned, none) != 1 || !none.empty();
    // off: every member aligned, nothing inherited (the nomination as before it)
    sub.on = false; pairs.clear(); inherited.clear();
    bad += !Nominate(hits, (size_t)-1, 0.0, keys, membersof, nameof, pairs, &most, &why, 0.3, 1, &sub, &inherited);
    bad += pairs.size() != 9 || !inherited.empty() || most != 7;
    printf("%d\n", bad);
    return bad != 0;
}
""")
    binary = tmp_path / "check"
    build = subprocess.run(["g++", "-std=c++17", "-O1", "-pthread", "-I", str(ROOT / "method/sgseek/src"), "-o", str(binary),
                            str(source)], capture_output=True, text=True, check=False)
    assert build.returncode == 0, build.stderr[-3000:]
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_adapter_passes_the_configured_segment_search_to_run_py():
    from algorithms import make_adapter
    from benchmark.config import load_config
    from benchmark.__main__ import _apply_overrides
    configured = load_config(ROOT / "configs" / "algorithms.toml")["sgseek"]
    adds = ["--rep-letters=/w/index/clu/reps", "--graph-walk=/w/index/graph.npz:1000:8", "--segment-index=/w/index/segidx",
            "--segment-weights=/w/trained_model.pt"]
    adapter = make_adapter("sgseek", {**configured, "cpu_threads": 30, "overrides": adds,
                                        "args": {**configured["args"], "search": _apply_overrides(
                                            configured["args"]["search"], adds, [])}}, ROOT)
    assert "-segment-segidx-fp32-share500-" in adapter.name and "-start-free-oneprocess-" in adapter.name
    adapter.foldseek.query_db, adapter.foldseek.target_db = "/q", "/t"
    command = adapter.command(SearchBatch(Path("/q"), Path("/t"), {}), Path("/out"))
    driver = command[:command.index("--")]
    assert driver[driver.index("--segment-index") + 1] == "/w/index/segidx"
    assert driver[driver.index("--segment-weights") + 1] == "/w/trained_model.pt"
    assert not {"--segment-engine", "--segment-precision", "--rank", "--compose-inproc"} & set(command)
