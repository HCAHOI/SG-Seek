"""The CATH set (datasets.cath): labels, the query rule, the evaluator on its tables, the spike-in database."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from algorithms import SearchBatch
from datasets.cath import label, select, tables
from datasets.scop140.adapter import _evaluate_search, mean_fmax
from test_concat_foldseek_db import _db

EVALUATOR = Path(__file__).resolve().parents[1] / "data/processed/scop140/evaluation/evaluate_ordered_lists.pl"


def c(code: str) -> tuple[str, ...]:
    return tuple(code.split("."))


def test_label_is_the_deepest_shared_level_and_another_topology_is_false():
    q = c("1.10.8.10.1")
    assert label(q, c("1.10.8.10.1")) == "3"
    assert label(q, c("1.10.8.10.2")) == "2"
    assert label(q, c("1.10.8.20.1")) == "1"
    assert label(q, c("1.10.9.10.1")) == "-"
    assert label(q, c("3.10.8.10.1")) == "-"


def test_rule_class_exclusion_all_three_levels_one_per_superfamily():
    codes = {
        "1aaaA00": c("1.10.8.10.1"),   # chosen: first by name of its superfamily
        "1abaA00": c("1.10.8.10.1"),   # same superfamily, later name
        "1bbbA00": c("1.10.8.10.2"),
        "1cccA00": c("1.10.8.20.1"),   # no family mate
        "1dddA00": c("1.10.8.20.2"),
        "2eeeA00": c("2.40.50.10.1"),  # excluded PDB entry
        "2effA00": c("2.40.50.10.1"),
        "2fffA00": c("2.40.50.10.2"),
        "2gggA00": c("2.40.50.20.1"),
        "4hhhA00": c("4.10.1.10.1"),   # class 4
        "4hiiA00": c("4.10.1.10.1"),
    }
    queries, counts = select(codes, excluded={"2eee"})
    assert queries == [("1aaaA00", c("1.10.8.10.1")), ("2effA00", c("2.40.50.10.1"))]
    assert counts["class 1-3"] == 9 and counts["a target at each level"] == 3 and counts["one per superfamily"] == 2
    combinetable, query_list = tables(codes, queries)
    symbols = {row.split("\t")[0]: row.split("\t")[1] for row in combinetable.splitlines()}
    assert "1aaaA00" not in symbols and "2effA00" not in symbols
    assert symbols["1abaA00"] == "3-" and symbols["2eeeA00"] == "-3" and symbols["1dddA00"] == "1-"
    assert query_list.splitlines()[0] == "1aaaA00\t1.10.8.10.1\t1aaaA00"


@pytest.mark.skipif(not EVALUATOR.exists(), reason="SCOP140's evaluator not present here")
def test_fmax_on_a_hand_made_case(tmp_path):
    codes = {"1qqqA00": c("1.10.8.10.1"), "2rrrA00": c("2.60.40.10.1"), "1t1xA00": c("1.10.8.10.1"),
             "1t2xA00": c("1.10.8.10.2"), "1t3xA00": c("1.10.8.20.1"), "2t4xA00": c("2.60.40.10.1"),
             "3t5xA00": c("3.40.50.10.1")}
    combinetable, query_list = tables(codes, [("1qqqA00", codes["1qqqA00"]), ("2rrrA00", codes["2rrrA00"])])
    (tmp_path / "combinetable").write_text(combinetable)
    (tmp_path / "queries.list").write_text(query_list)
    (tmp_path / "q").mkdir()
    for q in ("1qqqA00", "2rrrA00"):
        (tmp_path / "q" / f"{q}.pdb").write_text("")
    hits = tmp_path / "hits.tsv"
    # query 1: a false positive first, then one target per level, and a background hit (dropped, counted)
    hits.write_text("1qqqA00\tAF-X1-F1-model_v6\t0.95\n1qqqA00\t3t5xA00\t0.9\n1qqqA00\t1t1xA00\t0.8\n"
                    "1qqqA00\t1t3xA00\t0.7\n1qqqA00\t1t2xA00\t0.6\n2rrrA00\t2t4xA00\t0.5\n")
    batch = SearchBatch(tmp_path / "q", tmp_path / "db", {
        "query_aliases": {"1qqqA00": "1qqqA00", "2rrrA00": "2rrrA00"},
        "target_aliases": {t: t for t in codes if t not in ("1qqqA00", "2rrrA00")},
        "evaluate_ordered_lists.pl": str(EVALUATOR), "combinetable.pdb70": str(tmp_path / "combinetable"),
        "scope_140_targets.list": str(tmp_path / "queries.list")})
    (tmp_path / "art").mkdir()
    _evaluate_search(hits, "x", batch, tmp_path / "art")
    text = (tmp_path / "art" / "fmax.txt").read_text()
    assert text.startswith("# hits outside the target list, not evaluated: 1\n")
    # query 1 at each level: P = 2, TP = 1, T = 1 -> F = 2/3 (printed 0.67); query 2 has a family target only (F = 1)
    assert mean_fmax(text, "fold") == pytest.approx(0.67)
    assert mean_fmax(text, "superfamily") == pytest.approx(0.67)
    assert mean_fmax(text, "family") == pytest.approx((0.67 + 1.0) / 2)


def test_cath34k_leaves_out_scop140_queries_and_its_disjoint_set(tmp_path, monkeypatch):
    """process_cath34k picks one query per superfamily, leaving out the PDB entries of SCOP140's queries and of its
    fold-disjoint target set; the targets are the other S40 domains (db/cath34k)."""
    import io
    import json
    import sys
    import tarfile
    from datasets import process_datasets
    raw = tmp_path / "data" / "raw" / "cath"
    raw.mkdir(parents=True)
    codes = {"1aaaA00": "1 10 8 10 1", "1abaA00": "1 10 8 10 1", "1bbbA00": "1 10 8 10 2", "1cccA00": "1 10 8 20 1",
             "2eeeA00": "2 40 50 10 1", "2effA00": "2 40 50 10 1", "2fffA00": "2 40 50 10 2", "2gggA00": "2 40 50 20 1"}
    (raw / "cath-domain-list.txt").write_text("# CATH\n" + "".join(f"{d} {c} 1 1 1 1 100 2.0\n" for d, c in codes.items()))
    (raw / "cath-dataset-nonredundant-S40.list").write_text("".join(f"{d}\n" for d in codes))
    with tarfile.open(raw / "cath-dataset-nonredundant-S40.pdb.tgz", "w:gz") as archive:
        for d in codes:
            data = f"ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND {d}\n".encode()
            member = tarfile.TarInfo(f"dompdb/{d}")
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    processed = tmp_path / "data" / "processed"
    (processed / "scop140" / "evaluation").mkdir(parents=True)
    (processed / "scop140" / "evaluation" / "scope_140_targets.list").write_text("d1xyza_ x x1xyzA_\n")
    monkeypatch.setattr(process_datasets, "scop140_disjoint_entries", lambda scop140: {"2eee"})
    built = []
    monkeypatch.setattr(process_datasets, "cath_database", lambda archive, targets, db: built.append((targets, db)))
    made = json.loads(process_datasets.process_cath34k(raw, processed / "cath34k").read_text())
    assert made["target_dir"] == "db/cath34k" and made["query_count"] == 2
    assert built[0][1] == processed / "cath34k" / "db/cath34k" and set(built[0][0]).isdisjoint({"1aaaA00", "2effA00"})
    assert sorted(p.name for p in (processed / "cath34k" / "queries").iterdir()) == ["1aaaA00.pdb", "2effA00.pdb"]
