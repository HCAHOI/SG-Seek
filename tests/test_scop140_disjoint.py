"""The disjoint query set's labels and selection (datasets.scop140.disjoint)."""
from __future__ import annotations

from pathlib import Path

import pytest

from datasets.scop140.disjoint import label, select, tables, target_codes

EVALUATION = Path(__file__).resolve().parents[1] / "data/processed/scop140/evaluation"


def test_label_is_the_best_level_over_the_chains_domains_and_family_zero_is_ignored():
    assert label("a.1.1.1", ["a.1.1.1", "b.2.1.1"]) == "3"
    assert label("a.1.1.1", ["a.1.1.2"]) == "2"
    assert label("a.1.1.1", ["a.1.2.1", "a.1.1.2"]) == "2"
    assert label("a.1.1.1", ["a.1.2.1"]) == "1"
    assert label("a.1.1.1", ["a.2.1.1"]) == "-"
    assert label("a.1.1.1", ["a.1.1.0", "l.1.1.1"]) == "."
    assert label("a.1.1.1", ["a.1.1.0", "a.1.1.2"]) == "2"


@pytest.mark.skipif(not (EVALUATION / "combinetable.pdb70").exists(), reason="SCOP140 not processed here")
def test_the_rule_reproduces_the_distributed_table_but_three_superfamily_cells():
    rows = [line.rstrip("\n").split("\t") for line in (EVALUATION / "combinetable.pdb70").read_text().splitlines()]
    queries = [line.split()[1] for line in (EVALUATION / "scope_140_targets.list").read_text().splitlines()]
    differ = [(chain, i) for chain, symbols, codes in rows for i, sccs in enumerate(queries)
              if label(sccs, codes.split()) != symbols[i]]
    # the distribution says superfamily where the codes it carries say fold (3kygA, 3nopC, 4k4iA)
    assert sorted(chain for chain, _ in differ) == ["3kygA", "3nopC", "4k4iA"]


def test_selection_is_fold_disjoint_whole_chain_one_per_superfamily_and_self_is_ignored():
    targets = target_codes([
        "1aaaA\t-\ta.1.1.1 \n",   # chosen for a.1.1: first by id
        "1bbbA\t-\ta.1.1.1 \n",   # same superfamily, later id
        "1cccA\t-\ta.1.1.2 \n",   # multi-domain in dir.cla: not a query, still a superfamily target
        "1dddA\t-\tb.1.1.1 \n",   # fold of a SCOP140 query
        "1eeeA\t-\ta.1.2.1 \n",   # no family positive
        "1fffA\t-\ta.1.1.0 \n",   # family undefined
        "1gggA\t-\tl.1.1.1 \n",   # class l
        "1hhhA\t-\ta.1.1.2 a.3.1.1 \n",  # two codes
    ])
    cla = {p: [(f"d{p}a_", "A:", codes[0])] for chain, codes in targets.items() for p in [chain[:4]]}
    cla["1ccc"] = [("d1ccca1", "A:1-50", "a.1.1.2"), ("d1ccca2", "A:51-99", "a.1.1.2")]
    queries, counts = select(targets, cla, folds={"b.1"})
    assert queries == [("1aaaA", "a.1.1.1", "d1aaaa_")]
    assert counts["whole-chain single domain"] == 6 and counts["fold-disjoint"] == 3 and counts["family and superfamily-or-fold positives"] == 2
    combinetable, query_list = tables(targets, queries)
    symbols = {line.split("\t")[0]: line.split("\t")[1] for line in combinetable.splitlines()}
    assert symbols == {"1aaaA": ".", "1bbbA": "3", "1cccA": "2", "1dddA": "-", "1eeeA": "1", "1fffA": ".",
                       "1gggA": "-", "1hhhA": "2"}
    assert query_list == "1aaaA\ta.1.1.1\td1aaaa_\n"
