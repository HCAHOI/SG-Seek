from pathlib import Path

from datasets.homstrad import build, read_ali, read_pairs, reference_pairs
from datasets.reference_free.homstrad import overlap, summarize

ALI = """C; family:  toy
>P1;a1
structureX:a1:   1 :A:   5 :A:toy: : 2.0: 20
AC-D/E*
>P1;b2
structureX:b2:   1 :A:   4 :A:toy: : 2.0: 20
ACG-/K*
>P1;c3
structureX:c3:   1 :A:   4 :A:toy: : 2.0: 20
-CGD/E*
"""


def atm(sequence: str) -> str:
    names = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "G": "GLY", "K": "LYS"}
    return "".join(f"ATOM  {i + 1:5d}  CA  {names[c]} A{i + 1:4d}    {i:8.3f}{0:8.3f}{0:8.3f}  1.00 20.00           C\n"
                   for i, c in enumerate(sequence))


def test_reference_pairs_skip_gaps_and_chain_breaks():
    assert reference_pairs("AC-D/E", "ACG-/K") == ([0, 1, 3], [0, 1, 3])
    assert reference_pairs("AC-D/E", "-CGD/E") == ([1, 2, 3], [0, 2, 3])


def test_build_pairs_first_member_against_the_rest(tmp_path: Path):
    family = tmp_path / "in" / "toy"
    family.mkdir(parents=True)
    (family / "TOY.ali").write_text(ALI)
    for name, row in read_ali(family / "TOY.ali"):
        (family / f"{name}.atm").write_text(atm(row.replace("-", "").replace("/", "")))
    counts = build(tmp_path / "in", tmp_path / "out")
    assert counts == {"families": 1, "structures": 3, "pair_count": 2, "first_last_pairs": 1}
    pairs = read_pairs(tmp_path / "out" / "pairs.tsv")
    assert [(p["query"], p["target"], p["first_last"]) for p in pairs] == [
        ("toy__a1", "toy__b2", False), ("toy__a1", "toy__c3", True)]
    assert pairs[1]["reference"] == ([1, 2, 3], [0, 2, 3])
    assert sorted(p.name for p in (tmp_path / "out" / "queries").iterdir()) == ["toy__a1.pdb"]


def test_overlap_and_missing_pairs():
    assert overlap([0, 1, 2], [0, 1, 3], ([0, 1, 2, 3], [0, 1, 2, 3])) == (0.5, 2 / 3)
    rows = [dict(found=True, sensitivity=0.5, precision=1.0, tm_query=0.6, tm_target=0.4),
            dict(found=False, sensitivity=0.0, precision=None, tm_query=0.0, tm_target=0.0)]
    s = summarize(rows)
    assert (s["found"], s["sensitivity"], s["precision"], s["tm_best"], s["tm_best_ge_0.5"]) == (1, 0.25, 0.5, 0.3, 1)
