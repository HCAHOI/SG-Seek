"""structure_id's string-only form against the pathlib one it replaced (git show 2db947a:src/algorithms/base.py), on
the names the benchmark sees and on random combinations of the parts its edge cases are made of."""
from __future__ import annotations

import random
import re
from pathlib import Path

from algorithms.base import structure_id


def pathlib_form(value: str) -> str:
    name = Path(value).name
    while Path(name).suffix.lower() in {".pdb", ".ent", ".cif", ".gz"}:
        name = Path(name).stem
    return re.sub(r"_MODEL_\d+_[A-Za-z0-9]+$", "", name.replace("-", ""), flags=re.IGNORECASE)


def test_structure_id_is_the_pathlib_form():
    rng = random.Random(3)
    parts = ["d1abca_", "AF-Q8BGR2-F1-model_v6", ".pdb", ".PDB", ".ent", ".gz", ".cif", ".", "..", "/", "a", "-",
             "_MODEL_3_A", "_model_12_b9", "x.y", " ", "Chn:A", "", "q/", "./"]
    cases = ["", ".", "..", "/", ".pdb", "a.", "a..gz", ".gz.pdb", "x/.", "x/..", "a/b/", "1abc_MODEL_12_Ab.pdb.gz",
             "/q/d1abca_.ent", "d1a4ya___0.json"]
    cases += ["".join(rng.choice(parts) for _ in range(rng.randint(1, 6))) for _ in range(50000)]
    assert [c for c in cases if structure_id(c) != pathlib_form(c)] == []
