"""alphabet_eval.NameTable reads a lookup as read_lookup's dict does: a key's name (its last line's when given twice),
KeyError for a key it lacks, and many names at once by take()."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from algorithms.sgseek.index import alphabet_eval as ae  # noqa: E402


def test_name_table_is_read_lookup(tmp_path):
    (tmp_path / "db.lookup").write_text("5\tb\t0\n2\tä\t1\n9\tc\t0\n5\td\t2\n")
    want, table = ae.read_lookup(str(tmp_path / "db.lookup")), ae.NameTable.of(str(tmp_path / "db.lookup"))
    assert dict(table) == want and len(table) == 3 and list(table) == [2, 5, 9]
    assert table.take([9, 2, 5]) == ["c", "ä", "d"] and table.take([]) == []
    with pytest.raises(KeyError):
        table[3]
