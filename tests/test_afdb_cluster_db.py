"""afdb_cluster_db's padded copy of a database without 3Di: the two key mappings renamedbkeys reads and the padded
database's lookup, from makepaddedseqdb's order lookup (new key, name, old key) and the database's lookup."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from algorithms.sgseek.index import afdb_cluster_db  # noqa: E402


def test_mappings_and_the_renamed_lookup(tmp_path):
    (tmp_path / "order").write_text("1\tx\t30\n0\ty\t12\n")
    (tmp_path / "lookup").write_text("7\ta\t0\n12\tb\t1\n30\tc\t0\n41\td\t2\n")
    m1, m2 = tmp_path / "m1", tmp_path / "m2"
    new_of = afdb_cluster_db.mappings(str(tmp_path / "order"), str(tmp_path / "lookup"), str(m1), str(m2))
    assert m1.read_text() == "30\t1\n12\t0\n"
    assert m2.read_text() == "30\t1\n12\t0\n7\t2\n41\t3\n"
    afdb_cluster_db.renamed_lookup(str(tmp_path / "lookup"), new_of, str(tmp_path / "gpu"))
    assert (tmp_path / "gpu").read_text() == "0\tb\t1\n1\tc\t0\n"
