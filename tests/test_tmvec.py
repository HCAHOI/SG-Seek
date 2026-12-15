from pathlib import Path

import pytest

from algorithms.base import SearchBatch
from algorithms.tmvec.adapter import TMVecAdapter, alignment_cigar, native_target_supported
from datasets.reference_free import pairs


@pytest.mark.parametrize("q,t,expected", [
    ("ACDE", "ACDE", ([0, 1, 2, 3], [0, 1, 2, 3])),
    ("-ACD-EF", "GAC-HEF", ([0, 1, 3, 4], [1, 2, 4, 5])),
])
def test_alignment_correspondence(q, t, expected):
    assert pairs(*alignment_cigar(q, t)) == expected


def test_parse_truncates_each_query_and_preserves_cosine(tmp_path):
    raw = tmp_path / "tmvec"
    raw.mkdir()
    (raw / "hits.tsv").write_text("q\tt1\t0.9\t1\nq\tt2\t0.8\t2\nq\tt3\t0.7\t3\nr\tt2\t0.6\t1\n")
    adapter = TMVecAdapter("tmvec", dict(variant="gpu", version="test", workloads=["search"],
                            args=["--k=2"], max_hits_per_query=2), Path.cwd())
    out = adapter.parse(SearchBatch(tmp_path, tmp_path, {}), tmp_path)
    rows = Path(out["normalized_hits"]).read_text().splitlines()
    assert rows == ["q\tt1\t0.9", "q\tt2\t0.8", "r\tt2\t0.6"]
    assert out["query_outputs"] == 2


def test_bad_alignment_rejected():
    with pytest.raises(ValueError):
        alignment_cigar("AC", "A")
    with pytest.raises(ValueError):
        alignment_cigar("A-", "A-")


def test_authors_cuda_column_capacity_includes_boundary_column():
    assert native_target_supported(1000, 2048)
    assert native_target_supported(2047, 2048)
    assert not native_target_supported(2048, 2048)
    assert not native_target_supported(2551, 2048)
