import importlib.util
from pathlib import Path
import random
import sys


def module(monkeypatch):
    source = Path(__file__).resolve().parents[1] / "scripts/analysis"
    monkeypatch.syspath_prepend(str(source))
    spec = importlib.util.spec_from_file_location("tmvec_overlap_test", source / "tmvec_overlap.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_sifts_and_direct_accession_names(monkeypatch):
    m = module(monkeypatch)
    assert m.accession("AF-Q9WY52-F1-model_v4_TED01") == "Q9WY52"
    assert m.accession("AFP12345F1") == "P12345"
    assert m.accession("AF-A0A1234567-F1-model_v4") == "A0A1234567"
    assert m.accession("AF-Q6ZVD8-2-F1-model_v6") == "Q6ZVD8-2"
    assert m.accession("AF-Q99PJ1-22-F1-model_v6") == "Q99PJ1-22"
    mapping = {("1abc", "A"): {"P12345"}}
    assert m.pdb_chain("d1abca_", mapping) == {"P12345"}
    assert m.pdb_chain("1abcA00", mapping) == {"P12345"}
    assert m.pdb_chain("1abc_A", mapping) == {"P12345"}
    assert m.pdb_chain("2abcA00", mapping) is None
    assert m.pdb_chain("20210724_00000031_1", mapping) is None
    assert m.pdb_chain("2021-07-24_00000031_1", mapping) is None
    assert m.pdb_chain("7abc_AAA", {("7abc", "AAA"): {"Q12345"}}) == {"Q12345"}
    mapping["1abc", "a"] = {"Q12345"}
    assert m.pdb_chain("d1abca_", mapping) is None  # ambiguity is unresolved


def test_query_kmer_filter_keeps_high_identity_substitutions_and_indels(monkeypatch):
    m = module(monkeypatch)
    rng = random.Random(0)
    m.QUERY = ["".join(rng.choices("ACDEFGHIKLMNPQRSTVWY", k=100)) for _ in range(40)]
    m.QUERY.append("ACDEFGHIKLMNPQ")
    m.SHORT = [40]
    m.KMERS = {}
    for i, seq in enumerate(m.QUERY):
        for word in {seq[j:j + 8] for j in range(len(seq) - 7)}:
            m.KMERS.setdefault(word, []).append(i)
    for i, seq in enumerate(m.QUERY[:-1]):
        substituted = list(seq)
        for j in rng.sample(range(len(seq)), 5):
            substituted[j] = "X"
        assert i in m.candidate_queries("".join(substituted))
        assert i in m.candidate_queries(seq[:35] + "XXX" + seq[35:])
        assert i in m.candidate_queries(seq[:35] + seq[38:])
    assert 40 in m.candidate_queries("ACDEFGHIKLMNPX")


def test_cameo_query_requires_explicit_pdb_header(monkeypatch, tmp_path):
    m = module(monkeypatch)
    atom = "ATOM      1  CA  ALA C   1       0.000   0.000   0.000  1.00 10.00           C\n"
    (tmp_path / "2021-07-24_00000031_1.pdb").write_text(atom)
    assert m.pdb_header_keys(tmp_path) == {}
    header = "HEADER".ljust(62) + "1ABC\n"
    (tmp_path / "2021-07-24_00000031_1.pdb").write_text(header + atom)
    assert m.pdb_header_keys(tmp_path) == {"20210724_00000031_1": "1abc_C"}
