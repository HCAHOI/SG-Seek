from collections import Counter
from threading import Barrier
from types import SimpleNamespace

from algorithms.ssalign.run import _batch_embeddings, _encode_saprot


def test_parallel_extraction_is_cached_and_batches_preserve_every_structure():
    barrier = Barrier(2)
    lengths = {"a": 2, "b": 2, "c": 8, "d": 30}
    calls, batches = [], []

    def extract(tool, path, *, plddt_mask, process_id):
        calls.append(path)
        barrier.wait(timeout=5)  # fails if extraction accidentally becomes serial
        return {"A": ("A" * lengths[path], "s" * lengths[path], "As" * lengths[path])}

    def embed(paths, cuda_device):
        batches.append(list(paths))
        return {p: (seq, len(combined))
                for p, (seq, combined) in upstream.generate_3di_sequences(paths).items()}

    upstream = SimpleNamespace(FOLDSEEK_PATH="foldseek", get_struc_seq=extract,
                               load_esm_saprot=lambda path: None,
                               generate_saprot_embeddings_gpu=embed)
    _batch_embeddings(upstream, 20, workers=2, batch_residues=10)
    output = upstream.generate_saprot_embeddings(["d", "c", "b", "a"], "cuda:0")
    assert batches == [["b", "a"], ["c"], ["d"]]
    assert Counter(calls) == Counter(lengths.keys())
    assert output == {p: ("s" * n, 2 * n) for p, n in lengths.items()}
    assert upstream.generate_3di_sequences(["b", "a"]) == {
        p: ("s" * lengths[p], "As" * lengths[p]) for p in ("b", "a")}
    assert len(calls) == 4


def test_saprot_pair_tokenizer_preserves_unknown_pairs_and_rejects_truncation():
    alphabet = SimpleNamespace(tok_to_idx={"Aa": 5, "C#": 6, "#s": 7, "##": 8})
    assert _encode_saprot(alphabet, "AaC##s##") == [5, 6, 7, 8]
    try:
        _encode_saprot(alphabet, "AaC")
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete residue token was accepted")


def test_parser_keeps_native_ranking_and_cross_query_scores(tmp_path):
    import csv
    import json
    from algorithms.base import SearchBatch
    from algorithms.ssalign.adapter import SSAlignAdapter

    queries = tmp_path / "queries"
    queries.mkdir()
    (queries / "q.pdb").touch()
    native = tmp_path / "ssalign"
    native.mkdir()
    (native / "complete.json").write_text(json.dumps({"query_count": 1, "target_count": 3}))
    # The low-cosine SAligner segment need not follow cosine/SS_score order.
    (native / "q.pdb.ssalign").write_text(
        "query_pdb,target_id,prefilter_score,Score,SS_score\n"
        "q.pdb,a.pdb,0.5,,0.715\n"
        "q.pdb,c.pdb,0.1,30,0.479\n"
        "q.pdb,b.pdb,0.2,20,0.538\n")
    adapter = SSAlignAdapter("ssalign", {"variant": "gpu", "version": "5fe2fb9",
        "workloads": ["search"], "executable": "python", "cpu_threads": 1,
        "max_hits_per_query": 2}, tmp_path)
    result = adapter.parse(SearchBatch(queries, tmp_path, {"query_count": 1, "target_count": 3}), tmp_path)
    assert (tmp_path / "normalized_hits.tsv").read_text().splitlines() == ["q\ta\t-0.0", "q\tc\t-1.0"]
    with open(result["ssalign_scores"]) as handle:
        scores = list(csv.DictReader(handle, delimiter="\t"))
    assert [(r["target"], r["SS_score"]) for r in scores] == [("a", "0.715"), ("c", "0.479")]
    assert scores[0]["Score"] == ""
    assert adapter.native_outputs(tmp_path) == [native]
