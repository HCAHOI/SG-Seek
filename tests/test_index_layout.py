"""python -m algorithms.sgseek.index.index_layout: an index of the earlier layout brought to the smaller one in place."""
import sys
from pathlib import Path

import numpy as np
import pytest

from algorithms.sgseek.index import index_layout  # noqa: E402
from algorithms.sgseek.index import scan_cluster  # noqa: E402


def old_index(tmp_path, *, same_letters=True):
    idx = tmp_path / "idx"
    clu, reps, coarse, beam = idx / "clu", idx / "clu" / "reps", idx / "coarse", idx / "graph.beam"
    for d in (reps, coarse, beam):
        d.mkdir(parents=True)
    rows = np.array([[2, 1, 0.4, 0.45, 0], [3, 1, 0.7, 0.6, 1]])
    with (clu / "edges.tsv").open("w") as handle:
        scan_cluster.write_edges(handle, rows)
    for part in ("aligned", "kmer"):
        np.savez(idx / f"graph-{part}-hop.npz", names=np.array(["a", "b"]))
    np.save(beam / "dst.npy", np.array([1, 0], np.int32))
    np.save(beam / "aligned.npy", np.array([1, 0], np.uint8))
    # entries 1, 2, 3 of lengths 2, 3, 1; the representatives are 3 and 1, in that order
    letters = np.array([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]], np.uint8)
    np.save(coarse / "keys-idx-sclu-gpu.npy", np.array([1, 2, 3]))
    np.save(coarse / "offsets-idx-sclu-gpu.npy", np.array([0, 2, 5, 6]))
    np.save(coarse / "letters-idx-sclu-gpu.npy", letters)
    np.save(reps / "keys-idx-sclu-gpu.npy", np.array([3, 1]))
    for f, track in enumerate(("learned_a", "learned_b")):
        tok = np.concatenate([letters[f, 5:6], letters[f, 0:2]])
        if not same_letters:
            tok[0] += 1
        np.save(reps / f"{track}_tok.npy", tok)
        np.save(reps / f"{track}_len.npy", np.array([1, 2]))
        np.save(reps / f"{track}_matrix.npy", np.zeros((2, 2), np.int32))
    return idx, rows


def test_the_layout_frees_the_copies_and_keeps_what_the_search_reads(tmp_path):
    idx, rows = old_index(tmp_path)
    assert index_layout.main([str(idx), "--dry-run"]) == 0
    assert (idx / "clu" / "edges.tsv").exists() and (idx / "graph-kmer-hop.npz").exists()
    assert index_layout.main([str(idx)]) == 0
    assert not (idx / "clu" / "edges.tsv").exists()
    assert np.array_equal(scan_cluster.read_edges(idx / "clu" / "edges.npy"), rows)
    assert not list(idx.glob("graph-*-hop.npz")) and (idx / "graph.beam" / "aligned.npy").exists()
    reps = idx / "clu" / "reps"
    assert not list(reps.glob("*_tok.npy")) and not list(reps.glob("*_len.npy"))
    assert sorted(p.name for p in reps.glob("*_matrix.npy")) == ["learned_a_matrix.npy", "learned_b_matrix.npy"]
    # brought once, nothing left to do
    assert index_layout.main([str(idx)]) == 0


def test_scan_letters_that_differ_from_the_coarse_letters_stop_it(tmp_path):
    idx, _rows = old_index(tmp_path, same_letters=False)
    with pytest.raises(SystemExit, match="differ"):
        index_layout.letters_step(idx, False)
    assert (idx / "clu" / "reps" / "learned_a_tok.npy").exists()


def test_int8_vectors_hold_each_vector_to_half_a_step(tmp_path):
    rng = np.random.default_rng(0)
    emb = rng.standard_normal((5, 128)).astype(np.float16)
    emb[2] = 0
    q, s = index_layout.int8_vectors(emb, rows=2)
    assert q.dtype == np.int8 and s.dtype == np.float32 and np.abs(q).max() == 127
    assert np.all(np.abs(q * s[:, None] - emb.astype(np.float32)) <= s[:, None] / 2 + 1e-7)
    assert not q[2].any() and s[2] == 1
    idx = tmp_path / "idx"
    (idx / "segidx").mkdir(parents=True)
    np.save(idx / "segidx" / "emb.npy", emb)
    assert index_layout.vectors_step(idx, False) > 0
    assert np.array_equal(np.load(idx / "segidx" / "emb.npy"), q)
    assert np.array_equal(np.load(idx / "segidx" / "emb-scale.npy"), s)
    assert index_layout.vectors_step(idx, False) == 0
