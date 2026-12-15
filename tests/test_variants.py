"""The ablation index variants: index-build --variant fills the build's options, empty writes the graph alone."""
from __future__ import annotations

import argparse

import numpy as np

from algorithms.sgseek.index import variants
from benchmark import __main__ as cli


def test_variant_options_and_output(monkeypatch, tmp_path):
    monkeypatch.setattr(variants, "target_db", lambda dataset: f"/db/{dataset}")
    assert variants.build_options("scop140", "singleton") == {"db": "/db/scop140", "cluster_tm": 2.0}
    three = variants.build_options("scop140", "3di")
    assert three["learned_letters"] == "none" and three["word_alphabet"] == "3di" and three["vector_model"].endswith("one_encoder.pt")
    assert variants.out_dir("scop140", "3di").name == "scop140-3di"


def test_index_build_variant_fills_args_and_empty_needs_no_engine(monkeypatch, tmp_path):
    monkeypatch.setattr(variants, "target_db", lambda dataset: f"/db/{dataset}")
    args = argparse.Namespace(variant="singleton", dataset="cath34k", db=None, out=None)
    assert cli.apply_variant(args)
    assert args.db == "/db/cath34k" and args.cluster_tm == 2.0 and args.out.endswith("cath34k-singleton")
    made = []
    monkeypatch.setattr(variants, "empty_graph", lambda dataset: made.append(dataset) or tmp_path / "graph.npz")
    assert not cli.apply_variant(argparse.Namespace(variant="empty", dataset="scop140", db=None, out=None))
    assert made == ["scop140"]


def test_empty_graph_keeps_every_node_and_no_edge(tmp_path):
    graph = variants.none_of(["a", "b", "c"])
    assert graph["ptr"].tolist() == [0, 0, 0, 0] and len(graph["dst"]) == 0
    keys = tmp_path / "keys-x-sclu-gpu.npy"
    np.save(keys, np.array([3, 1, 2]))
    out = variants.write_graph(tmp_path / "out", "graph", graph, np.array([3, 1, 2]), keys)
    assert out.exists() and (tmp_path / "out/graph.beam/keys-x-sclu-gpu.npy").exists()
