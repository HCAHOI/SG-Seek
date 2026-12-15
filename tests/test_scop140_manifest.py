"""search.json paths: relative ones resolve against the manifest's directory, absolute ones stay."""
from __future__ import annotations

import json

from datasets.scop140.adapter import load


def test_relative_paths_resolve_against_manifest(tmp_path):
    manifest = tmp_path / "spikein" / "search.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({
        "input_version": "rcsb-first-model-v1", "query_count": 1,
        "query_dir": "../scop140/queries", "target_dir": "/abs/targets",
        "combinetable.pdb70": "../scop140/evaluation/combinetable.pdb70",
    }))
    [batch] = load(manifest)
    assert batch.query_dir == tmp_path / "scop140" / "queries"
    assert str(batch.target_dir) == "/abs/targets"
    assert batch.metadata["combinetable.pdb70"] == str(tmp_path / "scop140" / "evaluation" / "combinetable.pdb70")
