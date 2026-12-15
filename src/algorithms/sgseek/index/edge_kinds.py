"""graph.beam/aligned.npy for an index built before the cache existed (python -m
algorithms.sgseek.index.index_caches write_edge_kinds)"""
from __future__ import annotations

import sys
from pathlib import Path

from algorithms.sgseek.index import index_caches  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for index in sys.argv[1:]:
        index_caches.write_edge_kinds(index)
