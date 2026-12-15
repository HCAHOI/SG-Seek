"""Optional persisted entrance indexes. Built through benchmark entry-index, never during a search."""
import json
import time
from pathlib import Path

import numpy as np


def build_words(letters, output, alphabet="joint"):
    import sys
    import torch
    from algorithms.sgseek.index.scan_mates import GPUAdaptiveWordIndex
    letters, output = Path(letters), Path(output)
    began = time.perf_counter()
    tokens = {k: np.load(letters / f"{k}.npy", mmap_mode="r")
              for k in ("3di_tok", "3di_len", "contact5d_tok", "contact5d_len")}
    index = GPUAdaptiveWordIndex(tokens, None, listed=2000, alphabet=alphabet)
    for first in range(0, index.n, 100000):
        index.add(np.arange(first, min(first + 100000, index.n), dtype=np.int64))
    torch.cuda.synchronize()
    built = time.perf_counter() - began
    index.save(output)
    meta = json.loads((output / "manifest.json").read_text())
    meta.update(build_seconds=built, total_seconds=time.perf_counter() - began,
                index_bytes=sum(f.stat().st_size for f in output.glob("*.npy")), source=str(letters.resolve()))
    (output / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)
    return meta

