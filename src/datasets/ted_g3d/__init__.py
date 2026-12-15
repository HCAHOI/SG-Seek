"""TED-G3D: TED domains of AFDB structures with independent Gene3D superfamily labels.

evaluate.py is the dataset's evaluator (the benchmark's `ted-g3d` adapter). build.py makes the dataset:
`python -m datasets.process_datasets --dataset ted-g3d` (1M, the Swiss-Prot domains) and `--dataset ted-g3d-5m`.
"""
from .evaluate import (evaluate, load, manifest_name, querywise_fmax, ranked_hits, read_truth, relationship,
                       score_rankings, workload)

__all__ = ["evaluate", "load", "manifest_name", "querywise_fmax", "ranked_hits", "read_truth", "relationship",
           "score_rankings", "workload"]
