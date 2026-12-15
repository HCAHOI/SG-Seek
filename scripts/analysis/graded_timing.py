"""Wall time of the graded-edge index step (python -m algorithms.sgseek.index.graded_edges) on each homology dataset's
index, three repeats; writes graded-timing.json under the paper_tables path for report.py.

    python scripts/analysis/graded_timing.py     (one GPU, every CPU thread, nothing else running)
"""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from benchmark.config import load_config, path  # noqa: E402
O = path("grid")
indexes = load_config(ROOT / "configs/indexes.toml")
out = {}
for d in ("scop140", "cath34k", "ted-g3d", "ted-g3d-5m"):
    index = Path(indexes[d]["graph"]).parent
    dest = O / "graded-timing" / d
    seconds = []
    for _ in range(3):
        began = time.monotonic()
        subprocess.run([sys.executable, "-m", "algorithms.sgseek.index.graded_edges", str(index), str(dest)], check=True,
                       stdout=subprocess.DEVNULL, env=dict(os.environ, PYTHONPATH=str(ROOT / "src")))
        seconds.append(time.monotonic() - began)
    out[d] = {"seconds": seconds, "bytes": sum(f.stat().st_size for f in dest.iterdir())}
    print(d, out[d], flush=True)
O.mkdir(parents=True, exist_ok=True)
(O / "graded-timing.json").write_text(json.dumps(out, indent=1) + "\n")
