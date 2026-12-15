"""Table S6's index sizes, without following symbolic links: every SG-Seek index (configs/indexes.toml, with its
sequence-bypass table <target>-aa-tok) and every target build of the measurement grid ({paths.grid}/indexes/<dataset>/
<build>), each measured as the sum of its regular files' sizes (lstat; symbolic links listed with their targets).

    python scripts/analysis/index_sizes.py      (writes index-sizes.json under the grid path)
"""
import json
import os
from pathlib import Path

from benchmark import analysis as t
from benchmark.config import ROOT, load_config

R = t.R


def measure(path):
    files = links = 0
    total = 0
    targets = []
    for root, dirs, names in os.walk(path, followlinks=False):
        for name in names + [d for d in dirs if os.path.islink(os.path.join(root, d))]:
            p = os.path.join(root, name)
            st = os.lstat(p)
            if os.path.islink(p):
                links += 1
                targets.append([os.path.relpath(p, path), os.readlink(p)])
            elif os.path.isfile(p):
                files += 1
                total += st.st_size
    return dict(bytes=total, files=files, symlinks=links, symlink_targets=targets[:20])


def main():
    out = {"sgseek": {}, "builds": {}}
    for ds, index in load_config(ROOT / "configs/indexes.toml").items():
        d = Path(index["target"]).parent
        if d.exists():
            out["sgseek"][ds] = measure(d)
        tok = Path(t.dataset(ds)["target_dir"] + "-aa-tok") if (ROOT / "data").exists() else None
        if tok and tok.exists():
            out["sgseek"][ds + "-aa-tok"] = measure(tok)
    for d in sorted((R / "indexes").glob("*/*")):
        if d.is_dir():
            out["builds"][f"{d.parent.name}/{d.name}"] = measure(d)
    t.save(R / "index-sizes.json", out)
    print(json.dumps({k: {n: v["bytes"] for n, v in x.items()} for k, x in out.items()}, indent=1))


if __name__ == "__main__":
    main()
