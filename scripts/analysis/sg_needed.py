"""Bytes of the linked target database that an SG-Seek index actually reads (Table S6): for every symbolic link to a
data file in the index, the entries listed in its .index (MMseqs/Foldseek index: id, offset, length) are summed.

    python scripts/analysis/sg_needed.py      (after index_sizes.py; writes sg-needed.json under the grid path)
"""
import json
import os
from pathlib import Path

from benchmark import analysis as t
from benchmark.config import ROOT, load_config

os.chdir(t.R)
INDEX = {ds: str(Path(i["target"]).parent) for ds, i in load_config(ROOT / "configs/indexes.toml").items()}

ds_list = ["scop140", "cath34k", "pdb20", "ted-g3d", "afdb590k-top1000", "ted-g3d-5m"]
d = json.load(open("index-sizes.json"))
out = {}
for ds in ds_list:
    root = INDEX[ds]
    entries = {}  # physical file -> {(offset, length)}: several links share one file, and their indexes overlap
    for r, dirs, names in os.walk(root):
        for n in names:
            p = os.path.join(r, n)
            if not os.path.islink(p) or n.endswith((".index", ".dbtype", ".lookup")) or not os.path.isfile(p):
                continue
            real = os.path.realpath(p)
            idx = p + ".index"
            if not os.path.exists(idx):
                entries.setdefault(real, set()).add((0, os.path.getsize(real)))  # no index: the whole file is read
                continue
            entries.setdefault(real, set()).update((int(f[1]), int(f[2])) for f in (l.split() for l in open(idx)) if f)
    needed = 0
    for spans in entries.values():  # union of byte ranges per file
        end = -1
        for off, length in sorted(spans):
            lo, hi = max(off, end), off + length
            if hi > lo:
                needed += hi - lo
            end = max(end, hi)
    own = d["sgseek"][ds]["bytes"]  # index_sizes.py: the index's own files
    out[ds] = dict(own=own, linked_needed=needed, total=own + needed)
    print(ds, "own %.3f GiB, linked entries read %.3f GiB, total %.3f GiB" % (own / 2**30, needed / 2**30, (own + needed) / 2**30))
d["sg_linked_target_data"] = dict(definition="sum of .index entry lengths of the linked target-database files read by the SG-Align index", sizes=out)
json.dump(d, open("index-sizes.json", "w"), indent=1)
