"""Every SG-Seek pool entry / TED-G3D target pair (1M and 5M) that overlap_uniform.py found matching, by identifier or
by identity >= 0.95, with both accessions and lengths and where the pool entry's sequence came from (UniProtKB:
the current UniProtKB sequence reproduces the pool's token pack; masked pack: kept as the pack's decoding; UniParc:
otherwise, as pool_sequences.py assigned them).

    python scripts/analysis/sgseek_ted_pairs.py --run DIR --pool DIR     (writes DIR/sgseek-ted-pairs.tsv)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from pool_sequences import ACC, decode, fits, fasta, uniprot

POOL_SET = "SG-Seek pool-clean"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    args = parser.parse_args()
    pool = dict(fasta(open(args.pool / "pool-clean.fasta")))
    masked_kept = set(json.loads((args.pool / "pool-sequences.json").read_text())["unresolved_kept_masked"])
    rows = []
    with open(args.run / "identity95-pairs-all.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["training_set"] == POOL_SET and r["evaluation_set"].startswith("TED-G3D"):
                rows.append(dict(evaluation_set=r["evaluation_set"], ted_domain=r["evaluation_id"],
                                 ted_length=r["evaluation_length"], pool_entry=r["training_id"],
                                 pool_length=r["training_length"], identity=r["identity"], match="identity95"))
    with open(args.run / "members-large.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["training_set"] == POOL_SET and r["evaluation_set"].startswith("TED-G3D") and r["id_match"]:
                rows.append(dict(evaluation_set=r["evaluation_set"], ted_domain=r["target"], ted_length="",
                                 pool_entry=r["id_match"], pool_length=str(len(pool[r["id_match"]])), identity="",
                                 match="identifier"))
    masked = dict(decode())
    accs, current = sorted({ACC.match(r["pool_entry"]).group(1) for r in rows}), {}
    for i in range(0, len(accs), 500):
        current.update(uniprot(accs[i:i + 500]))
    for r in rows:
        n = r["pool_entry"]
        acc = ACC.match(n).group(1)
        r["pool_accession"], r["ted_accession"] = acc, ACC.match(r["ted_domain"]).group(1)
        r["pool_sequence_source"] = ("masked pack" if n in masked_kept else
                                     "UniProtKB" if acc in current and fits(current[acc], masked[n]) else "UniParc")
    cols = ["evaluation_set", "ted_domain", "ted_accession", "ted_length", "pool_entry", "pool_accession",
            "pool_length", "identity", "match", "pool_sequence_source"]
    rows.sort(key=lambda r: (r["evaluation_set"], r["ted_domain"], r["pool_entry"]))
    with open(args.run / "sgseek-ted-pairs.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(r[c] for c in cols) + "\n")
    print(len(rows), "pairs")


if __name__ == "__main__":
    main()
