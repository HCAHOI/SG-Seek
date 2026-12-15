"""SG-Seek's training pool (pool-clean, 302,912 AFDB50 entries) as amino-acid sequences, for overlap_uniform.py.

The sequences are matched to the scan's token pack ({paths.data}/training/homologues/tokens: lengths and
5-bit residue codes, with tantan / repeat / lowercase-masked residues as X). Each entry's sequence is taken from UniProt (current
release; the AFDB entry's accession) and accepted only when it reproduces the pack: same length and the same residue
at every unmasked position. An entry whose accession is no longer in UniProtKB (about half of AFDB50: deleted as "not
part of a reference proteome") or whose current sequence does not reproduce the pack is looked up in UniParc (UniProt ID
mapping, UniProtKB AC to UniParc), which keeps the sequences of deleted and historical accessions; the one
reproducing the pack is taken. An entry still without one is kept
as the pack's decoding (masked residues X) and flagged.

    python scripts/analysis/pool_sequences.py --out DIR      (writes DIR/pool-clean.fasta and DIR/pool-sequences.json)
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from benchmark.config import path

DATA = path("data") / "training"   # the training data of models/README.md: pool-clean, homologues/tokens
TOKENS = DATA / "homologues/tokens"
SWISSPROT = path("tmvec") / "overlap/uniprot_sprot.fasta.gz"   # downloaded by tmvec_overlap.py
LETTERS = "ACDEFGHIKLMNPQRSTVWY"            # codes 0..19 (AaTables.inc kCode); 20 = X
CODE = {c: i for i, c in enumerate(LETTERS)} | {"B": 2, "Z": 3, "J": 9}
ACC = re.compile(r"AF-([A-Z0-9]{6,10}(?:-[0-9]+)?)-F(\d+)")


def decode():
    build = json.loads((TOKENS / "build.json").read_text())
    keys, lengths = np.load(TOKENS / "keys.npy"), np.load(TOKENS / "aa_len.npy")
    pack = np.load(TOKENS / "aa_pack.npy")
    words = (lengths + 5) // 6
    first = np.concatenate([[0], np.cumsum(words)])
    names = dict(line.split("\t")[:2] for line in (DATA / "pool-clean.lookup").read_text().splitlines())
    table = np.array(list(LETTERS + "X"))
    out = []
    for i, (k, n) in enumerate(zip(keys, lengths)):
        w = pack[first[i]:first[i + 1]]
        codes = ((w[:, None] >> (5 * np.arange(6, dtype=np.uint32))) & 31).reshape(-1)[:n]
        out.append((names[str(k)], "".join(table[codes])))
    assert len(out) == build["entries"] and sum(map(len, (s for _, s in out))) == build["residues"]
    return out


def fasta(lines):
    name, seq = None, []
    for line in lines:
        line = line.strip()
        if line.startswith(">"):
            if name is not None:
                yield name, "".join(seq)
            name, seq = line[1:].split("|")[1] if "|" in line else line[1:].split()[0], []
        elif line:
            seq.append(line)
    if name is not None:
        yield name, "".join(seq)


def get(url, tries=5):
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read().decode()
        except Exception:
            time.sleep(5 * (t + 1))
    return None


def uniprot(batch):
    text = get("https://rest.uniprot.org/uniprotkb/accessions?format=fasta&size=500&accessions=" + ",".join(batch))
    return dict(fasta(text.splitlines())) if text else {}


def uniparc(batch):
    """acc -> every UniParc sequence UniProt's ID mapping gives it (deleted and historical accessions included)."""
    data = urllib.parse.urlencode({"from": "UniProtKB_AC-ID", "to": "UniParc", "ids": ",".join(batch)}).encode()
    for t in range(5):
        try:
            with urllib.request.urlopen("https://rest.uniprot.org/idmapping/run", data=data, timeout=300) as r:
                job = json.loads(r.read())["jobId"]
            break
        except Exception:
            time.sleep(10 * (t + 1))
    while True:
        status = json.loads(get(f"https://rest.uniprot.org/idmapping/status/{job}") or "{}")
        if status.get("jobStatus") in (None, "FINISHED") or "results" in status:
            break
        time.sleep(10)
    text = get(f"https://rest.uniprot.org/idmapping/uniparc/results/stream/{job}?fields=upi,sequence&format=tsv")
    out = {}
    for line in (text or "").splitlines()[1:]:
        acc, upi, seq = line.split("\t")
        out.setdefault(acc, []).append(seq)
    return out


def fits(seq: str, masked: str) -> bool:
    return len(seq) == len(masked) and all(m == "X" or CODE.get(c, 20) == LETTERS.index(m) for c, m in zip(seq, masked))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retry", action="store_true",
                        help="look up the entries a previous run kept masked again, in ID-mapping jobs of 1,000")
    args = parser.parse_args()
    if args.retry:
        return retry_unresolved(args.out)
    start = time.time()
    pool = decode()
    accs = sorted({ACC.match(n).group(1) for n, _ in pool})
    found, wanted = {}, set(accs)
    with gzip.open(SWISSPROT, "rt") as f:
        found.update((a, s) for a, s in fasta(f) if a in wanted)
    missing = [a for a in accs if a not in found]
    batches = [missing[i:i + 500] for i in range(0, len(missing), 500)]
    with ThreadPoolExecutor(4) as ex:
        for part in ex.map(uniprot, batches):
            found.update(part)
    status, sequences = {"uniprot": 0, "uniparc": 0, "masked_pack": 0}, {}
    retry = []
    for n, masked in pool:
        s = found.get(ACC.match(n).group(1))
        if s is not None and fits(s, masked):
            sequences[n] = s
            status["uniprot"] += 1
        else:
            retry.append((n, masked))
    print("uniprotkb", status, len(retry), time.time() - start, flush=True)
    accs_retry = sorted({ACC.match(n).group(1) for n, _ in retry})
    archive = {}
    for i in range(0, len(accs_retry), 50000):
        archive.update(uniparc(accs_retry[i:i + 50000]))
        print("uniparc", i, len(archive), time.time() - start, flush=True)
    unresolved = []
    for n, masked in retry:
        s = next((v for v in archive.get(ACC.match(n).group(1), []) if fits(v, masked)), None)
        if s is not None:
            sequences[n] = s
            status["uniparc"] += 1
        else:
            sequences[n] = masked
            status["masked_pack"] += 1
            unresolved.append(n)
    with open(args.out / "pool-clean.fasta", "w") as f:
        for n, _ in pool:
            f.write(f">{n}\n{sequences[n]}\n")
    (args.out / "pool-sequences.json").write_text(json.dumps(dict(
        entries=len(pool), accessions=len(accs), swissprot_file=str(SWISSPROT), uniprot_rest_resolved=len(found),
        status=status, unresolved_kept_masked=unresolved, seconds=time.time() - start), indent=1) + "\n")
    print(status, time.time() - start)


def retry_unresolved(out: Path):
    """A UniProt ID-mapping job of 50,000 accessions can return a fraction of its mappings; map the entries left
    masked again in jobs of 1,000 and rewrite the FASTA and the record."""
    start = time.time()
    record = json.loads((out / "pool-sequences.json").read_text())
    current = dict(fasta(open(out / "pool-clean.fasta")))
    masked = dict(decode())
    left = record["unresolved_kept_masked"]
    accs = sorted({ACC.match(n).group(1) for n in left})
    archive = {}
    for i in range(0, len(accs), 1000):
        archive.update(uniparc(accs[i:i + 1000]))
        print("retry uniparc", i, len(archive), time.time() - start, flush=True)
    still = []
    for n in left:
        s = next((v for v in archive.get(ACC.match(n).group(1), []) if fits(v, masked[n])), None)
        if s is None:
            still.append(n)
        else:
            current[n] = s
    record["status"]["uniparc"] += len(left) - len(still)
    record["status"]["masked_pack"] = len(still)
    record["unresolved_kept_masked"] = still
    record["retry"] = dict(entries=len(left), resolved=len(left) - len(still), batch=1000, seconds=time.time() - start)
    with open(out / "pool-clean.fasta", "w") as f:
        for n, _ in masked.items():
            f.write(f">{n}\n{current[n]}\n")
    (out / "pool-sequences.json").write_text(json.dumps(record, indent=1) + "\n")
    print(record["status"], time.time() - start)


if __name__ == "__main__":
    main()
