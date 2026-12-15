"""TED-G3D 5M: the 1M domains plus TED domains of AFDB50 chains, to 5,000,000.

Chains of the AFDB50 Foldseek database not already in TED-G3D 1M are taken in SHA256(chain ID) order (first byte < 32);
their TED domains are cut by the same rules as the 1M set (boundaries, residue count and sequence MD5 checked), appended
to a copy of the 1M database until 5,000,000 domains. The new domains are labelled by the same Gene3D workflow; the
1M labels are kept. Identity pairs and the stock Foldseek database follow as for 1M.
"""
import collections
import contextlib
import csv
import gzip
import hashlib
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np

from algorithms.sgseek.index.alphabet_eval import decode_ca_fast
from . import common as c, database, gene3d, identity, queries
from .domains import chain_id, indices

AFDB50_URL = "https://foldseek.steineggerlab.workers.dev/afdb50.tar.gz"
GOAL = 5000000
OUT = c.TED5M


class NativeDB:
    """A Foldseek-format data file, possibly split into prefix.0, prefix.1, ...; entry(offset, size) across the parts."""
    def __init__(self, prefix):
        self.prefix = Path(prefix)
        files = [self.prefix] if self.prefix.is_file() else sorted(
            [p for p in self.prefix.parent.glob(self.prefix.name + ".[0-9]*") if p.name.rsplit(".", 1)[1].isdigit()],
            key=lambda p: int(p.name.rsplit(".", 1)[1]))
        assert files, prefix
        self.files = files
        self.sizes = np.array([p.stat().st_size for p in files])
        self.ends = np.cumsum(self.sizes)
        self.starts = np.r_[0, self.ends[:-1]]
        self.handles = [p.open("rb") for p in files]

    def entry(self, offset, size):
        out = []
        while size:
            i = int(np.searchsorted(self.ends, offset, side="right"))
            n = min(size, int(self.ends[i] - offset))
            f = self.handles[i]
            f.seek(offset - int(self.starts[i]))
            out.append(f.read(n))
            offset += n
            size -= n
        return b"".join(out)

    def rows(self):
        for line in Path(str(self.prefix) + ".index").open():
            k, o, n = map(int, line.split())
            yield k, self.entry(o, n)

    def close(self):
        for f in self.handles:
            f.close()


def extraction():
    saved = OUT / "done/extracted.json"
    if saved.exists():
        return c.read(saved)
    archive = c.download(AFDB50_URL, OUT / "source/afdb50.tar.gz")
    root = OUT / "afdb50-unpacked"
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            relative = Path(member.name)
            assert not relative.is_absolute() and ".." not in relative.parts
            tar.extract(member, root, filter="data")
    db = root / "afdb50"
    assert Path(str(db) + ".index").is_file() and Path(str(db) + "_ca.index").is_file()
    result = {"database": str(db)}
    c.save(saved, result)
    return result


def select(db):
    saved = OUT / "selection/result.json"
    if saved.exists():
        return c.read(saved)
    folder = saved.parent
    folder.mkdir(parents=True, exist_ok=True)
    unsorted, ordered = folder / "chains-unsorted.tsv", folder / "chains-by-hash.tsv"
    keys = np.fromiter((int(line.split(None, 1)[0]) for line in Path(str(db) + ".index").open()), dtype=np.int64)
    mask = np.zeros(int(keys.max()) + 1, dtype=bool)
    mask[keys] = True
    existing = set()
    with (c.PREPARED / "ted/domain-map.tsv").open() as src:
        for row in csv.DictReader(src, delimiter="\t"):
            cid = chain_id(row["chain"].encode())
            assert cid is not None
            existing.add(cid)
    selected = seen = bad = 0
    with Path(str(db) + ".lookup").open("rb") as src, unsorted.open("wb") as out:
        for line in src:
            f = line.split(b"\t", 2)
            key = int(f[0])
            if key >= len(mask) or not mask[key]:
                continue
            seen += 1
            name = f[1]
            cid = chain_id(name)
            if cid is None:
                bad += 1
                continue
            if cid in existing:
                continue
            h = hashlib.sha256(cid).digest()
            if h[0] >= 32:
                continue
            out.write(h.hex().encode() + b"\t" + cid + b"\t" + str(key).encode() + b"\t" + name + b"\n")
            selected += 1
    assert seen == len(keys), (seen, len(keys))
    temp = folder / "sort-tmp"
    temp.mkdir(exist_ok=True)
    subprocess.run(["sort", "--parallel=8", "-S", "4G", "-T", str(temp), "-k1,1", "-k2,2", "-o", str(ordered), str(unsorted)],
                   check=True)
    result = {"source_database": str(db), "representative_chains": seen, "selected_chains": selected,
              "malformed_chain_names": bad, "existing_domain_chains_excluded": len(existing), "ordered": str(ordered)}
    c.save(saved, result)
    return result


def boundaries(selection):
    saved = OUT / "selection/boundaries.json"
    if saved.exists():
        return c.read(saved)
    wanted = set()
    with Path(selection["ordered"]).open("rb") as src:
        for line in src:
            wanted.add(line.split(b"\t", 2)[1])
    target = OUT / "selection/TED-selected-chains.tsv.gz"
    matched = scanned = 0
    proc = subprocess.Popen(["pigz", "-dc", "-p", "4", str(c.TED_SOURCE)], stdout=subprocess.PIPE)
    try:
        with gzip.open(target, "wb", compresslevel=1) as dest:
            for line in proc.stdout:
                scanned += 1
                if chain_id(line.split(b"\t", 1)[0]) in wanted:
                    dest.write(line)
                    matched += 1
        assert proc.wait() == 0
    finally:
        proc.stdout.close()
    result = {"selected": str(target), "source_rows_scanned": scanned, "selected_domains": matched}
    c.save(saved, result)
    return result


def cut(db, selection, boundary):
    saved = OUT / "done/domains.json"
    if saved.exists():
        return c.read(saved)
    wanted_keys = set()
    for line in Path(selection["ordered"]).open("rb"):
        h, cid, key, name = line.rstrip(b"\n").split(b"\t")
        wanted_keys.add(int(key))
    groups = collections.defaultdict(list)
    with gzip.open(boundary["selected"], "rb") as src:
        for line in src:
            r = line.rstrip(b"\n").split(b"\t")
            assert len(r) == 21
            groups[chain_id(r[0])].append((r[0].decode(), r[1].decode(), r[3].decode(), int(r[4]), r[13].decode(),
                                           r[14].decode(), r[15].decode()))

    def offsets(suffix):
        out = {}
        for line in Path(str(db) + suffix + ".index").open():
            key, off, n = map(int, line.split())
            if key in wanted_keys:
                out[key] = (off, n)
        return out
    aa_offsets, ca_offsets = offsets(""), offsets("_ca")
    aa, ca = NativeDB(db), NativeDB(str(db) + "_ca")
    old = c.DOMAINS

    def valid_groups(stats):
        with Path(selection["ordered"]).open("rb") as src:
            for line in src:
                h, cid, key, name = line.rstrip(b"\n").split(b"\t")
                key = int(key)
                if cid not in groups:
                    stats["chain_without_TED"] += 1
                    continue
                if key not in aa_offsets or key not in ca_offsets:
                    stats["missing_structure_index"] += 1
                    continue
                seq = aa.entry(*aa_offsets[key]).rstrip(b"\0\n").upper()
                assert seq and all(65 <= b <= 90 for b in seq), "unsupported encoded AA source payload"
                coords = decode_ca_fast(ca.entry(*ca_offsets[key]), len(seq))
                valid = []
                for tedid, md5, chop, nres, label, level, method in groups[cid]:
                    try:
                        ix = indices(chop)
                    except ValueError:
                        stats["invalid_boundaries"] += 1
                        continue
                    if len(ix) != nres or not len(ix) or max(ix) >= len(seq):
                        stats["length_or_bounds_mismatch"] += 1
                        continue
                    piece = bytes(seq[i] for i in ix)
                    if hashlib.md5(piece).hexdigest() != md5:
                        stats["domain_sequence_MD5_mismatch"] += 1
                        continue
                    if len(ix) <= 3:
                        stats["domain_too_short"] += 1
                        continue
                    valid.append((tedid, piece, np.asarray(coords[ix], dtype="<f4"), chop, md5, label, level, method))
                    stats["valid_domains"] += 1
                if valid:
                    yield name.decode(), key, valid

    folder = OUT / "domains"
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "targets"
    for suffix in ("", "_h", "_ca"):
        for ext in ("", ".index", ".dbtype"):
            shutil.copyfile(str(old) + suffix + ext, str(out) + suffix + ext)
    shutil.copyfile(str(old) + ".lookup", str(out) + ".lookup")
    count = c.count(old)
    stats = collections.Counter()
    with contextlib.ExitStack() as stack:
        data = {s: stack.enter_context(Path(str(out) + s).open("ab")) for s in ("", "_h", "_ca")}
        idx = {s: stack.enter_context(Path(str(out) + s + ".index").open("a")) for s in data}
        names = stack.enter_context(Path(str(out) + ".lookup").open("a"))
        mapping = stack.enter_context((folder / "new-domain-map.tsv").open("w"))
        fa = stack.enter_context((folder / "new-domains.fasta").open("w"))
        mapping.write("domain\tchain\tkey\tchopping\tsequence_md5\tTED_family\tTED_level\tTED_method\n")
        for chain, key, parts in valid_groups(stats):
            for tedid, piece, coords, chop, md5, label, level, method in parts:
                payloads = {"": piece + b"\n\0", "_h": tedid.encode() + b"\n\0",
                            "_ca": np.ascontiguousarray(coords.T, dtype="<f4").tobytes() + b"\0"}
                for s, b in payloads.items():
                    idx[s].write(f"{count}\t{data[s].tell()}\t{len(b)}\n")
                    data[s].write(b)
                names.write(f"{count}\t{tedid}\t0\n")
                mapping.write(f"{tedid}\t{chain}\t{key}\t{chop}\t{md5}\t{label}\t{level}\t{method}\n")
                fa.write(">" + tedid + "\n" + piece.decode() + "\n")
                count += 1
            if count >= GOAL:
                break
    aa.close()
    ca.close()
    assert count >= 4900000, ("insufficient validated selected chains", count)
    result = {"database": str(out), "domains": count, "inherited_domains": c.count(old), "new_domains": count - c.count(old),
              "new_domain_map": str(folder / "new-domain-map.tsv"), "new_FASTA": str(folder / "new-domains.fasta"),
              "counts": stats}
    c.save(saved, result)
    return result


def build(shards=64):
    db = Path(extraction()["database"])
    selection = select(db)
    domain = cut(db, selection, boundaries(selection))
    confirmed = OUT / "references/new-hmm-confirmed-domains.tsv"
    if not confirmed.exists():
        gene3d.write_confirmed(gene3d.label(Path(domain["new_FASTA"]), OUT / "hmm/full", shards), confirmed)
    target = Path(domain["database"])
    pairs = identity.build(target, OUT)
    searched = database.build(target, OUT)   # the Foldseek database with 3Di (_ss) that the searches read
    truth = OUT / "references/target-truth.tsv"
    n, labelled = queries.write_truth(str(target) + ".lookup", [confirmed, gene3d.build()], truth)
    assert n == domain["domains"]
    c.save(OUT / "analysis/truth-inventory.json", {"targets": n, "labelled": labelled, "unlabelled": n - labelled})
    return queries.manifest("ted-g3d-5m", searched, truth, pairs, "ted-gene3d-5m-v1", OUT / "target-preparation")
