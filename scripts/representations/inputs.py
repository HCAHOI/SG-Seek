"""Pinned input packs for representation-only experiments; no search/index changes."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from benchmark import analysis as u
from datasets.ted_g3d.identity import query_db
from algorithms import structure_id
from algorithms.sgseek.index.alphabet_eval import decode_ca_fast

OUT = u.path("grid") / "analysis" / "representations"
ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
CODE = np.full(256, 20, np.uint8)
for _i, _a in enumerate(ALPHABET):
    CODE[ord(_a)] = CODE[ord(_a.lower())] = _i
PAIR_SHA = "76d475202b1a8e66762991ade1c93ddb8e9a80b7ce30085d539f751df9130866"


def save(path, data):
    u.save(path, data)


def lookup(prefix):
    with Path(str(prefix) + ".lookup").open() as f:
        return {int(row[0]): row[1] for row in (line.rstrip("\n").split("\t") for line in f)}


def index(prefix, suffix=""):
    return np.loadtxt(str(prefix) + suffix + ".index", dtype=np.int64, ndmin=2)


def pack(prefix, name, *, wanted=None, neo_index=None, aliases=None, limit=None, ss_prefix=None, vectors_only=False):
    """All CA/AA/3Di from one source record; existing Neo letters mapped by the same ID and residue count."""
    from datasets.scop140.adapter import _known_structure_id
    prefix = str(prefix)
    directory = OUT / "inputs" / (name + ("-profile" if limit else ""))
    record = directory / "input.json"
    if record.exists():
        return u.read(record)
    directory.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    raw_names = lookup(prefix)
    names = {k: (_known_structure_id(n, aliases) if aliases is not None else n) for k, n in raw_names.items()}
    assert all(names.values()) and len(set(names.values())) == len(names)
    aa_index = index(prefix)
    if wanted is not None:
        aa_index = aa_index[np.asarray([names[int(row[0])] in wanted for row in aa_index])]
        assert set(names[int(row[0])] for row in aa_index) == set(wanted)
    total_entries = len(aa_index)
    total_residues = int((aa_index[:, 2] - 2).sum())
    if limit:
        # Evenly spread by original entry position; no score-dependent selection.
        aa_index = aa_index[np.linspace(0, total_entries - 1, min(limit, total_entries), dtype=int)]
    keys = aa_index[:, 0]
    lens = aa_index[:, 2] - 2
    assert np.all(lens >= 3)
    offsets = np.r_[0, np.cumsum(lens)].astype(np.int64)
    ids = [names[int(k)] for k in keys]
    ca_index = {int(k): (int(o), int(n)) for k, o, n in index(prefix, "_ca")}
    ss_prefix = str(ss_prefix or prefix)
    ss_index = {} if vectors_only else {int(k): (int(o), int(n)) for k, o, n in index(ss_prefix, "_ss")}
    ss_keys = None
    ss_aa_index = None
    if ss_prefix != prefix:
        by_name = {structure_id(n): k for k, n in lookup(ss_prefix).items()}
        assert {structure_id(n) for n in ids} <= by_name.keys()
        ss_keys = {int(k): by_name[structure_id(n)] for k, n in zip(keys, ids)}
        ss_aa_index = {int(k): (int(o), int(n)) for k, o, n in index(ss_prefix)}
    neo = None
    if neo_index is not None:
        from algorithms.sgseek import coarse_letters
        target = Path(neo_index) / (Path(neo_index).name + "-sclu-gpu")
        nk, no, nt = coarse_letters.targets_of(neo_index, target)
        members = str(target) + "_seq" if Path(str(target) + "_seq.lookup").exists() else str(target)
        target_names = {int(k): structure_id(n) for k, n in lookup(members).items()}
        ni = {target_names[int(k)]: i for i, k in enumerate(nk)}
        assert {structure_id(n) for n in ids} <= ni.keys()
        neo = no, nt, ni
    ca = np.lib.format.open_memmap(directory / "ca.npy", mode="w+", dtype=np.float32, shape=(int(offsets[-1]), 3))
    features = np.lib.format.open_memmap(directory / "features.npy", mode="w+", dtype=np.uint8, shape=(int(offsets[-1]), 4))
    features[:, :2] = 255  # Query Neo letters are filled by the exact frozen native encoder later.
    aa_ascii = np.lib.format.open_memmap(directory / "aa-ascii.npy", mode="w+", dtype=np.uint8, shape=(int(offsets[-1]),))
    metadata_seconds = time.monotonic() - began
    active = time.monotonic()
    with open(prefix, "rb") as af, open(ss_prefix + "_ss" if not vectors_only else prefix, "rb") as sf, open(prefix + "_ca", "rb") as cf, open(ss_prefix, "rb") as saf:
        for j, (key, ao, an) in enumerate(aa_index):
            key, ao, an = int(key), int(ao), int(an)
            lo, hi = int(offsets[j]), int(offsets[j + 1])
            af.seek(ao); aa = af.read(an).rstrip(b"\0\n")
            sskey = ss_keys[key] if ss_keys is not None else key
            if vectors_only:
                ss = b"X" * len(aa)
            else:
                so, sn = ss_index[sskey]; sf.seek(so); ss = sf.read(sn).rstrip(b"\0\n")
            if ss_aa_index is not None:
                sao, san = ss_aa_index[sskey]; saf.seek(sao); saa = saf.read(san).rstrip(b"\0\n")
                assert len(saa) == len(aa) and np.array_equal(CODE[np.frombuffer(saa, np.uint8)], CODE[np.frombuffer(aa, np.uint8)])
            co, cn = ca_index[key]; cf.seek(co); xyz = decode_ca_fast(cf.read(cn), len(aa))
            assert len(aa) == len(ss) == hi - lo and xyz.shape == (hi - lo, 3)
            ca[lo:hi] = xyz
            aa_ascii[lo:hi] = np.frombuffer(aa, np.uint8)
            features[lo:hi, 2] = CODE[np.frombuffer(ss, np.uint8)]
            features[lo:hi, 3] = CODE[np.frombuffer(aa, np.uint8)]
            if neo is not None:
                no, nt, ni = neo; at = ni[structure_id(ids[j])]
                assert int(no[at + 1] - no[at]) == hi - lo
                features[lo:hi, :2] = nt[:, int(no[at]):int(no[at + 1])].T
    for array in (ca, features, aa_ascii):
        array.flush()
    np.save(directory / "ids.npy", np.asarray(ids, dtype=f"S{max(map(len, ids))}"))
    np.save(directory / "offsets.npy", offsets)
    np.save(directory / "keys.npy", keys)
    result = dict(name=name, source=prefix, directory=str(directory), structures=len(ids), residues=int(offsets[-1]),
        total_source_structures=total_entries, total_source_residues=total_residues,
        source_lookup_sha256=u.digest(Path(prefix + ".lookup")), source_index_sha256=u.digest(Path(prefix + ".index")),
        source_ca_index_sha256=u.digest(Path(prefix + "_ca.index")), neo_index=str(neo_index) if neo_index else None,
        ss_source=ss_prefix if not vectors_only else None,
        ss_source_index_sha256=u.digest(Path(ss_prefix + "_ss.index")) if not vectors_only else None, vectors_only=vectors_only,
        feature_columns=["Neo_a", "Neo_b", "3Di", "AA"], feature_alphabet=ALPHABET,
        metadata_seconds=metadata_seconds, active_seconds=time.monotonic() - active,
        seconds=time.monotonic() - began, bytes=sum(p.stat().st_size for p in directory.glob("*.npy")), revision=u.REV)
    save(record, result)
    u.log("INPUT PACK " + json.dumps({k: result[k] for k in ("name", "structures", "residues", "seconds", "bytes")}))
    return result


def sized_pack(prefix, name, **kwargs):
    if (OUT / "inputs" / name / "input.json").exists():
        return u.read(OUT / "inputs" / name / "input.json")
    probe = pack(prefix, name, limit=1024, **kwargs)
    ratio = probe["total_source_residues"] / probe["residues"]
    gate = dict(profile=probe, projected_seconds=probe["metadata_seconds"] + probe["active_seconds"] * ratio,
                projected_bytes=probe["bytes"] * ratio, free_bytes=shutil.disk_usage(OUT).free,
                cpu_threads=16, source_structures=probe["total_source_structures"])
    gate["passed"] = gate["projected_seconds"] <= 28800 and gate["projected_bytes"] < gate["free_bytes"] / 2
    save(OUT / "gates" / (name + "-inputs.json"), gate)
    assert gate["passed"], gate
    return pack(prefix, name, **kwargs)


def prepare(which):
    p = u.setup()
    OUT.mkdir(exist_ok=True)
    save(OUT / "launch-sizing.json", dict(work_structures=1700000, projected_seconds=600,
         cpu_threads=16, projected_bytes=12 << 30, decision="Frozen input extraction; per-pack profile gates before full extraction"))
    if which == "small":
        for ds in ("scop140", "cath34k"):
            meta = p.dataset(ds)
            targets = sized_pack(meta["target_dir"], ds + "-targets", neo_index=u.index_for(p, ds))
            assert targets["structures"] == meta["target_count"]
            if ds == "cath34k":
                qdb = query_db()
            else:
                qdb = OUT / "query-db" / ds / "queries"
                if not Path(str(qdb) + ".dbtype").exists():
                    qdb.parent.mkdir(parents=True, exist_ok=True)
                    subprocess.run([str(p.FS), "createdb", meta["query_dir"], str(qdb), "--threads", "16"], check=True,
                                   stdout=(qdb.parent / "createdb.log").open("w"), stderr=subprocess.STDOUT)
            queries = sized_pack(qdb, ds + "-queries", aliases=meta["query_aliases"])
            assert queries["structures"] == meta["query_count"]
        sized_pack(query_db(), "ted-pairs-queries")
    else:
        ds = which
        result = sized_pack(p.dataset(ds)["target_dir"], ds + "-targets", vectors_only=True)
        assert result["structures"] == p.dataset(ds)["target_count"]
        if ds == "afdb590k-top1000":
            from datasets.reference_free import structure_files
            meta=p.dataset(ds);qdb=OUT/"query-db"/ds/"queries"
            if not Path(str(qdb)+".dbtype").exists():
                qdb.parent.mkdir(parents=True,exist_ok=True)
                with (qdb.parent/"createdb.log").open("w") as log:
                    subprocess.run([str(p.FS),"createdb",meta["query_dir"],str(qdb),"--threads","16"],check=True,stdout=log,stderr=subprocess.STDOUT)
            aliases={n:n for n in structure_files(Path(meta["query_dir"]))}
            record=sized_pack(qdb,ds+"-queries",aliases=aliases,vectors_only=True)
            assert record["structures"]==meta["query_count"]
    save(OUT / "done" / (which + "-inputs.json"), dict(status="complete", revision=u.REV))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("which", choices=["small", "ted-g3d", "afdb590k-top1000"])
    args = parser.parse_args()
    os.nice(15)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:16])   # at most 16 of the available CPUs
    prepare(args.which)
