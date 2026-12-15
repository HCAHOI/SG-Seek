"""Gene3D superfamily labels by the standard sequence-HMM workflow (Gene3D CURRENT_RELEASE): hmmsearch of every
domain against the Gene3D HMM library (-Z 1e7, domE/incdomE 1e-3), cath-resolve-hits (HMM coverage 80, bitscore 25),
the official assignment script (gene3d_assign.py), then per domain the resolved family with the largest boundary
overlap (ties: E-value, bits, family, match); a domain is labelled when that overlap is >= 0.8.

The library is scanned in contiguous model shards in parallel (same hits as one whole-library run) and the shards'
outputs are merged in model order into cath-resolve-hits through a FIFO.

Tools (configs/paths.toml): `hmmsearch` (HMMER 3.4) and `cath_resolve_hits`.
"""
import concurrent.futures
import csv
import hashlib
import os
import shutil
import stat
import tarfile
import threading
import urllib.request
from pathlib import Path

from benchmark.config import path
from . import common as c

BASE = "https://download.cathdb.info/gene3d/CURRENT_RELEASE/"
E = c.GENE3D / "E"
ASSIGN = Path(__file__).with_name("gene3d_assign.py")
MODELS = 66720


def tools():
    return path("hmmsearch"), path("cath_resolve_hits")


def library():
    """The HMM library (hmms/main.hmm) and the assignment script's inputs, downloaded once."""
    for rel, dest in [("current_release_version.txt", "source/current_release_version.txt"),
                      ("gene3d_hmmsearch/discontinuous/discontinuous_regs.pkl.py3", "discontinuous/discontinuous_regs.pkl"),
                      ("gene3d_hmmsearch/cath_release/cath-domain-list.txt", "cath_release/cath-domain-list.txt")]:
        c.download(BASE + rel, E / dest)
    main = E / "hmms/main.hmm"
    if not main.exists():
        archive = c.download(BASE + "gene3d_hmmsearch/hmms.tar.gz", E / "source/hmms.tar.gz")
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                if member.name == "hmms/main.hmm":
                    main.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as src, main.with_suffix(".part").open("wb") as dst:
                        shutil.copyfileobj(src, dst, 8 << 20)
                    main.with_suffix(".part").replace(main)
                    break
    return main


def split_models(work, shards):
    """Contiguous complete HMM records in `shards` files of about equal size; every model exactly once."""
    root = work / f"models{shards}"
    saved = root / "models.json"
    if saved.exists():
        return c.read(saved)
    root.mkdir(parents=True, exist_ok=True)
    source = library()
    goal = source.stat().st_size / shards
    paths, names, buffer, part, size, out = [], [], bytearray(), 0, 0, None
    original, joined = hashlib.sha256(), hashlib.sha256()
    with source.open("rb") as f:
        for line in f:
            original.update(line)
            buffer.extend(line)
            if line.startswith(b"NAME "):
                names.append(line.split()[1].decode())
            if line.strip() == b"//":
                if out is None:
                    p = root / f"{part:02d}.hmm"
                    out = p.open("wb")
                    paths.append(str(p))
                    size = 0
                out.write(buffer)
                joined.update(buffer)
                size += len(buffer)
                buffer.clear()
                if size >= goal and part < shards - 1:
                    out.close()
                    out = None
                    part += 1
    if out:
        out.close()
    assert not buffer and len(paths) == shards and len(names) == MODELS and original.hexdigest() == joined.hexdigest()
    result = {"paths": paths, "models": len(names), "source": str(source)}
    c.save(saved, result)
    return result


def stitch(parts, sink):
    """The shards' hmmsearch outputs as one: the first file's prologue, every Query block in order, the last footer."""
    for i, p in enumerate(parts):
        active, prefix, footer = False, [], []
        for line in Path(p).open():
            if line.startswith("Query:"):
                if i == 0 and prefix:
                    sink.writelines(prefix)
                    prefix = []
                active, footer = True, []
            if active:
                sink.write(line)
                if line.strip() == "//":
                    active = False
            elif not line.startswith("Query:"):
                if i == 0:
                    prefix.append(line)
                footer.append(line)
        if i == len(parts) - 1:
            sink.writelines(footer)


def resolve(parts, work):
    """cath-resolve-hits on the stitched shards, streamed through a FIFO (the merged text is never written)."""
    if (work / "resolve/execution.json").exists():
        return c.read(work / "resolve/execution.json")
    _, crh = tools()
    fifo = work / "merged-hmmsearch.pipe"
    if not fifo.exists():
        os.mkfifo(fifo)
    assert stat.S_ISFIFO(fifo.stat().st_mode)
    failure = []

    def producer():
        try:
            with fifo.open("w", buffering=8 << 20) as f:
                stitch(parts, f)
        except Exception as ex:  # surfaced after the consumer ends
            failure.append(repr(ex))
    thread = threading.Thread(target=producer, daemon=True)
    thread.start()
    execution = c.command([crh, "--min-dc-hmm-coverage=80", "--worst-permissible-bitscore", "25", "--output-hmmer-aln",
                           "--input-format", "hmmsearch_out", fifo], work / "resolve")
    thread.join()
    assert not failure, failure
    return execution


def label(fasta, work, shards=32):
    """hmmsearch (shards in parallel), resolve and assign for the domains of `fasta`; returns {domain: best hit}."""
    hmmsearch, _ = tools()
    work.mkdir(parents=True, exist_ok=True)
    models = split_models(c.GENE3D / "hmm", shards)

    def scan(item):
        i, model = item
        root = work / f"shard-{i:02d}"
        root.mkdir(exist_ok=True)
        c.command([hmmsearch, "-Z", "10000000", "--domE", ".001", "--incdomE", ".001", "--cpu", "0", "--domtblout",
                   root / "hits.domtbl", "-o", root / "hits.hmmsearch", model, fasta], root / "scan")
    with concurrent.futures.ThreadPoolExecutor(max_workers=shards) as pool:
        list(pool.map(scan, enumerate(models["paths"])))
    resolve([work / f"shard-{i:02d}/hits.hmmsearch" for i in range(shards)], work)
    resolved = work / "resolved.crh"
    if not resolved.exists():
        shutil.copyfile(work / "resolve/stdout.txt", resolved)
    c.command([c.python(), ASSIGN, resolved], work / "assign", cwd=E)   # reads ./discontinuous and ./cath_release
    return best_hits(fasta, Path(str(resolved) + ".csv"))


def lengths_of(fasta):
    out, name = {}, None
    for line in Path(fasta).open():
        if line.startswith(">"):
            name = line[1:].strip()
            out[name] = 0
        else:
            out[name] += len(line.strip())
    return out


def best_hits(fasta, assigned):
    lengths = lengths_of(fasta)
    best = {}
    with Path(assigned).open() as f:
        for r in csv.reader(f):
            if not r or r[0].startswith("#"):
                continue
            q, family, bits, bounds, evalue = r[2], r[1], float(r[4]), r[6], float(r[9])
            assert evalue <= .001 and bits >= 25
            positions = set()
            for part in bounds.split(","):
                a, b = map(int, part.split("-"))
                positions.update(range(a, b + 1))
            assert positions and min(positions) >= 1 and max(positions) <= lengths[q]
            hit = {"family": family, "evalue": evalue, "bits": bits, "bounds": bounds, "overlap": len(positions) / lengths[q]}
            key = (-hit["overlap"], evalue, -bits, family, r[3])
            if q not in best or key < best[q][0]:
                best[q] = (key, hit)
    return {q: hit for q, (_, hit) in best.items()}


def write_confirmed(hits, dest):
    """domain -> superfamily for the domains whose best resolved family covers >= 0.8 of the domain."""
    confirmed = {}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as out:
        out.write("domain\tsuperfamily\tevalue\tresolved_boundary_overlap\tresolved_bounds\n")
        for q in sorted(hits):
            h = hits[q]
            if h["overlap"] >= .8:
                confirmed[q] = h["family"]
                out.write(f"{q}\t{h['family']}\t{h['evalue']}\t{h['overlap']}\t{h['bounds']}\n")
    return confirmed


def domains_fasta(db, dest):
    names = {int(r.split("\t")[0]): r.split("\t")[1] for r in Path(str(db) + ".lookup").read_text().splitlines()}
    with Path(db).open("rb") as src, dest.open("w") as out:
        for line in Path(str(db) + ".index").open():
            key, offset, size = map(int, line.split())
            src.seek(offset)
            out.write(">" + names[key] + "\n" + src.read(size).rstrip(b"\0\n").decode() + "\n")
    return dest


def build(shards=32):
    """Labels of the TED-G3D 1M domains: gene3d/ted/hmm-confirmed-domains.tsv."""
    dest = c.GENE3D / "ted/hmm-confirmed-domains.tsv"
    if dest.exists():
        return dest
    fasta = E / "all-domains.fasta"
    if not fasta.exists():
        E.mkdir(parents=True, exist_ok=True)
        domains_fasta(c.DOMAINS, fasta.with_suffix(".part")).replace(fasta)
    write_confirmed(label(fasta, E / "runs/full", shards), dest)
    return dest
