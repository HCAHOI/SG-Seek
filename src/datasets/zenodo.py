"""The processed datasets as one Zenodo record: one <dataset>.tar.zst each, unpacking to data/processed/<dataset>/.

    python -m datasets.zenodo fetch DATASET                       # download and unpack (users)
    python -m datasets.zenodo fetch training                      # the encoder's training data, into {paths.data}/training
    python -m datasets.zenodo pack DATASET OUT [--extra NAME=PATH ...]   # how each archive was made
    python -m datasets.zenodo pack-training DATA HOLDOUT OUT       # the training archive (models/README.md)
    python -m datasets.zenodo upload --title TITLE FILE ...       # a draft deposition (ZENODO_API_KEY), DOI reserved

An archive larger than PART bytes is stored as <dataset>.tar.zst.part00, .part01, ... (consecutive byte ranges);
fetch concatenates them. An archive holds the manifest (search.json, every path relative) and the files it names: queries/, db/ (the Foldseek
target database), structures/, evaluation/, truth.tsv, identity95.json, pairs.tsv, as the dataset uses them. TM-align is
not shipped: fetch copies the configured one into evaluation/ (process_datasets.evaluation_tmalign).
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import subprocess
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmark.config import path
from datasets import manifest

RECORD = 24297843   # the data record (10.5281/zenodo.24297843)
API = "https://zenodo.org/api"
AGENT = {"User-Agent": "sgseek-datasets/1.0"}   # Zenodo refuses requests without one
COMPONENTS = ("", "_ca", "_h", "_ss")
EVALUATION = ("evaluate_ordered_lists.pl", "combinetable.pdb70", "scope_140_targets.list", "pdb70_and_scope.list")
RENAME = {"query_dir": "queries", "structure_dir": "structures", "truth": "truth.tsv",
          "identity_pairs": "identity95.json", "pairs": "pairs.tsv"}
TOOLS = ("TMalign", "TMalign_batch")
PART = 2 << 30   # bytes per uploaded part
ATTEMPTS = 5


def compact_database(prefix: Path, dest: Path) -> None:
    """A standalone copy of a Foldseek database holding only the entries its index lists (a database that shares the
    data files of a larger library otherwise carries all of it): createsubdb --subdb-mode 0 per component."""
    keys = dest.parent / f"{dest.name}.keys"
    keys.write_text("".join(line.split("\t", 1)[0] + "\n" for line in open(f"{prefix}.index")))
    for suffix in COMPONENTS:
        if Path(f"{prefix}{suffix}.dbtype").exists():
            subprocess.run([str(path("foldseek")), "createsubdb", str(keys), f"{prefix}{suffix}", f"{dest}{suffix}",
                            "--subdb-mode", "0", "-v", "1"], check=True, stdout=subprocess.DEVNULL)
    # createsubdb leaves <dest>.lookup (and .source) as symlinks to the source's files: writing through one would
    # truncate the source database's own file, so the links are removed and real files written in their place.
    for ext in (".lookup", ".source", "_mapping", "_taxonomy"):   # the last two: Foldseek's taxonomy, never read here
        if os.path.islink(f"{dest}{ext}"):
            os.unlink(f"{dest}{ext}")
    wanted = set(keys.read_text().split())
    with open(f"{prefix}.lookup") as src, open(f"{dest}.lookup.tmp", "w") as out:
        out.writelines(line for line in src if line.split("\t", 1)[0] in wanted)
    os.replace(f"{dest}.lookup.tmp", f"{dest}.lookup")
    if Path(f"{prefix}.source").exists():
        shutil.copyfile(f"{prefix}.source", f"{dest}.source")
    links = [str(f) for f in dest.parent.glob(f"{dest.name}*") if f.is_symlink()]
    assert not links, f"compact_database left links to the source database: {links}"
    keys.unlink()


def stage(dataset: str, out: Path, extra: dict[str, Path]) -> Path:
    """out/<dataset>/: links to the manifest's files under their archive names, and the relative manifest."""
    meta = manifest.read(dataset)
    root = out / dataset
    root.mkdir(parents=True)
    record = {}
    for key, value in meta.items():
        if key in TOOLS:
            continue
        if key in ("target_dir", "packed_structure_db"):
            prefix = Path(value)
            (root / "db").mkdir(exist_ok=True)
            if not Path(f"{root / 'db' / prefix.name}.index").exists():
                compact_database(prefix, root / "db" / prefix.name)
            record[key] = f"db/{prefix.name}"
        elif key in RENAME or key in EVALUATION:
            name = RENAME.get(key) or f"evaluation/{key}"
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).symlink_to(Path(value))
            record[key] = name
        elif isinstance(value, str) and os.path.isabs(value):
            continue   # a provenance note naming a machine location
        else:
            record[key] = value
    for name, source in extra.items():
        (root / name).symlink_to(source)
        if name == "structures":
            record["structure_dir"] = "structures"
    (root / "search.json").write_text(json.dumps(record, indent=2) + "\n")
    return root


def self_contained(root: Path) -> bool:
    """A processed dataset directory holding every file its manifest names (relative paths inside it), no links."""
    if not (root / "search.json").is_file():
        return False
    meta = json.loads((root / "search.json").read_text())
    for key in manifest.PATH_FIELDS:
        value = meta.get(key)
        if isinstance(value, str) and (os.path.isabs(value) or value.startswith(("{", "~", ".."))):
            return False
    return not any(os.path.islink(os.path.join(d, n)) for d, dirs, files in os.walk(root) for n in dirs + files)


def pack(dataset: str, out: Path, extra: dict[str, Path], level: int = 10) -> Path:
    """The archive of data/processed/<dataset>/ as it is when self-contained, else of a staged copy (stage())."""
    own = path("data") / "processed" / dataset
    contained = not extra and self_contained(own)
    staged = own if contained else stage(dataset, out / "stage", extra)
    archive = out / f"{dataset}.tar.zst"
    # TM-align is not shipped (fetch installs the configured one into evaluation/): of evaluation/, only the
    # evaluators' own files, and no evaluation/ at all when it holds nothing else
    tools = []
    if contained and (staged / "evaluation").is_dir():
        files = sorted((staged / "evaluation").glob("*"))
        tools = [f"--exclude=./evaluation/{f.name}" for f in files if f.name not in EVALUATION]
        if len(tools) == len(files):
            tools = ["--exclude=./evaluation"]
    tar = subprocess.Popen(["tar", "-C", str(staged), *tools, "-chf", "-", "."], stdout=subprocess.PIPE)
    subprocess.run(["zstd", "-q", "-T0", f"-{level}", "--long=27", "-o", str(archive)], stdin=tar.stdout, check=True)
    if tar.wait() != 0:
        raise RuntimeError(f"tar of {staged} failed")
    if not contained:
        shutil.rmtree(staged)   # links and the compacted database copy
    return archive


TRAINING = ("pairs-train.tsv", "hard-negatives.tsv", "convention.json", "homologues/homolog-pairs-train-queries.tsv",
            "homologues/train-queries.txt", "homologues/measure-queries.txt")


def pack_training(data: Path, holdout: Path, out: Path, level: int = 10) -> Path:
    """training.tar.zst: what the training steps of models/README.md read. The training pool (pool-clean) and the holdout
    structures (holdout/truth-targets) as standalone Foldseek databases, the holdout's truth rows, the training pairs, hard
    negatives and homologue pairs."""
    root = out / "stage" / "training"
    (root / "holdout").mkdir(parents=True)
    (root / "homologues").mkdir()
    compact_database(data / "pool-clean", root / "pool-clean")
    compact_database(holdout / "truth-targets", root / "holdout" / "truth-targets")
    for name in TRAINING:
        shutil.copyfile(data / name, root / name)
    for name in ("truth.tsv", "convention.json"):
        shutil.copyfile(holdout / name, root / "holdout" / name)
    archive = out / "training.tar.zst"
    tar = subprocess.Popen(["tar", "-C", str(root), "-cf", "-", "."], stdout=subprocess.PIPE)
    subprocess.run(["zstd", "-q", "-T0", f"-{level}", "--long=27", "-o", str(archive)], stdin=tar.stdout, check=True)
    if tar.wait() != 0:
        raise RuntimeError(f"tar of {root} failed")
    shutil.rmtree(root.parent)
    return archive


def _request(method: str, url: str, token: str, body=None, headers=None):
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                                          **AGENT, **(headers or {})})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read() or b"{}")


def create_draft(token: str, title: str, description: str) -> dict:
    """A new draft deposition with a reserved DOI: {id, bucket, doi}."""
    meta = {"metadata": {"title": title, "upload_type": "dataset", "description": description, "prereserve_doi": True,
                         "creators": [{"name": "SG-Seek authors"}]}}
    d = _request("POST", f"{API}/deposit/depositions", token, meta)
    return {"id": d["id"], "bucket": d["links"]["bucket"], "doi": d["metadata"]["prereserve_doi"]["doi"]}


class _Slice:
    """bytes [start, start + size) of an open file, read as a stream."""

    def __init__(self, f, start: int, size: int):
        f.seek(start)
        self.f, self.left = f, size

    def read(self, n: int = -1) -> bytes:
        n = self.left if n < 0 else min(n, self.left)
        data = self.f.read(n)
        self.left -= len(data)
        return data


def _put(bucket: str, name: str, file: Path, start: int, size: int, token: str) -> None:
    url = urllib.parse.urlparse(f"{bucket}/{name}")
    conn = http.client.HTTPSConnection(url.netloc, timeout=3600)
    with open(file, "rb") as f:
        conn.request("PUT", url.path, body=_Slice(f, start, size),
                     headers={"Authorization": f"Bearer {token}", "Content-Type": "application/octet-stream",
                              "Content-Length": str(size), **AGENT})
        r = conn.getresponse()
        body = r.read()
    if r.status >= 500:   # Zenodo overloaded: retried like a dropped connection
        raise http.client.HTTPException(f"upload of {name}: {r.status} {body[:300]!r}")
    if r.status >= 300:
        raise RuntimeError(f"upload of {name}: {r.status} {body[:300]!r}")


def _put_retried(bucket: str, name: str, file: Path, start: int, size: int, token: str) -> None:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            _put(bucket, name, file, start, size, token)
            print("uploaded", name, flush=True)
            return
        except (OSError, http.client.HTTPException) as e:
            if attempt == ATTEMPTS:
                raise
            print(f"{name}: attempt {attempt} failed ({e!r}), retrying", flush=True)


def upload(bucket: str, file: Path, token: str, jobs: int = 4) -> None:
    """One file into the deposition's bucket, streamed; above PART bytes as numbered parts sent over `jobs`
    connections. Each part is retried ATTEMPTS times (a dropped connection otherwise loses hours of a large upload)."""
    total = file.stat().st_size
    pieces = [(file.name, 0, total)] if total <= PART else \
        [(f"{file.name}.part{i:02d}", start, min(PART, total - start)) for i, start in enumerate(range(0, total, PART))]
    with ThreadPoolExecutor(jobs) as pool:
        for done in [pool.submit(_put_retried, bucket, name, file, start, size, token)
                     for name, start, size in pieces]:
            done.result()


def _files(record: str) -> list[str]:
    with urllib.request.urlopen(urllib.request.Request(f"{API}/records/{record}", headers=AGENT)) as r:
        return [f["key"] for f in json.loads(r.read())["files"]]


def fetch(dataset: str, record: str | None = None, archive: list[Path] | None = None) -> Path:
    """Download <dataset>.tar.zst of the record (or read the local ARCHIVE files, its parts in order) and unpack it as
    data/processed/<dataset>/."""
    training = dataset == "training"
    dest = path("data") / ("training" if training else f"processed/{dataset}")
    if (dest / ("pairs-train.tsv" if training else "search.json")).exists():
        return dest
    if archive:
        sources = [lambda f=f: open(f, "rb") for f in archive]
    else:
        record = record or RECORD
        if not record:
            raise SystemExit("no Zenodo record configured (datasets.zenodo.RECORD); pass --record or --archive")
        names = sorted(n for n in _files(record) if n == f"{dataset}.tar.zst" or n.startswith(f"{dataset}.tar.zst.part"))
        if not names:
            raise SystemExit(f"record {record} has no {dataset}.tar.zst")
        sources = [lambda n=n: urllib.request.urlopen(urllib.request.Request(
            f"https://zenodo.org/records/{record}/files/{n}?download=1", headers=AGENT)) for n in names]
    dest.mkdir(parents=True, exist_ok=True)
    unpack = subprocess.Popen(["tar", "-C", str(dest), "-xf", "-", "--use-compress-program", "zstd -d --long=27"],
                              stdin=subprocess.PIPE)
    for source in sources:   # the parts in order are the archive
        with source() as src:
            shutil.copyfileobj(src, unpack.stdin, 8 << 20)
    unpack.stdin.close()
    if unpack.wait() != 0:
        raise RuntimeError(f"unpacking {dataset} into {dest} failed")
    if training:
        return dest
    meta = json.loads((dest / "search.json").read_text())
    if dataset in ("pdb20", "afdb590k-top1000", "homstrad"):   # the TM-align -I evaluators
        from datasets.process_datasets import evaluation_tmalign
        evaluation_tmalign(dest / "evaluation")
        meta["TMalign"] = "evaluation/TMalign"
        (dest / "search.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("dataset")
    f.add_argument("--record")
    f.add_argument("--archive", type=Path, nargs="+", help="local archive files (its parts in order) instead of the record")
    p = sub.add_parser("pack")
    p.add_argument("dataset")
    p.add_argument("out", type=Path)
    p.add_argument("--extra", action="append", default=[], help="NAME=PATH, a further file or folder of the archive")
    p.add_argument("--level", type=int, default=10)
    t = sub.add_parser("pack-training")
    t.add_argument("data", type=Path, help="the training data directory (pool-clean, pairs-train.tsv, ...)")
    t.add_argument("holdout", type=Path, help="the holdout directory (truth-targets, truth.tsv)")
    t.add_argument("out", type=Path)
    u = sub.add_parser("upload")
    u.add_argument("--title", required=True)
    u.add_argument("--description", default="Processed benchmark datasets of SG-Seek; unpack with python -m datasets.zenodo fetch.")
    u.add_argument("--deposition", help="an existing draft's id and bucket as ID,BUCKET (else a new draft)")
    u.add_argument("--jobs", type=int, default=4, help="parts sent at once")
    u.add_argument("files", type=Path, nargs="+")
    a = parser.parse_args()
    if a.cmd == "fetch":
        print(fetch(a.dataset, a.record, a.archive))
    elif a.cmd == "pack-training":
        print(pack_training(a.data, a.holdout, a.out))
    elif a.cmd == "pack":
        extra = dict((k, Path(v)) for k, v in (e.split("=", 1) for e in a.extra))
        print(pack(a.dataset, a.out, extra, a.level))
    else:
        token = os.environ["ZENODO_API_KEY"]
        if a.deposition:
            dep_id, bucket = a.deposition.split(",", 1)
            draft = {"id": dep_id, "bucket": bucket}
        else:
            draft = create_draft(token, a.title, a.description)
            print(json.dumps(draft))
        for file in a.files:
            upload(draft["bucket"], file, token, a.jobs)


if __name__ == "__main__":
    main()
