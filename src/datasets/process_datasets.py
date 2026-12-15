"""Build a processed dataset (data/processed/<name>/search.json and its files):

    python -m datasets.process_datasets --dataset scop140 | cath34k | pdb20 | afdb590k-top1000 | ted-g3d | ted-g3d-5m | homstrad

Order: scop140, cath34k, pdb20, afdb590k-top1000, then ted-g3d (it needs cath34k's queries and the AFDB Swiss-Prot
database) and ted-g3d-5m. Raw locations and sources are in configs/datasets.toml."""
from __future__ import annotations

import argparse
import gzip
import os
import shutil
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
from algorithms import structure_id
from benchmark.config import load_config, path as config_path
from datasets.manifest import portable, write as manifest_write

QUERY_COUNT, TARGET_COUNT = 140, 15211
SCOP140_INPUT_VERSION = "rcsb-first-model-v1"


def first_model(lines: Iterable[str]) -> Iterator[str]:
    seen: set[tuple[str, str, str]] = set()
    previous: tuple[str, str, str] | None = None
    for line in lines:
        if line.startswith("ENDMDL") and seen:
            break
        if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
            residue = line[21], line[22:26], line[26]
            if residue in seen and residue != previous:
                break
            seen.add(residue)
            previous = residue
        yield line
    yield "END\n"


def pdb_chain(path: Path, chain: str) -> tuple[list[str], int]:
    with gzip.open(path, "rt") as source:
        lines = [line for line in first_model(source)
                 if line.startswith(("ATOM  ", "HETATM")) and line[21] == chain]
    atoms = [line for line in lines
             if line.startswith("ATOM  ") and line[12:16] == " CA " and line[16] in " A"]
    residues = [line[21:27] for line in atoms]
    if not atoms or len(residues) != len(set(residues)):
        raise ValueError(f"{path.name} chain {chain}: empty chain or repeated CA residue identifiers")
    return lines + ["TER\n", "END\n"], len(atoms)


def query_aliases(path: Path) -> dict[str, str]:
    aliases = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        query, _, domain = line.split()[:3]
        aliases[structure_id(query)] = aliases[structure_id(domain)] = structure_id(domain)
    return aliases


def process_scop140(directory: Path, output: Path) -> Path:
    files = {name: next(directory.rglob(name)) for name in (
        "evaluate_ordered_lists.pl", "combinetable.pdb70",
        "scope_140_targets.list", "pdb70_and_scope.list",
    )}
    queries = sorted(path for path in next(directory.rglob("scope140_pdb")).iterdir() if path.is_file())
    # The distributed chain files omit four-digit residue numbers and model separators.
    target_source = directory / "rcsb_pdb"
    target_ids = [line.split()[0] for line in files["pdb70_and_scope.list"].read_text().splitlines() if line.strip()]
    query_rows = files["scope_140_targets.list"].read_text().splitlines()
    if len(queries) != QUERY_COUNT or len([line for line in query_rows if line.strip()]) != QUERY_COUNT or len(set(target_ids)) != TARGET_COUNT or len(target_ids) != TARGET_COUNT:
        raise ValueError(f"SCOP140 size mismatch: expected {QUERY_COUNT} queries and {TARGET_COUNT} targets")
    if any(not (target_source / f"{identifier[:4]}.pdb.gz").is_file() for identifier in target_ids):
        from datasets.scop140.download import download_all
        download_all(directory)
    output.mkdir(parents=True)
    for subdir in ("queries", "structures", "evaluation"):
        (output / subdir).mkdir()
    for query in queries:
        with query.open() as source:
            lines = [line for line in first_model(source) if not line.startswith("MODEL ")]
        (output / "queries" / query.name).write_text("".join(lines))
    lengths = {}
    for identifier in target_ids:
        lines, lengths[identifier] = pdb_chain(target_source / f"{identifier[:4]}.pdb.gz", identifier[4:])
        (output / "structures" / f"{identifier}.pdb").write_text("".join(lines))
    for name, source in files.items():
        shutil.copy2(source, output / "evaluation" / name)
    db, skipped = target_db(sorted((output / "structures").iterdir()), output)
    if skipped:
        raise ValueError(f"createdb skipped {skipped}")
    return manifest_write(output / "search.json", {
        "query_dir": output / "queries",
        "target_dir": output / db, "structure_dir": output / "structures",
        "query_count": len(queries), "target_count": len(target_ids),
        "input_version": SCOP140_INPUT_VERSION,
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "target_source": portable(target_source, output),
        "target_lengths": lengths,
        "query_aliases": query_aliases(files["scope_140_targets.list"]),
        "target_aliases": {structure_id(name): structure_id(name) for name in target_ids},
        **{name: output / "evaluation" / name for name in files},
    })


# CATH v4.4.0 S40: 550 queries (one per superfamily) against the other 34,103 S40 domains.
def process_cath34k(directory: Path, output: Path) -> Path:
    return process_cath(directory, output, "db/cath34k",
                        "CATH v4.4.0 S40 domains (cath-dataset-nonredundant-S40) less the queries, alone")


def process_cath(directory: Path, output: Path, target_dir: str, target_source: str) -> Path:
    import tarfile
    from datasets.cath import read_codes, select, tables
    processed = directory.parents[1] / "processed"
    excluded = {line.split()[2][1:5] for line in (processed / "scop140/evaluation/scope_140_targets.list").read_text().splitlines() if line.strip()}
    excluded |= scop140_disjoint_entries(processed / "scop140")
    codes = read_codes(directory / "cath-domain-list.txt", directory / "cath-dataset-nonredundant-S40.list")
    queries, counts = select(codes, excluded)
    output.mkdir(parents=True)
    (output / "queries").mkdir()
    (output / "evaluation").mkdir()
    wanted = {q for q, _ in queries}
    with tarfile.open(directory / "cath-dataset-nonredundant-S40.pdb.tgz") as archive:
        for member in archive:
            if member.isfile() and Path(member.name).name in wanted:
                (output / "queries" / f"{Path(member.name).name}.pdb").write_bytes(archive.extractfile(member).read())
    if len(list((output / "queries").iterdir())) != len(queries):
        raise FileNotFoundError("a query's domain is missing from the S40 archive")
    combinetable, query_list = tables(codes, queries)
    (output / "evaluation" / "combinetable.pdb70").write_text(combinetable)
    (output / "evaluation" / "queries.list").write_text(query_list)
    rows = [line.split("\t") for line in combinetable.splitlines()]
    targets = [row[0] for row in rows]
    (output / "evaluation" / "targets.list").write_text("".join(f"{t}\n" for t in targets))
    present = {(symbol, i) for row in rows for i, symbol in enumerate(row[1])}
    level_counts = {name: sum((symbol, i) in present for i in range(len(queries)))
                    for name, symbol in (("fold", "1"), ("superfamily", "2"), ("family", "3"))}
    pairs = Counter(symbol for row in rows for symbol in row[1])
    manifest = {
        "query_dir": "queries", "target_dir": target_dir,
        "query_count": len(queries), "target_count": len(targets),
        "input_version": SCOP140_INPUT_VERSION, "prepared_at": datetime.now(timezone.utc).isoformat(),
        "target_source": target_source,
        "query_aliases": query_aliases(output / "evaluation" / "queries.list"),
        "target_aliases": {t: t for t in targets},
        "evaluate_ordered_lists.pl": "../scop140/evaluation/evaluate_ordered_lists.pl",
        "combinetable.pdb70": "evaluation/combinetable.pdb70", "scope_140_targets.list": "evaluation/queries.list",
        "query_selection": counts, "queries_with_targets": level_counts,
        "labelled_pairs": {"family": pairs["3"], "superfamily": pairs["2"], "fold": pairs["1"], "false": pairs["-"]},
        "label_scope": "CATH: 3 same S35 cluster, 2 same superfamily, 1 same topology, - other topology",
    }
    cath_database(directory / "cath-dataset-nonredundant-S40.pdb.tgz", targets, output / target_dir)
    manifest["structure_dir"] = str(Path(target_dir).parent / "structures")   # the targets' files, no query
    return manifest_write(output / "search.json", manifest)


SCOPE_CLA = "https://scop.berkeley.edu/downloads/parse/dir.cla.scope.2.08-stable.txt"


def scop140_disjoint_entries(scop140: Path) -> set[str]:
    """PDB entries of SCOP140's whole-chain single-domain targets fold-disjoint from its queries (one per
    superfamily; datasets.scop140.disjoint); CATH's query choice leaves them out as it leaves out the SCOP140 queries."""
    import urllib.request
    from datasets.scop140.disjoint import select, target_codes
    from datasets.scop140.domains import read_cla
    cla = scop140 / "dir.cla.scope.2.08-stable.txt"
    if not cla.exists():
        urllib.request.urlretrieve(SCOPE_CLA, cla)
    evaluation = scop140 / "evaluation"
    targets = target_codes((evaluation / "combinetable.pdb70").read_text().splitlines())
    folds = {".".join(line.split()[1].split(".")[:2])
             for line in (evaluation / "scope_140_targets.list").read_text().splitlines() if line.strip()}
    queries, _ = select(targets, read_cla(cla), folds)
    return {chain[:4].lower() for chain, _, _ in queries}


def cath_database(archive: Path, targets: list[str], db: Path) -> None:
    """The S40 domains' Foldseek database (createdb of the extracted dompdb/ files), less the queries."""
    import subprocess
    import tarfile
    structures = db.parent / "dompdb"
    structures.mkdir(parents=True)
    with tarfile.open(archive) as source:
        for member in source:
            if member.isfile():
                (structures / Path(member.name).name).write_bytes(source.extractfile(member).read())
    foldseek = str(config_path("foldseek", ROOT))
    subprocess.run([foldseek, "createdb", str(structures), str(db.parent / "s40"), "--threads", "8"], check=True)
    keep = db.parent / "targets.list"
    keep.write_text("".join(f"{t}\n" for t in targets))
    s40 = str(db.parent / "s40")
    # Foldseek's createsubdb takes _ss and _ca along with the sequences; the headers follow by key
    subprocess.run([foldseek, "createsubdb", str(keep), s40, str(db), "--id-mode", "1"], check=True)
    keys = db.parent / "targets.keys"
    keys.write_text("".join(line.split("\t", 1)[0] + "\n" for line in open(str(db) + ".index")))
    subprocess.run([foldseek, "createsubdb", str(keys), s40 + "_h", str(db) + "_h"], check=True)
    # createsubdb links <db>.lookup and .source to the source's (all S40 domains, the queries included): the targets'
    # own lookup in their place (SG-Seek reads the database size from it)
    for ext in (".lookup", ".source"):
        if os.path.islink(str(db) + ext):
            os.unlink(str(db) + ext)
    wanted = set(keys.read_text().split())
    with open(s40 + ".lookup") as src, open(str(db) + ".lookup", "w") as out:
        out.writelines(line for line in src if line.split("\t", 1)[0] in wanted)
    shutil.copyfile(s40 + ".source", str(db) + ".source")
    n = sum(1 for _ in open(str(db) + ".index"))
    if n != len(targets) or len(wanted) != len(targets):
        raise ValueError(f"{db}: {n} entries for {len(targets)} targets")
    # the targets' structure files (hard links into dompdb/, which also holds the queries) for the coordinate tools
    files = db.parent / "structures"
    files.mkdir(exist_ok=True)
    for t in targets:
        if not (files / t).exists():
            os.link(structures / t, files / t)


# A reference-free set's target database, as the other sets'
def target_db(files: list[Path], output: Path) -> tuple[str, list[str]]:
    import subprocess
    foldseek = ROOT / load_config(ROOT / "configs" / "algorithms.toml")["foldseek-gpu"]["executable"]
    import tempfile
    (output / "db").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output / "db") as links:   # createdb's input folder, removed afterwards
        for path in files:
            (Path(links) / path.name).symlink_to(path.resolve())
        subprocess.run([str(foldseek), "createdb", links, str(output / "db" / "targets"), "--threads", "8"],
                       check=True, stdout=subprocess.DEVNULL)
    kept = {structure_id(line.split("\t")[1]) for line in (output / "db" / "targets.lookup").read_text().splitlines()}
    # createdb skips a chain of only unknown residues (UNK); listed, not an error
    return "db/targets", sorted(structure_id(p.name) for p in files if structure_id(p.name) not in kept)


def evaluation_tmalign(destination: Path) -> None:
    """The configured TMalign and the sources its batch re-scorer is built from (datasets.reference_free.tmalign
    .batch_binary): TMalign.cpp and the headers beside it."""
    tmalign = config_path("tmalign", ROOT)
    destination.mkdir()
    for source in (tmalign, tmalign.parent / "TMalign.cpp", *sorted(tmalign.parent.glob("*.h"))):
        shutil.copy2(source, destination / source.name)


# GTalign's PDB20 (datasets.reference_free.tmalign)
GTALIGN_EVALUATION = "https://github.com/minmarg/gtalign-evaluation"


def process_pdb20(directory: Path, output: Path) -> Path:
    if not (directory / "chains.tsv").exists():
        import subprocess
        from datasets.pdb20 import download
        source = directory / "gtalign-evaluation"
        if not source.exists():
            subprocess.run(["git", "clone", "--depth", "1", GTALIGN_EVALUATION, str(source)], check=True)
        download(directory, source / "db-pdb20.lst", source / "queries-pdb20")
    rows = [line.split("\t") for line in (directory / "chains.tsv").read_text().splitlines()[1:]]
    kept = [directory / "targets" / f"{chain}.pdb" for chain, status, _ in rows if status in ("ok", "renamed")]
    dropped = {chain: status for chain, status, _ in rows if status not in ("ok", "renamed")}
    sources = [line.split("\t")[:2] for line in (directory / "entries.tsv").read_text().splitlines()[1:]]
    output.mkdir(parents=True)
    shutil.copytree(directory / "queries", output / "queries")
    evaluation_tmalign(output / "evaluation")
    db, skipped = target_db(kept, output)
    manifest = {
        "query_dir": "queries", "target_dir": db, "targets_not_in_foldseek_db": skipped,
        "structure_dir": os.path.relpath(directory / "targets", output), "TMalign": "evaluation/TMalign",
        "query_count": len(list((output / "queries").iterdir())), "target_count": len(kept),
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "target_source": "RCSB mmCIF (obsolete entries from the wwPDB obsolete archive) of the chains of "
                         "https://github.com/minmarg/gtalign-evaluation db-pdb20.lst (pdb20_211110), GTalign's preprocessing",
        "targets_dropped": dropped, "targets_renamed_chain": sorted(c for c, status, _ in rows if status == "renamed"),
        "entries_obsolete": sorted(e for e, s in sources if s == "obsolete"),
        "entries_missing": sorted(e for e, s in sources if s == "missing"),
        # plot_TMscores_pdb20.sh's NN: the querytm panel's first 30,000 ranks, the besttm panel's 112,000; each
        # query's first 4,000 (GTalign's --nhits 4000 and Foldseek's --max-seqs 4000 there), the same cut for every
        # tool
        "depths": {"querytm": 30000, "besttm": 112000}, "hits_per_query": 4000,
    }
    return manifest_write(output / "search.json", manifest)


# HOMSTRAD (datasets.homstrad, datasets.reference_free.homstrad): alignment quality on family pairs
def process_homstrad(directory: Path, output: Path) -> Path:
    from datasets import homstrad
    families = homstrad.download(directory)
    output.mkdir(parents=True)
    counts = homstrad.build(families, output)
    evaluation_tmalign(output / "evaluation")
    db, skipped = target_db(sorted((output / "structures").iterdir()), output)
    if skipped:
        raise ValueError(f"createdb skipped {skipped}")
    manifest = {
        "query_dir": "queries", "target_dir": db, "structure_dir": "structures", "pairs": "pairs.tsv",
        "TMalign": "evaluation/TMalign", "query_count": counts["families"], "target_count": counts["structures"],
        **counts, "prepared_at": datetime.now(timezone.utc).isoformat(),
        "target_source": homstrad.ARCHIVE,
        # every family member among each query's hits: the alignment benchmark scores the pairs, not the ranking
        "hits_per_query": counts["structures"],
    }
    return manifest_write(output / "search.json", manifest)


def main() -> None:
    datasets = load_config(ROOT / "configs" / "datasets.toml")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(datasets), required=True)
    parser.add_argument("--directory", type=Path, help="override the configured raw source directory")
    parser.add_argument("--output", type=Path, help="fresh processed output directory")
    args = parser.parse_args()
    config = datasets[args.dataset]
    directory = args.directory if args.directory is not None else ROOT / config["directory"]
    if args.dataset in ("ted-g3d", "ted-g3d-5m"):
        from datasets.ted_g3d.build import build
        print(build(args.dataset))
        return
    directory.mkdir(parents=True, exist_ok=True)
    output = args.output if args.output is not None else config_path("data", ROOT) / "processed" / args.dataset
    from datasets import afdb590k
    processors = {"scop140": process_scop140, "cath34k": process_cath34k, "pdb20": process_pdb20,
                  "afdb590k-top1000": afdb590k.process, "homstrad": process_homstrad}
    print(processors[args.dataset](directory, output))


if __name__ == "__main__":
    main()
