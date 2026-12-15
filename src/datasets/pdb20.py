"""GTalign's PDB20 targets (gtalign-evaluation db-pdb20.lst, snapshot pdb20_211110) rebuilt from RCSB, and its
queries prepared the same way"""
from __future__ import annotations

import hashlib
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

CURRENT = "https://files.rcsb.org/download/{entry}.cif.gz"
OBSOLETE = "https://files.wwpdb.org/pub/pdb/data/structures/obsolete/mmCIF/{mid}/{entry}.cif.gz"


def gtalign_filter(lines: list[str]) -> list[str]:
    """commands-run-pdb20.sh's Perl preprocessing, line for line"""
    out, record = [], []
    previous_chain, previous_number = "_", "    "
    flags = set()
    for line in lines:
        if line.startswith(("ATOM", "TER")):
            if line[22:26] != previous_number or line[21:22] != previous_chain:
                previous_chain, previous_number = line[21:22], line[22:26]
                if len(flags) == 4:
                    out.extend(record)
                record, flags = [], set()
            if line[16:17] in (" ", "A") and line[12:16] in (" N  ", " CA ", " C  ", " O  "):
                flags.add(line[12:16])
            record.append(line)
        else:
            if len(flags) == 4 and record:
                out.extend(record)
            record, flags = [], set()
            if not line.startswith("HETATM"):
                out.append(line)
        if line.startswith("ENDMDL"):
            break
    if len(flags) == 4 and record:
        out.extend(record)
    return out


def residues(lines: list[str]) -> int:
    return sum(1 for line in lines if line.startswith("ATOM") and line[12:16] == " CA " and line[16:17] in (" ", "A"))


def fetch(entry: str, raw: Path) -> tuple[str, str, str]:
    path = raw / f"{entry}.cif.gz"
    sources = [("current", CURRENT.format(entry=entry)),
               ("obsolete", OBSOLETE.format(mid=entry.lower()[1:3], entry=entry.lower()))]
    marker = raw / f"{entry}.source"
    if path.is_file() and marker.is_file():
        source = marker.read_text().strip()
    else:
        source = "missing"
        for name, url in sources:
            data = None
            for attempt in range(6):  # RCSB answers 5xx under load (2026-10-27): back off, then try again
                try:
                    data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "download_pdb20"}),
                                                  timeout=120).read()
                    break
                except urllib.error.HTTPError as error:
                    if error.code == 404:
                        break  # try the obsolete archive, or retain an explicit missing entry
                    if error.code < 500 or attempt == 5:
                        raise
                    time.sleep(2 ** attempt)
                except urllib.error.URLError:
                    if attempt == 5:
                        raise
                    time.sleep(2 ** attempt)
            else:
                continue
            if data is None:
                continue
            path.write_bytes(data)
            marker.write_text(name + "\n")
            source = name
            break
    digest = hashlib.sha256(path.read_bytes()).hexdigest() if source != "missing" else ""
    return entry, source, digest


def convert(cif: Path, chains: list[str], targets: Path) -> list[tuple[str, str, int]]:
    import gemmi
    structure = gemmi.read_structure(str(cif))
    model = structure[0]
    rows = []
    for name in chains:
        chain_id = f"{cif.name[:4]}_{name}"
        found = [chain for chain in model if chain.name == name]
        status = "ok"
        if not found and len(name) == 3 and len(set(name)) == 1:
            # wwPDB renamed author chains like AAA to A after 2021 (6TIF, 6XTD: v1-0 has AAA/BBB, v2-1 A/B)
            found, status = [chain for chain in model if chain.name == name[0]], "renamed"
        if not found:
            rows.append((chain_id, "chain-missing", 0))
            continue
        single = gemmi.Structure()
        piece = gemmi.Model("1")
        chain = found[0].clone()
        chain.name = name if len(name) == 1 else "A"   # a PDB record holds one character
        piece.add_chain(chain)
        single.add_model(piece)
        # ANISOU records would split every residue in the filter (a non-ATOM record ends a residue group); the chain
        # files GTalign filtered had none, or a chain like 2WGM_m would have come out empty
        text = single.make_pdb_string(gemmi.PdbWriteOptions(minimal=True)).splitlines(keepends=True)
        lines = gtalign_filter([line for line in text if not line.startswith(("ANISOU", "CRYST1"))])
        count = residues(lines)
        if count < 3:
            rows.append((chain_id, "fewer-than-3-residues", count))
            continue
        (targets / f"{chain_id}.pdb").write_text("".join(lines))
        rows.append((chain_id, status, count))
    return rows


def download(out: Path, listing: Path, query_source: Path, jobs: int = 16) -> None:
    """out/{raw,targets,queries}, entries.tsv and chains.tsv from GTalign's PDB20 list and query files."""
    raw, targets, queries = out / "raw", out / "targets", out / "queries"
    for d in (raw, targets, queries):
        d.mkdir(parents=True, exist_ok=True)
    wanted: dict[str, list[str]] = {}
    for line in listing.read_text().split():
        entry, _, chain = line.partition("_")
        wanted.setdefault(entry, []).append(chain)
    with ThreadPoolExecutor(jobs) as pool:
        fetched = list(pool.map(lambda e: fetch(e, raw), sorted(wanted)))
    with open(out / "entries.tsv", "w") as handle:
        handle.write("entry\tsource\tsha256\n")
        handle.writelines(f"{e}\t{s}\t{d}\n" for e, s, d in fetched)
    present = [e for e, s, _ in fetched if s != "missing"]
    rows = [(f"{e}_{c}", "entry-missing", 0) for e, s, _ in fetched if s == "missing" for c in wanted[e]]
    with ProcessPoolExecutor(jobs) as pool:
        for part in pool.map(convert, [raw / f"{e}.cif.gz" for e in present], [wanted[e] for e in present],
                             [targets] * len(present), chunksize=16):
            rows.extend(part)
    with open(out / "chains.tsv", "w") as handle:
        handle.write("chain\tstatus\tresidues\n")
        handle.writelines(f"{c}\t{s}\t{n}\n" for c, s, n in sorted(rows))
    for query in sorted(query_source.iterdir()):
        lines = gtalign_filter(query.read_text().splitlines(keepends=True))
        (queries / query.name).write_text("".join(lines))
    counts: dict[str, int] = {}
    for _, status, _ in rows:
        counts[status] = counts.get(status, 0) + 1
    sources: dict[str, int] = {}
    for _, source, _ in fetched:
        sources[source] = sources.get(source, 0) + 1
    print(f"entries {sources}; chains {counts}; queries {len(list(queries.iterdir()))}")

