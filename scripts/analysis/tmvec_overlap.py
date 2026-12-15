"""Bounded TM-Vec overlap audit authorized 2026-11-11: SIFTS IDs and UniProt sequence proxy.

After main timing only. Work: 640M accession cells, ~1.6k query sequences against resolved
training proxies; wall cap 1h (REST cap30min); up to64 CPU workers, <64GiB RAM projected,
<1GiB additional sequence/map/receipt files. Unknown sources remain unresolved.
"""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import csv
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import threading
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from benchmark import analysis as t
from benchmark.config import path  # noqa: E402

W = t.W
B = path("tmvec")
OUT = B / "overlap"
INPUT = path("grid") / "analysis" / "representations" / "inputs"
DATA = path("data") / "processed"
SIFTS = "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_uniprot.tsv.gz"
SWISS = "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz"
PARQUET = B / "training/swiss_under_1000_320M.parquet"
DEADLINE = 0.
QUERY = []
KMERS = {}
SHORT = []
REQUEST_LOCK = threading.Lock()
LAST_REQUEST = 0.


def read(path):
    return json.loads(Path(path).read_text())


def checkpoint(value):
    value["elapsed_seconds"] = time.time() - value["started_epoch"]
    t.save(OUT / "summary.json", value)


def remaining():
    return max(0., DEADLINE - time.time())


def download(url, dest, cap=600):
    if Path(dest).exists() and Path(dest).stat().st_size:
        return True
    if remaining() < 20:
        return False
    return subprocess.run(["curl", "-fL", "--retry", "1", "--max-time", str(int(min(cap, remaining() - 10))),
                           "-o", str(dest), url], stdout=subprocess.DEVNULL).returncode == 0


def unique_column(task):
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    group, column = task
    table = pq.ParquetFile(PARQUET).read_row_group(group, columns=[column])
    return pc.unique(table[column]).to_pylist()


def training_ids():
    saved = OUT / "training-accessions.txt"
    if saved.exists():
        return set(saved.read_text().splitlines())
    import pyarrow.parquet as pq
    groups = pq.ParquetFile(PARQUET).metadata.num_row_groups
    tasks = [(i, col) for i in range(groups) for col in ("chain_1", "chain_2")]
    ids = set()
    with ProcessPoolExecutor(min(64, len(tasks), len(os.sched_getaffinity(0))), mp_context=mp.get_context("fork")) as pool:
        for chunk in pool.map(unique_column, tasks):
            ids.update(chunk)
    saved.write_text("\n".join(sorted(ids)) + "\n")
    return ids


def entries(ds, side):
    name = "ted-pairs-queries" if ds.startswith("ted-g3d") and side == "queries" else ds + "-" + side
    root = INPUT / name
    if not (root / "ids.npy").exists():
        root = B / "inputs" / name
    if (root / "ids.npy").exists():
        yield from np.load(root / "ids.npy").astype(str)
    else:
        prefix = read(DATA / ds / "search.json")["target_dir"]
        with open(prefix + ".lookup") as f:
            for row in csv.reader(f, delimiter="\t"):
                yield row[1]


def accession(name):
    m = re.match(r"^AF-?([A-Z0-9]{6,10}(?:-[0-9]+)?)-?F\d+", name)
    if m:
        return m.group(1)
    token = name.split("_", 1)[0]
    return token if re.fullmatch(r"(?:[A-Z0-9]{6}|[A-Z0-9]{10})(?:-[0-9]+)?", token) else None


def pdb_chain(name, mapping):
    if re.fullmatch(r"d[0-9][A-Za-z0-9]{3}[A-Za-z0-9._][A-Za-z0-9_]", name):
        pdb, chain = name[1:5].lower(), name[5]
        options = {frozenset(mapping[k]) for k in ((pdb, chain), (pdb, chain.upper())) if k in mapping}
        return next(iter(options)) if len(options) == 1 else None
    # Match complete PDB/chain or CATH-domain identifiers, never a date-coded CAMEO prefix.
    m = re.fullmatch(r"([0-9][A-Za-z0-9]{3})[_:.]([A-Za-z0-9]+)", name)
    if m is None:
        m = re.fullmatch(r"([0-9][A-Za-z0-9]{3})([A-Za-z0-9])(?:[0-9]{2})?", name)
    if not m:
        return None
    pdb, chain = m.group(1).lower(), m.group(2)
    if (pdb, chain) in mapping:
        return mapping[pdb, chain]
    options = {frozenset(mapping[k]) for k in ((pdb, chain.upper()), (pdb, chain.lower())) if k in mapping}
    return next(iter(options)) if len(options) == 1 else None


def pdb_header_keys(directory):
    """Use explicit local PDB header identifiers only; CAMEO dates never imply PDB codes."""
    from algorithms import structure_id
    result = {}
    for path in sorted(Path(directory).iterdir()):
        if not path.is_file() or not path.name.endswith((".pdb", ".ent", ".pdb.gz")):
            continue
        opener = gzip.open if path.name.endswith(".gz") else open
        codes, chains = set(), set()
        with opener(path, "rt") as f:
            for line in f:
                if line.startswith("ENDMDL"):
                    break
                if line.startswith("HEADER"):
                    code = line[62:66].strip()
                    if re.fullmatch(r"[1-9][A-Za-z0-9]{3}", code):
                        codes.add(code.lower())
                elif line.startswith("DBREF "):
                    code = line[7:11].strip()
                    if re.fullmatch(r"[1-9][A-Za-z0-9]{3}", code):
                        codes.add(code.lower())
                elif line.startswith("ATOM") and line[12:16] == " CA " and line[16:17] in (" ", "A"):
                    chains.add(line[21:22].strip())
        if len(codes) == len(chains) == 1:
            result[structure_id(path.name)] = next(iter(codes)) + "_" + next(iter(chains))
    return result


def id_audit(train, sifts):
    mapping, timestamp = {}, None
    with gzip.open(sifts, "rt") as f:
        for line in f:
            if line.startswith("#"):
                timestamp = line.strip()
                continue
            header = line.rstrip().split("\t")
            break
        for row in csv.DictReader(f, fieldnames=header, delimiter="\t"):
            mapping.setdefault((row["PDB"].lower(), row["CHAIN"]), set()).add(row["SP_PRIMARY"])
    result, query_maps = {}, {}
    pdb_meta = read(DATA / "pdb20/search.json")
    header_keys = pdb_header_keys(pdb_meta["query_dir"])
    t.save(OUT / "pdb20-header-keys.json", dict(explicit_local_pdb_keys=header_keys,
           interpretation="only explicit HEADER/DBREF ID plus unique ATOM CA chain; date-coded identifiers unresolved otherwise"))
    renamed = set()
    chains = path("data") / "raw/pdb20/chains.tsv"   # configs/datasets.toml [pdb20] directory
    if chains.exists():
        with chains.open() as f:
            renamed = {row["chain"] for row in csv.DictReader(f, delimiter="\t") if row["status"] == "renamed"}
    for ds in ("scop140", "cath34k", "ted-g3d", "ted-g3d-5m", "pdb20", "afdb590k-top1000"):
        result[ds] = {}
        for side in ("queries", "targets"):
            direct = ds == "afdb590k-top1000" or (ds.startswith("ted-g3d") and side == "targets")
            total, mapped, overlap, unique, matched_unique, examples = 0, 0, 0, set(), set(), []
            details = {}
            for name in entries(ds, side):
                total += 1
                acc = accession(name) if direct else None
                ids = {acc} if acc else (None if direct else pdb_chain(name, mapping))
                if not ids and ds == "pdb20" and side == "queries" and name in header_keys:
                    ids = pdb_chain(header_keys[name], mapping)
                if not ids and ds == "pdb20" and side == "targets" and name in renamed:
                    entry, chain = name.split("_", 1)
                    if len(chain) == 3 and len(set(chain)) == 1:
                        ids = pdb_chain(entry + "_" + chain[0], mapping)
                if ids:
                    mapped += 1
                    unique.update(ids)
                    matches = set(ids) & train
                    if matches:
                        overlap += 1
                        matched_unique.update(matches)
                    if side == "queries":
                        details[name] = dict(accessions=sorted(ids), training_accessions=sorted(matches), status="mapped")
                else:
                    if len(examples) < 20:
                        examples.append(name)
                    if side == "queries":
                        details[name] = dict(accessions=[], training_accessions=[], status="unresolved",
                            reason="no unambiguous PDB-chain/accession mapping in inspected inputs; CAMEO dates are not PDB IDs")
                if total % 100000 == 0 and remaining() < 30:
                    break
            result[ds][side] = dict(entries_processed=total, mapped=mapped, unresolved=total - mapped,
                mapping_coverage=mapped / total if total else None, id_overlap=overlap if mapped else None,
                matched_among_mapped=overlap, id_mapping_complete=mapped == total,
                unique_mapped_accessions=len(unique), unique_training_accessions_matched=len(matched_unique),
                mapping="direct UniProt accession" if direct else "EBI SIFTS PDB-chain parent accessions",
                unresolved_examples=examples, scope="exact accession including isoform; not sequence/fragment coverage" if direct else "PDB-chain parent-accession exposure; not fragment coverage")
            if side == "queries":
                query_maps[ds] = details
    t.save(OUT / "query-id-matches.json", query_maps)
    return result, timestamp


def swiss_sequences(train, path):
    values, name, seq = {}, None, []
    def keep():
        if name in train:
            values[name] = "".join(seq).upper()
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if name:
                    keep()
                pieces = line[1:].split()[0].split("|")
                name, seq = pieces[1] if len(pieces) >= 2 else pieces[0], []
            else:
                seq.append(line.strip())
        if name:
            keep()
    return values


def rest_batch(batch, cutoff):
    global LAST_REQUEST
    if time.time() > cutoff - 20:
        return {}, "budget_not_requested"
    query = " OR ".join("accession:" + x for x in batch)
    url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode(
          dict(query="(" + query + ")", format="json", size=500))
    for attempt in range(2):
        if time.time() > cutoff - 20:
            return {}, "budget_not_requested"
        try:
            with REQUEST_LOCK:
                time.sleep(max(0., .25 - (time.monotonic() - LAST_REQUEST)))
                LAST_REQUEST = time.monotonic()
            req = urllib.request.Request(url, headers={"User-Agent": "protein-alignment-research/1.0"})
            with urllib.request.urlopen(req, timeout=min(20, max(1, cutoff - time.time() - 5))) as response:
                data = json.load(response)
            wanted, found = set(batch), {}
            for row in data.get("results", []):
                aliases = {row["primaryAccession"], *row.get("secondaryAccessions", [])}
                for key in wanted & aliases:
                    found[key] = row["sequence"]["value"].upper()
            return found, "ok"
        except urllib.error.HTTPError as error:
            if attempt == 0 and (error.code == 429 or error.code >= 500) and time.time() < cutoff - 40:
                try:
                    pause = min(30., float(error.headers.get("Retry-After", 3)))
                except (TypeError, ValueError):
                    pause = 3.
                time.sleep(max(0., pause))
                continue
            return {}, str(error)
        except Exception as error:
            return {}, str(error)


def query_sequences():
    seen, values, indices = {}, [], {}
    for ds in ("scop140", "cath34k", "ted-g3d", "pdb20", "afdb590k-top1000"):
        name = "ted-pairs-queries" if ds == "ted-g3d" else ds + "-queries"
        root = (INPUT if (INPUT / name / "ids.npy").exists() else B / "inputs") / name
        ids, off = np.load(root / "ids.npy").astype(str), np.load(root / "offsets.npy")
        aa = np.load(root / "aa-ascii.npy", mmap_mode="r")
        indices[ds] = {}
        for i, n in enumerate(ids):
            seq = aa[off[i]:off[i + 1]].tobytes().decode().upper()
            if seq not in seen:
                seen[seq] = len(values)
                values.append(seq)
            indices[ds][n] = seen[seq]
    indices["ted-g3d-5m"] = indices["ted-g3d"]
    return values, indices


def match_chunk(chunk):
    from plmsearch_overlap import identity
    found = {}
    processed = 0
    for acc, seq in chunk:
        if time.time() > DEADLINE - 10:
            break
        possible = candidate_queries(seq)
        for i in possible - found.keys():
            q = QUERY[i]
            if min(len(q), len(seq)) < .95 * max(len(q), len(seq)):
                continue
            value = identity(q, seq)
            if value >= .95:
                found[i] = (acc, value)
        processed += 1
    return found, processed


def candidate_queries(seq):
    possible = set(SHORT)
    if len(seq) < 32:
        possible.update(range(len(QUERY)))
    else:
        for j in range(len(seq) - 7):
            possible.update(KMERS.get(seq[j:j + 8], ()))
    return possible


def identity_proxy(sequences):
    global QUERY, KMERS, SHORT
    QUERY, indices = query_sequences()
    KMERS, SHORT = {}, [i for i, q in enumerate(QUERY) if len(q) < 32]
    for i, q in enumerate(QUERY):
        for km in {q[j:j + 8] for j in range(len(q) - 7)}:
            KMERS.setdefault(km, []).append(i)
    items = list(sequences.items())
    chunks = [items[i:i + 4000] for i in range(0, len(items), 4000)]
    found, processed = {}, 0
    with ProcessPoolExecutor(min(64, max(1, len(chunks)), len(os.sched_getaffinity(0))), mp_context=mp.get_context("fork")) as pool:
        for hits, count in pool.map(match_chunk, chunks):
            found.update(hits)
            processed += count
            t.save(OUT / "identity-progress.json", dict(training_proxy_sequences_processed=processed,
                   total_resolved_training_sequences=len(items), unique_queries=len(QUERY), matched_queries=len(found)))
    complete = processed == len(items)
    result = {}
    for ds, rows in indices.items():
        hit = {n: dict(training_accession=found[i][0], identity=found[i][1]) for n, i in rows.items() if i in found}
        result[ds] = dict(queries=len(rows), matches_ge_95=len(hit), training_scan_complete=complete,
                         no_match_in_resolved_proxy=len(rows) - len(hit) if complete else None,
                         matches=hit, status="complete_on_resolved_proxy" if complete else "partial_budget",
                         interpretation="UniProt-sequence proxy; no-match does not certify absence from SwissModel training")
    return result


def main():
    global DEADLINE
    OUT.mkdir(exist_ok=True)
    t.R = B
    locked = "--locked" in sys.argv
    with nullcontext() if locked else t.exclusive():
        while not locked:
            foreign = t.foreign_load(10)
            if foreign < 2 and not t.gpu_apps() and not t.own_busy():
                break
            t.log(f"WAIT TMVEC AUDIT load={os.getloadavg()} foreign={foreign}")
            time.sleep(30)
        budget_path = OUT / "budget.json"
        started = read(budget_path)["started_epoch"] if budget_path.exists() else time.time()
        cap = min(3600, int(os.environ.get("TMVEC_AUDIT_CAP_SECONDS", "3600")))
        t.save(budget_path, dict(started_epoch=started, deadline_epoch=started + cap))
        DEADLINE = started + cap - 50  # reserve time to persist partial receipts
        result = read(OUT / "summary.json") if (OUT / "summary.json").exists() else dict(
              started_epoch=started, wall_cap_seconds=cap,
              sequence_interpretation="UniProt-sequence proxy: SwissModel may cover fragments and historical versions may differ",
              training_source="released Swiss-large320M pair pool; fitting/validation split membership not reconstructed")
        result.update(execution_context=os.environ.get("TMVEC_AUDIT_CONTEXT", "serial_after_main"),
                      cpu_affinity=sorted(os.sched_getaffinity(0)), wall_cap_seconds=cap,
                      source_commit=revision())
        if remaining() < 20:
            result["status"] = "partial_budget"
            checkpoint(result)
            return
        result["status"] = "in_progress"
        checkpoint(result)
        train = training_ids()
        result["training_accessions"] = len(train)
        checkpoint(result)
        sif = OUT / "pdb_chain_uniprot.tsv.gz"
        if download(SIFTS, sif):
            result["id"], result["sifts_header"] = id_audit(train, sif)
        else:
            result["id_status"] = "unresolved_sifts_download"
        checkpoint(result)
        swiss = OUT / "uniprot_sprot.fasta.gz"
        sequences = swiss_sequences(train, swiss) if download(SWISS, swiss) else {}
        proxy_path = OUT / "training-uniprot-proxy.fasta"
        if proxy_path.exists():
            sequences.update(swiss_sequences(train, proxy_path))
        result["swissprot_resolved_training_accessions"] = len(sequences)
        checkpoint(result)
        missing = sorted(train - sequences.keys())
        cutoff = min(time.time() + 1800, DEADLINE - 300)
        batches = [missing[i:i + 100] for i in range(0, len(missing), 100)]
        with (OUT / "rest-requests.jsonl").open("a") as log, proxy_path.open("w") as proxy:
            for name, seq in sorted(sequences.items()):
                proxy.write(f">{name}\n{seq}\n")
            proxy.flush()
            with ThreadPoolExecutor(8) as pool:
                futures = {pool.submit(rest_batch, batch, cutoff): batch for batch in batches}
                for future in as_completed(futures):
                    values, status = future.result()
                    sequences.update(values)
                    for name, seq in values.items():
                        proxy.write(f">{name}\n{seq}\n")
                    proxy.flush()
                    log.write(json.dumps(dict(requested=futures[future], resolved=list(values), status=status)) + "\n")
        unresolved = sorted(train - sequences.keys())
        (OUT / "unresolved-training-accessions.txt").write_text("\n".join(unresolved) + "\n")
        result.update(resolved_training_accessions=len(sequences), unresolved_training_accessions=len(unresolved),
                      rest_wall_cap_seconds=1800, proxy_source_urls=[SWISS, "https://rest.uniprot.org/uniprotkb/search"],
                      sifts_source=SIFTS)
        checkpoint(result)
        if remaining() > 30 and sequences:
            result["sequence_proxy"] = identity_proxy(sequences)
        else:
            result["sequence_proxy_status"] = "unresolved_budget_or_no_source_sequences"
        result["status"] = "complete_on_available_sources" if remaining() > 10 else "partial_budget"
        checkpoint(result)
        t.log("TMVEC AUDIT DONE " + json.dumps({k: v for k, v in result.items() if k not in ("id", "sequence_proxy")}))


def refresh_isoform_ids():
    """Correct ID format coverage within the original budget, without rerunning proxy matching."""
    if time.time() >= read(OUT / "budget.json")["deadline_epoch"]:
        raise SystemExit("original audit budget expired")
    result = read(OUT / "summary.json")
    train = set((OUT / "training-accessions.txt").read_text().splitlines())
    mapped = overlap = total = 0
    unique, matched, examples = set(), set(), []
    for name in entries("afdb590k-top1000", "targets"):
        total += 1
        acc = accession(name)
        if acc:
            mapped += 1
            unique.add(acc)
            if acc in train:
                overlap += 1
                matched.add(acc)
        elif len(examples) < 20:
            examples.append(name)
    value = result["id"]["afdb590k-top1000"]["targets"]
    value.update(entries_processed=total, mapped=mapped, unresolved=total - mapped,
         mapping_coverage=mapped / total, id_overlap=overlap if mapped else None,
         matched_among_mapped=overlap, id_mapping_complete=mapped == total,
         unique_mapped_accessions=len(unique), unique_training_accessions_matched=len(matched),
         unresolved_examples=examples, mapping="direct UniProt accession; isoform IDs preserved exactly",
         scope="exact accession including isoform, not canonical-parent sequence identity")
    result["id_format_correction"] = "recognized AFDB isoform IDs; no canonical collapse or sequence-proxy change"
    result["id_source_commit"] = revision()
    checkpoint(result)
    print("AFDB_ISOFORM_ID_COVERAGE", json.dumps(value), flush=True)


if __name__ == "__main__":
    refresh_isoform_ids() if "--refresh-isoform-ids" in sys.argv else main()
