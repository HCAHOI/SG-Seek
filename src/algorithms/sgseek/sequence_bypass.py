"""The sequence bypass: the AA prefilter and the alignment task's merge; retrieval and merging use no benchmark labels."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from algorithms import structure_id


def merge_by_qtm(neo: Path, neo_alignments: Path, aa_alignments: Path, output: Path, output_alignments: Path) -> dict:
    """The alignment task's merge (run.py --qtm-ranked-alignments): every aligned pair of the sequence bypass and every
    structure row scored by its own alignment's qTM, a pair with both alignments the higher's"""
    best: dict[tuple[str, str], tuple[float, str, str]] = {}
    with neo.open(newline="") as rows, neo_alignments.open() as lines:
        for row in csv.reader(rows, delimiter="\t"):
            line = lines.readline().rstrip("\n").split("\t")
            if line[:3] != row[:3] or len(line) != 6:
                raise ValueError(f"the structure rows' alignments are not in their order: {row[:3]}, {line[:3]}")
            best[row[0], row[1]] = (float(row[2]), row[2], "\t".join(line[3:]))
        if lines.readline():
            raise ValueError("more structure alignments than rows")
    correspondence = {}
    with aa_alignments.open() as handle:
        for q, t, qstart, tstart, cigar, *_approx, qtm in csv.reader(handle, delimiter="\t"):
            correspondence[structure_id(q), structure_id(t)] = (float(qtm), f"{qstart}\t{tstart}\t{cigar}")
    counts = {"aa_rows": len(correspondence), "aa_rows_new": 0, "aa_alignment_kept": 0, "structure_alignment_kept": 0}
    for pair, (qtm, alignment) in correspondence.items():
        if pair not in best:
            counts["aa_rows_new"] += 1
            best[pair] = (qtm, repr(qtm), alignment)
        elif qtm > best[pair][0]:
            counts["aa_alignment_kept"] += 1
            best[pair] = (qtm, repr(qtm), alignment)
        else:
            counts["structure_alignment_kept"] += 1
    ordered = sorted(best.items(), key=lambda item: item[1][0], reverse=True)
    with output.open("w") as sink, output_alignments.open("w") as lines:
        for (q, t), (_qtm, text, alignment) in ordered:
            sink.write(f"{q}\t{t}\t{text}\n")
            lines.write(f"{q}\t{t}\t{text}\t{alignment}\n")
    return {"ranking": "qTM of each row's own alignment", **counts, "rows": len(ordered)}


def validate_target(target: str) -> None:
    if not Path(target + ".dbtype").is_file() or not Path(target + ".ready").is_file():
        raise ValueError("sequence bypass requires a separately built AA GPU database")
    if Path(target + ".ready").read_text() != "BLOSUM62; mask=1; mask-prob=0.9\n":
        raise ValueError("sequence bypass target has incompatible AA padding provenance")


# the scan prefilter's token directory (<target>-aa-tok) and its files; its letters aa_pack.npy (pack_letters) or,
# made before it, aa_tok.npy (a byte each)
TOKEN_FILES = ("aa_len.npy", "keys.npy", "lookup_offsets.npy", "build.json")
LETTER_FILES = ("aa_pack.npy", "aa_tok.npy")


def pack_letters(codes: np.ndarray, lengths: np.ndarray, part: int = 1 << 22) -> np.ndarray:
    """Codes below 32 as uint32 words of six 5-bit codes (code k of a word at bits 5k), each entry from a word of
    its own (the engine's ScanTargets::packed)."""
    lengths = np.asarray(lengths, np.int64)
    if len(codes) and int(codes.max()) >= 32:
        raise ValueError("a code above 5 bits")
    words = (lengths + 5) // 6
    first = np.concatenate([[0], np.cumsum(words)])
    starts = np.concatenate([[0], np.cumsum(lengths)])
    out = np.zeros(int(first[-1]) + 1, np.uint32)
    for a in range(0, len(lengths), part):
        b = min(len(lengths), a + part)
        n = lengths[a:b]
        # each code's slot among six a word, from its entry's first word
        slot = np.arange(starts[b] - starts[a], dtype=np.int64) - np.repeat(starts[a:b] - starts[a] - 6 * (first[a:b] - first[a]), n)
        padded = np.zeros(6 * int(first[b] - first[a]), np.uint32)
        padded[slot] = codes[starts[a]:starts[b]]
        padded = padded.reshape(-1, 6)
        out[first[a]:first[b]] = sum(padded[:, k] << np.uint32(5 * k) for k in range(6))
    return out[:-1] if len(out) > 1 else out[:0]


# list length per query and score cut (half bits), as Marv's prefilter uses
SCAN_MAX_SEQS, SCAN_CUT = 2000, 30
MASKING = ("tantan, BLOSUM62 likelihood ratios, posterior >= 0.9; runs of more than 6 equal letters; lowercase "
           "letters (makepaddedseqdb --mask 1 --mask-prob 0.9 under Foldseek's --mask-n-repeat 6, --mask-lower-case 1)")


def read_sequences(db: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A database's keys, offsets (one more than the keys) and letters (uint8, without newline and NUL), in data
    order."""
    from .sequence_correspondence import data_parts
    index = np.array(Path(db + ".index").read_bytes().split(), dtype=np.int64).reshape(-1, 3)
    index = index[np.argsort(index[:, 1], kind="stable")]
    data = np.concatenate([np.fromfile(part, dtype=np.uint8) for part in data_parts(Path(db))])
    lengths = index[:, 2] - 2
    if (lengths < 0).any() or (index[:, 1] + index[:, 2] > len(data)).any():
        raise ValueError(f"{db}: an entry outside its data")
    # +1 at each entry's start and -1 at its end, cumulated, marks residues
    mark = np.zeros(len(data) + 1, np.int32)
    np.add.at(mark, index[:, 1], 1)
    np.add.at(mark, index[:, 1] + lengths, -1)
    letters = data[np.cumsum(mark[:-1], dtype=np.int32) > 0]
    offsets = np.zeros(len(index) + 1, np.int64)
    np.cumsum(lengths, out=offsets[1:])
    if offsets[-1] != len(letters):
        raise ValueError(f"{db}: overlapping entries")
    return index[:, 0].copy(), offsets, letters


def lookup_offsets(db: str, keys: np.ndarray) -> np.ndarray:
    """The byte offset of each key's line in the database's .lookup (key, name, file)."""
    raw = Path(db + ".lookup").read_bytes().split(b"\n")
    if raw and raw[-1] == b"":
        raw.pop()
    starts = np.zeros(len(raw), np.int64)
    np.cumsum([len(line) + 1 for line in raw[:-1]], out=starts[1:])
    found = dict(zip((int(line.split(b"\t", 1)[0]) for line in raw), starts.tolist()))
    missing = [int(k) for k in keys.tolist() if int(k) not in found]
    if missing:
        raise ValueError(f"{db}.lookup lacks keys {missing[:5]}")
    return np.array([found[int(k)] for k in keys.tolist()], np.int64)


def _stamps(db: str) -> list:
    from .sequence_correspondence import _stamp, data_parts
    return [_stamp(str(p)) for p in data_parts(Path(db))] + [_stamp(db + ".index"), _stamp(db + ".lookup")]


def make_tokens(library: str, db: str, out: str) -> dict:
    """Writes the scan's token directory for a target database: masked codes, lengths, keys, lookup offsets, and
    build.json so that validate_tokens refuses tokens of a changed database."""
    from . import engine
    started = time.perf_counter()
    path = Path(out)
    path.mkdir(parents=True, exist_ok=False)
    keys, offsets, letters = read_sequences(db)
    codes, masked = engine.aa_tokens(library, letters, offsets)
    np.save(path / "aa_pack.npy", pack_letters(codes, np.diff(offsets)))
    np.save(path / "aa_len.npy", np.diff(offsets))
    np.save(path / "keys.npy", keys)
    np.save(path / "lookup_offsets.npy", lookup_offsets(db, keys))
    record = {"db": db, "stamps": _stamps(db), "entries": len(keys), "residues": int(offsets[-1]),
              "masked": masked, "masking": MASKING,
              "letters": "aa_pack.npy: six 5-bit codes a uint32 word, an entry from a word of its own",
              "seconds": time.perf_counter() - started}
    (path / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def validate_tokens(tokens: str, db: str) -> None:
    """Checks the token directory was made from this database as it is now."""
    if not all((Path(tokens) / name).is_file() for name in TOKEN_FILES) or \
            not any((Path(tokens) / name).is_file() for name in LETTER_FILES):
        raise ValueError(f"{tokens} is not a token directory (sequence_bypass.make_tokens)")
    record = json.loads((Path(tokens) / "build.json").read_text())
    if record["stamps"] != _stamps(db):
        raise ValueError(f"{tokens} was made from another state of {db}; remove it to make it again")


def scan_prefilter(library: str, query: str, tokens: str, out: Path) -> dict:
    """Runs our scan and writes its lists as Marv's prefilter database, with the target database's own keys."""
    from . import engine
    from .sequence_correspondence import write_records
    qkeys, offsets, letters = read_sequences(query)
    counts, entries, scores, seconds = engine.aa_scan(library, tokens, letters, offsets, SCAN_MAX_SEQS, SCAN_CUT)
    tkeys = np.load(Path(tokens) / "keys.npy")
    order = np.argsort(qkeys, kind="stable")
    write_records(out, ((int(qkeys[q]), [f"{int(tkeys[e])}\t{int(v)}\t0" for e, v in
                                         zip(entries[q, :counts[q]].tolist(), scores[q, :counts[q]].tolist())])
                        for q in order.tolist()), 7)
    return {"queries": len(qkeys), "pairs": int(counts.sum()), "scan_seconds": seconds}


def search(library: str, query: str, target: str, output: Path, prefilter: str = "marv") -> dict:
    """The AA route's prefilter, its lists as Marv's prefilter database (foldseek.tsv.pref): Marv in the engine over the
    padded AA database (marv), or our scan over the token directory (scan)"""
    if prefilter == "scan":
        output.mkdir(exist_ok=False)
        started = time.perf_counter()
        found = scan_prefilter(library, query, target, output / "foldseek.tsv.pref")
        record = {"target": target, "ranking": "density", "max_seqs": SCAN_MAX_SEQS, "cut": SCAN_CUT,
                  "prefilter_only": True, "prefilter": "scan", **found, "commands": [],
                  "search_seconds": time.perf_counter() - started}
        (output / "search.json").write_text(json.dumps(record, indent=2) + "\n")
        return record
    validate_target(target)
    output.mkdir(exist_ok=False)
    started = time.perf_counter()
    from .engine import aa_prefilter
    aa_prefilter(library, query, target, 2000, str(output / "foldseek.tsv") + ".pref")
    record = {"target": target, "ranking": "density", "max_seqs": 2000, "evalue": 0.001, "prefilter_only": True,
              "prefilter": "engine", "commands": [], "search_seconds": time.perf_counter() - started}
    (output / "search.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


# scan_pipeline's batch count: each batch's scan overlaps the alignment of the ones before; more batches repeat shared
# targets' preparation
SCAN_PIPELINE_BATCHES = 4
# correspondence files concatenated across batches
PIPELINE_FILES = ("block-aligner.tsv",)


def scan_pipeline(library: str, query: str, tokens: str, output: Path, a: argparse.Namespace,
                  batches: int = SCAN_PIPELINE_BATCHES) -> dict:
    """Scan prefilter and correspondence pipelined: batches scanned on a thread, each aligned as soon as it is
    scanned. Must write the same files as search(prefilter="scan") then sequence_correspondence.prepare."""
    import queue
    import threading
    from . import engine
    from .sequence_correspondence import aa_residues, prepare_engine, scan_keymap
    if getattr(a, "alignments", False):
        raise ValueError("the pipelined scan bypass has no --qtm-ranked-alignments (scan, then prepare)")
    output.mkdir(exist_ok=False)
    a.out.mkdir(exist_ok=False, parents=True)
    started = time.perf_counter()
    qkeys, offsets, letters = read_sequences(query)
    order = np.argsort(qkeys, kind="stable")  # by key, as scan_prefilter writes them
    parts = [part for part in np.array_split(order, max(1, min(batches, len(order)))) if len(part)]
    scanned: queue.Queue = queue.Queue()
    stop = threading.Event()
    spans: dict = {"scan": [], "correspondence": []}
    scan_seconds = {"call": 0.0, "load": 0.0, "profiles": 0.0, "scans": 0.0, "gate": 0.0}

    def scan() -> None:
        try:
            with engine.AaScanIndex(library, tokens) as index:
                scan_seconds["load"] = index.load_seconds
                for k, part in enumerate(parts):
                    if stop.is_set():
                        return
                    began = time.perf_counter()
                    lengths = offsets[part + 1] - offsets[part]
                    batch_offsets = np.zeros(len(part) + 1, np.int64)
                    np.cumsum(lengths, out=batch_offsets[1:])
                    batch_letters = np.concatenate([letters[offsets[q]:offsets[q + 1]] for q in part.tolist()]) \
                        if len(part) else np.zeros(0, np.uint8)
                    counts, entries, scores, seconds = index.batch(batch_letters, batch_offsets, SCAN_MAX_SEQS, SCAN_CUT)
                    for name in ("call", "profiles", "scans", "gate"):
                        scan_seconds[name] += seconds[name]
                    spans["scan"].append([began - started, time.perf_counter() - started])
                    scanned.put((k, counts, entries, scores))
        except BaseException as error:  # re-raised by the correspondence loop
            scanned.put(error)

    scanning = threading.Thread(target=scan)
    scanning.start()
    try:
        # list-independent setup while the first batch waits at the gate
        engine.seq_align_hold(library, a.query, a.target)
        dbresidues = aa_residues(a.target)
        tkeys = np.load(Path(tokens) / "keys.npy")
        table = scan_keymap(tokens)
        qnames = {int(key): structure_id(name) for key, name, *_ in
                  (line.rstrip().split("\t") for line in Path(a.query + ".lookup").read_text().splitlines())}
        names: dict = {}
        totals: dict = {}
        pairs = 0
        with open(a.target + ".lookup", "rb") as lookup:
            def name_of(t: int) -> str:
                name = names.get(t)
                if name is None:
                    lookup.seek(int(table[t, 1]))
                    name = names[t] = structure_id(lookup.readline().decode().split("\t", 2)[1])
                return name
            for _ in parts:
                got = scanned.get()
                if isinstance(got, BaseException):
                    raise got
                k, counts, entries, scores = got
                began = time.perf_counter()
                part = parts[k]
                pref = [(int(qkeys[q]), [f"{int(tkeys[e])}\t{int(v)}\t0" for e, v in
                                         zip(entries[i, :counts[i]].tolist(), scores[i, :counts[i]].tolist())])
                        for i, q in enumerate(part.tolist())]
                pairs += int(counts.sum())
                wanted = np.unique(tkeys[entries[np.arange(entries.shape[1])[None, :] < counts[:, None]]])
                if len(wanted) and (wanted[-1] >= len(table) or (table[wanted, 0] < 0).any()):
                    raise ValueError("AA prefilter and structure database target sets differ")
                batch = argparse.Namespace(**{**vars(a), "out": a.out / f"batch-{k:03d}", "dbresidues": dbresidues})
                batch.out.mkdir()
                found = prepare_engine(batch, pref, table, a.query, qnames, name_of, began)
                for name, value in found.items():
                    if name in ("seq_align_engine_seconds",):
                        totals[name] = {n: totals.get(name, {}).get(n, 0.0) + v for n, v in value.items()}
                    elif isinstance(value, (int, float)) and not isinstance(value, bool) and name not in ("dbresidues", "tmcover"):
                        totals[name] = totals.get(name, 0) + value
                    elif name not in totals:
                        totals[name] = value
                spans["correspondence"].append([began - started, time.perf_counter() - started])
    except BaseException:
        stop.set()
        raise
    finally:
        scanning.join()
        engine.seq_align_release(library)
    # the batches' files, concatenated in their order
    for name in PIPELINE_FILES:
        with (a.out / name).open("wb") as out:
            for k in range(len(parts)):
                out.write((a.out / f"batch-{k:03d}" / name).read_bytes())
    for k in range(len(parts)):
        directory = a.out / f"batch-{k:03d}"
        for name in (*PIPELINE_FILES, "features.json"):
            (directory / name).unlink()
        directory.rmdir()
    totals.update(aa_case=str(a.aa), target=a.target, seconds=time.perf_counter() - started)
    (a.out / "features.json").write_text(json.dumps(totals, indent=2) + "\n")
    record = {"target": tokens, "ranking": "density", "max_seqs": SCAN_MAX_SEQS, "cut": SCAN_CUT,
              "prefilter_only": True, "prefilter": "scan", "queries": len(qkeys), "pairs": pairs,
              "scan_seconds": scan_seconds, "commands": [],
              "pipeline": {"batches": len(parts), "batch_queries": [len(p) for p in parts], **spans},
              "search_seconds": spans["scan"][-1][1] if spans["scan"] else 0.0}
    (output / "search.json").write_text(json.dumps(record, indent=2) + "\n")
    return {**record, "correspondence": totals}
