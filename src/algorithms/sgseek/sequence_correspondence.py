"""The sequence bypass's correspondence: its prefiltered pairs aligned and superposed in the engine; no labels or
evaluator dependencies."""
from __future__ import annotations
import json
import time
from pathlib import Path

import numpy as np

from algorithms import structure_id


def data_parts(prefix: Path) -> list[Path]:
    """An MMseqs database's data files: the file itself, or the numbered parts threads write."""
    parts = [prefix] if prefix.is_file() else sorted(
        (p for p in prefix.parent.glob(prefix.name + ".*") if p.suffix[1:].isdigit()),
        key=lambda p: int(p.suffix[1:]))
    if not parts:
        raise FileNotFoundError(prefix)
    return parts


def aa_residues(db: str) -> int:
    """The residues `align` computes E-values against (DBReader::getAminoAcidDBSize): the data's bytes less each
    entry's newline and null."""
    entries = Path(db + ".index").read_bytes().count(b"\n")
    return sum(p.stat().st_size for p in data_parts(Path(db))) - 2 * entries


def records(prefix: Path):
    """MMseqs uncompressed data records; threads may write multiple numbered parts."""
    parts = data_parts(prefix)
    index = sorted((int(off), int(size), int(key)) for key, off, size in
                   (line.split() for line in Path(str(prefix) + ".index").read_text().splitlines()))
    part = 0
    base = 0
    handle = parts[part].open("rb")
    try:
        for offset, size, key in index:
            while offset >= base + parts[part].stat().st_size:
                base += parts[part].stat().st_size
                handle.close()
                part += 1
                handle = parts[part].open("rb")
            handle.seek(offset - base)
            data = handle.read(size)
            if len(data) != size or not data.endswith(b"\0"):
                raise ValueError(f"invalid/split/compressed record: {prefix}, key {key}")
            yield key, data[:-1].decode().splitlines()
    finally:
        handle.close()


def write_records(prefix: Path, entries, dbtype: int):
    with prefix.open("wb") as data, Path(str(prefix) + ".index").open("w") as index:
        for key, rows in entries:
            body = ("".join(row + "\n" for row in rows) + "\0").encode()
            index.write(f"{key}\t{data.tell()}\t{len(body)}\n")
            data.write(body)
    Path(str(prefix) + ".dbtype").write_bytes(dbtype.to_bytes(4, "little"))


def _stamp(path: str) -> list:
    st = Path(path).stat()
    return [path, st.st_size, st.st_mtime_ns]


def keymap(aa_target: str, target: str, build: bool = True) -> np.ndarray:
    """Per key of the padded AA database: the original database's key of the same name (-1: none) and the byte
    offset of the AA entry's line in its .lookup."""
    path, record = Path(aa_target + ".keymap.npy"), Path(aa_target + ".keymap.json")
    stamps = [_stamp(aa_target + ".lookup"), _stamp(target + ".lookup")]
    if path.is_file() and record.is_file():
        if json.loads(record.read_text()) != stamps:
            raise ValueError(f"{path} was made from other lookups; remove it to rebuild")
        return np.load(path)
    if not build:
        raise FileNotFoundError(f"{path}: made with the AA padding (the adapter's index build)")
    original = {}
    with open(target + ".lookup") as handle:
        for line in handle:
            key, name, *_ = line.rstrip().split("\t")
            original[name] = int(key)
    rows = []
    with open(aa_target + ".lookup", "rb") as handle:
        at = 0
        for raw in handle:
            key, name, *_ = raw.decode().rstrip().split("\t")
            rows.append((int(key), original.get(name, -1), at))
            at += len(raw)
    table = np.full((max(k for k, _o, _a in rows) + 1, 2), -1, dtype=np.int64)
    for key, orig, at in rows:
        table[key] = (orig, at)
    np.save(path, table)
    record.write_text(json.dumps(stamps) + "\n")
    return table


def scan_keymap(tokens: str) -> np.ndarray:
    """The keymap for scan prefilter records, whose targets already are structure keys: identity plus lookup
    offsets."""
    keys = np.load(Path(tokens) / "keys.npy")
    at = np.load(Path(tokens) / "lookup_offsets.npy")
    table = np.full((int(keys.max()) + 1 if len(keys) else 0, 2), -1, dtype=np.int64)
    table[keys, 0], table[keys, 1] = keys, at
    return table


def prepare(a):
    a.out.mkdir(exist_ok=False, parents=True)
    started = time.perf_counter()
    # Map only referenced padded keys, through the target's key map; the original target remains the complete DB.
    pref = list(records(a.aa / "foldseek.tsv.pref"))
    wanted = sorted({int(row.split("\t", 1)[0]) for _, rows in pref for row in rows})
    # scan records use structure keys; Marv's use the padded AA database's
    scan = getattr(a, "prefilter", "marv") == "scan"
    table = scan_keymap(a.aa_target) if scan else keymap(a.aa_target, a.target, build=getattr(a, "build_keymap", True))
    if wanted and (wanted[-1] >= len(table) or (table[wanted, 0] < 0).any()):
        raise ValueError("AA prefilter and structure database target sets differ")
    original = {k: int(table[k, 0]) for k in wanted}
    # a target's name read when a row is written
    offset = {original[k]: int(table[k, 1]) for k in wanted}
    target_names = {}
    lookup = open((a.target if scan else a.aa_target) + ".lookup", "rb")

    def name_of(t: int) -> str:
        name = target_names.get(t)
        if name is None:
            lookup.seek(offset[t])
            name = target_names[t] = structure_id(lookup.readline().decode().split("\t", 2)[1])
        return name
    query = getattr(a, "query", None) or str(a.aa / "foldseek.tsv.query")
    qnames = {int(key): structure_id(name) for key, name, *_ in
              (line.rstrip().split("\t") for line in Path(query + ".lookup").read_text().splitlines())}
    try:
        return prepare_engine(a, pref, table, query, qnames, name_of, started)
    finally:
        lookup.close()


# the alignment task's first call: TM only where min(qTM, tTM) <= aligned pairs / longer chain can reach 0.5 (that
# call's TM decides nothing: every pair is aligned again for its own alignment, kept_alignments)
TM_COVER = 0.5
BATCH_PAIRS = 1 << 24


def prepare_engine(a, pref, table, query, qnames, name_of, started):
    """Queries in the prefilter's order. a.budget (absent: 0): the most bytes of the device each engine call takes,
    beside a search on another thread (run.py)."""
    from algorithms.sgseek import engine
    keys = np.array([key for key, _ in pref], np.int64)
    sizes = np.array([len(rows) for _, rows in pref], np.int64)
    offsets = np.zeros(len(keys) + 1, np.int64)
    np.cumsum(sizes, out=offsets[1:])
    targets = table[np.array([int(row.split("\t", 1)[0]) for _, rows in pref for row in rows], np.int64), 0]
    # the target's residue count, given by a batched caller
    residues = getattr(a, "dbresidues", None) or aa_residues(a.target)
    parts, inner, calls = [], {"call": 0.0, "prepare": 0.0, "device": 0.0, "rows": 0.0}, 0
    align_began = time.perf_counter()
    q0 = 0
    while q0 < len(keys):
        q1 = min(max(int(np.searchsorted(offsets, offsets[q0] + BATCH_PAIRS, side="right")) - 1, q0 + 1), len(keys))
        p0, p1 = int(offsets[q0]), int(offsets[q1])
        if p1 > p0:
            rows, _o, _r, seconds = engine.seq_align(a.library, query, a.target, keys[q0:q1], offsets[q0:q1 + 1] - p0,
                                                     targets[p0:p1], segcap=0,
                                                     # the evidence merge: every pair's TM
                                                     tmcover=0.0 if getattr(a, "evidence_rows", None) is not None
                                                     else TM_COVER, dbresidues=residues,
                                                     runs=False, budget=getattr(a, "budget", 0))
            if not (np.array_equal(rows["t"], targets[p0:p1]) and
                    np.array_equal(rows["q"], np.repeat(keys[q0:q1], sizes[q0:q1]))):
                raise RuntimeError("sgseek_seq_align returned rows out of the list's order")
            parts.append(rows)
            inner = {name: inner[name] + seconds[name] for name in inner}
            calls += 1
        q0 = q1
    rows = np.concatenate(parts) if parts else np.zeros(0, engine.SEQ_ROW)
    align_seconds = time.perf_counter() - align_began
    pair_q = np.repeat(np.arange(len(keys)), sizes)
    bits = rows["bits"].astype(np.int64)
    aligned = (rows["status"] & engine.SEQ_NO_ALIGNMENT) == 0
    # every aligned pair, each query's in align's order
    order = np.lexsort((rows["t"], rows["tlen"], -bits, rows["evalue"], pair_q))
    order = order[aligned[order]]
    counts = {"prefilter_pairs": int(offsets[-1]), "aligned": int(aligned.sum())}
    if getattr(a, "evidence_rows", None) is not None:
        # the evidence merge: every aligned pair, held for the engine's merge (HitsTable::WriteEvidence)
        tm = np.where(rows["qtm"][order] > 0, (rows["qtm"][order] + rows["ttm"][order]) / 2, -1.0)
        a.evidence_rows.append(([qnames[int(keys[qi])] for qi in pair_q[order].tolist()],
                                [name_of(t) for t in rows["t"][order].tolist()], rows["evalue"][order].copy(), tm))
    # the alignment task: every aligned pair's alignment
    kept_record = kept_alignments(a, query, keys, pair_q[order], rows["t"][order], rows[order], qnames, name_of,
                                  residues) if getattr(a, "alignments", False) else None

    block = np.flatnonzero((rows["status"] & engine.SEQ_BLOCK_ALIGNER) != 0)
    (a.out / "block-aligner.tsv").write_text("".join(
        f"{qnames[int(q)]}\t{name_of(int(t))}\n" for q, t in zip(rows["q"][block].tolist(), rows["t"][block].tolist())))
    result = {"kind": "offline_correspondence_features", "aa_case": str(a.aa), "target": a.target, "align": "engine",
              "commands": [], **counts, "dbresidues": residues, "tmcover": TM_COVER, "seq_align_calls": calls,
              "seq_align_engine_seconds": inner, "seq_align_seconds": align_seconds,
              "block_aligner_pairs": len(block),
              **({"alignments": kept_record} if kept_record is not None else {}),
              "seconds": time.perf_counter() - started}
    (a.out / "features.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return result


# --qtm-ranked-alignments: the runs a kept pair's correspondence holds in the first call (more are aligned again for
# them)
ALIGNMENT_SEGCAP = 64


def runs_cigar(runs) -> str:
    """A correspondence's runs of consecutive aligned pairs (q0, t0, length"""
    ops: list[list] = []
    end_q = end_t = None
    for q0, t0, length in runs:
        if end_q is not None:
            for count, op in ((q0 - end_q, "I"), (t0 - end_t, "D")):
                if count < 0:
                    raise ValueError(f"runs out of order: {runs}")
                if count:
                    ops.append([count, op])
        if ops and ops[-1][1] == "M":
            ops[-1][0] += length
        else:
            ops.append([length, "M"])
        end_q, end_t = q0 + length, t0 + length
    return "".join(f"{count}{op}" for count, op in ops)


def kept_alignments(a, query, keys, qi, targets, first, qnames, name_of, residues) -> dict:
    """The alignment task (run.py --qtm-ranked-alignments): every aligned pair aligned again with its runs, its qTM
    the engine's own superposition's, into alignments.tsv"""
    from algorithms.sgseek import engine
    began = time.perf_counter()
    queries, counts = np.unique(qi, return_counts=True)
    offsets = np.zeros(len(queries) + 1, np.int64)
    np.cumsum(counts, out=offsets[1:])
    rows, run_offsets, runs, seconds = engine.seq_align(a.library, query, a.target, keys[queries], offsets, targets,
                                                        segcap=ALIGNMENT_SEGCAP, tmcover=0.0, dbresidues=residues,
                                                        budget=getattr(a, "budget", 0))
    if not np.array_equal(rows["t"], targets):
        raise RuntimeError("sgseek_seq_align returned rows out of the list's order")
    searched = first["qtm"] >= 0
    pairs = []
    for k, (q, t) in enumerate(zip(np.repeat(queries, counts).tolist(), targets.tolist())):
        segs = runs[run_offsets[k]:run_offsets[k + 1]].tolist()
        pairs.append((qnames[int(keys[q])], name_of(t), segs[0][0] + 1, segs[0][1] + 1, runs_cigar(segs), k))
    aligned = time.perf_counter()
    # the last column is the engine's own superposition qTM, written as the sixth
    with (a.out / "alignments.tsv").open("w") as out:
        for q, t, qstart, tstart, cigar, k in pairs:
            qtm = float(rows["qtm"][k])
            out.write(f"{q}\t{t}\t{qstart}\t{tstart}\t{cigar}\t{qtm!r}\t{float(rows['ttm'][k])!r}\t{qtm!r}\n")
    return {"pairs": int(len(targets)), "segcap": ALIGNMENT_SEGCAP,
            "score_differs": int((rows["score"] != first["score"]).sum()),
            "tm_differs": int((searched & ((rows["qtm"] != first["qtm"]) | (rows["ttm"] != first["ttm"]))).sum()),
            "seq_align_engine_seconds": seconds, "align_seconds": aligned - began,
            "write_seconds": time.perf_counter() - aligned, "seconds": time.perf_counter() - began}
