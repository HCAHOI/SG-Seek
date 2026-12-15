"""The coarse alignment's structure letters: 3Di, learned_a with its own matrix and gaps, or a model's tracks."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

DIR = "coarse"                 # <index>/coarse
RECORD = "coarse.json"
LETTERS = "learned_a"
GAP_OPEN, GAP_EXTEND = 10, 2
TRACKS = "tracks"              # the record's letters on the tracks path
CHOICES = ("auto", "3di", "learned", TRACKS)
ENCODER = "learned_model.bin"  # the index's encoder, beside its packed letters (<index>/clu/reps)
LAMBDA_QUARTER_BITS = math.log(2) / 4
PAD_SCORE = -10                # quarter bits, the matrix's letters past the model's
PAD_FREQ = 1e-5


def index_of(rep_letters: str | Path) -> Path:
    """The index whose representatives' letters are rep_letters (<index>/clu/reps)."""
    return Path(rep_letters).parent.parent


def record_of(index: str | Path) -> dict | None:
    """The index's coarse.json, or None when the coarse alignment uses 3Di."""
    path = Path(index) / DIR / RECORD
    return json.loads(path.read_text()) if path.is_file() else None


def resolve(value: str | None, rep_letters: str | Path | None) -> str:
    """Resolves --coarse-letters for the index of rep_letters; refuses a choice whose letters differ from the
    targets'."""
    value = value or "auto"
    if value not in CHOICES:
        raise ValueError(f"--coarse-letters takes {', '.join(CHOICES)}: {value}")
    record = record_of(index_of(rep_letters)) if rep_letters else None
    tracks = record is not None and record.get("letters") == TRACKS
    learned = record is not None and not tracks
    if value == "auto":
        return TRACKS if tracks else "learned" if learned else "3di"
    if (value == TRACKS) != tracks:
        raise ValueError(f"--coarse-letters={value}: the index ({rep_letters and index_of(rep_letters)}) "
                         f"{'carries' if tracks else 'does not carry'} a model's tracks ({DIR}/{RECORD})")
    if value == "learned" and not learned:
        raise ValueError(f"--coarse-letters=learned: the index ({rep_letters and index_of(rep_letters)}) has no "
                         f"{DIR}/{RECORD} (build_index.py --coarse-letters learned)")
    if value == "3di" and learned:
        raise ValueError(f"--coarse-letters=3di: the index's targets carry {LETTERS} in _ss ({index_of(rep_letters)}/{DIR})")
    return value


def foldseek_args(index: str | Path, record: dict | None = None) -> list[str]:
    """The index's coarse matrix and gaps as Foldseek arguments."""
    record = record if record is not None else record_of(index)
    if record is None:
        raise ValueError(f"{index}: no {DIR}/{RECORD}")
    matrix = str((Path(index) / DIR / record["matrix"]).absolute())
    go, ge = record["gap_open"], record["gap_extend"]
    return ["--sub-mat", f"aa:{matrix},nucl:{matrix}", "--gap-open", f"aa:{go},nucl:{go}",
            "--gap-extend", f"aa:{ge},nucl:{ge}"]


FOLDSEEK_OWN = ("--sub-mat", "--gap-open", "--gap-extend")


def check_line(line: list[str]) -> None:
    """Refuses a Foldseek line that already sets the matrix or gaps the index supplies."""
    if set_ := [a for a in line if a.split("=")[0] in FOLDSEEK_OWN]:
        raise ValueError(f"the coarse alignment's matrix and gaps come from the index (coarse/{RECORD}); the line sets {set_}")


def _index(path: str) -> np.ndarray:
    """A Foldseek .index as int64 rows (key, offset, length), in file order."""
    rows = np.fromfile(path, dtype=np.int64, sep=" ")
    if rows.size % 3:
        raise ValueError(f"{path}: not key / offset / length lines")
    return rows.reshape(-1, 3)


def _index_text(rows: np.ndarray) -> str:
    return "".join(f"{k}\t{o}\t{n}\n" for k, o, n in rows.tolist())


def _write_index(path: str, rows: np.ndarray, source: str, source_rows: np.ndarray) -> None:
    """Writes rows as an .index; copies source's bytes when they already are exactly those lines."""
    data = np.fromfile(source, np.uint8)
    if np.array_equal(rows, source_rows) and len(data):
        digit = (data >= ord("0")) & (data <= ord("9"))
        tab, newline = data == ord("\t"), data == ord("\n")
        # a number's first character: at the start or after a tab or newline
        first = np.r_[True, tab[:-1] | newline[:-1]]
        leading = first[:-1] & (data[:-1] == ord("0")) & digit[1:]
        if (digit | tab | newline).all() and newline[-1] and int(newline.sum()) == len(rows) and \
                int(tab.sum()) == 2 * len(rows) and not leading.any():
            data.tofile(path)
            return
    Path(path).write_text(_index_text(rows))


def letter_db(src: str, dst: str, keys, lengths, tokens) -> None:
    """Copies database src to dst with `_ss` replaced by the letters (0-19, as 3Di characters), other parts linked.
    Every entry needs letters of its record's length."""
    import os
    from algorithms.sgseek.index.gpu_scan import THREEDI
    chars = np.frombuffer(THREEDI.encode(), np.uint8)
    tokens = np.asarray(tokens)
    if len(tokens) and int(tokens.max()) >= len(chars):
        raise ValueError(f"letters up to {int(tokens.max())}: {len(chars)} characters")
    lengths = np.asarray(lengths, np.int64)
    keys = np.asarray(keys, np.int64)
    ends = np.cumsum(lengths)
    if len(ends) and ends[-1] != len(tokens):
        raise ValueError(f"{len(tokens)} letters for lengths summing to {int(ends[-1])}")
    starts = ends - lengths
    ss = _index(src + "_ss.index")
    entries = ss[:, 0]
    # each entry's position among keys (the last of a repeated key)
    order = np.argsort(keys, kind="stable")
    last = np.r_[keys[order][1:] != keys[order][:-1], True] if len(keys) else np.zeros(0, bool)
    order = order[last]
    at = np.searchsorted(keys[order], entries)
    found = (at < len(order)) & (keys[order][np.minimum(at, max(len(order) - 1, 0))] == entries) if len(order) else \
        np.zeros(len(entries), bool)
    if missing := entries[~found][:3].tolist():
        raise ValueError(f"{src}: no letters for keys {missing}")
    pos = order[at]
    n = ss[:, 2]
    if bad := np.flatnonzero(lengths[pos] + 2 != n)[:1].tolist():
        e = bad[0]
        raise SystemExit(f"entry {int(entries[e])}: {int(lengths[pos[e]])} letters for a 3Di record of {int(n[e]) - 2}")
    # the records in the index's order: each entry's letters, then newline and NUL
    if np.array_equal(pos, np.arange(len(keys))):
        text = chars[tokens]
    else:
        lp = lengths[pos]
        within = np.arange(int(lp.sum()), dtype=np.int64) - np.repeat(np.cumsum(lp) - lp, lp)
        text = chars[tokens[np.repeat(starts[pos], lp) + within]]
    offsets = np.cumsum(n) - n
    body = np.empty(int(n.sum()), np.uint8)
    newline = offsets + lengths[pos]
    letter = np.ones(len(body), bool)
    letter[newline] = letter[newline + 1] = False
    body[letter] = text
    body[newline], body[newline + 1] = ord("\n"), 0
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    wanted = set(entries.tolist())
    for part in ("", "_h", "_ca", "_ss"):
        Path(dst + part + ".dbtype").write_bytes(Path(src + part + ".dbtype").read_bytes())
        if part == "_ss":
            body.tofile(dst + "_ss")
            _write_index(dst + "_ss.index", np.stack([entries, offsets, n], 1), src + "_ss.index", ss)
            continue
        every = _index(src + part + ".index")
        rows = every[np.isin(every[:, 0], entries)]
        link = Path(dst + part)
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(os.path.realpath(src + part))
        _write_index(dst + part + ".index", rows, src + part + ".index", every)
    with open(src + ".lookup") as f:
        Path(dst + ".lookup").write_text("".join(l for l in f if int(l.split("\t")[0]) in wanted))


def matrix_of(model_path: str | Path) -> np.ndarray:
    """The model's learned_a substitution matrix, in quarter bits (learned_letters.track_matrices)."""
    from algorithms.sgseek.index import learned_letters
    return learned_letters.track_matrices(learned_letters.model_blob(model_path))[LETTERS]


def write_matrix(path: Path, m: np.ndarray, freq: np.ndarray, title: str) -> dict:
    """Writes a Foldseek .out matrix in quarter bits with lambda ln2/4 and the background, so Foldseek keeps the
    log-odds and rescales them to its bit factor."""
    from algorithms.sgseek.index.gpu_scan import THREEDI
    n = len(THREEDI)
    full = np.full((n, n), PAD_SCORE, np.int64)
    full[:len(m), :len(m)] = m
    f = np.full(n, PAD_FREQ)
    f[:len(freq)] = freq
    f /= f.sum()
    lines = [f"# {title}, quarter bits (round(4 log2 odds))",
             "# Background (precomputed optional): " + " ".join(f"{x:.7g}" for x in f) + " 0.00001",
             f"# Lambda     (precomputed optional): {LAMBDA_QUARTER_BITS:.6f}",
             "  " + "".join(f"{c:>4}" for c in THREEDI + "X")]
    for i, c in enumerate(THREEDI):
        lines.append(c + " " + "".join(f"{v:>4}" for v in full[i]) + f"{0:>4}")
    lines.append("X " + "".join(f"{0:>4}" for _ in range(n + 1)))
    path.write_text("\n".join(lines) + "\n")
    expected = float((np.outer(f, f) * full).sum()) / 4
    return {"expected_bits": round(expected, 3), "diag_bits_mean": round(float(np.diag(m).mean()) / 4, 3),
            "max_bits": float(m.max()) / 4, "min_bits": float(m.min()) / 4}


def build(db: str, index: str | Path, letters: dict, model_path: str | Path,
          matrix: np.ndarray | None = None) -> tuple[str, dict]:
    """Writes <index>/coarse/: the learned_a copy of db, its matrix and coarse.json; returns the copy's prefix and
    the record."""
    began = time.perf_counter()
    d = Path(index).absolute() / DIR
    d.mkdir(parents=True, exist_ok=True)
    copy = str(d / Path(db).name)
    tokens = np.asarray(letters[f"{LETTERS}_tok"])
    letter_db(db, copy, letters["keys"], letters[f"{LETTERS}_len"], tokens)
    m = matrix_of(model_path) if matrix is None else np.asarray(matrix)
    freq = np.bincount(tokens.astype(np.int64), minlength=len(m)).astype(float)
    freq /= max(freq.sum(), 1.0)
    stats = write_matrix(d / f"{LETTERS}.out", m, freq, f"{LETTERS} of {model_path}")
    record = {"letters": LETTERS, "database": Path(db).name, "source": str(db), "matrix": f"{LETTERS}.out",
              "gap_open": GAP_OPEN, "gap_extend": GAP_EXTEND, "model": str(model_path), "matrix_stats": stats,
              "letters_used": int((freq > 0).sum()), "entries": len(letters["keys"]),
              "seconds": round(time.perf_counter() - began, 1)}
    (d / RECORD).write_text(json.dumps(record, indent=1) + "\n")
    return copy, record


def query_db(query_db: str, rep_letters: str | Path, library: str, out: str | Path) -> tuple[str, dict]:
    """Copies the query database into out with learned_a letters in `_ss`, by the index's encoder (the one the
    targets were lettered with); returns its prefix and a record."""
    from algorithms.sgseek.index import alphabet_eval as ae
    from algorithms.sgseek.index import learned_letters
    began = time.perf_counter()
    encoder = Path(rep_letters) / ENCODER
    keys, cas = [], []
    for k, _n, ca, _ss in ae.read_structures(query_db, fast=True):
        keys.append(k)
        cas.append(np.asarray(ca, np.float32))
    tracks, lens = learned_letters.native_letters(library, encoder, cas)
    la = tracks[0]
    copy = str(Path(out).absolute() / Path(query_db).name)
    letter_db(query_db, copy, keys, lens, la)
    return copy, {"letters": LETTERS, "queries": len(keys), "database": copy, "encoder": str(encoder),
                  "seconds": round(time.perf_counter() - began, 3)}


# the tracks path
TRACK_MATRICES = "tracks-matrices.npz"


def tracks_build(index: str | Path, model_path: str | Path) -> dict:
    """Writes <index>/coarse/coarse.json and the matrices of the model's tracks (learned_letters.coarse_of);
    returns the record."""
    from algorithms.sgseek.index import learned_letters
    coarse = learned_letters.coarse_of(learned_letters.model_blob(model_path))
    if coarse is None:
        raise ValueError(f"{model_path} carries no coarse alignment tracks")
    d = Path(index).absolute() / DIR
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / TRACK_MATRICES, **{f"matrix_{f}": m for f, m in enumerate(coarse["matrices"])})
    record = {"letters": TRACKS, "model": str(model_path), "matrices": TRACK_MATRICES,
              **{k: v for k, v in coarse.items() if k != "matrices"}}
    (d / RECORD).write_text(json.dumps(record, indent=1) + "\n")
    return record


def session_tracks(index: str | Path, record: dict | None = None) -> dict:
    """The record's sizes, matrices, biases, amino-acid factor and gaps as Session.coarse_tracks takes them."""
    record = record if record is not None else record_of(index)
    if record is None or record.get("letters") != TRACKS:
        raise ValueError(f"{index}: no tracks record ({DIR}/{RECORD})")
    with np.load(Path(index) / DIR / record["matrices"]) as z:
        matrices = [np.asarray(z[f"matrix_{f}"], np.int16) for f in range(len(record["sizes"]))]
    return {"sizes": list(record["sizes"]), "matrices": matrices, "bias": list(record["bias"]),
            "aa_factor": float(record["aa_factor"]), "gap_open": int(record["gap_open"]),
            "gap_extend": int(record["gap_extend"])}


def track_letters(letters: dict, names: list[str] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """keys, offsets and letters [tracks, residues] of a letters dict's factors (learned_a, learned_b, ...), the
    entries in its order."""
    tracks = sorted(k[:-4] for k in letters if k.endswith("_tok") and k.startswith("learned_"))
    lens = np.asarray(letters[f"{tracks[0]}_len"], np.int64)
    for t in tracks[1:]:
        if not np.array_equal(np.asarray(letters[f"{t}_len"]), lens):
            raise ValueError(f"track {t}'s lengths differ from {tracks[0]}'s")
    offsets = np.zeros(len(lens) + 1, np.int64)
    np.cumsum(lens, out=offsets[1:])
    flat = np.stack([np.asarray(letters[f"{t}_tok"], np.uint8) for t in tracks])
    return np.asarray(letters["keys"], np.int64), offsets, flat


def as_bytes(names) -> np.ndarray:
    """Names as a bytes array (ASCII by numpy's cast, else UTF-8 one at a time)."""
    names = np.asarray(names)
    if names.dtype.kind == "S":
        return names
    try:
        return names.astype(np.bytes_)
    except UnicodeEncodeError:
        return np.char.encode(names.astype(str), "utf-8")


def sorted_find(hay: np.ndarray, needles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Whether each needle is in hay, and the place of its last occurrence there (0 where it is not)."""
    order = np.argsort(hay, kind="stable")
    at = np.searchsorted(hay[order], needles, side="right") - 1
    ok = at >= 0
    ok[ok] = hay[order[at[ok]]] == needles[ok]
    return ok, np.where(ok, order[np.maximum(at, 0)], 0) if len(order) else np.zeros(len(needles), np.int64)


def targets_build(index: str | Path, target: str | Path, names, tracks: tuple) -> dict:

    from algorithms.sgseek.index import alphabet_eval as ae
    began = time.perf_counter()
    target = str(target)
    members = target + "_seq" if Path(target + "_seq.lookup").is_file() else target
    # the lookups as sorted arrays, not dicts: every member's key and name, the representatives' (keys are unique,
    # names too)
    mkeys, mnames = ae.read_lookup_arrays(members + ".lookup")
    rkeys, rnames = ae.read_lookup_arrays(target + ".lookup")
    by_key = np.argsort(mkeys, kind="stable")
    keys, knames = mkeys[by_key], mnames[by_key]
    found, i = sorted_find(mnames, rnames)
    if wrong := rkeys[~found | (mkeys[i] != rkeys)][:3].tolist():
        raise SystemExit(f"{target}: representatives {wrong} have other keys in {members}")
    del mkeys, mnames, rkeys, rnames
    names = as_bytes(names)
    _keys0, offsets0, flat0 = tracks
    found, at = sorted_find(names, knames)
    if missing := knames[~found][:3].astype(str).tolist():
        raise SystemExit(f"{members}: no letters for {missing}")
    lens = offsets0[at + 1] - offsets0[at]
    offsets = np.zeros(len(keys) + 1, np.int64)
    np.cumsum(lens, out=offsets[1:])
    d = Path(index) / DIR
    name = Path(target).name
    np.save(d / f"keys-{name}.npy", keys)
    np.save(d / f"offsets-{name}.npy", offsets)
    flat = np.lib.format.open_memmap(d / f"letters-{name}.npy", mode="w+", dtype=flat0.dtype,
                                     shape=(flat0.shape[0], int(offsets[-1])))
    gather_entries(flat0, offsets0[at], lens, offsets, flat)
    flat.flush()
    del flat
    return {"entries": len(keys), "residues": int(offsets[-1]), "seconds": round(time.perf_counter() - began, 1)}


def gather_entries(src: np.ndarray, starts: np.ndarray, lens: np.ndarray, offsets: np.ndarray, out: np.ndarray,
                   chunk: int = 1 << 24) -> None:
    """out[:, offsets[i]:offsets[i + 1]] = src[:, starts[i]:starts[i] + lens[i]] for every entry i, in runs of about
    chunk residues, so the gather index never spans the whole array."""
    i, n = 0, len(lens)
    while i < n:
        j = max(i + 1, int(np.searchsorted(offsets, offsets[i] + chunk, side="right")) - 1)
        j = min(j, n)
        run = lens[i:j]
        local = np.arange(int(offsets[j] - offsets[i]), dtype=np.int64) - np.repeat(offsets[i:j] - offsets[i], run)
        out[:, offsets[i]:offsets[j]] = src[:, np.repeat(starts[i:j], run) + local]
        i = j


def targets_of(index: str | Path, target: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The search's target letters (targets_build), mapped."""
    d, name = Path(index) / DIR, Path(target).name
    path = d / f"letters-{name}.npy"
    if not path.is_file():
        raise SystemExit(f"the index lacks the coarse alignment's target letters: {path} (build_index.py writes them)")
    return (np.load(d / f"keys-{name}.npy"), np.load(d / f"offsets-{name}.npy"), np.load(path, mmap_mode="r"))


def query_tracks(query_db: str, rep_letters: str | Path, library: str, out: str | Path, segment_index=None
                 ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], dict]:
    """The queries' letters of every factor by the index's encoder (the targets' encoder), for the coarse alignment
    and saved in out for the letter scan (sgseek --letter-scan-query-letters); with a segment index that carries the
    vector head, each query's whole-chain vector from the same pass of the encoder, saved in out as vectors.npy for the
    segment search (sgseek --segment-query-vectors)."""
    from algorithms.sgseek.index import alphabet_eval as ae
    from algorithms.sgseek.index import learned_letters
    began = time.perf_counter()
    encoder = Path(rep_letters) / ENCODER
    keys, cas = [], []
    for k, _n, ca, _ss in ae.read_structures(query_db, fast=True):
        keys.append(k)
        cas.append(np.asarray(ca, np.float32))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if segment_index:
        from algorithms.sgseek import segment_index as si
        if (Path(segment_index) / si.ENCODER).read_bytes() != encoder.read_bytes():
            raise ValueError(f"{segment_index}/{si.ENCODER} is not the encoder of {encoder}: the letters and vectors "
                             "come from one pass of one encoder")
        head = Path(segment_index) / si.VECTOR_HEAD
        size = int(np.frombuffer(head.read_bytes()[16:20], np.int32)[0])   # NVH1, hidden, width, heads, out
        whole = np.arange(len(cas), dtype=np.int64)
        tracks, lens, vectors = learned_letters.native_encode(library, encoder, head, cas, whole, np.zeros_like(whole),
                                                              np.array([len(c) for c in cas], np.int64), size)
        np.save(out / "vectors.npy", vectors)
    else:
        tracks, lens = learned_letters.native_letters(library, encoder, cas)
    keys = np.asarray(keys, np.int64)
    np.save(out / "keys.npy", keys)
    for name, t in zip(learned_letters.factor_names(len(tracks)), tracks):
        np.save(out / f"{name}_tok.npy", t)
        np.save(out / f"{name}_len.npy", lens)
    offsets = np.zeros(len(keys) + 1, np.int64)
    np.cumsum(lens, out=offsets[1:])
    flat = np.stack([np.asarray(t, np.uint8) for t in tracks]) if tracks else np.zeros((0, 0), np.uint8)
    return (keys, offsets, flat), {"letters": TRACKS, "queries": len(keys), "encoder": str(encoder),
                                   "vectors": bool(segment_index), "seconds": round(time.perf_counter() - began, 3)}
