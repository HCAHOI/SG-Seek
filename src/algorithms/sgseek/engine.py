"""libsgseek.so's interface through ctypes: a session opened once with sgseek's options, its calls on lists in
memory."""
from __future__ import annotations

import contextlib
import ctypes
import itertools
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

# a build row: query key, reference key, the TM-scores normalised by the query and by the reference (four decimals)
ROW = np.dtype([("q", "<i8"), ("t", "<i8"), ("tmq", "<f8"), ("tmr", "<f8")])
# a start transform's floats (StartTransforms::NFIELDS): the rotation row-major, then the translation
START_FIELDS = 12

_I64 = ctypes.POINTER(ctypes.c_longlong)


def csr(lists: Mapping[int, Sequence[int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A list as the arrays the interface takes, the queries in key order, each query's targets in their order."""
    queries = np.array(sorted(lists), dtype=np.int64)
    counts = np.array([len(lists[q]) for q in queries.tolist()], dtype=np.int64)
    offsets = np.zeros(len(queries) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    targets = np.fromiter((t for q in queries.tolist() for t in lists[q]), dtype=np.int64, count=int(offsets[-1]))
    return queries, offsets, targets


def _pointer(array: np.ndarray):
    return array.ctypes.data_as(_I64)


def aa_prefilter(lib: str | Path, query: str | Path, target: str | Path, max_seqs: int, out: str | Path) -> int:
    """The sequence bypass's prefilter in this process (sgseek_aa_prefilter,
    method/sgseek/src/prefilter/AaPrefilter.cpp)"""
    library = ctypes.CDLL(str(lib))
    call = library.sgseek_aa_prefilter
    call.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_longlong, ctypes.c_char_p]
    call.restype = ctypes.c_longlong
    n = call(str(query).encode(), str(target).encode(), int(max_seqs), str(out).encode())
    if n < 0:
        error = library.sgseek_error
        error.argtypes = [ctypes.c_void_p]
        error.restype = ctypes.c_char_p
        raise RuntimeError(f"sgseek_aa_prefilter: {error(None).decode()}")
    return n


def _error(library) -> str:
    error = library.sgseek_error
    error.argtypes = [ctypes.c_void_p]
    error.restype = ctypes.c_char_p
    return error(None).decode(errors="replace")


def aa_scan(lib: str | Path, tokens: str | Path, letters: np.ndarray, offsets: np.ndarray, max_seqs: int,
            cut: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """The sequence bypass's prefilter by our scan: each query's top max_seqs target entries above cut, without a
    session. Returns counts, entries (into the directory's keys.npy), scores and the phases' seconds."""
    library = ctypes.CDLL(str(lib))
    call = library.sgseek_aa_scan
    call.argtypes = [ctypes.c_char_p, ctypes.c_void_p, _I64, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_int,
                     _I64, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
    call.restype = ctypes.c_longlong
    letters = np.ascontiguousarray(letters, dtype=np.uint8)
    offsets = np.ascontiguousarray(offsets, dtype=np.int64)
    nq = len(offsets) - 1
    counts = np.zeros(nq, np.int64)
    entries = np.zeros((nq, max_seqs), np.int32)
    scores = np.zeros((nq, max_seqs), np.float32)
    seconds = (ctypes.c_double * 5)()
    if call(str(tokens).encode(), letters.ctypes.data, _pointer(offsets), nq, int(max_seqs), int(cut), _pointer(counts),
            entries.ctypes.data, scores.ctypes.data, seconds) < 0:
        raise RuntimeError(f"sgseek_aa_scan: {_error(library)}")
    return counts, entries, scores, dict(zip(("call", "load", "profiles", "scans", "gate"), seconds))


class AaScanIndex:
    """aa_scan in parts: the tokens loaded once, then batches. Takes no library lock, so seq_align can run on
    another thread. A context manager."""

    def __init__(self, lib: str | Path, tokens: str | Path):
        self.lib = ctypes.CDLL(str(lib))
        self.lib.sgseek_aa_scan_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_double)]
        self.lib.sgseek_aa_scan_open.restype = ctypes.c_void_p
        self.lib.sgseek_aa_scan_batch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, _I64, ctypes.c_longlong,
                                                    ctypes.c_longlong, ctypes.c_int, _I64, ctypes.c_void_p,
                                                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
        self.lib.sgseek_aa_scan_batch.restype = ctypes.c_longlong
        self.lib.sgseek_aa_scan_close.argtypes = [ctypes.c_void_p]
        self.lib.sgseek_aa_scan_close.restype = None
        self.lib.sgseek_aa_scan_error.argtypes = []
        self.lib.sgseek_aa_scan_error.restype = ctypes.c_char_p
        seconds = ctypes.c_double(0)
        self.handle = self.lib.sgseek_aa_scan_open(str(tokens).encode(), ctypes.byref(seconds))
        if not self.handle:
            raise RuntimeError(f"sgseek_aa_scan_open: {self.lib.sgseek_aa_scan_error().decode(errors='replace')}")
        self.load_seconds = seconds.value

    def batch(self, letters: np.ndarray, offsets: np.ndarray, max_seqs: int,
              cut: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """aa_scan's results for these queries."""
        letters = np.ascontiguousarray(letters, dtype=np.uint8)
        offsets = np.ascontiguousarray(offsets, dtype=np.int64)
        nq = len(offsets) - 1
        counts = np.zeros(nq, np.int64)
        entries = np.zeros((nq, max_seqs), np.int32)
        scores = np.zeros((nq, max_seqs), np.float32)
        seconds = (ctypes.c_double * 4)()
        if self.lib.sgseek_aa_scan_batch(self.handle, letters.ctypes.data, _pointer(offsets), nq, int(max_seqs),
                                           int(cut), _pointer(counts), entries.ctypes.data, scores.ctypes.data,
                                           seconds) < 0:
            raise RuntimeError(f"sgseek_aa_scan_batch: {self.lib.sgseek_aa_scan_error().decode(errors='replace')}")
        return counts, entries, scores, dict(zip(("call", "profiles", "scans", "gate"), seconds))

    def close(self) -> None:
        if self.handle:
            self.lib.sgseek_aa_scan_close(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def seq_align_hold(lib: str | Path, query: str | Path, target: str | Path) -> None:
    """Holds seq_align's two databases open across calls until seq_align_release."""
    library = ctypes.CDLL(str(lib))
    library.sgseek_seq_align_hold.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    library.sgseek_seq_align_hold.restype = ctypes.c_int
    if library.sgseek_seq_align_hold(str(query).encode(), str(target).encode()) < 0:
        raise RuntimeError(f"sgseek_seq_align_hold: {_error(library)}")


def seq_align_release(lib: str | Path) -> None:
    library = ctypes.CDLL(str(lib))
    library.sgseek_seq_align_release.argtypes = []
    library.sgseek_seq_align_release.restype = None
    library.sgseek_seq_align_release()


def scan_gate(lib: str | Path, closed: bool) -> None:
    """Closes or opens the scan gate; while closed, aa_scan waits until the search's letter scan has returned."""
    library = ctypes.CDLL(str(lib))
    library.sgseek_scan_gate.argtypes = [ctypes.c_int]
    library.sgseek_scan_gate.restype = ctypes.c_int
    library.sgseek_scan_gate(1 if closed else 0)


def aa_tokens(lib: str | Path, letters: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, int]:
    """Target entries' amino acids as codes, masked to X as makepaddedseqdb --mask 1 does; and the count masked."""
    library = ctypes.CDLL(str(lib))
    call = library.sgseek_aa_tokens
    call.argtypes = [ctypes.c_void_p, _I64, ctypes.c_longlong, ctypes.c_void_p]
    call.restype = ctypes.c_longlong
    letters = np.ascontiguousarray(letters, dtype=np.uint8)
    offsets = np.ascontiguousarray(offsets, dtype=np.int64)
    codes = np.empty_like(letters)
    masked = call(letters.ctypes.data, _pointer(offsets), len(offsets) - 1, codes.ctypes.data)
    return codes, int(masked)


# a sequence alignment row (SeqAlignRow, method/sgseek/src/coarse/SeqAlign.h, 88 bytes)
SEQ_NO_ALIGNMENT, SEQ_BLOCK_ALIGNER, SEQ_NO_CA = 1, 2, 4
SEQ_ROW = np.dtype([("q", "<i8"), ("t", "<i8"), ("evalue", "<f8"), ("qtm", "<f8"), ("ttm", "<f8"), ("score", "<i4"),
                    ("bits", "<i4"), ("qstart", "<i4"), ("qend", "<i4"), ("tstart", "<i4"), ("tend", "<i4"),
                    ("alnlen", "<i4"), ("nmatch", "<i4"), ("nseg", "<i4"), ("qlen", "<i4"), ("tlen", "<i4"),
                    ("status", "<i4")])
assert SEQ_ROW.itemsize == 88, "SEQ_ROW must match SeqAlignRow (static_assert in SeqAlign.h)"


def seq_align(lib: str | Path, query: str | Path, target: str | Path, queries: np.ndarray, offsets: np.ndarray,
              targets: np.ndarray, segcap: int = 8, tmcover: float = 0.0,
              dbresidues: int = 0, runs: bool = True, budget: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """The amino-acid alignment of a list's pairs, keys of the Foldseek databases query and target, with the
    TM-scores of each alignment's correspondence (sgseek_seq_align, method/sgseek/src/coarse/SeqAlign.cpp)"""
    library = ctypes.CDLL(str(lib))
    call = library.sgseek_seq_align
    call.argtypes = [ctypes.c_char_p, ctypes.c_char_p, _I64, _I64, ctypes.c_longlong, _I64, ctypes.c_int,
                     ctypes.c_double, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_void_p,
                     ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)]
    call.restype = ctypes.c_longlong
    error = library.sgseek_error
    error.argtypes = [ctypes.c_void_p]
    error.restype = ctypes.c_char_p

    def run(qs, offs, ts, cap, cover):
        qs, offs, ts = (np.ascontiguousarray(a, dtype=np.int64) for a in (qs, offs, ts))
        rows = np.empty(len(ts), dtype=SEQ_ROW)
        # a pair's first nseg runs written (none without runs)
        segs = np.empty((len(ts), max(cap, 1), 3), dtype=np.int32) if cap else None
        seconds = (ctypes.c_double * 4)()
        n = call(str(query).encode(), str(target).encode(), _pointer(qs), _pointer(offs), len(qs), _pointer(ts),
                 int(cap), float(cover), int(dbresidues), int(budget), rows.ctypes.data_as(ctypes.c_void_p),
                 segs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if cap else None, seconds)
        if n < 0:
            raise RuntimeError(f"sgseek_seq_align: {error(None).decode(errors='replace')}")
        return rows, segs, dict(zip(("call", "prepare", "device", "rows"), seconds))

    if not runs:
        rows, _segs, seconds = run(queries, offsets, targets, 0, tmcover)
        return rows, None, None, seconds
    rows, segs, seconds = run(queries, offsets, targets, segcap, tmcover)
    nseg = rows["nseg"].astype(np.int64)
    run_offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum(nseg, out=run_offsets[1:])
    flat = np.zeros((int(run_offsets[-1]), 3), dtype=np.int32)
    # the runs of the pairs that fit, in place (segcap 0: none fit, every pair with runs is aligned again)
    if segs is not None:
        held = (np.arange(segs.shape[1])[None, :] < nseg[:, None]) & (nseg <= segcap)[:, None]
        i, j = np.nonzero(held)
        flat[run_offsets[i] + j] = segs[i, j]
    over = np.flatnonzero(nseg > segcap)
    if len(over):
        # the pairs whose runs did not fit, again as a list of their own (each its query's entry), without the TM
        # search (no pair's aligned pairs reach twice the longer chain): their rows are the first call's
        again, again_segs, more = run(rows["q"][over], np.arange(len(over) + 1), rows["t"][over], int(nseg[over].max()),
                                      2.0)
        seconds = {k: v + more[k] for k, v in seconds.items()}
        if not (np.array_equal(again["score"], rows["score"][over]) and np.array_equal(again["nseg"], rows["nseg"][over])):
            raise RuntimeError("sgseek_seq_align: a pair aligned differently when aligned again")
        i, j = np.nonzero(np.arange(again_segs.shape[1])[None, :] < nseg[over][:, None])
        flat[run_offsets[over[i]] + j] = again_segs[i, j]
    return rows, run_offsets, flat, seconds


def structure_db(lib: str | Path, inputs: Sequence[str | Path], out: str | Path, threads: int) -> dict:
    """A structure database without 3Di at out (sgseek_structure_db, method/sgseek/src/coarse/StructureDB.cpp)"""
    import time
    began = time.perf_counter()
    library = ctypes.CDLL(str(lib))
    call = library.sgseek_structure_db
    call.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_longlong, ctypes.c_char_p, ctypes.c_int, _I64]
    call.restype = ctypes.c_longlong
    words = (ctypes.c_char_p * len(inputs))(*[str(i).encode() for i in inputs])
    counts = np.zeros(5, np.int64)
    if call(words, len(inputs), str(out).encode(), int(threads), _pointer(counts)) < 0:
        raise RuntimeError(f"sgseek_structure_db: {_error(library)}")
    return {**dict(zip(("files", "unreadable", "too_short", "not_protein", "entries"), counts.tolist())),
            "seconds": round(time.perf_counter() - began, 3)}


class WordIndex:


    keep_scores = True  # the per-query score dictionaries (last_scores) beside the lists

    def __init__(self, lib: str | Path, tok: np.ndarray, lens: np.ndarray, sizes: Sequence[int], kmax: int, head: int,
                 m: int | None, band: int = 4, part: int = 1 << 26, listed: int = 100, session: Session | None = None,
                 chunk: int = 1 << 26):
        self._lib_path = lib
        self.lib = ctypes.CDLL(str(lib))
        _words_api(self.lib)
        # residue-major letters (step a residue), or track-major [step, residues] (scan_mates.word_letters' tracks,
        # read in place)
        self.tok = np.ascontiguousarray(tok)
        if self.tok.dtype not in (np.uint8, np.int16):
            raise ValueError(f"letters are uint8 or int16, not {self.tok.dtype}")
        self.lens = np.ascontiguousarray(lens, dtype=np.int64)
        self.sizes, self.step = tuple(int(x) for x in sizes), len(sizes)
        self.kmax, self.head, self.band, self.listed = int(kmax), int(head), int(band), int(listed)
        self.m = None if m is None else int(m)
        self.n = len(self.lens)
        if self.tok.ndim == 2 and self.tok.shape[0] != self.step:
            raise ValueError(f"{self.tok.shape[0]} tracks for {self.step} letters a residue")
        if self.tok.size < int(self.lens.sum()) * self.step:
            raise ValueError(f"{self.tok.size} letters for {int(self.lens.sum())} residues of {self.step} letters")
        self.session = session
        self.stored = np.zeros(self.n, dtype=bool)
        self.last: dict = {}
        self.last_scores: dict = {}
        sizes_ = np.ascontiguousarray(self.sizes, dtype=np.int32)
        on = session.handle if session is not None else None
        if self.tok.ndim == 2:
            self.handle = self.lib.sgseek_words_open_tracks(on, self.tok.ctypes.data, self.tok.itemsize,
                                                              self.tok.shape[1], _pointer(self.lens), self.n,
                                                              sizes_.ctypes.data, self.step, self.kmax, self.head,
                                                              self.band)
        else:
            self.handle = self.lib.sgseek_words_open(on, self.tok.ctypes.data, self.tok.itemsize,
                                                       _pointer(self.lens), self.n, sizes_.ctypes.data, self.step,
                                                       self.kmax, self.head, self.band)
        if not self.handle:
            raise RuntimeError(f"sgseek_words_open: {_error(self.lib)}")
        self._chunk, self._part = int(chunk), int(part)
        self._plan()

    def _live(self):
        if not getattr(self, "handle", None):
            raise RuntimeError("the word index is closed")
        return self.handle

    def _failed(self, call: str) -> RuntimeError:
        error = self.lib.sgseek_error
        error.argtypes = [ctypes.c_void_p]
        error.restype = ctypes.c_char_p
        handle = self.session.handle if self.session is not None and self.session.handle else None
        return RuntimeError(f"{call}: {error(handle).decode(errors='replace')}")

    def _plan(self) -> None:
        if self.lib.sgseek_words_plan(self._live(), self._chunk, self._part) < 0:
            raise self._failed("sgseek_words_plan")

    @property
    def chunk(self) -> int:
        """The residues a segment is built from at most (an add's chunks)."""
        return self._chunk

    @chunk.setter
    def chunk(self, value: int) -> None:
        self._chunk = int(value)
        self._plan()

    @property
    def part(self) -> int:
        """The postings a rank gathers at a time (at least one query); the lists do not depend on it."""
        return self._part

    @part.setter
    def part(self, value: int) -> None:
        self._part = int(value)
        self._plan()

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.sgseek_words_close(self.handle)
            self.handle = None

    def __del__(self):
        with contextlib.suppress(Exception):  # the interpreter may be shutting down
            self.close()

    def _chunks(self, ids: np.ndarray) -> list[np.ndarray]:
        """ids in order, in consecutive runs of at most `chunk` residues (one run for a longer structure)."""
        cum = np.cumsum(self.lens[ids])
        cuts = np.r_[0, np.flatnonzero(np.diff(cum // self.chunk)) + 1, len(ids)]
        return [ids[a:b] for a, b in itertools.pairwise(cuts) if b > a]

    def add(self, ids) -> None:
        ids = np.asarray(ids, np.int64)
        ids = ids[~self.stored[ids]]
        if not len(ids):
            return
        for part in self._chunks(ids):
            part = np.ascontiguousarray(part)
            if self.lib.sgseek_words_add(self._live(), _pointer(part), len(part)) < 0:
                raise self._failed("sgseek_words_add")
        self.stored[ids] = True

    def slab(self) -> WordIndex:
        """An index over none of the structures yet, on the same letters and session, counting this one's
        structures as stored (GPUAdaptiveWordIndex.slab)."""
        out = WordIndex(self._lib_path, self.tok, self.lens, self.sizes, self.kmax, self.head, self.m, band=self.band,
                        part=self.part, listed=self.listed, session=self.session, chunk=self.chunk)
        out.stored = self.stored.copy()
        out.keep_scores = self.keep_scores
        return out

    def window_bytes(self) -> int:
        """The device bytes a window takes in a segment: its code, position, structure id and tail."""
        return 8 + (2 if self.lens.max(initial=1) < (1 << 15) else 4) + 4 + (4 if self.head < self.kmax else 0)

    def bytes(self) -> dict:
        """The segments' device bytes, the room a session leaves beside a kept arena, the segments, the windows
        held, a window's bytes and the device's free memory now."""
        out = np.zeros(6, np.int64)
        if self.lib.sgseek_words_bytes(self._live(), _pointer(out)) < 0:
            raise self._failed("sgseek_words_bytes")
        return dict(zip(("resident", "room", "segments", "windows", "window_bytes", "device_free"), out.tolist()))

    def derived_m(self, allowed, new) -> int:
        """GPUAdaptiveWordIndex.derived_m: m = sqrt(2·T·listed / (band·L)) over the call's targets."""
        ids = np.flatnonzero(allowed) if allowed is not None else np.concatenate((np.flatnonzero(self.stored), new))
        if allowed is None:
            ids = np.unique(ids)
        T = max(1, len(ids))
        L = max(1.0, float(self.lens[ids].mean())) if len(ids) else 1.0
        return max(1, int(np.ceil(np.sqrt(2.0 * T * self.listed / (self.band * L)))))

    def word_counts(self, queries, cap: int) -> np.ndarray:
        """GPUAdaptiveWordIndex.word_counts: each query window's count of its first k letters, k = 2..kmax, at most
        cap; the queries stored."""
        queries = np.asarray(queries, np.int64)
        assert self.stored[queries].all(), "the queries are counted as stored"
        return self.rank(queries, 0, counts=int(cap))

    def rank(self, queries, top: int, allowed=None, *, query_tokens=None, arrays: bool = False, positions: bool = False,
             totals=None, scores: bool = False, counts: int | None = None):
        """GPUAdaptiveWordIndex.rank: the lists by query id, or with arrays (offsets, targets[, scores]); the mean
        postings read a query. counts: word_counts' rows instead."""
        if query_tokens is not None or positions:
            raise NotImplementedError("query_tokens and positions are the torch index's (scan_mates.GPUAdaptiveWordIndex)")
        queries = np.ascontiguousarray(queries, dtype=np.int64)
        nq = len(queries)
        new = np.ascontiguousarray(queries[~self.stored[queries]])
        m = self.m if self.m is not None else self.derived_m(allowed, new)
        allowed_a = None
        if allowed is not None:
            allowed_a = np.ascontiguousarray(np.asarray(allowed, dtype=bool)).view(np.uint8)
            if len(allowed_a) != self.n:
                raise ValueError(f"allowed holds {len(allowed_a)} structures, not {self.n}")
        totals_a = None
        if totals is not None:
            totals_a = np.ascontiguousarray(np.asarray(totals, dtype=np.int64))
            assert totals_a.ndim == 2 and totals_a.shape[0] == self.kmax - 1, \
                "a count for each word length and query window"
        stats = np.zeros(3 + self.kmax - 1, np.int64)
        got = self.lib.sgseek_words_rank(
            self._live(), _pointer(queries), nq, _pointer(new) if len(new) else None, len(new), int(top),
            allowed_a.ctypes.data if allowed_a is not None else None, int(m),
            _pointer(totals_a) if totals_a is not None else None, totals_a.size if totals_a is not None else 0,
            -1 if counts is None else int(counts), _pointer(stats))
        if got < 0:
            raise self._failed("sgseek_words_rank")
        nw = int(stats[0])
        self.last = {"positions": nw, "skipped": 0, "m": m,
                     **{f"read_{k}": int(stats[3 + k - 2]) for k in range(2, self.kmax + 1)}}
        if counts is not None:
            out = np.empty((self.kmax - 1, nw), np.int64)
            if self.lib.sgseek_words_take(self.handle, None, None, None, _pointer(out)) < 0:
                raise self._failed("sgseek_words_take")
            return out
        self.last["skipped"] = int(stats[1])
        read = float(int(stats[2])) / max(1, nq)
        offsets, targets, best = np.empty(nq + 1, np.int64), np.empty(got, np.int64), np.empty(got, np.int64)
        if self.lib.sgseek_words_take(self.handle, _pointer(offsets), _pointer(targets), _pointer(best), None) < 0:
            raise self._failed("sgseek_words_take")
        import time
        started = time.perf_counter()
        if self.keep_scores or not arrays:
            out = [targets[offsets[i]:offsets[i + 1]].tolist() for i in range(nq)]
        if self.keep_scores:
            hits = [best[offsets[i]:offsets[i + 1]].tolist() for i in range(nq)]
            self.last_scores = {int(queries[i]): dict(zip(out[i], hits[i])) for i in range(nq)}
        else:
            self.last_scores = {}
        if arrays:
            listed = (offsets, targets, best) if scores else (offsets, targets)
        else:
            listed = {int(queries[i]): out[i] for i in range(nq)}
        self.last["lists_seconds"] = time.perf_counter() - started
        return listed, read


def _words_api(lib) -> None:
    """The word index's calls' signatures (sgseek_words_*)."""
    lib.sgseek_words_open.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, _I64, ctypes.c_longlong,
                                        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.sgseek_words_open.restype = ctypes.c_void_p
    if hasattr(lib, "sgseek_words_open_tracks"):
        lib.sgseek_words_open_tracks.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong,
                                                   _I64, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_int,
                                                   ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.sgseek_words_open_tracks.restype = ctypes.c_void_p
    lib.sgseek_words_plan.argtypes = [ctypes.c_void_p, ctypes.c_longlong, ctypes.c_longlong]
    lib.sgseek_words_plan.restype = ctypes.c_int
    lib.sgseek_words_add.argtypes = [ctypes.c_void_p, _I64, ctypes.c_longlong]
    lib.sgseek_words_add.restype = ctypes.c_int
    lib.sgseek_words_rank.argtypes = [ctypes.c_void_p, _I64, ctypes.c_longlong, _I64, ctypes.c_longlong,
                                        ctypes.c_longlong, ctypes.c_void_p, ctypes.c_longlong, _I64,
                                        ctypes.c_longlong, ctypes.c_longlong, _I64]
    lib.sgseek_words_rank.restype = ctypes.c_longlong
    lib.sgseek_words_take.argtypes = [ctypes.c_void_p, _I64, _I64, _I64, _I64]
    lib.sgseek_words_take.restype = ctypes.c_longlong
    lib.sgseek_words_bytes.argtypes = [ctypes.c_void_p, _I64]
    lib.sgseek_words_bytes.restype = ctypes.c_int
    lib.sgseek_words_close.argtypes = [ctypes.c_void_p]
    lib.sgseek_words_close.restype = None


class Session:
    """A sgseek session: `Session(lib, argv)` opens it (argv as the executable takes it, without the program
    name), the calls run on it, close() ends it; one a process at a time."""

    def __init__(self, lib: str | Path, argv: Sequence[str]):
        self.lib = ctypes.CDLL(str(lib))
        self.lib.sgseek_open.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        self.lib.sgseek_open.restype = ctypes.c_void_p
        self.lib.sgseek_align.argtypes = [ctypes.c_void_p, _I64, _I64, ctypes.c_longlong, _I64, ctypes.c_void_p,
                                           ctypes.c_longlong]
        self.lib.sgseek_align.restype = ctypes.c_longlong
        self.lib.sgseek_search.argtypes = [ctypes.c_void_p]
        self.lib.sgseek_search.restype = ctypes.c_longlong
        self.lib.sgseek_entrance.argtypes = [ctypes.c_void_p, _I64, _I64, ctypes.c_longlong, _I64, ctypes.c_char_p]
        self.lib.sgseek_entrance.restype = ctypes.c_int
        for name in ("sgseek_report", "sgseek_error"):
            getattr(self.lib, name).argtypes = [ctypes.c_void_p]
            getattr(self.lib, name).restype = ctypes.c_char_p
        self.lib.sgseek_close.argtypes = [ctypes.c_void_p]
        self.lib.sgseek_close.restype = None
        words = ["sgseek", *argv]
        self._argv = (ctypes.c_char_p * (len(words) + 1))(*[w.encode() for w in words], None)
        self.handle = self.lib.sgseek_open(len(words), self._argv)
        if not self.handle:
            raise RuntimeError(f"sgseek_open: {self.lib.sgseek_error(None).decode(errors='replace')}")

    def _failed(self, call: str) -> RuntimeError:
        return RuntimeError(f"{call}: {self.lib.sgseek_error(self.handle).decode(errors='replace')}")

    def align(self, queries: np.ndarray, offsets: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """The build's alignment of the list's pairs: every hit's row (ROW)."""
        queries, offsets, targets = (np.ascontiguousarray(a, dtype=np.int64) for a in (queries, offsets, targets))
        rows = np.empty(len(targets), dtype=ROW)
        n = self.lib.sgseek_align(self.handle, _pointer(queries), _pointer(offsets), len(queries), _pointer(targets),
                                   rows.ctypes.data_as(ctypes.c_void_p), len(rows))
        if n < 0:
            raise self._failed("sgseek_align")
        return rows[:n]

    def align_record(self, queries: np.ndarray, offsets: np.ndarray, targets: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray]:
        """align(), with each listed pair's start from the coarse alignment"""
        queries, offsets, targets = (np.ascontiguousarray(a, dtype=np.int64) for a in (queries, offsets, targets))
        rows = np.empty(len(targets), dtype=ROW)
        starts = np.empty((len(targets), START_FIELDS), dtype=np.float32)
        call = self.lib.sgseek_align_record
        call.argtypes = [ctypes.c_void_p, _I64, _I64, ctypes.c_longlong, _I64, ctypes.c_void_p, ctypes.c_longlong,
                         ctypes.c_void_p]
        call.restype = ctypes.c_longlong
        n = call(self.handle, _pointer(queries), _pointer(offsets), len(queries), _pointer(targets),
                 rows.ctypes.data_as(ctypes.c_void_p), len(rows), starts.ctypes.data_as(ctypes.c_void_p))
        if n < 0:
            raise self._failed("sgseek_align_record")
        return rows[:n], starts

    def align_from(self, queries: np.ndarray, offsets: np.ndarray, targets: np.ndarray, starts: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray]:
        """The build's refinement of the list's pairs from given starts instead of the coarse alignment's: starts
        as (pairs, 12) or (pairs, slots, 12) in the list's order (align_record's layout; a NaN first float: no
        start)."""
        queries, offsets, targets = (np.ascontiguousarray(a, dtype=np.int64) for a in (queries, offsets, targets))
        starts = np.asarray(starts, dtype=np.float32)
        if starts.ndim == 2:
            starts = starts[:, None, :]
        if starts.shape[0] != len(targets) or starts.shape[2] != START_FIELDS:
            raise ValueError(f"starts {starts.shape} for {len(targets)} pairs")
        starts = np.ascontiguousarray(starts)
        rows = np.empty(len(targets), dtype=ROW)
        slots = np.empty(len(targets), dtype=np.int32)
        call = self.lib.sgseek_align_from
        call.argtypes = [ctypes.c_void_p, _I64, _I64, ctypes.c_longlong, _I64, ctypes.c_void_p, ctypes.c_longlong,
                         ctypes.c_void_p, ctypes.c_longlong, ctypes.c_void_p]
        call.restype = ctypes.c_longlong
        n = call(self.handle, _pointer(queries), _pointer(offsets), len(queries), _pointer(targets),
                 starts.ctypes.data_as(ctypes.c_void_p), starts.shape[1], rows.ctypes.data_as(ctypes.c_void_p),
                 len(rows), slots.ctypes.data_as(ctypes.c_void_p))
        if n < 0:
            raise self._failed("sgseek_align_from")
        return rows[:n], slots[:n]

    def align_free(self, queries: np.ndarray, offsets: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """The build's refinement of the list's pairs from the superposition search (no coarse alignment, no
        starts), as the search's second round runs it: every hit's row (ROW)."""
        queries, offsets, targets = (np.ascontiguousarray(a, dtype=np.int64) for a in (queries, offsets, targets))
        rows = np.empty(len(targets), dtype=ROW)
        call = self.lib.sgseek_align_free
        call.argtypes = [ctypes.c_void_p, _I64, _I64, ctypes.c_longlong, _I64, ctypes.c_void_p, ctypes.c_longlong]
        call.restype = ctypes.c_longlong
        n = call(self.handle, _pointer(queries), _pointer(offsets), len(queries), _pointer(targets),
                 rows.ctypes.data_as(ctypes.c_void_p), len(rows))
        if n < 0:
            raise self._failed("sgseek_align_free")
        return rows[:n]

    _TRACKS_ARGS = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double,
                    ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_longlong, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]

    @staticmethod
    def _letter_set(keys, offsets, letters, tracks: int):
        keys = np.ascontiguousarray(keys, dtype=np.int64)
        offsets = np.ascontiguousarray(offsets, dtype=np.int64)
        letters = np.ascontiguousarray(letters, dtype=np.uint8)
        if letters.ndim != 2 or letters.shape[0] != tracks or letters.shape[1] != int(offsets[-1]) or \
                len(offsets) != len(keys) + 1:
            raise ValueError(f"letters {letters.shape} for {tracks} tracks of {int(offsets[-1])} residues, "
                             f"{len(keys)} keys and {len(offsets)} offsets")
        return keys, offsets, letters

    def coarse_tracks(self, keys: np.ndarray, offsets: np.ndarray, letters: np.ndarray, sizes: Sequence[int],
                      matrices: Sequence[np.ndarray], bias: Sequence[int], aa_factor: float, gap_open: int,
                      gap_extend: int, queries: tuple | None = None) -> None:
        """The coarse alignment's letters given directly for the session's next calls, in place of the database's
        3Di (sgseek_coarse_tracks)"""
        target = self._letter_set(keys, offsets, letters, len(sizes))
        query = self._letter_set(*queries, len(sizes)) if queries is not None else None
        flat = np.ascontiguousarray(np.concatenate([np.asarray(m, np.int16).reshape(-1) for m in matrices]))
        sizes_ = np.ascontiguousarray(sizes, dtype=np.int32)
        bias_ = np.ascontiguousarray(bias, dtype=np.int32)
        call = self.lib.sgseek_coarse_tracks
        call.argtypes = self._TRACKS_ARGS
        call.restype = ctypes.c_int
        qk, qo, ql = query if query is not None else (None, None, None)
        if call(self.handle, len(sizes_), sizes_.ctypes.data, flat.ctypes.data, bias_.ctypes.data, float(aa_factor),
                int(gap_open), int(gap_extend), len(target[0]), target[0].ctypes.data, target[1].ctypes.data,
                target[2].ctypes.data, len(qk) if query is not None else -1,
                qk.ctypes.data if query is not None else None, qo.ctypes.data if query is not None else None,
                ql.ctypes.data if query is not None else None) < 0:
            raise self._failed("sgseek_coarse_tracks")
        self._tracks = (target, query)

    def clear_coarse_tracks(self) -> None:
        """The database's 3Di in the coarse alignment again."""
        call = self.lib.sgseek_coarse_tracks
        call.argtypes = self._TRACKS_ARGS
        call.restype = ctypes.c_int
        if call(self.handle, 0, None, None, None, 0.0, 0, 0, 0, None, None, None, -1, None, None, None) < 0:
            raise self._failed("sgseek_coarse_tracks")
        self._tracks = None

    def coarse_matrices(self, aa_factor: float = 0.0) -> dict:
        """The matrices and gaps the coarse alignment builds from the session's line (sgseek_coarse_matrices)"""
        m3, ma = np.zeros((21, 21), np.int16), np.zeros((21, 21), np.int16)
        code, back, gaps = np.zeros(256, np.uint8), np.zeros(21), np.zeros(5, np.int32)
        call = self.lib.sgseek_coarse_matrices
        call.argtypes = [ctypes.c_void_p, ctypes.c_double] + [ctypes.c_void_p] * 5
        call.restype = ctypes.c_int
        if call(self.handle, float(aa_factor), m3.ctypes.data, ma.ctypes.data, code.ctypes.data, back.ctypes.data,
                gaps.ctypes.data) < 0:
            raise self._failed("sgseek_coarse_matrices")
        return {"3di": m3, "aa": ma, "code3di": code, "background": back, "gap_open": int(gaps[0]),
                "gap_extend": int(gaps[1]), "bias": bool(gaps[2]), "bias_scale": gaps[3] / 1000.0,
                "score_bias": gaps[4] / 1000.0}

    def search(self) -> None:
        """The search; its hits table is written at the session's --hits-table."""
        if self.lib.sgseek_search(self.handle) < 0:
            raise self._failed("sgseek_search")

    def hits_evidence(self, path: str | Path, qids: list[str], tids: list[str], evalues: np.ndarray, tms: np.ndarray,
                      targets: int) -> tuple[int, int]:
        """The last search's hits table and the aligned amino-acid pairs scored by evidence beyond chance at path
        (sgseek_hits_evidence, HitsTable::WriteEvidence; tms negative where not measured): (rows written, pairs the
        table lacked)."""
        n = len(qids)
        q = (ctypes.c_char_p * n)(*[x.encode() for x in qids])
        t = (ctypes.c_char_p * n)(*[x.encode() for x in tids])
        es = np.ascontiguousarray(evalues, dtype=np.float64)
        tm = np.ascontiguousarray(tms, dtype=np.float64)
        counts = np.zeros(1, dtype=np.int64)
        call = self.lib.sgseek_hits_evidence
        call.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_longlong, ctypes.POINTER(ctypes.c_char_p),
                         ctypes.POINTER(ctypes.c_char_p), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong, _I64]
        call.restype = ctypes.c_longlong
        rows = call(self.handle, str(path).encode(), n, q, t, es.ctypes.data_as(ctypes.c_void_p),
                    tm.ctypes.data_as(ctypes.c_void_p), int(targets), _pointer(counts))
        if rows < 0:
            raise self._failed("sgseek_hits_evidence")
        return int(rows), int(counts[0])

    def report(self) -> dict:
        """The last call's report: the numbers its log lines carry."""
        return json.loads(self.lib.sgseek_report(self.handle).decode())

    def close(self) -> None:
        if self.handle:
            self.lib.sgseek_close(self.handle)
            self.handle = None

    def leave(self) -> None:
        """The handle dropped without its close: the process's exit frees the session's memory and its device
        context."""
        self.handle = None

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
