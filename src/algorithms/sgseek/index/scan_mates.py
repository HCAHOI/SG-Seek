#!/usr/bin/env python3
"""Generate and rank word-hit candidates for structural clustering."""
import copy
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np


def word_tokens_flat(t, alphabet: str) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """The selected alphabet's flat letters, each structure's length and the letters' sizes"""
    if alphabet in ("joint", "learned"):
        # a position's letters of every track as one letter of their product (X where any is X)
        if alphabet == "joint":
            names, sizes = ("3di", "contact5d"), (20, 15)
        else:
            names = learned_tracks(t)
            sizes = tuple(int(x) for x in t.get("learned_sizes", (20, 15)))
            if len(names) != len(sizes):
                raise ValueError(f"learned tracks {names} for sizes {sizes}")
        lens = np.asarray(t[f"{names[0]}_len"]).astype(np.int64)
        if alphabet == "learned" and "learned_partial" in t and len(names) > 1:
            return np.stack([np.asarray(t[f"{name}_tok"]) for name in names], 1).reshape(-1), lens, sizes
        code = np.zeros(len(t[f"{names[0]}_tok"]), np.int64)
        bad = np.zeros(len(code), bool)
        for name, size in zip(names, sizes):
            d = np.asarray(t[f"{name}_tok"]).astype(np.int64)
            bad |= d >= size
            code = code * size + d
        total = int(np.prod(sizes))
        return np.where(bad, total, code), lens, (total,)
    # a single alphabet's letters as given (no int64 copy: the index keeps them in the narrowest type that holds them)
    return (np.asarray(t[f"{alphabet}_tok"]), np.asarray(t[f"{alphabet}_len"]).astype(np.int64),
            ({"3di": 20, "contact5d": 15}[alphabet],))


# Default longest word: the longest whose code fits an int64 beside a 21-bit id, so existing indexes keep their words
KMAX_ID_BITS = 21
# A code read by factors: words of at most this many residues (learned_letters.py metrics' --kmax)
KMAX_RESIDUES = 6
HEAD_BITS = 63   # the bits of a factor word's first code


def default_kmax(base: int) -> int:
    k = 2
    while (base ** (k + 1) - 1).bit_length() + KMAX_ID_BITS <= 63:
        k += 1
    return k


def head_letters(sizes, kmax: int) -> int:
    """The first letters of a kmax-letter word (sizes cycled, each with its X and past-end letters) whose code fits
    an int64; the rest go in a second code (an int32)."""
    k, span = 0, 1
    while k < kmax and span * (sizes[k % len(sizes)] + 2) < 1 << HEAD_BITS:
        span *= sizes[k % len(sizes)] + 2
        k += 1
    return k


def learned_tracks(t) -> tuple[str, ...]:
    """The learned factors' track names (learned_a, learned_b, ...) in order."""
    return tuple(sorted(k[:-4] for k in t.keys() if k.startswith("learned_") and k.endswith("_tok")))


def factor_rows(t) -> np.ndarray | None:
    """The learned factors' letters as one [factors, residues] array: the array the letters dict's tracks are rows of
    when they are (build_index's stacked tracks), else a stacked copy; None for fewer than two factors."""
    names = learned_tracks(t)
    if len(names) < 2:
        return None
    rows = [np.asarray(t[f"{name}_tok"]) for name in names]
    base = rows[0].base
    while isinstance(base, np.ndarray) and base.ndim != 2:  # through views of views (a mapped file's rows)
        base = base.base
    if isinstance(base, np.ndarray) and base.flags.c_contiguous and len(base) == len(rows) and \
            all(r.shape == base[i].shape and r.dtype == base.dtype and
                r.__array_interface__["data"][0] == base[i].__array_interface__["data"][0] for i, r in enumerate(rows)):
        return np.asarray(base)
    return np.stack(rows)


def word_letters(t, alphabet: str = "joint", kmax: int | None = None):
    """The letters (uint8, or int16 past 254 letters), lengths, letter sizes, longest word and head letters that
    GPUAdaptiveWordIndex reads t with (its __init__'s rule and checks)"""
    tracks = factor_rows(t) if alphabet == "learned" and "learned_partial" in t else None
    if tracks is not None:
        # the factors' letters track-major, read in place (engine.WordIndex), not interleaved into a copy
        tok, lens = tracks, np.asarray(t[f"{learned_tracks(t)[0]}_len"]).astype(np.int64)
        sizes = tuple(int(x) for x in t.get("learned_sizes", (20, 15)))
        if len(sizes) != len(tracks):
            raise ValueError(f"learned tracks {learned_tracks(t)} for sizes {sizes}")
    else:
        tok, lens, sizes = word_tokens_flat(t, alphabet)
    sizes, step = tuple(int(x) for x in sizes), len(sizes)
    tok = np.ascontiguousarray(tok, dtype=np.uint8 if max(sizes) + 2 <= 256 else np.int16)
    lens = np.ascontiguousarray(lens, dtype=np.int64)
    if kmax is None:
        kmax = default_kmax(sizes[0] + 2) if step == 1 else KMAX_RESIDUES * step
    kmax = int(kmax)
    head = kmax if step == 1 else head_letters(sizes, kmax)
    bases = [sizes[j % step] + 2 for j in range(kmax)]
    span = int(np.prod(bases[:head], dtype=object)) if head else 1
    tail = int(np.prod(bases[head:], dtype=object)) if head < kmax else 1
    assert kmax >= 2 and head >= 2 and span < 1 << 63, f"a {kmax}-letter code does not fit an int64"
    assert tail < 1 << 31, f"a {kmax}-letter code does not fit an int64 and an int32"
    assert len(lens) < (1 << 31), "structure ids are int32"
    return tok, lens, sizes, kmax, head


def _lower_bound(sorted_values, lo, hi, value):
    """Per element, the first index in [lo, hi) of the sorted runs whose value is at least `value` (hi if none)."""
    import torch
    lo, hi = lo.clone(), hi.clone()
    while True:
        active = lo < hi
        if not bool(active.any()):
            return lo
        mid = torch.div(lo + hi, 2, rounding_mode="floor")
        below = sorted_values[torch.clamp(mid, max=max(len(sorted_values) - 1, 0))].to(torch.int64) < value
        lo = torch.where(active & below, mid + 1, lo)
        hi = torch.where(active & ~below, mid, hi)


class GPUAdaptiveWordIndex:
    """At each query position the shortest word of the selected alphabet (joint by default), from 2 letters up to
    kmax, that occurs at most m times among the targets is read, or nothing"""

    B = 302
    keep_scores = True  # graph construction can omit the per-candidate score dictionaries
    chunk = 1 << 27  # residues a segment is built from at most: _windows holds several int64 arrays of that length

    def __init__(self, t, m: int | None, band: int = 4, part: int = 1 << 26, listed: int = 100, alphabet: str = "joint",
                 kmax: int | None = None):
        import torch
        self.torch = torch
        self.dev = "cuda"
        tok, lens, sizes = word_tokens_flat(t, alphabet)
        # step letters a residue (the factors of a code read by factors, else one); the word's j-th letter has sizes[j
        # % step] letters, its X and the past-end letter after them
        self.alphabet, self.sizes, self.step = alphabet, tuple(sizes), len(sizes)
        self.size, self.B = self.sizes[0], self.sizes[0] + 2
        # letters 0..size + 1: one byte each for a single alphabet (no copy when given as bytes), two for the joint
        self.tok = np.asarray(tok, dtype=np.uint8 if max(self.sizes) + 2 <= 256 else np.int16)
        self.lens = np.asarray(lens, np.int64)
        self.toff = np.r_[0, np.cumsum(self.lens)].astype(np.int64) * self.step
        # m None: derived per call from the targets (derived_m), for a list of `listed` candidates
        self.m, self.band, self.part, self.listed = (None if m is None else int(m)), int(band), int(part), int(listed)
        self.n = len(self.lens)
        if kmax is None:
            kmax = default_kmax(self.B) if self.step == 1 else KMAX_RESIDUES * self.step
        self.kmax = int(kmax)
        # the letters in the int64 code; the rest in the int32 tail (codes read by factors only)
        self.head = self.kmax if self.step == 1 else head_letters(self.sizes, self.kmax)
        assert self.kmax >= 2 and self.head >= 2 and self._span(0) < 1 << 63, f"a {self.kmax}-letter code does not fit an int64"
        assert self._tail_span(self.head) < 1 << 31, f"a {self.kmax}-letter code does not fit an int64 and an int32"
        assert self.n < (1 << 31), "structure ids are int32"
        self.pos_dtype = torch.int16 if self.lens.max(initial=1) < (1 << 15) else torch.int32
        # (window codes int64 sorted, positions, structure ids int32, batches, tails int32 or None)
        self.segments: list[tuple] = []
        self.stored = np.zeros(self.n, dtype=bool)

    def _base(self, j: int) -> int:
        return self.sizes[j % self.step] + 2

    def _span(self, k: int) -> int:
        """The codes a word of k letters spans: the product of the bases of letters k..head - 1."""
        return int(np.prod([self._base(j) for j in range(k, self.head)], dtype=object)) if k < self.head else 1

    def _tail_span(self, k: int) -> int:
        """The tail codes a word of k > head letters spans: the product of the bases of letters k..kmax - 1."""
        return int(np.prod([self._base(j) for j in range(k, self.kmax)], dtype=object)) if k < self.kmax else 1

    def _windows(self, ids: np.ndarray):
        """The structures' windows whose first two letters are valid: kmax-word code (int64), structure id,
        position (the residue it starts at), the structure's row in ids (in order) and the tail code (int32, or
        None)."""
        torch = self.torch
        ids = np.asarray(ids, np.int64)
        lens = self.lens[ids] * self.step
        first = np.r_[0, np.cumsum(lens)[:-1]]
        gather = np.repeat(self.toff[ids] - first, lens) + np.arange(int(lens.sum()))
        tok = torch.as_tensor(self.tok[gather].astype(np.int64), device=self.dev)
        lens_d = torch.as_tensor(lens, device=self.dev)
        starts = torch.cat((torch.zeros(1, dtype=torch.int64, device=self.dev), torch.cumsum(lens_d, 0)[:-1]))
        # a window a residue, two letters at least
        nwin = torch.div(torch.clamp(lens_d - 2 + self.step, min=0), self.step, rounding_mode="floor")
        woff = torch.cat((torch.zeros(1, dtype=torch.int64, device=self.dev), torch.cumsum(nwin, 0)))
        row = torch.repeat_interleave(torch.arange(len(ids), device=self.dev), nwin)
        pos = torch.arange(int(nwin.sum()), device=self.dev) - woff[:-1][row]
        at = starts[row] + pos * self.step
        end = starts[row] + lens_d[row]
        code = torch.zeros(len(at), dtype=torch.int64, device=self.dev)
        tail = torch.zeros(len(at), dtype=torch.int64, device=self.dev) if self.head < self.kmax else None
        ok = torch.ones(len(at), dtype=torch.bool, device=self.dev)
        last = max(len(tok) - 1, 0)
        for j in range(self.kmax):
            size = self.sizes[j % self.step]
            letter = torch.where(at + j < end, tok[torch.clamp(at + j, max=last)], torch.full_like(at, size + 1))
            if j < 2:
                ok &= letter < size
            if j < self.head:
                code = code * (size + 2) + letter
            else:
                tail = tail * (size + 2) + letter
        return (code[ok], torch.as_tensor(ids, device=self.dev)[row][ok], pos[ok], row[ok],
                None if tail is None else tail[ok].to(torch.int32))

    def _merge(self, x, y, step: int = 1 << 20):
        """Stable lexicographic merge with bounded rank scratch, including factor-code tails."""
        torch = self.torch
        (kx, px, sx, bx, tx), (ky, py, sy, by, ty) = x, y
        assert (tx is None) == (ty is None)
        n = len(kx) + len(ky)
        out = torch.empty(n, dtype=torch.int64, device=self.dev)
        pos = torch.empty(n, dtype=px.dtype, device=self.dev)
        sid = torch.empty(n, dtype=torch.int32, device=self.dev)
        tail = None if tx is None else torch.empty(n, dtype=tx.dtype, device=self.dev)
        for key, p, s, t, other, other_tail, right in (
                (kx, px, sx, tx, ky, ty, False), (ky, py, sy, ty, kx, tx, True)):
            for i in range(0, len(key), step):
                sl = slice(i, i + step)
                rank = torch.searchsorted(other, key[sl], right=right)
                if t is not None and len(other):
                    lo = torch.searchsorted(other, key[sl]) if right else rank
                    hi = rank if right else torch.searchsorted(other, key[sl], right=True)
                    # Widen before +1 so the upper bound also handles INT32_MAX.
                    rank = _lower_bound(other_tail, lo, hi, t[sl].to(torch.int64) + int(right))
                    del lo, hi
                at = torch.arange(i, min(i + step, len(key)), device=self.dev) + rank
                out[at], pos[at], sid[at] = key[sl], p[sl], s[sl]
                if tail is not None:
                    tail[at] = t[sl]
                del rank, at
        return out, pos, sid, bx + by, tail

    def _merge_fits(self, x, y):
        """Keep searchable segments separate if their union would exhaust device memory."""
        torch = self.torch
        free, _ = torch.cuda.mem_get_info()
        reusable = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        output = sum(a.numel() * a.element_size() for seg in (x, y)
                     for a in (seg[0], seg[1], seg[2], seg[4]) if a is not None)
        return output + (1 << 30) <= free + reusable

    def _order(self, code, tail):
        """The stable order by code, then tail (none: by code)."""
        torch = self.torch
        if tail is None:
            return torch.sort(code, stable=True).indices
        o = torch.sort(tail, stable=True).indices
        return o[torch.sort(code[o], stable=True).indices]

    def _segment(self, ids, batches: int):
        torch = self.torch
        code, sid, pos, _row, tail = self._windows(ids)
        o = self._order(code, tail)
        return code[o], pos[o].to(self.pos_dtype), sid[o].to(torch.int32), batches, None if tail is None else tail[o]

    def add(self, ids) -> None:
        torch = self.torch
        ids = np.asarray(ids, np.int64)
        ids = ids[~self.stored[ids]]
        if not len(ids):
            return
        # one segment per chunk of at most `chunk` residues (an --extend build adds all its representative in one
        # call; at 10M one segment of them needed 10 GiB a temporary), each merged in as a batch of its own
        for part in self._chunks(ids):
            self.segments.append(self._segment(part, 1))
            while len(self.segments) >= 2 and self.segments[-1][3] >= self.segments[-2][3]:
                if not self._merge_fits(self.segments[-2], self.segments[-1]):
                    break
                y, x = self.segments.pop(), self.segments.pop()
                self.segments.append(self._merge(x, y))
                del x, y
        self.stored[ids] = True
        torch.cuda.empty_cache()

    def slab(self):
        """An index over none of the structures yet that shares this one's letters and counts this one's structures
        as stored: what is added to it is what this one lacks, and this one's structures are never ranked as
        new."""
        out = copy.copy(self)
        out.segments, out.stored, out.last = [], self.stored.copy(), {}
        return out

    def window_bytes(self) -> int:
        """The device bytes a window takes in a segment: its code, position, structure id and tail."""
        return 8 + (2 if self.pos_dtype == self.torch.int16 else 4) + 4 + (4 if self.head < self.kmax else 0)

    def _chunks(self, ids: np.ndarray) -> list[np.ndarray]:
        """ids in order, in consecutive runs of at most `chunk` residues (one run for a longer structure)."""
        cum = np.cumsum(self.lens[ids])
        cuts = np.r_[0, np.flatnonzero(np.diff(cum // self.chunk)) + 1, len(ids)]
        return [ids[a:b] for a, b in itertools.pairwise(cuts) if b > a]

    def derived_m(self, allowed, new) -> int:
        """The most occurrences a word may have: as many as keep the random two-hit candidates a query expects
        within its list."""
        ids = np.flatnonzero(allowed) if allowed is not None else np.concatenate((np.flatnonzero(self.stored), new))
        if allowed is None:
            ids = np.unique(ids)
        T = max(1, len(ids))
        L = max(1.0, float(self.lens[ids].mean())) if len(ids) else 1.0
        return max(1, int(np.ceil(np.sqrt(2.0 * T * self.listed / (self.band * L)))))

    def save(self, directory) -> None:
        """Persist the postings for search; packed target letters need not be loaded during lookups."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=False)
        np.save(out / "lengths.npy", self.lens)
        for i, (key, pos, sid, _batches, tail) in enumerate(self.segments):
            np.save(out / f"keys-{i}.npy", key.cpu().numpy())
            if tail is not None:
                np.save(out / f"tails-{i}.npy", tail.cpu().numpy())
            np.save(out / f"positions-{i}.npy", pos.cpu().numpy())
            np.save(out / f"ids-{i}.npy", sid.cpu().numpy())
        factors = {"factor_sizes": list(self.sizes), "head": self.head} if self.step > 1 else {}
        (out / "manifest.json").write_text(json.dumps({"n": self.n, "ids": "column",
            "kmax": self.kmax, "band": self.band, "alphabet": self.alphabet, "alphabet_size": self.size,
            "base": self.B, **factors, "segments": [b for _k, _p, _s, b, _t in self.segments]}, indent=2) + "\n")

    @classmethod
    def load(cls, directory, listed: int = 2000):
        import torch

        from algorithms.sgseek.segment_index import to_gpu
        root = Path(directory)
        meta = json.loads((root / "manifest.json").read_text())
        out = cls.__new__(cls)
        out.torch, out.dev = torch, "cuda"
        out.n, out.kmax, out.band = (meta[k] for k in ("n", "kmax", "band"))
        out.alphabet, out.size, out.B = meta.get("alphabet", "joint"), meta.get("alphabet_size", 300), meta.get("base", 302)
        out.sizes = tuple(meta.get("factor_sizes", [out.size]))
        out.step, out.head = len(out.sizes), meta.get("head", out.kmax)
        out.lens = np.load(root / "lengths.npy")
        out.stored = np.ones(out.n, dtype=bool)
        out.m, out.listed, out.part = None, listed, 1 << 24
        out.segments = []
        for i, b in enumerate(meta["segments"]):
            key = to_gpu(root / f"keys-{i}.npy")
            if meta.get("ids") == "column":
                sid = to_gpu(root / f"ids-{i}.npy")
            else:   # older format: the id in the key's low sid_bits
                sid = (key & ((1 << meta["sid_bits"]) - 1)).to(torch.int32)
                key = key >> meta["sid_bits"]
            tail = to_gpu(root / f"tails-{i}.npy") if out.head < out.kmax else None
            out.segments.append((key, to_gpu(root / f"positions-{i}.npy"), sid, b, tail))
        return out

    def word_counts(self, queries, cap: int) -> np.ndarray:
        """Each query window's count among this index's windows of its first k letters, k = 2..kmax (a row each),
        at most cap; the windows in rank's order, the queries stored."""
        queries = np.asarray(queries, np.int64)
        assert self.stored[queries].all(), "the queries are counted as stored"
        return self.rank(queries, 0, counts=int(cap))

    def rank(self, queries, top: int, allowed=None, *, query_tokens=None, arrays: bool = False, positions: bool = False,
             totals=None, scores: bool = False, counts: int | None = None):
        """Each query's first `top` targets (structure ids): the stored structures and the queries not stored,
        those allowed (a bool per structure id; None: all); and the mean postings read."""
        torch = self.torch
        dev = self.dev
        queries = np.asarray(queries, np.int64)
        if query_tokens is None:
            qcode, _qsid, qpos, qrow, qtail = self._windows(queries)
            new = queries[~self.stored[queries]]
        else:
            query_index = GPUAdaptiveWordIndex(query_tokens, self.m, band=self.band, alphabet=self.alphabet,
                                               kmax=self.kmax)
            qcode, _qsid, qpos, qrow, qtail = query_index._windows(queries)
            new = np.zeros(0, dtype=np.int64)
        segs = list(self.segments)
        if len(new):
            segs.append(self._segment(new, 0))  # the batch's own structures are targets of one another (build)
        m = self.m if self.m is not None else self.derived_m(allowed, new)
        # each position's shortest word of 2..kmax letters, all valid, that occurs at most m times
        nw = len(qcode)
        chosen = torch.zeros(nw, dtype=torch.bool, device=dev)
        lo = [torch.zeros(nw, dtype=torch.int64, device=dev) for _ in segs]
        cnt = [torch.zeros(nw, dtype=torch.int64, device=dev) for _ in segs]
        valid = torch.ones(nw, dtype=torch.bool, device=dev)
        if totals is not None:
            totals = torch.as_tensor(np.asarray(totals, np.int64), device=dev)
            assert totals.shape == (self.kmax - 1, nw), "a count for each word length and query window"
        counted = []  # counts: each word length's row
        self.last = {"positions": nw, "skipped": 0, "m": m}
        block = None  # past the head: each segment's windows of the query window's whole head code
        for k in range(2, self.kmax + 1):
            if k <= self.head:
                scale = self._span(k)
                prefix = torch.div(qcode, scale, rounding_mode="floor")
                valid &= (prefix % self._base(k - 1)) < self.sizes[(k - 1) % self.step]
                lo_b, hi_b = prefix * scale, (prefix + 1) * scale
                ranges = [(torch.searchsorted(key, lo_b), torch.searchsorted(key, hi_b)) for key, *_ in segs]
            else:
                if block is None:
                    block = [(torch.searchsorted(key, qcode), torch.searchsorted(key, qcode, right=True))
                             for key, *_ in segs]
                scale = self._tail_span(k)
                prefix = torch.div(qtail.to(torch.int64), scale, rounding_mode="floor")
                valid &= (prefix % self._base(k - 1)) < self.sizes[(k - 1) % self.step]
                lo_b, hi_b = prefix * scale, (prefix + 1) * scale
                ranges = [(_lower_bound(seg[4], a, z, lo_b), _lower_bound(seg[4], a, z, hi_b))
                          for seg, (a, z) in zip(segs, block)]
            total = sum(z - a for a, z in ranges) if ranges else torch.zeros(nw, dtype=torch.int64, device=dev)
            if counts is not None:
                counted.append(torch.clamp(total, max=counts).cpu().numpy())
            if totals is not None:
                total = totals[k - 2]
            take = ~chosen & valid & (total <= m)
            for s, (a, z) in enumerate(ranges):
                lo[s] = torch.where(take, a, lo[s])
                cnt[s] = torch.where(take, z - a, cnt[s])
            chosen |= take
            self.last[f"read_{k}"] = int(take.sum())
            del prefix, lo_b, hi_b, ranges, total, take
        if counts is not None:
            return np.stack(counted) if counted else np.zeros((0, nw), np.int64)
        self.last["skipped"] = int((~chosen).sum())
        per = sum(cnt) if cnt else torch.zeros(nw, dtype=torch.int64, device=dev)
        nq = len(queries)
        per_query = torch.zeros(nq, dtype=torch.int64, device=dev).index_add_(0, qrow, per)
        read = float(per_query.sum()) / max(1, nq)
        allowed_d = torch.as_tensor(np.asarray(allowed, bool), device=dev) if allowed is not None else None
        q_d = torch.as_tensor(queries if query_tokens is None else np.full(nq, -1), device=dev)
        out: list[list[int]] = [[] for _ in range(nq)]
        hits: list[list[int]] = [[] for _ in range(nq)]  # each listed target's score, its most hits in one band
        bounds = torch.searchsorted(qrow, torch.arange(nq + 1, device=dev)).cpu().numpy()  # qrow is sorted
        cum = np.r_[0, np.cumsum(per_query.cpu().numpy())]
        n = self.n
        parts: list[tuple] = []  # arrays: each part's (query row, target, score or None)
        hit_parts: list[tuple[np.ndarray, ...]] = []  # positions: each part's listed hits (query row, target, i, j)
        a0 = 0
        while a0 < nq:
            b0 = min(max(a0 + 1, int(np.searchsorted(cum, cum[a0] + self.part, "right")) - 1), nq)
            w0, w1 = int(bounds[a0]), int(bounds[b0])
            keys, hit_rows = [], []
            for (_seg, spos, ssid, _b, _t), l, c in zip(segs, lo, cnt):
                c_lo, c_n = l[w0:w1], c[w0:w1]
                total = int(c_n.sum())
                if not total:
                    continue
                first = torch.cumsum(c_n, 0) - c_n
                idx = torch.repeat_interleave(c_lo - first, c_n) + torch.arange(total, device=dev)
                r = torch.repeat_interleave(qrow[w0:w1] - a0, c_n)
                tg = ssid[idx].to(torch.int64)
                diag = torch.div(spos[idx].to(torch.int64) - torch.repeat_interleave(qpos[w0:w1], c_n),
                                 self.band, rounding_mode="floor")
                keep = tg != q_d[a0:b0][r]
                if allowed_d is not None:
                    keep &= allowed_d[tg]
                keys.append(((r * n + tg) * 100000 + (diag + 50000))[keep])
                if positions:
                    qi = torch.repeat_interleave(qpos[w0:w1], c_n).to(torch.int64)
                    hit_rows.append(torch.stack((r[keep], tg[keep], qi[keep], spos[idx].to(torch.int64)[keep])))
                    del qi
                del idx, r, tg, diag, keep
            if keys:
                key = torch.cat(keys)
                del keys
                uk, kc = torch.unique(key, return_counts=True)
                del key
                uk, kc = uk[kc >= 2], kc[kc >= 2]
                pair = torch.div(uk, 100000, rounding_mode="floor")
                pk, inv = torch.unique_consecutive(pair, return_inverse=True)
                best = torch.zeros(len(pk), dtype=kc.dtype, device=dev).scatter_reduce_(0, inv, kc, "amax")
                r, tg = torch.div(pk, n, rounding_mode="floor"), pk % n
                # per query: count descending, ties by target id
                o = torch.sort(-best, stable=True).indices
                r, tg, best = r[o], tg[o], best[o]
                o = torch.sort(r, stable=True).indices
                r, tg, best = r[o], tg[o], best[o]
                rank = torch.arange(len(r), device=dev) - torch.searchsorted(r, r)
                sel = rank < top
                lists_started = time.perf_counter()
                if positions and hit_rows:
                    hit = torch.cat(hit_rows, 1)
                    hit = hit[:, torch.isin(hit[0] * n + hit[1], r[sel] * n + tg[sel])]
                    for key in (lambda h: h[3], lambda h: h[2], lambda h: h[0] * n + h[1]):   # by pair, i, then j
                        hit = hit[:, torch.sort(key(hit), stable=True).indices]
                    hit = hit.cpu().numpy()
                    hit_parts.append((hit[0] + a0, hit[1], hit[2], hit[3]))
                del hit_rows
                r, tg = r[sel].cpu().numpy(), tg[sel].cpu().numpy()
                if self.keep_scores or scores:
                    best = best[sel].cpu().numpy()
                if arrays:
                    parts.append((r + a0, tg, best if scores else None))
                cut = np.searchsorted(r, np.arange(b0 - a0 + 1))
                for i in range(b0 - a0) if not arrays or self.keep_scores else ():
                    out[a0 + i] = tg[cut[i]:cut[i + 1]].tolist()
                    if self.keep_scores:
                        hits[a0 + i] = best[cut[i]:cut[i + 1]].tolist()
                self.last["lists_seconds"] = self.last.get("lists_seconds", 0.0) + time.perf_counter() - lists_started
            a0 = b0
        if positions:
            cols = [np.concatenate(c) for c in zip(*hit_parts)] if hit_parts else [np.zeros(0, np.int64)] * 4
            self.last_positions = {"query": queries[cols[0]], "target": cols[1], "i": cols[2], "j": cols[3]}
        torch.cuda.empty_cache()
        # the scores beside the lists (the clustering's --join words reads them): query -> {target: most hits in one
        # band}
        lists_started = time.perf_counter()
        self.last_scores = {int(queries[i]): dict(zip(out[i], hits[i])) for i in range(nq)} if self.keep_scores else {}
        if arrays:
            # the parts cover the queries in order, each part's rows sorted
            rows = np.concatenate([r for r, _t, _s in parts]) if parts else np.zeros(0, np.int64)
            listed = (np.r_[0, np.cumsum(np.bincount(rows, minlength=nq))].astype(np.int64),
                      np.concatenate([t for _r, t, _s in parts]).astype(np.int64) if parts else np.zeros(0, np.int64))
            if scores:
                listed += (np.concatenate([s for _r, _t, s in parts]).astype(np.int64) if parts else np.zeros(0, np.int64),)
        else:
            listed = {int(queries[i]): out[i] for i in range(nq)}
        self.last["lists_seconds"] = self.last.get("lists_seconds", 0.0) + time.perf_counter() - lists_started
        return listed, read
