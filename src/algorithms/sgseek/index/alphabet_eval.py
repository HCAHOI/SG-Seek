#!/usr/bin/env python3
"""Read structural database encodings and construct substitution matrices."""

from __future__ import annotations

import struct
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
LETTERS = "ACDEFGHIKLMNPQRSTVWY"


# Foldseek databases, in and out
def read_index(path: str) -> list[tuple[int, int, int]]:
    out = []
    with open(path) as handle:
        for line in handle:
            key, offset, length = line.split("\t")
            out.append((int(key), int(offset), int(length)))
    return out


def read_lookup(path: str) -> dict[int, str]:
    names = {}
    with open(path) as handle:
        for line in handle:
            key, name = line.split("\t", 2)[:2]
            names[int(key)] = name
    return names


def read_lookup_arrays(path: str, part: int = 1 << 24) -> tuple[np.ndarray, np.ndarray]:
    """read_lookup's keys (int64) and names (bytes) as two arrays in the file's order, read a part at a time."""
    keys, names = [], []
    with open(path, "rb") as handle:
        while block := handle.readlines(part):
            rows = [line.split(b"\t", 2)[:2] for line in block]
            keys.append(np.array([int(k) for k, _n in rows], np.int64))
            names.append(np.array([n for _k, n in rows], np.bytes_))
    return (np.concatenate(keys) if keys else np.zeros(0, np.int64),
            np.concatenate(names) if names else np.zeros(0, np.bytes_))


class NameTable(Mapping):
    """read_lookup's mapping (key to name) held as two sorted arrays, keys and bytes, not a dict of str; take()
    gives many names at once."""

    def __init__(self, keys: np.ndarray, names: np.ndarray):
        order = np.argsort(keys, kind="stable")
        self.sorted_keys, self.sorted_names = np.asarray(keys, np.int64)[order], np.asarray(names)[order]

    @classmethod
    def of(cls, path: str) -> "NameTable":
        return cls(*read_lookup_arrays(path))

    def _at(self, keys) -> np.ndarray:
        # a key given twice: its last line, as read_lookup's dict keeps
        at = np.searchsorted(self.sorted_keys, keys, side="right") - 1
        if (at < 0).any() or (self.sorted_keys[np.maximum(at, 0)] != keys).any():
            raise KeyError(np.asarray(keys)[(at < 0) | (self.sorted_keys[np.maximum(at, 0)] != keys)][:3].tolist())
        return at

    def __getitem__(self, key) -> str:
        return self.sorted_names[self._at(np.array([key], np.int64))[0]].decode()

    def take(self, keys) -> list[str]:
        keys = np.asarray(keys, np.int64)
        return [n.decode() for n in self.sorted_names[self._at(keys)].tolist()] if len(keys) else []

    def __iter__(self):
        return iter(np.unique(self.sorted_keys).tolist())

    def __len__(self) -> int:
        return len(np.unique(self.sorted_keys))


def decode_ca(entry: bytes, length: int) -> np.ndarray:
    if len(entry) >= length * 12:
        return np.frombuffer(entry[:length * 12], dtype=np.float32).reshape(3, length).T.astype(np.float64)
    out = np.zeros((3, length))
    pos = 0
    for axis in range(3):
        start = struct.unpack_from("<i", entry, pos)[0]
        pos += 4
        diffs = np.frombuffer(entry[pos:pos + 2 * (length - 1)], dtype=np.int16).astype(np.int64)
        pos += 2 * (length - 1)
        out[axis] = (start + np.concatenate(([0], np.cumsum(diffs)))) / 1000.0
    return out.T


def decode_ca_fast(entry: bytes, length: int) -> np.ndarray:
    """The same integer delta decode, with all three axes in one strided cumulative sum."""
    if len(entry) >= length * 12:
        return np.frombuffer(entry[:length * 12], dtype=np.float32).reshape(3, length).T.astype(np.float64)
    stride = 4 + 2 * (length - 1)
    starts = np.ndarray((3,), dtype="<i4", buffer=entry, strides=(stride,))
    deltas = np.ndarray((3, length - 1), dtype="<i2", buffer=entry, offset=4, strides=(stride, 2))
    coords = np.empty((3, length), dtype=np.int64)
    coords[:, 0] = 0
    np.cumsum(deltas, axis=1, dtype=np.int64, out=coords[:, 1:])
    coords += starts[:, None]
    out = coords.astype(np.float64)
    out /= 1000.0
    return out.T


def read_structures(prefix: str, wanted=None, skip=(), *, fast=False):
    """(key, name, CA (L,3), 3Di string) for every entry of a Foldseek database; with `wanted` (names) only those
    and without `skip`, filtered before an entry is read or decoded (index-build log B68)."""
    names = read_lookup(prefix + ".lookup")
    decode = decode_ca_fast if fast else decode_ca
    if not Path(prefix + "_ss.index").is_file():
        lengths = {k: n - 2 for k, _o, n in read_index(prefix + ".index")}
        with open(prefix + "_ca", "rb") as ca_file:
            for key, offset, size in read_index(prefix + "_ca.index"):
                name = names.get(key, str(key))
                if (wanted is not None and name not in wanted) or name in skip:
                    continue
                ca_file.seek(offset)
                yield key, name, decode(ca_file.read(size), lengths[key]), None
        return
    ss_index = {k: (o, n) for k, o, n in read_index(prefix + "_ss.index")}
    with open(prefix + "_ca", "rb") as ca_file, open(prefix + "_ss", "rb") as ss_file:
        for key, offset, size in read_index(prefix + "_ca.index"):
            name = names.get(key, str(key))
            if (wanted is not None and name not in wanted) or name in skip:
                continue
            so, sn = ss_index[key]
            ss_file.seek(so)
            ss = ss_file.read(sn).rstrip(b"\0\n").decode()
            ca_file.seek(offset)
            yield key, name, decode(ca_file.read(size), len(ss)), ss


# geometry
def angles(ca: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Virtual bond angle at i (i-1, i, i+1) and dihedral at i (i-1, i, i+1, i+2), NaN at ends."""
    n = len(ca)
    theta = np.full(n, np.nan)
    tau = np.full(n, np.nan)
    if n < 4:
        return theta, tau
    b = np.diff(ca, axis=0)  # b[i] = ca[i+1] - ca[i]
    nb = np.linalg.norm(b, axis=1)
    cos = (-(b[:-1] * b[1:]).sum(axis=1)) / (nb[:-1] * nb[1:] + 1e-9)
    theta[1:n - 1] = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    n1 = np.cross(b[:-2], b[1:-1])
    n2 = np.cross(b[1:-1], b[2:])
    m1 = np.cross(n1, b[1:-1] / (nb[1:-1, None] + 1e-9))
    x = (n1 * n2).sum(axis=1)
    y = (m1 * n2).sum(axis=1)
    tau[1:n - 2] = -np.degrees(np.arctan2(y, x))  # the sign that gives a right-handed helix +50
    return theta, tau


def local_class(theta: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """0 helix (theta ~ 91, tau ~ 50), 1 strand (theta > 105, |tau| > 150), 2 coil, 3 undefined."""
    cls = np.full(len(theta), 3)
    ok = ~np.isnan(theta) & ~np.isnan(tau)
    helix = ok & (theta > 80) & (theta < 100) & (tau > 30) & (tau < 75)
    strand = ok & (theta > 105) & (np.abs(tau) > 150)
    cls[ok] = 2
    cls[helix] = 0
    cls[strand] = 1
    return cls


def partner(ca: np.ndarray, min_sep: int = 6) -> np.ndarray:
    """For each residue, the index of its nearest CA at least min_sep apart, -1 when none."""
    n = len(ca)
    out = np.full(n, -1)
    if n <= min_sep:
        return out
    d = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=2)
    i, j = np.indices((n, n))
    d[np.abs(i - j) < min_sep] = np.inf
    best = d.argmin(axis=1)
    out[np.isfinite(d[np.arange(n), best])] = best[np.isfinite(d[np.arange(n), best])]
    return out


def contact5_matrix() -> np.ndarray:
    s = np.zeros((15, 15))
    for a in range(15):
        for b in range(15):
            ca, sa = a // 5, a % 5
            cb, sb = b // 5, b % 5
            s[a, b] = 5 * (ca == cb) + 5 * max(0, 2 - abs(sa - sb)) / 2 - 5
    return s


SEP5D = np.array([10, 20, 40, 100])


def tokens_contact5d(ca: np.ndarray) -> str:
    """contact5 with the separation buckets 6-9, 10-19, 20-39, 40-99, 100+ (vectorised)."""
    theta, tau = angles(ca)
    cls = local_class(theta, tau)
    part = partner(ca)
    idx = np.arange(len(ca))
    code = cls * 5 + np.searchsorted(SEP5D, np.abs(part - idx), side="right")
    ok = (cls != 3) & (part >= 0)
    letters = np.array(list(LETTERS[:15]))
    return "".join(np.where(ok, letters[np.clip(code, 0, 14)], "X"))


def contact5d_codes_batch(cas: list[np.ndarray], device: str = "cuda", budget: int = 1 << 26, *, fused=False) -> list[np.ndarray]:
    """tokens_contact5d for many entries at once, as codes (0..14, 15 = X), on the device in float64"""
    import torch
    partner_kernel = None
    if fused and device != "cpu":
        try:
            from algorithms.sgseek.partners import partners as partner_kernel
        except ImportError:
            pass
    lens = np.array([len(c) for c in cas], np.int64)
    if not len(cas):
        return []
    flat_h = np.concatenate(cas)
    starts = np.r_[0, np.cumsum(lens)[:-1]]
    owner = np.repeat(np.arange(len(cas)), lens)
    pos = np.arange(len(flat_h)) - starts[owner]
    n_of = lens[owner]
    # angles, as angles() computes them for one entry (b[i] = ca[i+1] - ca[i]), elementwise on the device in float64
    flat = torch.as_tensor(flat_h, dtype=torch.float64, device=device)
    pos_t, n_t = torch.as_tensor(pos, device=device), torch.as_tensor(n_of, device=device)
    b = flat[1:] - flat[:-1]
    nb = torch.sqrt((b[:, 0] * b[:, 0] + b[:, 1] * b[:, 1]) + b[:, 2] * b[:, 2])
    theta = torch.full((len(flat_h),), float("nan"), dtype=torch.float64, device=device)
    tau = torch.full((len(flat_h),), float("nan"), dtype=torch.float64, device=device)
    dot = (b[:-1, 0] * b[1:, 0] + b[:-1, 1] * b[1:, 1]) + b[:-1, 2] * b[1:, 2]
    cos = (-dot) / (nb[:-1] * nb[1:] + 1e-9)
    t = torch.rad2deg(torch.arccos(torch.clamp(cos, -1, 1)))
    ok_t = (pos_t[1:-1] >= 1) & (pos_t[1:-1] <= n_t[1:-1] - 2) & (n_t[1:-1] >= 4)
    theta[1:-1] = torch.where(ok_t, t, theta[1:-1])

    def cross(u, v):  # numpy.cross's components
        return torch.stack((u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1], u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2],
                            u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]), dim=1)
    n1 = cross(b[:-2], b[1:-1])
    n2 = cross(b[1:-1], b[2:])
    m1 = cross(n1, b[1:-1] / (nb[1:-1, None] + 1e-9))
    x = (n1[:, 0] * n2[:, 0] + n1[:, 1] * n2[:, 1]) + n1[:, 2] * n2[:, 2]
    y = (m1[:, 0] * n2[:, 0] + m1[:, 1] * n2[:, 1]) + m1[:, 2] * n2[:, 2]
    d = -torch.rad2deg(torch.atan2(y, x))
    ok_d = (pos_t[1:-2] >= 1) & (pos_t[1:-2] <= n_t[1:-2] - 3) & (n_t[1:-2] >= 4)
    tau[1:-2] = torch.where(ok_d, d, tau[1:-2])
    theta, tau = theta.cpu().numpy(), tau.cpu().numpy()
    # collinear CA (x = y = 0): atan2 of signed zeros differs between the device and numpy; those few in numpy
    k = torch.nonzero((x == 0) & (y == 0) & ok_d).flatten().cpu().numpy()
    if len(k):
        b0, b1, b2 = (flat_h[k + 1 + j] - flat_h[k + j] for j in range(3))
        c1, c2 = np.cross(b0, b1), np.cross(b1, b2)
        cm = np.cross(c1, b1 / (np.linalg.norm(b1, axis=1)[:, None] + 1e-9))
        tau[k + 1] = -np.degrees(np.arctan2((cm * c2).sum(axis=1), (c1 * c2).sum(axis=1)))
    del flat, b, nb, dot, cos, t, n1, n2, m1, x, y, d
    cls = local_class(theta, tau)
    # partners on the device, entries of similar length together
    part = np.full(len(flat_h), -1, np.int64)
    order = np.argsort(lens, kind="stable")
    i = 0
    while i < len(order):
        L = int(lens[order[i]])
        j = i
        while j < len(order) and (j - i + 1) * int(lens[order[j]]) ** 2 <= budget or j == i:
            j += 1
        group = order[i:j]
        L = int(lens[group].max())
        if L > 6:
            B = len(group)
            ca = np.zeros((B, L, 3))
            mask = np.zeros((B, L), bool)
            for r, e in enumerate(group):
                ca[r, :lens[e]] = cas[e]
                mask[r, :lens[e]] = True
            c = torch.as_tensor(ca, device=device)
            if partner_kernel:
                best = partner_kernel(c, lens[group]).cpu().numpy()
            else:
                dist = None
                for axis in range(3):  # (dx^2 + dy^2) + dz^2, as numpy's norm sums the last axis
                    delta = c[:, :, None, axis] - c[:, None, :, axis]
                    dist = delta * delta if dist is None else dist + delta * delta
                    del delta
                dist = torch.sqrt(dist)
                ar = torch.arange(L, device=device)
                near = (ar[:, None] - ar[None, :]).abs() < 6
                valid = torch.as_tensor(mask, device=device)
                dist = dist.masked_fill(near[None] | ~valid[:, None, :], float("inf"))
                best = dist.argmin(dim=2)
                found = torch.isfinite(dist.gather(2, best[..., None]).squeeze(2)) & valid
                best = torch.where(found, best, torch.full_like(best, -1)).cpu().numpy()
                del dist
            del c
            for r, e in enumerate(group):
                if lens[e] > 6:
                    part[starts[e]:starts[e] + lens[e]] = best[r, :lens[e]]
        i = j
    if device != "cpu":
        torch.cuda.empty_cache()
    code = cls * 5 + np.searchsorted(SEP5D, np.abs(part - pos), side="right")
    ok = (cls != 3) & (part >= 0)
    out = np.where(ok, np.clip(code, 0, 14), 15).astype(np.int16)
    return np.split(out, np.cumsum(lens)[:-1])


ALPHABETS = {
    "contact5d": (tokens_contact5d, contact5_matrix, LETTERS[:15]),
}


def selftest() -> None:
    t = np.arange(40)
    helix = np.stack([2.3 * np.cos(t * 100 / 180 * np.pi), 2.3 * np.sin(t * 100 / 180 * np.pi), 1.5 * t], axis=1)
    theta, tau = angles(helix)
    assert 85 < np.nanmean(theta) < 100 and 40 < np.nanmean(tau) < 60, (np.nanmean(theta), np.nanmean(tau))
    assert (local_class(theta, tau)[2:-2] == 0).all()
    strand = np.stack([3.3 * t, 0.9 * (t % 2), np.zeros(40)], axis=1)
    theta_s, tau_s = angles(strand)
    assert (local_class(theta_s, tau_s)[2:-2] == 1).all(), (np.nanmean(theta_s), np.nanmean(tau_s))
    p = partner(helix)
    assert (p[6:-6] >= 0).all() and all(abs(p[i] - i) >= 6 for i in range(40) if p[i] >= 0)
    s = tokens_contact5d(helix)
    assert len(s) == 40 and set(s) <= set(LETTERS + "X")
    assert (contact5_matrix() == contact5_matrix().T).all()
    flat = np.concatenate([helix[:, 0], helix[:, 1], helix[:, 2]]).astype(np.float32).tobytes()
    assert np.allclose(decode_ca(flat + b"\0", 40), helix, atol=1e-4)
    print("selftest ok")
