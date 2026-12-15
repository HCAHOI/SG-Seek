"""Build segment embeddings and retrieve candidate representatives."""
from __future__ import annotations

import sys
import time
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize, silu
from algorithms.prefetch import prefetched

try:
    from numpy._core.multiarray import _set_madvise_hugepage
except ImportError:  # numpy < 2
    from numpy.core.multiarray import _set_madvise_hugepage
# Disable huge-page advice to avoid transparent-huge-page compaction stalls.
_set_madvise_hugepage(False)

from algorithms.sgseek.index import alphabet_eval as ae  # noqa: E402

DEV = "cuda"
CONTACT = 8.0          # Å, the split's contact graph
SPLIT_CELLS = 65536 * 512 * 8  # residue pairs a split batch holds (about 25 bytes of GPU memory each at its peak)
PROGRES_CONTACT = 10.0  # Å, Progres's graph (progres.contact_dist)
POS_DIM, POS_FREQ = 64, 2000  # Progres's sinusoidal residue-index encoding (pos_embed_dim, pos_embed_freq_inv)
LAYERS = 6


try:  # the edge MLP's elementwise work fused (Embedder.embed); without Triton the unfused path runs
    import triton
    import triton.language as tl

    @triton.jit
    def _contacts(C, LENGTHS, OUT, N, CELLS,
                  RADIUS: tl.constexpr, ROOT: tl.constexpr, EXCLUDE: tl.constexpr, BLOCK: tl.constexpr):
        z = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        batch, i, j = z // (N * N), (z // N) % N, z % N
        length = tl.load(LENGTHS + batch, mask=z < CELLS, other=0)
        ok = (z < CELLS) & (i < length) & (j < length)
        dx = tl.load(C + (batch * N + i) * 3, mask=ok, other=0) - tl.load(C + (batch * N + j) * 3, mask=ok, other=0)
        dy = tl.load(C + (batch * N + i) * 3 + 1, mask=ok, other=0) - tl.load(C + (batch * N + j) * 3 + 1, mask=ok, other=0)
        dz = tl.load(C + (batch * N + i) * 3 + 2, mask=ok, other=0) - tl.load(C + (batch * N + j) * 3 + 2, mask=ok, other=0)
        d = (dx * dx + dy * dy) + dz * dz
        if ROOT:
            close = tl.sqrt(d) <= RADIUS
        else:
            close = d <= RADIUS * RADIUS
        tl.store(OUT + z, ok & close & (tl.abs(i - j) >= EXCLUDE), mask=z < CELLS)

    @triton.jit
    def _round_bf16(x):
        """FP32 rounded to the nearest BF16 (ties to even), kept in FP32; for GPUs before sm_80. Finite values
        only."""
        u = x.to(tl.uint32, bitcast=True)
        u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
        return u.to(tl.float32, bitcast=True)

    @triton.jit
    def _edge_pre(A, Bm, FI, FJ, D2, W3, BIAS, OUT, E, H: tl.constexpr, BLOCK: tl.constexpr,
                  BF16: tl.constexpr = False, BF16_EMULATED: tl.constexpr = False):
        """OUT[e] = silu(A[fi[e]] + B[fj[e]] + d2[e] * w3 + bias), one pass over the edges."""
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = rows < E
        fi = tl.load(FI + rows, mask=ok, other=0)
        fj = tl.load(FJ + rows, mask=ok, other=0)
        d2 = tl.load(D2 + rows, mask=ok, other=0.0)
        cols = tl.arange(0, H)
        a = tl.load(A + fi[:, None] * H + cols[None, :], mask=ok[:, None], other=0.0)
        b = tl.load(Bm + fj[:, None] * H + cols[None, :], mask=ok[:, None], other=0.0)
        if BF16:
            # Autocast's two node products are BF16; their sum rounds before the FP32 distance term.
            ab = (a.to(tl.float32) + b.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        elif BF16_EMULATED:
            # before sm_80: FP32 copies, rounded as BF16
            ab = _round_bf16(a + b)
        else:
            ab = a + b
        x = ab + d2[:, None] * tl.load(W3 + cols)[None, :] + tl.load(BIAS + cols)[None, :]
        tl.store(OUT + rows[:, None] * H + cols[None, :], x * tl.sigmoid(x), mask=ok[:, None])

    @triton.jit
    def _edge_post(Y, BIAS, FI, MI, E, M: tl.constexpr, BLOCK: tl.constexpr):
        """MI[fi[e]] += silu(Y[e] + bias), one pass over the edges (atomic, as index_add_ on the device)."""
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = rows < E
        fi = tl.load(FI + rows, mask=ok, other=0)
        cols = tl.arange(0, M)
        y = tl.load(Y + rows[:, None] * M + cols[None, :], mask=ok[:, None], other=0.0).to(tl.float32) + tl.load(BIAS + cols)[None, :]
        tl.atomic_add(MI + fi[:, None] * M + cols[None, :], y * tl.sigmoid(y), mask=ok[:, None])

    FUSED = True
except ImportError:  # pragma: no cover
    FUSED = False


def contacts(c, lengths, radius, *, root=False, exclude=0, fused=True):
    """The dense contact mask, without materializing coordinate differences or distances."""
    b, n, _ = c.shape
    if FUSED and fused:
        out = torch.empty((b, n, n), dtype=torch.bool, device=c.device)
        _contacts[(triton.cdiv(b * n * n, 256),)](
            c, lengths, out, n, b * n * n, radius, root, exclude, 256, enable_fp_fusion=False)
        return out
    d = ((c[:, :, None, :] - c[:, None, :, :]) ** 2).sum(-1)
    close = d.sqrt() <= radius if root else d <= radius ** 2
    ar = torch.arange(n, device=c.device)
    valid = ar[None, :] < lengths[:, None]
    return close & valid[:, :, None] & valid[:, None, :] & ((ar[:, None] - ar[None, :]).abs() >= exclude)[None]


class Embedder:
    def __init__(self, weights: str, precision: str = "fp32", tokens: int = 65536, *, fused_contacts=False):
        self.w = {k: v.to(DEV) for k, v in torch.load(weights, map_location="cpu")["model"].items()}
        self.inv_freq = 1.0 / (POS_FREQ ** (torch.arange(0, POS_DIM, 2, device=DEV).float() / POS_DIM))
        self.precision, self.tokens = precision, tokens
        torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
        self.fused = FUSED  # the edge MLP's fused kernels (False: the unfused tensor operations)
        self.fused_contacts = fused_contacts
        # BF16 conversion needs sm_80; older GPUs get FP32 copies rounded as the BF16 path rounds
        self.bf16_emulated = precision == "bf16" and torch.cuda.get_device_capability(DEV) < (8, 0)

    def lin(self, x, name):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def features(self, c, L):
        """c (B, N, 3) padded Cα, L (B,) -> node features (B, N, 68), contacts, mask, as progres.coords_to_graph."""
        B, N, _ = c.shape
        ar = torch.arange(N, device=DEV)
        mask = ar[None, :] < L[:, None]
        adj = contacts(c, L, PROGRES_CONTACT, root=True, fused=self.fused_contacts)
        deg = adj.sum(dim=1).float()
        normdeg = deg / deg.max(dim=1, keepdim=True).values
        term = torch.zeros(B, N, 2, device=DEV)
        term[:, 0, 0] = 1.0
        term[torch.arange(B, device=DEV), L - 1, 1] = 1.0
        ab, bc, cd = c[:, 1:-2] - c[:, :-3], c[:, 2:-1] - c[:, 1:-2], c[:, 3:] - c[:, 2:-1]
        x1, x2 = torch.cross(ab, bc, dim=2), torch.cross(bc, cd, dim=2)
        tau = torch.atan2((torch.cross(x1, x2, dim=2) * normalize(bc, dim=2)).sum(dim=2), (x1 * x2).sum(dim=2)) / torch.pi
        taus = torch.zeros(B, N, device=DEV)
        taus[:, 1:N - 2] = tau
        taus = taus.masked_fill(ar[None, :] > (L[:, None] - 3), 0.0)  # tau sits on positions 1 .. L-3
        s = torch.einsum("i,j->ij", (ar + 1).float(), self.inv_freq)
        pos = torch.cat((s.sin(), s.cos()), dim=-1)[None].expand(B, -1, -1)
        x = torch.cat((normdeg[..., None], term, taus[..., None], pos), dim=2) * mask[..., None]
        return x, adj, mask

    @torch.no_grad()
    def embed(self, cas):
        """One unit-length embedding per structure (Progres's Model.forward)."""
        L = torch.tensor([len(a) for a in cas], device=DEV)
        c = pad(cas)
        x, adj, mask = self.features(c, L)
        B, N, _ = x.shape
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.precision == "bf16"):
            h = self.lin(x, "node_enc").reshape(B * N, -1)
            D = h.shape[1]
            bi, ii, jj = adj.nonzero(as_tuple=True)  # the contacts, self-contacts included, valid nodes only
            d2 = ((c[bi, ii] - c[bi, jj]) ** 2).sum(-1, keepdim=True)
            fi, fj = bi * N + ii, bi * N + jj
            fused = self.fused
            if fused:
                d2f = d2.reshape(-1).contiguous()
            for k in range(LAYERS):
                p = f"layers.{k}."
                W = self.w[p + "edge_mlp.0.weight"]
                if fused:
                    # the edge MLP in three passes over the edges: silu of the gathered sums, the matrix product, silu
                    # of the biased product scattered onto the nodes
                    E, H = len(fi), W.shape[0]
                    a, b = (h @ W[:, :D].T).contiguous(), (h @ W[:, D:2 * D].T).contiguous()
                    emulated = self.bf16_emulated
                    if emulated:
                        a, b = a.float(), b.float()
                    se = torch.empty(E, H, device=DEV, dtype=a.dtype)
                    _edge_pre[(triton.cdiv(E, 16),)](a, b, fi, fj, d2f, W[:, 2 * D].contiguous(),
                                                     self.w[p + "edge_mlp.0.bias"], se, E, H=H, BLOCK=16,
                                                     BF16=self.precision == "bf16" and not emulated,
                                                     BF16_EMULATED=emulated)
                    if emulated:
                        se = se.to(torch.bfloat16)
                    y = se @ self.w[p + "edge_mlp.3.weight"].T
                    mi = torch.zeros(B * N, y.shape[1], device=DEV)
                    _edge_post[(triton.cdiv(E, 32),)](y.float() if emulated else y.contiguous(),
                                                      self.w[p + "edge_mlp.3.bias"], fi, mi, E,
                                                      M=y.shape[1], BLOCK=32)
                    del a, b, se, y
                else:
                    e = (h @ W[:, :D].T)[fi] + (h @ W[:, D:2 * D].T)[fj] + d2 * W[:, 2 * D] + self.w[p + "edge_mlp.0.bias"]
                    m = silu(self.lin(silu(e), p + "edge_mlp.3"))
                    mi = torch.zeros(B * N, m.shape[1], device=DEV).index_add_(0, fi, m.float())
                h = self.lin(silu(self.lin(torch.cat((h, mi.to(h.dtype)), -1), p + "node_mlp.0")), p + "node_mlp.3") + h
            h = self.lin(silu(self.lin(h, "node_dec.0")), "node_dec.3").reshape(B, N, D) * mask[..., None]
            out = self.lin(silu(self.lin(h.float().sum(dim=1), "graph_dec.0")), "graph_dec.4")
        return normalize(out.float(), dim=1)

    def embed_all(self, cas):
        """Embeddings of length-sorted structures, batched."""
        out = [self.embed(cas[i:j]) for i, j in batches([len(a) for a in cas], lambda n: n, self.tokens)]
        return torch.cat(out) if out else torch.zeros(0, 128, device=DEV)


def export_native(weights: str, out: Path) -> Path:
    """Progres's weights as sgseek's segment search reads them (--segment-weights)"""
    emb = Embedder(weights)
    out.mkdir(parents=True, exist_ok=True)
    for name, value in emb.w.items():
        np.save(out / f"{name}.npy", value.float().cpu().numpy())
    np.save(out / "inv_freq.npy", emb.inv_freq.float().cpu().numpy())
    return out


def batches(lengths, cost, limit):
    """[i, j) spans of length-sorted entries: count x cost(the longest) within limit."""
    i = 0
    while i < len(lengths):
        j = i + 1
        while j < len(lengths) and (j + 1 - i) * cost(lengths[j]) <= limit:
            j += 1
        yield i, j
        i = j


def to_gpu(path: Path, part: int = 1 << 28) -> torch.Tensor:

    a = np.load(path, mmap_mode="r")
    src = a.reshape(-1)
    dtype = torch.from_numpy(np.zeros(1, a.dtype)).dtype
    out = torch.empty(src.shape[0], dtype=dtype, device=DEV)
    step = max(1, part // a.itemsize)
    bufs = [torch.empty(min(step, src.shape[0]), dtype=dtype).pin_memory() for _ in range(2)]
    done = [None, None]
    for n, i in enumerate(range(0, src.shape[0], step)):
        k, b = min(step, src.shape[0] - i), n % 2
        if done[b] is not None:
            done[b].synchronize()
        bufs[b][:k].numpy()[:] = src[i:i + k]
        out[i:i + k].copy_(bufs[b][:k], non_blocking=True)
        done[b] = torch.cuda.Event()
        done[b].record()
    torch.cuda.synchronize()
    return out.view(a.shape)


def pad(cas):
    N = max(len(a) for a in cas)
    c = torch.zeros(len(cas), N, 3)
    for i, a in enumerate(cas):
        c[i, :len(a)] = torch.from_numpy(a)
    return c.to(DEV)


@torch.no_grad()
def split(cas, m, max_depth=0, *, fused_contacts=False):
    """Candidate domains of a batch of chains"""
    chain, start, end = split_arrays(cas, m, max_depth, fused_contacts=fused_contacts)
    out = [[] for _ in cas]
    for c, s, e in zip(chain.tolist(), start.tolist(), end.tolist()):
        out[c].append((s, e))
    return out


@torch.no_grad()
def split_arrays(cas, m, max_depth=0, *, fused_contacts=False):
    """split's domains as (chain, start, end) int64 arrays in split's order: each chain's in turn, its whole chain
    first, then each level's halves in the order the level cut them."""
    L = torch.tensor([len(a) for a in cas], device=DEV)
    c = pad(cas)
    N = c.shape[1]
    ar = torch.arange(N, device=DEV)
    C = contacts(c, L, CONTACT, exclude=3, fused=fused_contacts)
    P = torch.zeros(len(cas), N + 1, N + 1, dtype=torch.int32, device=DEV)
    P[:, 1:, 1:] = C.int().cumsum(1).cumsum(2)
    del C
    b = torch.arange(len(cas), device=DEV)
    s, e = torch.zeros_like(L), L.clone()
    halves = [torch.stack((b, s, e), 1)]  # each level's rows, two per cut, in the order it cut them
    depth = 0
    while True:
        keep = e - s >= 2 * m
        b, s, e = b[keep], s[keep], e[keep]
        if not len(b) or (max_depth and depth >= max_depth):
            rows = torch.cat(halves).cpu().numpy().astype(np.int64)
            order = np.argsort(rows[:, 0], kind="stable")
            return rows[order, 0], rows[order, 1], rows[order, 2]
        depth += 1
        k = s[:, None] + m + ar[None, :]
        valid = k <= (e - m)[:, None]
        k = torch.minimum(k, e[:, None])
        bb, ss, ee = b[:, None], s[:, None], e[:, None]

        def rect(r0, r1, c0, c1):  # contacts of rows [r0, r1) with columns [c0, c1)
            return (P[bb, r1, c1] - P[bb, r0, c1] - P[bb, r1, c0] + P[bb, r0, c0]).double()
        inter = rect(ss, k, k, ee)
        ncut = inter / rect(ss, k, ss, ee).clamp(min=1) + inter / rect(k, ee, ss, ee).clamp(min=1)
        cut = k.gather(1, ncut.masked_fill(~valid, float("inf")).argmin(dim=1, keepdim=True))[:, 0]
        halves.append(torch.stack((b, s, cut, b, cut, e), 1).reshape(-1, 3))
        b, s, e = torch.cat((b, b)), torch.cat((s, cut)), torch.cat((cut, e))


class SpilledRows:
    """Rows of one dtype and width appended to a raw file a batch at a time and read back mapped."""

    def __init__(self, path: Path):
        self.path, self.handle, self.dtype, self.shape, self.count = Path(path), open(path, "wb"), None, (), 0

    def append(self, rows: np.ndarray) -> None:
        rows = np.ascontiguousarray(rows)
        if self.dtype is None:
            self.dtype, self.shape = rows.dtype, rows.shape[1:]
        if rows.dtype != self.dtype or rows.shape[1:] != self.shape:
            raise ValueError(f"{self.path}: rows of {rows.dtype} {rows.shape[1:]} after {self.dtype} {self.shape}")
        self.handle.write(rows.data)
        self.count += len(rows)

    def rows(self) -> np.ndarray:
        self.handle.close()
        if not self.count:
            raise ValueError(f"{self.path}: no rows")
        return np.memmap(self.path, self.dtype, "r", shape=(self.count, *self.shape))

    def remove(self) -> None:
        self.handle.close()
        from algorithms.sgseek.index.retention import remove
        remove(self.path)


def write_rows(path: Path, parts: list[np.ndarray], order: np.ndarray, chunk: int = 1 << 20) -> None:
    """np.save(path, np.concatenate(parts)[order]) without either array: the rows copied into the file a chunk of
    order at a time."""
    bounds = np.cumsum([0] + [len(p) for p in parts])
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.result_type(*parts),
                                    shape=(len(order), *parts[0].shape[1:]))
    for at in range(0, len(order), chunk):
        rows = order[at:at + chunk]
        which = np.searchsorted(bounds, rows, side="right") - 1
        block = np.empty((len(rows), *out.shape[1:]), out.dtype)
        for p in np.unique(which).tolist():
            m = which == p
            block[m] = parts[p][rows[m] - bounds[p]]
        out[at:at + len(rows)] = block
    out.flush()


def read(prefix, names=None, part=200000, keys=False, *, fast=False):
    """(name, Cα float32) of a Foldseek database in parts, entries under 4 residues dropped; names: the entries to
    read (all when None); with keys, (key, name, Cα)."""
    wanted = None if names is None else set(names)
    buf = []
    for key, name, ca, _ss in ae.read_structures(prefix, wanted, set(), fast=fast):  # filtered before decoding
        if len(ca) >= 4:
            buf.append((key, name, ca.astype(np.float32)) if keys else (name, ca.astype(np.float32)))
            if len(buf) == part:
                yield buf
                buf = []
    if buf:
        yield buf


VECTOR_HEAD, ENCODER = "vector_head.bin", "encoder.bin"   # an index's own vector head and the trunk it reads


def has_vector_head(index) -> bool:
    """Whether a segment index carries its own vector head (built with a model that has one): the search then
    embeds its queries by that head on the trunk's states (sgseek's segment search), with no Progres weights."""
    return (Path(index) / VECTOR_HEAD).is_file()


class PooledVectors:
    """A model's vector head (learned_letters.vector_head_of) run by the engine (sgseek_segment_vectors): each
    segment's vector pooled from the trunk's states of its whole chain."""

    def __init__(self, model, library, out: Path):
        from algorithms.sgseek.index import learned_letters as ll
        self.ll, self.library = ll, str(library)
        self.model_bin, self.head_bin = out / ENCODER, out / VECTOR_HEAD
        ll.export_native(model, self.model_bin)
        ll.export_vector_head(model, self.head_bin)
        self.size = int(ll.vector_head_of(ll.model_blob(model))["config"]["out"])

    def vectors(self, cas, owner, start, end) -> np.ndarray:
        """fp16 [sets][size] of set k = cas[owner[k]][start[k]:end[k]]."""
        return self.ll.native_vectors(self.library, self.model_bin, self.head_bin, cas, owner, start, end,
                                      self.size).astype(np.float16)


def build(args, names) -> list[str]:
    """The index at args.out over args.db's named entries (args"""
    started = time.perf_counter()
    timings = {}
    reference = getattr(args, "reference", False)
    pooled = getattr(args, "vector_model", None)

    @contextmanager
    def phase(name, gpu=False):
        if gpu:
            torch.cuda.synchronize()
        t = time.perf_counter()
        yield
        if gpu:
            torch.cuda.synchronize()
        timings[name] = timings.get(name, 0.0) + time.perf_counter() - t

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with phase("model", True):
        if pooled:
            emb = PooledVectors(pooled, args.library, out)
        else:
            emb = Embedder(args.weights, args.precision, args.tokens, fused_contacts=not reference)
    # every entry's name, and every segment's entry (its place in names), start, end and vector, in the order the
    # entries were read and each entry's segments by length (ties in split's order)
    names_read, seg_entry, seg_start, seg_end = [], [], [], []
    vectors = SpilledRows(out / "emb.partial")  # on disk as they come, not held
    t0, n = time.time(), 0
    def source_chunks():
        source = iter(read(args.db, names, fast=not reference))
        while True:
            with phase("read_work"):
                buf = next(source, None)
            if buf is None:
                return
            yield buf

    source = source_chunks() if reference else prefetched(source_chunks())
    while True:
        with phase("read_wait"):
            buf = next(source, None)
        if buf is None:
            break
        with phase("split", True):
            buf.sort(key=lambda x: len(x[1]))
            cas = [a for _, a in buf]
            parts = []
            for i, j in batches([len(a) for a in cas], lambda n: n * n, SPLIT_CELLS):
                c, s0, e0 = split_arrays(cas[i:j], args.min_domain, args.max_depth, fused_contacts=not reference)
                parts.append((c + i, s0, e0))
            chain, start, end = (np.concatenate(x) for x in zip(*parts))
            by_length = np.argsort(end - start, kind="stable")
            chain, start, end = chain[by_length], start[by_length], end[by_length]
        if pooled:
            # each segment pooled from its chain's states, in length order
            with phase("embed", True):
                e = emb.vectors(cas, chain, start, end)
        else:
            with phase("embed", True):
                device_e = emb.embed_all([cas[c][s0:e0] for c, s0, e0 in zip(chain.tolist(), start.tolist(),
                                                                              end.tolist())])
            with phase("copy", True):
                e = device_e.half().cpu().numpy()
                del device_e
        seg_entry.append(chain + len(names_read))
        seg_start.append(start)
        seg_end.append(end)
        vectors.append(e)
        names_read += [name for name, _ in buf]
        n += len(buf)
        print(f"{n} entries, {sum(map(len, seg_entry))} segments, {time.time() - t0:.0f} s", flush=True)
    t = time.perf_counter()
    # the entries by name, each one's segments kept in their order
    by_name = sorted(range(len(names_read)), key=names_read.__getitem__)
    place = np.empty(len(names_read), np.int64)
    place[by_name] = np.arange(len(names_read))
    owner = place[np.concatenate(seg_entry)] if seg_entry else np.zeros(0, np.int64)
    order = np.argsort(owner, kind="stable")
    timings["group"] = time.perf_counter() - t
    t = time.perf_counter()
    np.save(out / "names.npy", np.array([names_read[i] for i in by_name]))
    np.save(out / "owner.npy", owner[order].astype(np.int32))
    np.save(out / "start.npy", np.concatenate(seg_start)[order].astype(np.int32))
    np.save(out / "end.npy", np.concatenate(seg_end)[order].astype(np.int32))
    write_rows(out / "emb.npy", [vectors.rows()], order)
    vectors.remove()
    timings["write"] = time.perf_counter() - t
    report = {"precision": args.precision, "tokens": args.tokens, "reference": reference,
              "read_timing": "read_work overlaps other stages when prefetched; read_wait is consumer wait",
              "representatives": len(names_read),
              "segments": len(owner), "seconds": timings,
              "wall_seconds": time.perf_counter() - started}
    if pooled:
        import hashlib
        report.update(precision="fp32", vectors="vector head (engine)", model=str(pooled),
                      model_md5=hashlib.md5(Path(pooled).read_bytes()).hexdigest())
    (out / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    print(f"{len(names_read)} representatives, {len(owner)} segments, {time.time() - t0:.0f} s")
    del emb
    torch.cuda.empty_cache()
    return [names_read[i] for i in by_name]


def from_pass(out, model, entry_names, segments, names) -> list[str]:
    """build's index at out over the named entries, from the vectors the letters' pass of the encoder made
    (learned_letters.db_letters' segments: every entry's, cut as build cuts them): the same files in the same order
    (the entries by name, each one's segments by length, ties in the split's order), no second pass."""
    from algorithms.sgseek.index import learned_letters as ll
    import hashlib
    started = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ll.export_native(model, out / ENCODER)
    ll.export_vector_head(model, out / VECTOR_HEAD)
    place = {n: i for i, n in enumerate(np.asarray(entry_names).astype(str).tolist())}
    by_name = sorted(names)
    entry, start, end = segments["entry"], segments["start"], segments["end"]
    want = np.array([place[n] for n in by_name], np.int64)
    first, last = np.searchsorted(entry, want, "left"), np.searchsorted(entry, want, "right")
    counts = last - first
    owner = np.repeat(np.arange(len(want), dtype=np.int64), counts)
    rows = np.repeat(first, counts) + (np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts))
    rows = rows[np.lexsort((rows, end[rows] - start[rows], owner))]   # owner stays grouped as it was
    np.save(out / "names.npy", np.array(by_name))
    np.save(out / "owner.npy", owner.astype(np.int32))
    np.save(out / "start.npy", start[rows].astype(np.int32))
    np.save(out / "end.npy", end[rows].astype(np.int32))
    write_rows(out / "emb.npy", [segments["vectors"]], rows)
    report = {"precision": "fp32", "vectors": "vector head (engine), from the letters' pass of the encoder",
              "representatives": len(by_name), "segments": len(rows), "model": str(model),
              "model_md5": hashlib.md5(Path(model).read_bytes()).hexdigest(),
              "wall_seconds": time.perf_counter() - started}
    (out / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return by_name


@torch.no_grad()
def search_list(query_db: str, index: str, k: int, weights: str, entrance, keys: str, precision: str = "fp32",
                tokens: int = 65536) -> str:
    """The list (see the module's search), handed to entrance(queries, offsets, targets) as sgseek_entrance takes
    it"""
    if has_vector_head(index):
        raise ValueError(f"{index} carries its vector head: sgseek's segment search embeds its queries (native)")
    t0 = time.time()
    torch.zeros(1, device=DEV)
    tc = time.time()
    index = Path(index)
    names = np.load(index / "names.npy", mmap_mode="r")
    tkeys = np.load(keys)
    owner, E = to_gpu(index / "owner.npy").long(), to_gpu(index / "emb.npy")
    n_segments = E.shape[0]
    t1 = time.time()
    emb = Embedder(weights, precision, tokens)
    # by length, then name: the order of the query database sgseek reads (by sequence record size, then name), so
    # the embedding's batches are what they were when the driver wrote that database
    queries = sorted((x for buf in read(query_db, keys=True) for x in buf), key=lambda x: (len(x[2]), x[1]))
    Q = emb.embed_all([a for _, _, a in queries]).half()
    t2 = time.time()
    rows = []
    sim = best = None
    for i in range(0, len(queries), 16):
        sim = (Q[i:i + 16] @ E.T).float()
        best = torch.full((sim.shape[0], len(names)), -2.0, device=DEV)
        best.scatter_reduce_(1, owner[None].expand_as(sim), sim, "amax")
        rows.append(best.topk(min(k, len(names)), dim=1).indices.cpu().numpy())
    torch.cuda.synchronize()
    # sgseek sizes its arena from the GPU's free memory after this: the index leaves with the call
    del E, owner, Q, emb
    sim = best = None  # noqa: F841 (the last part's)
    torch.cuda.empty_cache()
    top = np.concatenate(rows) if rows else np.zeros((0, 0), dtype=np.int64)
    entrance(np.array([q for q, _, _ in queries], dtype=np.int64),
             np.arange(len(queries) + 1, dtype=np.int64) * top.shape[1] if len(queries) else np.zeros(1, dtype=np.int64),
             tkeys[top].reshape(-1).astype(np.int64))
    return (f"segment search: {len(queries)} queries x {len(names)} representatives ({n_segments} segments), "
            f"CUDA init {tc - t0:.1f} s, index load {t1 - tc:.1f} s, query embedding {t2 - t1:.1f} s, "
            f"search {time.time() - t2:.1f} s")
