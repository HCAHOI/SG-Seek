"""Exact FP64 nearest nonlocal C-alpha partners without a dense distance matrix."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _partner(C, LENGTHS, OUT, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    b, i = row // N, row % N
    length = tl.load(LENGTHS + b)
    offsets = tl.arange(0, BLOCK)
    xi = tl.load(C + (b * N + i) * 3)
    yi = tl.load(C + (b * N + i) * 3 + 1)
    zi = tl.load(C + (b * N + i) * 3 + 2)
    best = tl.full((), float("inf"), tl.float64)
    at = tl.full((), 2147483647, tl.int32)
    for tile in range(tl.cdiv(N, BLOCK)):
        j = tile * BLOCK + offsets
        ok = (i < length) & (j < length) & (tl.abs(i - j) >= 6)
        dx = xi - tl.load(C + (b * N + j) * 3, mask=ok, other=0)
        dy = yi - tl.load(C + (b * N + j) * 3 + 1, mask=ok, other=0)
        dz = zi - tl.load(C + (b * N + j) * 3 + 2, mask=ok, other=0)
        d = libdevice.sqrt_rn((dx * dx + dy * dy) + dz * dz)
        d = tl.where(ok, d, float("inf"))
        local_best = tl.min(d, axis=0)
        local_at = tl.min(tl.where(d == local_best, j, 2147483647), axis=0)
        at = tl.where(local_best < best, local_at, at)
        best = tl.minimum(best, local_best)
    tl.store(OUT + row, tl.where(best < float("inf"), at, -1))


def partners(c, lengths):
    if c.dtype != torch.float64:
        raise ValueError("contact5d partners require the original FP64 coordinates")
    b, n, _ = c.shape
    out = torch.empty((b, n), dtype=torch.int64, device=c.device)
    lens = torch.as_tensor(lengths, device=c.device)
    _partner[(b * n,)](c, lens, out, n, min(1024, triton.next_power_of_2(n)), enable_fp_fusion=False)
    return out
