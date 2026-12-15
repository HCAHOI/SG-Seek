
from __future__ import annotations

import numpy as np


def d0_final(L):
    d0 = 1.24 * np.cbrt(L - 15) - 1.8 if L > 21 else 0.5
    return max(d0, 0.5)


def d0_search_of(d0):
    return min(max(d0, 4.5), 8.0)


def kabsch(X, Y, W):
    """Batched weighted Kabsch: R, t with R @ x + t ~ y; X, Y (n, 3); W (B, n) 0/1."""
    w = W / W.sum(1, keepdims=True)
    cx = w @ X
    cy = w @ Y
    H = np.einsum("bn,ni,nj->bij", w, X, Y) - np.einsum("bi,bj->bij", cx, cy)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum("bij,bjk->bik", U, Vt)))
    D = np.ones((len(W), 3))
    D[:, 2] = d
    R = np.einsum("bji,bj,bkj->bik", Vt, D, U)  # V diag U^T
    t = cy - np.einsum("bij,bj->bi", R, cx)
    return R, t


def tm_search(X, Y, Lnorm, d0, d0s):
    """The best TM-score of aligned pairs X -> Y normalised by Lnorm: fragments of n / 2^i pairs at every start,
    each iterated (Kabsch on the pairs within the cut) up to 21 times; the best score, R and t."""
    n = len(X)
    Lmin = min(4, n)
    lens = []
    for i in range(5):
        L = int(n / 2 ** i)
        if L <= Lmin:
            lens.append(Lmin)
            break
        lens.append(L)
    else:
        lens.append(Lmin)
    best, bR, bt = -1.0, None, None
    idx = np.arange(n)
    for L in lens:
        starts = np.arange(0, n - L + 1)
        W = ((idx[None, :] >= starts[:, None]) & (idx[None, :] < starts[:, None] + L)).astype(float)
        for it in range(21):
            R, t = kabsch(X, Y, W)
            dist2 = (((np.einsum("bij,nj->bni", R, X) + t[:, None, :]) - Y[None]) ** 2).sum(-1)
            score = (1 / (1 + dist2 / d0 ** 2)).sum(1) / Lnorm
            k = int(score.argmax())
            if score[k] > best:
                best, bR, bt = float(score[k]), R[k], t[k]
            cut = (d0s - 1) if it == 0 else (d0s + 1)
            Wn = np.zeros_like(W)
            todo = np.ones(len(W), bool)
            c = cut
            while todo.any():
                m = dist2[todo] < c * c
                Wn[todo] = m
                ok = m.sum(1) >= 3
                rows = np.flatnonzero(todo)
                todo[rows[ok]] = False
                c += 0.5
                if n <= 3:
                    Wn[todo] = 1
                    break
            if np.array_equal(Wn, W):
                break
            W = Wn
    return best, bR, bt
