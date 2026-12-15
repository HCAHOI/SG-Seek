#!/usr/bin/env python3
"""Train, export and evaluate learned structural letters and their vector head."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np


SIZES = (20, 15)                   # the default code: two factors, 3Di's and contact5d's sizes
K = 16
MINSEP = 3
NB_FEATURES = 41
LOCAL_FEATURES = 27
RBF = np.linspace(3.0, 20.0, 12)
BUCKETS = (3, 5, 9, 17, 33, 65)   # |i - j| bucket lower bounds
MIN_LENGTH = 80                    # pairs with a shorter chain are skipped: short chains score high TM by chance
BANDS = ((0.4, 0.5), (0.5, 0.7), (0.7, 1.01))   # min-TM bands; below 0.4 is near random
CELLS = 6e7                        # distance cells per featurisation chunk
RESIDUES = 1.5e5                   # padded residues per chunk (the neighbour activations)
AA_MASK = 21                        # distinct from unknown / padding code 20
CHAIN_EDGES = (1, 2, 3, 4, 5, 7, 10, 15, 23, 34, 50, 75, 112)   # |i - j| buckets of the chain attention's bias
BACKGROUND_CELLS = 1.5e8           # code probabilities gathered for the collision objective's background pairs
PROB_CELLS = 2 ** 25               # code probabilities a chunk of the training's code terms holds


# features
def _unit(v, eps=1e-6):
    return v / (v.norm(dim=-1, keepdim=True) + eps)


def neighbour_search(X, mask, neighbours=K):
    """The min(neighbours, L) nearest CA at least MINSEP apart: distances [B, L, k] (inf past the chain's
    candidates) and positions [B, L, k]."""
    import torch
    L = X.shape[1]
    idx = torch.arange(L, device=X.device)
    D = torch.cdist(X, X)
    far = (idx[None, :] - idx[:, None]).abs() < MINSEP
    D = D.masked_fill(far[None] | ~mask[:, None, :] | ~mask[:, :, None], float("inf"))
    return torch.topk(D, min(neighbours, L), dim=-1, largest=False)


def featurize(X, mask, neighbours=K, index=False, found=None):
    """X [B, L, 3] CA with prefix-true mask [B, L] -> local [B, L, LOCAL_FEATURES], neighbours [B, L, K,
    NB_FEATURES] and their mask [B, L, K]; with index, also the neighbours' positions [B, L, K]."""
    import torch
    B, L, _ = X.shape
    dev = X.device
    idx = torch.arange(L, device=dev)
    n = mask.sum(1, keepdim=True)
    has_next = idx[None] < n - 1
    has_prev = (idx[None] >= 1) & mask
    Xn = torch.roll(X, -1, 1)
    Xp = torch.roll(X, 1, 1)
    vn = torch.where(has_next[..., None], Xn - X, torch.zeros_like(X))
    vp = torch.where(has_prev[..., None], Xp - X, -vn)
    vn = torch.where(has_next[..., None], vn, -vp)
    b = _unit(_unit(vn) + _unit(vp))
    nrm = _unit(torch.cross(vn, vp, dim=-1))
    c = torch.cross(b, nrm, dim=-1)
    R = torch.stack((b, nrm, c), -1)                                       # columns: the residue's frame
    # virtual bond angle at i and dihedral (i-1, i, i+1, i+2)
    cos_t = (_unit(vn) * _unit(vp)).sum(-1).clamp(-1, 1)
    ok_t = has_next & has_prev
    bb = Xn - X                                                            # bb[i] = X[i+1] - X[i]
    b0, b1, b2 = torch.roll(bb, 1, 1), bb, torch.roll(bb, -1, 1)
    n1, n2 = torch.cross(b0, b1, dim=-1), torch.cross(b1, b2, dim=-1)
    m1 = torch.cross(n1, _unit(b1), dim=-1)
    tau = -torch.atan2((m1 * n2).sum(-1), (n1 * n2).sum(-1))
    ok_d = has_prev & (idx[None] < n - 2)
    ang = torch.stack((cos_t, torch.sqrt(1 - cos_t ** 2), torch.cos(tau), torch.sin(tau)), -1)
    ang = ang * torch.stack((ok_t, ok_t, ok_d, ok_d), -1)
    ok = torch.stack((ok_t, ok_d), -1).float()
    feats = []
    for s in (-2, -1, 0, 1, 2):
        a = torch.roll(ang, -s, 1)
        o = torch.roll(ok, -s, 1)
        inside = ((idx + s >= 0) & (idx + s < L))[None, :, None]
        feats += [a[..., :2] * inside, o[..., :1] * inside]
        if s <= 1:
            feats += [a[..., 2:] * inside, o[..., 1:] * inside]
    local = torch.cat(feats, -1)[..., :LOCAL_FEATURES]
    # the K nearest CA at least MINSEP apart
    k = min(neighbours, L)
    d, j = neighbour_search(X, mask, neighbours) if found is None else (found[0][..., :k], found[1][..., :k].long())
    nbm = torch.isfinite(d)
    d = torch.where(nbm, d, torch.full_like(d, 30.0))
    Xj = torch.gather(X, 1, j.reshape(B, -1)[..., None].expand(-1, -1, 3)).reshape(B, L, k, 3)
    rel = torch.einsum("blck,blnc->blnk", R, Xj - X[:, :, None])           # R^T (x_j - x_i)
    direction = rel / (d[..., None] + 1e-6)
    rbf = torch.exp(-((d[..., None] - torch.as_tensor(RBF, device=dev, dtype=X.dtype)) / 1.5) ** 2)
    sep = (j - idx[None, :, None]).float()
    sign = torch.sign(sep)
    logsep = sign * torch.log1p(sep.abs()) / 6
    bucket = torch.bucketize(sep.abs(), torch.as_tensor(BUCKETS[1:], device=dev, dtype=sep.dtype))
    onehot = torch.nn.functional.one_hot(bucket + 6 * (sign > 0).long(), 12).float()
    Rj = torch.gather(R.reshape(B, L, 9), 1, j.reshape(B, -1)[..., None].expand(-1, -1, 9)).reshape(B, L, k, 3, 3)
    orient = torch.einsum("blci,blncj->blnij", R, Rj).reshape(B, L, k, 9)
    angj = torch.gather(ang, 1, j.reshape(B, -1)[..., None].expand(-1, -1, 4)).reshape(B, L, k, 4)
    nb = torch.empty((B, L, k, NB_FEATURES), device=dev, dtype=X.dtype)   # filled in place, no cat
    c = 0
    for part in (rbf, direction, logsep[..., None], onehot, orient, angj):
        nb[..., c:c + part.shape[-1]] = part
        c += part.shape[-1]
    if k < K:
        nb = torch.nn.functional.pad(nb, (0, 0, 0, K - k))
        nbm = torch.nn.functional.pad(nbm, (0, K - k))
        j = torch.nn.functional.pad(j, (0, K - k))
    if neighbours == 0:   # local features only: every neighbour masked
        nb, nbm = torch.zeros_like(nb), torch.zeros_like(nbm)
    if index:
        return local, nb * nbm[..., None], nbm, j
    return local, nb * nbm[..., None], nbm


def model_class():
    import torch
    from torch import nn

    def mlp(*sizes):
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(a, b), nn.GELU()]
        return nn.Sequential(*layers[:-1])

    def pool(e, nbm, att):
        a = att(e).squeeze(-1).masked_fill(~nbm, -1e4)
        w = torch.softmax(a, -1) * nbm
        pooled = (w[..., None] * e).sum(-2)
        mx = e.masked_fill(~nbm[..., None], -1e4).max(-2).values
        mx = torch.where(nbm.any(-1, keepdim=True), mx, torch.zeros_like(mx))
        return pooled, mx

    class ChainBlock(nn.Module):
        """One pre-norm self-attention block along the chain, biased per head by the signed sequence separation."""

        def __init__(self, hidden, heads=4):
            super().__init__()
            self.n_heads = heads
            self.norm1 = nn.LayerNorm(hidden)
            self.qkv = nn.Linear(hidden, 3 * hidden)
            self.out = nn.Linear(hidden, hidden)
            self.bias = nn.Embedding(2 * len(CHAIN_EDGES) + 1, heads)
            self.norm2 = nn.LayerNorm(hidden)
            self.ffn = mlp(hidden, 2 * hidden, hidden)

        def forward(self, z, mask):
            B, L, H = z.shape
            q, k, v = self.qkv(self.norm1(z)).reshape(B, L, 3, self.n_heads, H // self.n_heads).permute(2, 0, 3, 1, 4)
            idx = torch.arange(L, device=z.device)
            sep = idx[None, :] - idx[:, None]
            edges = torch.as_tensor(CHAIN_EDGES, device=z.device)
            bucket = torch.sign(sep) * torch.bucketize(sep.abs(), edges, right=True) + len(CHAIN_EDGES)
            bias = self.bias(bucket).permute(2, 0, 1)[None].to(q.dtype)                 # [1, heads, L, L]
            bias = bias.masked_fill(~mask[:, None, None, :], float("-inf"))
            a = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            z = z + self.out(a.transpose(1, 2).reshape(B, L, H))
            return z + self.ffn(self.norm2(z))

    class LocalChainBlock(ChainBlock):
        """Attention within a fixed residue radius, without constructing a full-chain mask."""

        def __init__(self, hidden, radius):
            super().__init__(hidden)
            self.radius = radius

        def forward(self, z, mask):
            B, L, H = z.shape
            r = self.radius
            q, k, v = self.qkv(self.norm1(z)).reshape(B, L, 3, self.n_heads, H // self.n_heads).permute(2, 0, 3, 1, 4)
            pad = (-L) % r
            q = nn.functional.pad(q, (0, 0, 0, pad)).unflatten(-2, (-1, r)).transpose(1, 2)
            def blocks(x):
                return nn.functional.pad(x, (0, 0, r, r + pad)).unfold(-2, 3 * r, r).permute(0, 2, 1, 4, 3)
            good = nn.functional.pad(mask, (r, r + pad), value=False).unfold(1, 3 * r, r)
            sep = torch.arange(-r, 2*r, device=z.device)[None, :] - torch.arange(r, device=z.device)[:, None]
            edges = torch.as_tensor(CHAIN_EDGES, device=z.device)
            bucket = torch.sign(sep) * torch.bucketize(sep.abs(), edges, right=True) + len(CHAIN_EDGES)
            bias = self.bias(bucket).permute(2, 0, 1)[None, None].to(q.dtype)
            allow = good[:, :, None, None, :] & (sep.abs() <= r)
            # Only padded queries can have no valid key. Give those rows a
            # dummy key to avoid NaNs on older SDPA math backends.
            allow = allow | ((~allow.any(-1, keepdim=True)) & (sep == 0))
            a = nn.functional.scaled_dot_product_attention(q, blocks(k), blocks(v),
                                                           attn_mask=bias.masked_fill(~allow, -float("inf")))
            z = z + self.out(a.transpose(2, 3).reshape(B, L + pad, H)[:, :L])
            return z + self.ffn(self.norm2(z))

    class Encoder(nn.Module):
        """The neighbour layer, optionally a second spatial layer over the neighbours' states (spatial2) and one
        attention block along the chain (chain), then one head per factor or level."""

        def __init__(self, hidden=96, sizes=SIZES, neighbours=K, structure="product", letter_dim=0, chain=False,
                     spatial2=False, state_norm=False, amino_dim=0, sequence_radius=0,
                     amino_mask_token=False, trunk_residue_limit=0):
            super().__init__()
            self.config = {"hidden": hidden, "sizes": list(sizes), "neighbours": neighbours}
            # options away from the default only, so the default's config and parameters stay as they were
            for key, value, default in (("structure", structure, "product"), ("letter_dim", letter_dim, 0),
                                        ("chain", chain, False), ("spatial2", spatial2, False),
                                        ("state_norm", state_norm, False), ("amino_dim", amino_dim, 0),
                                        ("sequence_radius", sequence_radius, 0),
                                        ("amino_mask_token", amino_mask_token, False),
                                        ("trunk_residue_limit", trunk_residue_limit, 0)):
                if value != default:
                    self.config[key] = value
            self.structure, self.chain, self.spatial2, self.state_norm = structure, chain, spatial2, state_norm
            self.tau = 1.0   # the straight-through softmax temperature of a residual code's conditioning
            self.amino = nn.Embedding(21, amino_dim) if amino_dim else None
            self.local = mlp(LOCAL_FEATURES + amino_dim, hidden, hidden)
            self.nb = mlp(NB_FEATURES, hidden, hidden, hidden)
            self.att = nn.Linear(hidden, 1)
            self.mix = mlp(3 * hidden, 2 * hidden, hidden)
            self.heads = nn.ModuleList(nn.Linear(hidden, s) for s in sizes)
            if spatial2:
                self.nb2 = mlp(2 * hidden, hidden, hidden)
                self.att2 = nn.Linear(hidden, 1)
                self.mix2 = mlp(3 * hidden, 2 * hidden, hidden)
            if sequence_radius:
                if chain:
                    raise ValueError("Choose either global or local chain attention")
                self.block = LocalChainBlock(hidden, sequence_radius)
            elif chain:
                self.block = ChainBlock(hidden)
            if structure == "residual":
                self.cond = nn.ModuleList(nn.Linear(s, hidden, bias=False) for s in sizes[:-1])
            if state_norm:
                self.register_buffer("state_mean", torch.zeros(hidden))
                self.register_buffer("state_var", torch.ones(hidden))
                self.register_buffer("state_steps", torch.zeros((), dtype=torch.long))
            if letter_dim:
                self.letters = nn.ModuleList(nn.Embedding(s, letter_dim) for s in sizes)
                self.scan_scale = nn.Parameter(torch.tensor(math.log(10.0)))
                self.scan_bias = nn.Parameter(torch.tensor(0.0))   # a pair's partner and negatives weighed evenly
            if amino_mask_token and not amino_dim:
                raise ValueError("A mask embedding requires the amino-acid input")
            # A zero start consumes no RNG, so the other initial weights are unchanged.
            self.amino_mask = nn.Parameter(torch.zeros(amino_dim)) if amino_mask_token else None

        @property
        def needs_index(self):
            return self.spatial2

        def forward(self, local, nb, nbm, index=None, mask=None, amino=None):
            return self.codes(self.trunk(local, nb, nbm, index, mask, amino=amino))

        def trunk(self, local, nb, nbm, index=None, mask=None, first=False, amino=None):
            """The residue states [B, L, hidden]; first: the neighbour layer's, before the second spatial layer."""
            e = self.nb(nb)
            pooled, mx = pool(e, nbm, self.att)
            if self.amino is not None:
                if amino is None or amino.shape != local.shape[:2]:
                    raise ValueError("Amino-acid input must match the padded residue coordinates")
                if self.amino_mask is None:
                    a = self.amino(amino)
                else:
                    a = self.amino(amino.clamp_max(20))
                    a = torch.where((amino == AA_MASK)[..., None], self.amino_mask, a)
                local = torch.cat((local, a), dim=-1)
            z = self.mix(torch.cat((self.local(local), pooled, mx), -1))
            if first:
                return z
            if self.spatial2:
                B, L, k = index.shape
                zj = torch.gather(z, 1, index.reshape(B, -1)[..., None].expand(-1, -1, z.shape[-1]))
                zj = zj.reshape(B, L, k, -1)
                e2 = self.nb2(torch.cat((e, zj.to(e.dtype)), -1))
                pooled2, mx2 = pool(e2, nbm, self.att2)
                z = z + self.mix2(torch.cat((z, pooled2, mx2), -1))
            if self.chain or self.config.get("sequence_radius"):
                z = self.block(z, mask)
            return z

        def codes(self, z):
            """The logits of each factor or level from the states, residue by residue."""
            if self.state_norm:
                z = (z - self.state_mean.to(z.dtype)) * torch.rsqrt(self.state_var + 1e-5).to(z.dtype)
            return self.head_logits(z)

        def standardize(self, z):
            """The states standardised by their own statistics over the rows of z [N, hidden], which the running
            statistics then follow (training)."""
            mean, var = z.mean(0), z.var(0, unbiased=False)
            with torch.no_grad():
                m = max(0.1, 1.0 / float(self.state_steps + 1))
                self.state_mean.lerp_(mean.detach(), m)
                self.state_var.lerp_(var.detach(), m)
                self.state_steps += 1
            return (z - mean) * torch.rsqrt(var + 1e-5)

        def head_logits(self, z):
            """The logits of each factor or level from the heads' input."""
            if self.structure != "residual":
                return [h(z) for h in self.heads]
            out, u = [], z
            for level, h in enumerate(self.heads):
                lg = h(u)
                out.append(lg)
                if level + 1 < len(self.heads):
                    u = u + self.cond[level](straight_through(lg, self.tau).to(u.dtype))
            return out
    return Encoder


def straight_through(logits, tau):
    """The one-hot of the argmax forward, the gradient of softmax(logits / tau) backward."""
    import torch
    p = torch.softmax(logits.float() / tau, -1)
    hard = torch.nn.functional.one_hot(p.argmax(-1), p.shape[-1]).to(p.dtype)
    return hard + p - p.detach()


def encode(model, X, M, bf16=False, amino=None):
    """The model's logits per factor or level for padded CA X with mask M: the features in float32, the network in
    bfloat16 with bf16."""
    import torch
    features = featurize(X, M, model.config.get("neighbours", K), index=model.needs_index)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=X.is_cuda and bf16):
        if not (model.needs_index or model.chain or model.amino is not None or model.config.get("sequence_radius")):
            return model(*features)
        return model(*features[:3], index=features[3] if model.needs_index else None, mask=M, amino=amino)


def build_model(config):
    return model_class()(hidden=config["hidden"], sizes=tuple(config["sizes"]), neighbours=config.get("neighbours", K),
                         structure=config.get("structure", "product"), letter_dim=config.get("letter_dim", 0),
                         chain=config.get("chain", False), spatial2=config.get("spatial2", False),
                         state_norm=config.get("state_norm", False), amino_dim=config.get("amino_dim", 0),
                         sequence_radius=config.get("sequence_radius", 0),
                         amino_mask_token=config.get("amino_mask_token", False),
                         trunk_residue_limit=config.get("trunk_residue_limit", 0))


def load_model(path, device="cuda"):
    import torch
    blob = torch.load(path, map_location=device, weights_only=False)
    m = build_model(blob["config"]).to(device)
    m.load_state_dict(blob["state"])
    m.eval()
    return m


ENGINE_TRACKS = 3                  # the letter scan's most tracks (cuscan)


def engine_reads(config) -> bool:
    """Whether the engine (culetters, the letter scan) reads this model: one to three independent factors of at
    most 255 letters (a byte with X) on the neighbour layer, optionally with the second spatial layer, any
    width."""
    sizes = config["sizes"]
    return (config.get("structure", "product") == "product" and 1 <= len(sizes) <= ENGINE_TRACKS
            and all(1 <= s <= 255 for s in sizes) and config.get("neighbours", K) <= K
            and not (config.get("chain") or config.get("sequence_radius") or config.get("amino_dim")))


def track_names(n):
    """The letter tracks' names: learned_a and learned_b for two factors (the engine's), learned_<i> otherwise."""
    return ("learned_a", "learned_b") if n == 2 else tuple(f"learned_{i}" for i in range(n))


def factor_names(n):
    """The engine's names of n factors' tracks: learned_a, learned_b, ..."""
    return tuple(f"learned_{chr(ord('a') + i)}" for i in range(n))


def legacy_native(config) -> bool:
    """Whether export_native writes the model as NLL1 / NLL2: two factors and no letter vectors on the neighbour
    layer alone (ll1n's form)."""
    return len(config["sizes"]) == 2 and not config.get("letter_dim") and not config.get("spatial2")


def model_blob(model_path) -> dict:
    import torch
    return torch.load(model_path, map_location="cpu", weights_only=False)


def track_matrices(blob) -> dict:
    """Each factor's scan matrix (int32, quarter bits) by its engine name (factor_names)"""
    sizes = blob["config"]["sizes"]
    F = len(sizes)
    if "matrices" in blob:
        return {name: np.asarray(blob["matrices"][old], np.int32) for name, old in zip(factor_names(F), track_names(F))}
    state = blob["state"]
    if "letters.0.weight" not in state:
        raise SystemExit("the model has neither matrices nor letter vectors: learned_letters.py matrices first")
    scale, bias = math.exp(float(state["scan_scale"])), float(state["scan_bias"])
    out = {}
    for f, name in enumerate(factor_names(F)):
        v = state[f"letters.{f}.weight"].double().numpy()
        v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12) / math.sqrt(F)
        out[name] = np.rint(4 / math.log(2) * (scale * v @ v.T + bias / F)).astype(np.int32)
    return out


def coarse_reads(model_path) -> bool:
    """Whether the coarse alignment reads the model's first factor by default"""
    blob = model_blob(model_path)
    return "matrices" in blob and blob["config"]["sizes"][0] <= 20


def coarse_kind(model_path) -> str:
    """The coarse alignment's letters a model gives by default: "tracks" (it carries them, coarse_of), "learned"
    (coarse_reads: its first factor in a database copy) or "3di"."""
    if coarse_of(model_blob(model_path)) is not None:
        return "tracks"
    return "learned" if coarse_reads(model_path) else "3di"


def encoder_macs(config, length=250) -> int:
    """Multiply-accumulates a residue at inference (chain attention at this chain length)."""
    h, k, sizes = config["hidden"], config.get("neighbours", K), config["sizes"]
    macs = (LOCAL_FEATURES + config.get("amino_dim", 0)) * h + h * h    # local
    macs += k * (NB_FEATURES * h + 2 * h * h) + k * h       # neighbour messages and their attention
    macs += 3 * h * 2 * h + 2 * h * h                       # mix
    if config.get("spatial2"):
        macs += k * (2 * h * h + h * h) + k * h + 3 * h * 2 * h + 2 * h * h
    if config.get("chain"):
        macs += 4 * h * h + 2 * length * h + 2 * h * 2 * h  # qkv, out, scores and values, feed-forward
    if radius := config.get("sequence_radius"):
        macs += 4 * h * h + 2 * min(length, 2*radius+1) * h + 2 * h * 2 * h
    macs += h * sum(sizes)                                  # heads
    return int(macs)


def batches_by_length(lengths, cells=CELLS, residues=RESIDUES):
    """Index groups whose padded distance matrices fit `cells` and padded residues `residues`, in length order."""
    order = np.argsort(lengths, kind="stable")
    group, out = [], []
    for i in order.tolist():
        L = int(lengths[i])
        if group and ((len(group) + 1) * L * L > cells or (len(group) + 1) * L > residues):
            out.append(group)
            group = []
        group.append(i)
    if group:
        out.append(group)
    return out


def trunk_chunk_residues(config):
    """Cap padding for offline wide trunks without changing the training batch."""
    if config.get("trunk_residue_limit"):
        return config["trunk_residue_limit"]
    if config.get("sequence_radius"):
        return 8192 if config["hidden"] >= 384 else 12288
    return RESIDUES


def pad(cas, idx, device):
    import torch
    L = max(len(cas[i]) for i in idx)
    X = np.zeros((len(idx), L, 3), np.float32)
    M = np.zeros((len(idx), L), bool)
    for r, i in enumerate(idx):
        X[r, :len(cas[i])] = cas[i]
        M[r, :len(cas[i])] = True
    return torch.as_tensor(X, device=device), torch.as_tensor(M, device=device)


def coarse_of(blob) -> dict | None:
    """The coarse alignment's tracks a model carries (the tracks path, engine.Session.coarse_tracks)"""
    mats = blob.get("coarse_matrices", {}).get("word")
    gaps = blob.get("coarse_gaps", {}).get("b")
    if mats is None or gaps is None:
        return None
    mats = [np.asarray(m, np.int16) for m in mats]
    if [m.shape[0] for m in mats] != list(blob["config"]["sizes"]):
        raise SystemExit("the coarse matrices are not the word head's factors' sizes")
    return {"sizes": [int(m.shape[0]) for m in mats], "matrices": mats, "bias": [0] * len(mats),
            "aa_factor": float(COARSE_UNIT), "gap_open": int(gaps["gap_open"]), "gap_extend": int(gaps["gap_extend"])}


def system_model(a) -> None:
    """The system's one model file"""
    import torch
    blob = model_blob(a.model)
    if coarse_of(blob) is None:
        raise SystemExit(f"{a.model}: no coarse_matrices word and coarse_gaps b")
    out = {k: v for k, v in blob.items() if k != "align_head"}
    out["coarse_matrices"] = {k: v for k, v in blob["coarse_matrices"].items() if k != "align"}
    out["coarse_matrices"]["stats"] = {"word": blob["coarse_matrices"]["stats"]["word"]}
    out["coarse_gaps"] = {"b": blob["coarse_gaps"]["b"]}
    out["source"] = str(a.model)
    torch.save(out, a.out)
    print("saved", a.out, json.dumps({k: v for k, v in coarse_of(out).items() if k != "matrices"}), flush=True)


def letters_flat(model, cas, device="cuda", bf16=True, amino=None):
    """Each factor's letters of every structure as one concatenated array per factor (uint8, int16 above 256
    letters), and the lengths; batched by length on the device."""
    import torch
    lens = np.array([len(c) for c in cas], np.int64)
    offs = np.r_[0, np.cumsum(lens)]
    out = [np.empty(int(offs[-1]), np.uint8 if s <= 256 else np.int16) for s in model.config["sizes"]]
    torch_type = [torch.uint8 if s <= 256 else torch.int16 for s in model.config["sizes"]]
    with torch.no_grad():
        for idx in batches_by_length(lens, residues=trunk_chunk_residues(model.config)):
            idx = np.asarray(idx)
            lg_ = lens[idx]
            L = int(lg_.max())
            flat = torch.as_tensor(np.concatenate([cas[i] for i in idx]), device=device)
            row = torch.repeat_interleave(torch.arange(len(idx), device=device), torch.as_tensor(lg_, device=device))
            col = torch.arange(len(flat), device=device) - torch.repeat_interleave(
                torch.as_tensor(np.r_[0, np.cumsum(lg_)[:-1]], device=device), torch.as_tensor(lg_, device=device))
            X = torch.zeros((len(idx), L, 3), device=device, dtype=flat.dtype)
            M = torch.zeros((len(idx), L), device=device, dtype=torch.bool)
            X[row, col] = flat
            M[row, col] = True
            # the features in float32, as trained; the network in bfloat16 unless bf16=False
            aa = pad_amino(amino, idx, L, device) if amino is not None else None
            logits = encode(model, X, M, bf16, amino=aa)
            # scatter the group's residues to each structure's place in the output
            where = np.repeat(offs[idx] - np.r_[0, np.cumsum(lg_)[:-1]], lg_) + np.arange(int(lg_.sum()))
            for t, lg in enumerate(logits):
                out[t][where] = lg.argmax(-1).to(torch_type[t])[M].cpu().numpy()
    return out, lens


def letters(model, cas, device="cuda", amino=None):
    """Each factor's letters of every structure (one list of arrays per factor)."""
    flat, lens = letters_flat(model, cas, device, amino=amino)
    cut = np.cumsum(lens)[:-1]
    return [np.split(f, cut) for f in flat]


def db_letters(prefix, model_path, device="cuda", part=50000, stats=None, library=None, wanted=None,
               vectors=None) -> dict:
    """Every entry's letters of each factor; with vectors (the engine's library, and the model's vector head), also
    every entry's segments (segment_index.split_arrays, as the segment index cuts them) and their vectors from the same
    pass of the encoder: out["segments"] = entry (its place in out's order), start, end and the vectors' file
    (vectors["spill"], fp16, removed by the caller)."""

    from itertools import islice

    from algorithms.sgseek.index import alphabet_eval as ae
    import torch

    from algorithms.prefetch import prefetched
    config = torch.load(model_path, map_location="cpu", weights_only=False)["config"]
    if not engine_reads(config):
        raise SystemExit(f"{model_path}: the engine reads one to {ENGINE_TRACKS} independent factors of at most 255 "
                         "letters without chain attention")
    if library:
        import tempfile
        model_bin = Path(tempfile.mkdtemp()) / "learned_model.bin"
        export_native(model_path, model_bin)
    else:
        model = load_model(model_path, device)
    keys, names, per, lengths = [], [], tuple([] for _ in config["sizes"]), []
    clock = {"read_work": 0.0, "read_wait": 0.0, "letters": 0.0}
    if vectors:
        if not library:
            raise ValueError("the letters and the vectors from one pass: the engine's encoder (library)")
        from algorithms.sgseek import segment_index as si
        head_bin = Path(model_bin).with_name("vector_head.bin")
        export_vector_head(model_path, head_bin)
        size = int(vector_head_of(model_blob(model_path))["config"]["out"])
        seg_entry, seg_start, seg_end = [], [], []
        spilled = si.SpilledRows(vectors["spill"])
        clock["split"] = 0.0
    began = time.perf_counter()

    def chunks():
        source = iter(ae.read_structures(prefix, wanted, fast=True))
        while True:
            t = time.perf_counter()
            buf = list(islice(source, part))
            if not buf:
                clock["read_work"] += time.perf_counter() - t
                return
            # the part's CA as float32, concatenated here for the engine's encoder
            cas = [np.asarray(ca, np.float32) for _k, _n, ca, _s in buf]
            flat = np.concatenate(cas) if library and cas else None
            clock["read_work"] += time.perf_counter() - t
            yield buf, cas, flat
    # read the next part on a thread while the device letters this one
    source = prefetched(chunks())
    while True:
        t = time.perf_counter()
        item = next(source, None)
        clock["read_wait"] += time.perf_counter() - t
        if item is None:
            break
        buf, cas, flat = item
        if vectors:
            # the part's segments as the segment index cuts them: the chains by length in batches, each chain's whole
            # chain first, then each level's halves; listed by chain, each chain's in that order
            t = time.perf_counter()
            by_len = np.argsort([len(c) for c in cas], kind="stable")
            sorted_cas = [cas[i] for i in by_len]
            cut = []
            for i, j in si.batches([len(a) for a in sorted_cas], lambda n: n * n, si.SPLIT_CELLS):
                c, s0, e0 = si.split_arrays(sorted_cas[i:j], vectors["min_domain"], vectors["max_depth"],
                                            fused_contacts=True)
                cut.append((by_len[c + i], s0, e0))
            chain, start, end = (np.concatenate(x) for x in zip(*cut))
            o = np.argsort(chain, kind="stable")
            chain, start, end = chain[o], start[o], end[o]
            torch.cuda.synchronize()
            clock["split"] += time.perf_counter() - t
        t = time.perf_counter()
        if vectors:
            tracks, part_lens, v = native_encode(library, model_bin, head_bin, cas, chain, start, end, size, flat)
            spilled.append(v.astype(np.float16))
            seg_entry.append(chain + len(keys))
            seg_start.append(start)
            seg_end.append(end)
        else:
            tracks, part_lens = native_letters(library, model_bin, cas, flat) if library else \
                letters_flat(model, cas, device)
        torch.cuda.synchronize()
        clock["letters"] += time.perf_counter() - t
        for store, track in zip(per, tracks):
            store.append(track)
        lengths.append(part_lens)
        keys.extend(k for k, _n, _c, _s in buf)
        names.extend(n for _k, n, _c, _s in buf)
    out = {"keys": np.array(keys), "names": np.array(names)}
    if vectors:
        out["segments"] = {"entry": np.concatenate(seg_entry), "start": np.concatenate(seg_start),
                           "end": np.concatenate(seg_end), "vectors": spilled.rows(), "spill": spilled}
    for name, arrays in zip(factor_names(len(per)), per):
        out[f"{name}_len"] = np.concatenate(lengths) if lengths else np.zeros(0, np.int64)
        out[f"{name}_tok"] = np.concatenate(arrays) if arrays else np.zeros(0, np.uint8)
    if tuple(config["sizes"]) != SIZES:
        out["learned_sizes"] = np.array(config["sizes"], np.int64)
    if not legacy_native(config) and len(per) > 1:
        # words of factor letters, ending anywhere in a residue's code (metrics' rule; scan_mates.word_tokens_flat)
        out["learned_partial"] = np.array(True)
    clock["wall"] = time.perf_counter() - began
    if stats is not None:
        stats.update({k: round(v, 3) for k, v in clock.items()}, entries=len(keys), model=str(model_path))
    print(f"-- learned letters: {len(keys)} entries, " + ", ".join(f"{k} {v:.1f} s" for k, v in clock.items()), flush=True)
    return out


def query_letters(query_db, model_path, out_dir, device="cuda") -> dict:
    """The queries' learned letters for the letter scan (sgseek --letter-scan-query-letters), saved as .npy files
    in out_dir; returns the count and the time."""
    import torch
    t = time.perf_counter()
    letters_of = db_letters(query_db, model_path, device)
    torch.cuda.empty_cache()   # free torch's cache before the search sizes its device memory
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "keys.npy", np.asarray(letters_of["keys"], np.int64))
    for name in factor_names(sum(k.endswith("_tok") for k in letters_of)):
        np.save(out / f"{name}_tok.npy", letters_of[f"{name}_tok"])
        np.save(out / f"{name}_len.npy", letters_of[f"{name}_len"])
    return {"queries": len(letters_of["keys"]), "seconds": round(time.perf_counter() - t, 3)}


NATIVE_LAYERS = ("local.0", "local.2", "nb.0", "nb.2", "nb.4", "att", "mix.0", "mix.2")   # then the heads
SPATIAL2_LAYERS = ("nb2.0", "nb2.2", "att2", "mix2.0", "mix2.2")   # the second spatial layer, before the heads


def export_native(model_path, out_path) -> None:
    """Writes the encoder's weights in culetters' format (LetterWeights::Read)"""
    blob = model_blob(model_path)
    state, config = blob["state"], blob["config"]
    if not engine_reads(config):
        raise SystemExit(f"{model_path}: the engine reads one to {ENGINE_TRACKS} independent factors of at most 255 "
                         "letters on the neighbour layer and the second spatial layer")
    neighbours, sizes, dim = config.get("neighbours", K), config["sizes"], config.get("letter_dim", 0)
    spatial2 = bool(config.get("spatial2"))
    with open(out_path, "wb") as f:
        if legacy_native(config):
            f.write(b"NLL1" if neighbours == K else b"NLL2")
            f.write(np.array([config["hidden"], *sizes], np.int32).tobytes())
            if neighbours != K:
                f.write(np.array([neighbours], np.int32).tobytes())
        elif spatial2:
            f.write(b"NLL4")
            f.write(np.array([config["hidden"], len(sizes), 0, neighbours, dim, 1, *sizes], np.int32).tobytes())
        else:
            f.write(b"NLL3")
            f.write(np.array([config["hidden"], len(sizes), 0, neighbours, dim, *sizes], np.int32).tobytes())
        for name in NATIVE_LAYERS + (SPATIAL2_LAYERS if spatial2 else ()) + tuple(f"heads.{i}" for i in range(len(sizes))):
            w, b = layer_weights(state, config, name)
            f.write(np.array(w.shape, np.int32).tobytes())
            f.write(np.ascontiguousarray(w, np.float32).tobytes())
            f.write(b.astype(np.float32).tobytes())
        if not legacy_native(config) and dim:
            for i in range(len(sizes)):
                f.write(np.ascontiguousarray(state[f"letters.{i}.weight"].float().numpy(), np.float32).tobytes())
            f.write(np.array([float(state["scan_scale"]), float(state["scan_bias"])], np.float32).tobytes())


def layer_weights(state, config, name):
    """A linear layer's weight and bias (float64); a head of a state_norm model with the running standardisation of
    its input folded in, so that it reads the raw states."""
    w, b = state[f"{name}.weight"].double().numpy(), state[f"{name}.bias"].double().numpy()
    if config.get("state_norm") and name.startswith("heads."):
        w = w / np.sqrt(state["state_var"].double().numpy() + 1e-5)[None, :]
        b = b - w @ state["state_mean"].double().numpy()
    return w, b


def native_factors(model_bin) -> int:
    """The factors (letter tracks) an export_native file's encoder writes."""
    with open(model_bin, "rb") as f:
        head = f.read(12)
    if head[:4] in (b"NLL1", b"NLL2"):
        return 2
    if head[:4] not in (b"NLL3", b"NLL4"):
        raise ValueError(f"{model_bin} is not a learned-letters weights file")
    return int(np.frombuffer(head[8:12], np.int32)[0])


def native_letters(library, model_bin, cas, flat=None) -> tuple[list[np.ndarray], np.ndarray]:
    """letters_flat's output by the engine's encoder (sgseek_learned_letters, float32), the one the search
    letters its queries with."""
    import ctypes
    lib = ctypes.CDLL(str(library))
    call = lib.sgseek_learned_letters
    call.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_int]
    call.restype = ctypes.c_int
    lens = np.array([len(c) for c in cas], np.int64)
    offs = np.ascontiguousarray(np.r_[0, np.cumsum(lens)], np.int64)
    # the structures' CA concatenated, unless the caller passes it
    if flat is None:
        flat = np.concatenate(cas) if cas else np.zeros((0, 3))
    flat = np.ascontiguousarray(flat, np.float32)
    F = native_factors(model_bin)
    out = np.empty((F, max(int(offs[-1]), 1)), np.uint8)   # factor f's letters in row f
    if call(str(model_bin).encode(), flat.ctypes.data, offs.ctypes.data, len(cas), out.ctypes.data, F) != 0:
        lib.sgseek_error.restype = ctypes.c_char_p
        lib.sgseek_error.argtypes = [ctypes.c_void_p]
        raise RuntimeError(f"sgseek_learned_letters: {lib.sgseek_error(None).decode(errors='replace')}")
    return [out[f, :int(offs[-1])] for f in range(F)], lens


VECTOR_LAYERS = ("pre.0", "pre.2", "att", "proj")   # the vector head's layers (the pooling head of train/vector_head.py)


def vector_head_of(blob) -> dict | None:
    """The vector head a model file carries (vector-head: train/vector_head.py's pooling head on its trunk), or None."""
    return blob.get("vector_head")


def carries_vector_head(model_path) -> bool:
    """Whether a model file carries its vector head (the segment index's vectors then, in place of Progres)."""
    return vector_head_of(model_blob(model_path)) is not None


def export_vector_head(model_path, out_path) -> None:
    """Writes a model's vector head in culetters' format (VectorHeadWeights::Read)"""
    blob = model_blob(model_path)
    head = vector_head_of(blob)
    if head is None:
        raise SystemExit(f"{model_path} has no vector head (learned_letters.py vector-head)")
    config, state = head["config"], head["state"]
    if config["hidden"] != blob["config"]["hidden"] or not blob["config"].get("state_norm"):
        raise SystemExit(f"{model_path}: the vector head reads the trunk's standardised states of width {config['hidden']}")
    with open(out_path, "wb") as f:
        f.write(b"NVH1")
        f.write(np.array([config["hidden"], config["width"], config["heads"], config["out"]], np.int32).tobytes())
        for name in VECTOR_LAYERS:
            w, b = state[f"{name}.weight"].double().numpy(), state[f"{name}.bias"].double().numpy()
            if name == "pre.0":
                w = w / np.sqrt(blob["state"]["state_var"].double().numpy() + 1e-5)[None, :]
                b = b - w @ blob["state"]["state_mean"].double().numpy()
            f.write(np.array(w.shape, np.int32).tobytes())
            f.write(np.ascontiguousarray(w, np.float32).tobytes())
            f.write(b.astype(np.float32).tobytes())


def native_vectors(library, model_bin, head_bin, cas, owner, start, end, size, flat=None) -> np.ndarray:
    """The vector head's unit vectors [sets][size] (float32) by the engine (sgseek_segment_vectors): set k the
    residues start[k] .. end[k] - 1 of cas[owner[k]], pooled from the trunk's states of the whole chain."""
    import ctypes
    lib = ctypes.CDLL(str(library))
    call = lib.sgseek_segment_vectors
    call.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong,
                     ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_int]
    call.restype = ctypes.c_int
    lens = np.array([len(c) for c in cas], np.int64)
    offs = np.ascontiguousarray(np.r_[0, np.cumsum(lens)], np.int64)
    if flat is None:
        flat = np.concatenate(cas) if cas else np.zeros((0, 3))
    flat = np.ascontiguousarray(flat, np.float32)
    owner, start, end = (np.ascontiguousarray(x, np.int64) for x in (owner, start, end))
    out = np.empty((len(owner), size), np.float32)
    if call(str(model_bin).encode(), str(head_bin).encode(), flat.ctypes.data, offs.ctypes.data, len(cas),
            owner.ctypes.data, start.ctypes.data, end.ctypes.data, len(owner), out.ctypes.data, size) != 0:
        lib.sgseek_error.restype = ctypes.c_char_p
        lib.sgseek_error.argtypes = [ctypes.c_void_p]
        raise RuntimeError(f"sgseek_segment_vectors: {lib.sgseek_error(None).decode(errors='replace')}")
    return out


def native_encode(library, model_bin, head_bin, cas, owner, start, end, size, flat=None
                  ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """native_letters' letters and native_vectors' vectors from one pass of the engine's encoder (sgseek_encode)."""
    import ctypes
    lib = ctypes.CDLL(str(library))
    call = lib.sgseek_encode
    call.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong,
                     ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong,
                     ctypes.c_void_p, ctypes.c_int]
    call.restype = ctypes.c_int
    lens = np.array([len(c) for c in cas], np.int64)
    offs = np.ascontiguousarray(np.r_[0, np.cumsum(lens)], np.int64)
    if flat is None:
        flat = np.concatenate(cas) if cas else np.zeros((0, 3))
    flat = np.ascontiguousarray(flat, np.float32)
    F = native_factors(model_bin)
    letters = np.empty((F, max(int(offs[-1]), 1)), np.uint8)
    owner, start, end = (np.ascontiguousarray(x, np.int64) for x in (owner, start, end))
    vectors = np.empty((len(owner), size), np.float32)
    if call(str(model_bin).encode(), str(head_bin).encode(), flat.ctypes.data, offs.ctypes.data, len(cas),
            letters.ctypes.data, F, owner.ctypes.data, start.ctypes.data, end.ctypes.data, len(owner),
            vectors.ctypes.data, size) != 0:
        lib.sgseek_error.restype = ctypes.c_char_p
        lib.sgseek_error.argtypes = [ctypes.c_void_p]
        raise RuntimeError(f"sgseek_encode: {lib.sgseek_error(None).decode(errors='replace')}")
    return [letters[f, :int(offs[-1])] for f in range(F)], lens, vectors


def add_vector_head(a) -> None:
    """--model with the vector head --head (train/vector_head.py train on that model's trunk) added as vector_head;
    the rest of the file's contents unchanged, checked tensor by tensor."""
    import hashlib

    import torch
    blob = model_blob(a.model)
    head = torch.load(a.head, map_location="cpu", weights_only=False)
    trunk_md5 = hashlib.md5(Path(a.model).read_bytes()).hexdigest()
    if head.get("trunk_md5") != trunk_md5:
        raise SystemExit(f"{a.head} was trained on the trunk of md5 {head.get('trunk_md5')}, {a.model} is {trunk_md5}")
    if vector_head_of(blob) is not None:
        raise SystemExit(f"{a.model} already has a vector head")
    out = dict(blob)
    out["vector_head"] = {"config": head["config"], "state": {k: v.detach().cpu() for k, v in head["state"].items()},
                          "trunk_md5": trunk_md5, "source": str(a.head)}
    torch.save(out, a.out)
    again = model_blob(a.out)

    def same(x, y):
        if isinstance(x, torch.Tensor):
            return isinstance(y, torch.Tensor) and x.dtype == y.dtype and torch.equal(x, y)
        if isinstance(x, dict):
            return isinstance(y, dict) and x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
        if isinstance(x, (list, tuple)):
            return type(x) is type(y) and len(x) == len(y) and all(same(u, v) for u, v in zip(x, y))
        if isinstance(x, np.ndarray):
            return isinstance(y, np.ndarray) and x.dtype == y.dtype and np.array_equal(x, y)
        return x == y
    if set(again) != set(blob) | {"vector_head"} or not all(same(blob[k], again[k]) for k in blob):
        raise SystemExit(f"{a.out}: the model's other contents changed")
    print("saved", a.out, json.dumps(head["config"]), "trunk md5", trunk_md5, flush=True)


# Device memory (MB) torch's context keeps beside the search after lettering the queries (sgseek --device-spare)
QUERY_DEVICE_MB = 768


def write_matrices(model_path, directory) -> None:
    """Writes the model's substitution matrices (<track>_matrix.npy, track_matrices) for the letter scan and its
    encoder (learned_model.bin) for the engine into directory."""
    export_native(model_path, Path(directory) / "learned_model.bin")
    for name, m in track_matrices(model_blob(model_path)).items():
        np.save(Path(directory) / f"{name}_matrix.npy", m)


def matrices(a) -> None:
    """Each track's substitution matrix, round(4 log2 odds) of aligned residue pairs in --pair-file's first --pairs
    rows against the letters' background, written into the model file."""
    import torch
    data = Path(a.data)
    rows = read_pairs(data / a.pair_file, a.pairs)
    wanted = {r["query"] for r in rows} | {r["target"] for r in rows}
    cas, _ss = structures(str(data / "pool-clean"), wanted)
    conv = tuple(json.loads((data / "convention.json").read_text()).values())
    names = sorted(cas)
    index = {n: i for i, n in enumerate(names)}
    tracks = letters(load_model(a.model), [cas[n] for n in names])
    blob = torch.load(a.model, map_location="cpu", weights_only=False)
    blob["matrices"] = {}
    for t_index, (track, size) in enumerate(zip(tracks, blob["config"]["sizes"])):
        freq = np.bincount(np.concatenate(track), minlength=size).astype(float) + 1
        freq /= freq.sum()
        joint = np.ones((size, size))
        for r in rows:
            c = correspondences(r, cas, conv)
            if c is None:
                continue
            p, d = c
            keep = runs_of(p, d <= 4.0)
            x, y = track[index[r["query"]]][p[keep, 0]], track[index[r["target"]]][p[keep, 1]]
            np.add.at(joint, (x, y), 1)
            np.add.at(joint, (y, x), 1)
        joint /= joint.sum()
        m = np.rint(4 * np.log2(joint / np.outer(freq, freq))).astype(np.int32)
        name = track_names(len(tracks))[t_index]
        blob["matrices"][name] = m
        print(name, "expected score (bits)", round(float((np.outer(freq, freq) * m).sum()) / 4, 3),
              "relative entropy (bits)", round(float((joint * np.log2(joint / np.outer(freq, freq))).sum()), 3), flush=True)
    torch.save(blob, a.model)


# pairs
CIGAR = re.compile(r"(\d+)([MID])")


def correspondences(row, cas, convention):
    """A pairs.tsv row's aligned residue pairs (0-based) and their distances after the superposition, or None.
    convention: (insertions consume the query, the transform moves the query)."""
    q, t = row["query"], row["target"]
    if q not in cas or t not in cas:
        return None
    qi, ti = row["qstart"] - 1, row["tstart"] - 1
    ins_query, move_query = convention
    qs, ts = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
    for n, op in CIGAR.findall(row["cigar"]):
        n = int(n)
        if op == "M":
            qs.append(np.arange(qi, qi + n))
            ts.append(np.arange(ti, ti + n))
            qi += n
            ti += n
        elif (op == "I") == ins_query:
            qi += n
        else:
            ti += n
    p = np.stack((np.concatenate(qs), np.concatenate(ts)), 1)
    if not len(p):
        return None
    A, B = cas[q], cas[t]
    ok = (p[:, 0] < len(A)) & (p[:, 1] < len(B))
    p = p[ok]
    u = np.array(row["u"], float).reshape(3, 3)
    tr = np.array(row["t"], float)
    if move_query:
        d = np.linalg.norm(A[p[:, 0]] @ u.T + tr - B[p[:, 1]], axis=1)
    else:
        d = np.linalg.norm(B[p[:, 1]] @ u.T + tr - A[p[:, 0]], axis=1)
    return p, d


def aligned_pairs(pairs, idx, cas, convention):
    """correspondences of a PairTable's rows idx at once: the rows of idx whose structures are in cas, and for each
    of their aligned pairs the row's position among them, the residue pair [n, 2] and its distance."""
    c = pairs.cols
    idx = np.asarray(idx, np.int64)
    idx = idx[[q in cas and t in cas for q, t in zip(c["query"][idx], c["target"][idx])]] if len(idx) else idx
    ins_query, move_query = convention
    ops = [CIGAR.findall(s) for s in c["cigar"][idx]]
    nops = np.array([len(o) for o in ops], np.int64)
    flat = [x for o in ops for x in o]
    n = np.array([int(x[0]) for x in flat], np.int64)
    kind = np.array([x[1] for x in flat], "U1")
    orow = np.repeat(np.arange(len(idx)), nops)
    match = kind == "M"
    adv_q = np.where(match | ((kind == "I") == ins_query), n, 0)
    adv_t = np.where(match | ((kind == "I") != ins_query), n, 0)
    first = np.r_[0, np.cumsum(nops)[:-1]]

    def before(adv, start):   # each op's position: the row's start plus the row's earlier advances
        cum = np.cumsum(adv) - adv
        return start[orow] - 1 + cum - cum[np.minimum(first, len(adv) - 1)][orow] if len(adv) else adv
    q0, t0 = before(adv_q, c["qstart"][idx]), before(adv_t, c["tstart"][idx])
    m_n = n[match]
    within = np.arange(int(m_n.sum())) - np.repeat(np.cumsum(m_n) - m_n, m_n)
    row = np.repeat(orow[match], m_n)
    p = np.stack((np.repeat(q0[match], m_n) + within, np.repeat(t0[match], m_n) + within), 1)
    # coordinates gathered from one concatenation of the rows' structures
    names = sorted(set(c["query"][idx]) | set(c["target"][idx]))
    where = {s: i for i, s in enumerate(names)}
    lens = np.array([len(cas[s]) for s in names], np.int64)
    offs = np.r_[0, np.cumsum(lens)[:-1]]
    xyz = np.concatenate([cas[s] for s in names]) if names else np.zeros((0, 3), np.float32)
    qid = np.array([where[s] for s in c["query"][idx]], np.int64)[row]
    tid = np.array([where[s] for s in c["target"][idx]], np.int64)[row]
    ok = (p[:, 0] < lens[qid]) & (p[:, 1] < lens[tid])
    p, row, qid, tid = p[ok], row[ok], qid[ok], tid[ok]
    A, B = xyz[offs[qid] + p[:, 0]].astype(np.float64), xyz[offs[tid] + p[:, 1]].astype(np.float64)
    u, tr = c["u"][idx].reshape(-1, 3, 3)[row], c["t"][idx][row]
    moved, fixed = (A, B) if move_query else (B, A)
    d = np.linalg.norm(np.einsum("nij,nj->ni", u, moved) + tr - fixed, axis=1)
    return idx, row, p, d


def runs_of(p, close, minimum=3, row=None):
    """The pairs in runs of at least `minimum` close pairs whose residues advance by one on both sides (and, with
    row, of one row)."""
    n = len(p)
    if not n:
        return np.zeros(0, bool)
    cont = close[1:] & close[:-1] & (p[1:, 0] == p[:-1, 0] + 1) & (p[1:, 1] == p[:-1, 1] + 1)
    if row is not None:
        cont &= row[1:] == row[:-1]
    edges = np.concatenate(([0], np.flatnonzero(~cont) + 1, [n]))
    length = np.diff(edges)
    return np.repeat(length >= minimum, length) & close


def read_pairs(path, limit=None, min_length=MIN_LENGTH):
    cols = ["query", "target", "qstart", "qend", "qlen", "tstart", "tend", "tlen", "cigar", "alntmscore", "qtmscore", "ttmscore", "fident", "evalue", "u", "t"]
    rows = []
    with open(path) as f:
        for line in f:
            r = dict(zip(cols, line.rstrip("\n").split("\t")))
            for c in ("qstart", "qend", "qlen", "tstart", "tend", "tlen"):
                r[c] = int(r[c])
            for c in ("alntmscore", "qtmscore", "ttmscore", "fident"):
                r[c] = float(r[c])
            r["u"] = [float(x) for x in r["u"].split(",")]
            r["t"] = [float(x) for x in r["t"].split(",")]
            if min(r["qlen"], r["tlen"]) < min_length:
                continue
            rows.append(r)
            if limit and len(rows) >= limit:
                break
    return rows


PAIR_COLUMNS = ("query", "target", "qstart", "qend", "qlen", "tstart", "tend", "tlen", "cigar", "alntmscore",
                "qtmscore", "ttmscore", "fident", "evalue", "u", "t")


class PairTable:
    """A pair table's columns as arrays, rows with a chain shorter than min_length dropped; row(i) is read_pairs'
    dict of row i."""

    def __init__(self, paths, min_length=MIN_LENGTH, limit=None):
        parts = []
        for path in paths:
            if limit:   # the first rows only, read line by line
                with open(path) as f:
                    for line in f:
                        x = line.rstrip("\n").split("\t")
                        if min(int(x[4]), int(x[7])) >= min_length:
                            parts.append(x)
                        if len(parts) >= limit:
                            break
                continue
            with open(path, "rb") as f:
                data = f.read()
            lines = data.split(b"\n")
            if lines and not lines[-1]:
                lines.pop()
            # the chain lengths read from the bytes, so that only the rows kept are split
            raw = np.frombuffer(data, np.uint8)
            tabs = np.flatnonzero(raw == 9)
            assert len(tabs) == (len(PAIR_COLUMNS) - 1) * len(lines), f"{path}: not {len(PAIR_COLUMNS)} columns a row"
            tabs = tabs.reshape(len(lines), -1)
            qlen, tlen = (self._integers(raw, tabs[:, c - 1] + 1, tabs[:, c]) for c in (4, 7))
            parts += [lines[i].decode().split("\t") for i in np.flatnonzero(np.minimum(qlen, tlen) >= min_length)]
        cols = dict(zip(PAIR_COLUMNS, zip(*parts))) if parts else {c: () for c in PAIR_COLUMNS}
        del parts
        self.cols = {c: np.array(cols[c], np.int64) for c in ("qstart", "qend", "qlen", "tstart", "tend", "tlen")}
        for c in ("alntmscore", "qtmscore", "ttmscore", "fident"):
            self.cols[c] = np.array(cols[c], np.float64)
        for c, width in (("u", 9), ("t", 3)):
            self.cols[c] = np.array(",".join(cols[c]).split(",") if cols[c] else [], np.float64).reshape(-1, width)
        for c in ("query", "target", "cigar", "evalue"):
            self.cols[c] = np.array(cols[c], object)

    @staticmethod
    def _integers(raw, lo, hi):
        """The non-negative decimal integers in raw[lo:hi], row by row."""
        width = hi - lo
        at = np.arange(int(width.max()))
        inside = at < width[:, None]
        digits = raw[np.minimum(lo[:, None] + at, len(raw) - 1)].astype(np.int64) - 48
        return (np.where(inside, digits, 0) * 10 ** np.where(inside, width[:, None] - 1 - at, 0)).sum(1)

    def __len__(self):
        return len(self.cols["qlen"])

    def row(self, i):
        r = {c: v[i] for c, v in self.cols.items()}
        for c in ("qstart", "qend", "qlen", "tstart", "tend", "tlen"):
            r[c] = int(r[c])
        for c in ("alntmscore", "qtmscore", "ttmscore", "fident"):
            r[c] = float(r[c])
        r["u"], r["t"] = r["u"].tolist(), r["t"].tolist()
        return r


def structures(prefix, wanted):
    from algorithms.sgseek.index import alphabet_eval as ae
    cas, ss = {}, {}
    for _k, name, ca, s in ae.read_structures(prefix, wanted=wanted, fast=True):
        cas[name] = np.asarray(ca, np.float32)
        ss[name] = s
    return cas, ss


def amino_codes(letters):
    """Map residue bytes to the 20 standard amino acids plus one unknown code."""
    table = np.full(256, 20, dtype=np.uint8)
    for i, letter in enumerate("ACDEFGHIKLMNPQRSTVWY"):
        table[ord(letter)] = table[ord(letter.lower())] = i
    return table[np.frombuffer(letters, dtype=np.uint8)]


def masked_amino(codes, mode, rng=None):
    """Return new codes; sample once per valid chain or residue, outside recomputation."""
    if mode == "none":
        return codes
    if mode == "all":
        return [np.full(len(chain), AA_MASK, np.uint8) for chain in codes]
    if mode == "chain":
        return [np.full(len(chain), AA_MASK, np.uint8) if masked else chain
                for chain, masked in zip(codes, rng.random(len(codes)) < .5)]
    if mode == "residue":
        return [np.where(rng.random(len(chain)) < .5, AA_MASK, chain).astype(np.uint8) for chain in codes]
    raise ValueError(mode)


def amino_mask_counts(codes):
    lengths = np.fromiter((len(c) for c in codes),np.int64,count=len(codes))
    masked = np.fromiter((np.count_nonzero(c == AA_MASK) for c in codes),np.int64,count=len(codes))
    return dict(residues=int(lengths.sum()),masked_residues=int(masked.sum()),chains=len(codes),
                fully_masked_chains=int(np.count_nonzero(masked == lengths)))


def structure_amino(prefix, cas):
    """Foldseek AA records aligned with the same residue coordinates, keyed by structure name."""
    from algorithms.sgseek.index.alphabet_eval import read_lookup
    from algorithms.sgseek.sequence_bypass import read_sequences

    names = read_lookup(str(prefix) + ".lookup")
    keys, offsets, flat = read_sequences(str(prefix))
    out = {}
    for key, a, b in zip(keys, offsets[:-1], offsets[1:]):
        n = names[int(key)]
        if n in cas:
            if len(cas[n]) != b-a:
                raise ValueError(f"Amino-acid and Cα lengths differ for {n}")
            out[n] = amino_codes(flat[a:b])
    if out.keys() != cas.keys():
        raise ValueError("Amino-acid records do not cover the requested coordinates")
    return out


def pad_amino(codes, idx, length, device):
    import torch
    data = np.full((len(idx), length), 20, dtype=np.int64)
    for row, i in enumerate(idx):
        data[row, :len(codes[i])] = codes[i]
    return torch.as_tensor(data, device=device)


def pick_convention(rows, cas):
    """The CIGAR / superposition convention under which the aligned residues lie closest (median distance)."""
    best = None
    for conv in ((True, True), (False, True), (True, False), (False, False)):
        ds = [np.median(c[1]) for r in rows[:300] if (c := correspondences(r, cas, conv)) is not None and len(c[1])]
        med = float(np.median(ds)) if ds else float("inf")
        print(f"convention insertion-in-query={conv[0]} move-query={conv[1]}: median distance {med:.2f} A", flush=True)
        if best is None or med < best[0]:
            best = (med, conv)
    return best[1]


def positive_arrays(pairs, idx, cas, convention, names):
    """Flat positives of a PairTable's rows idx: query structure index, target structure index, residue indices,
    weight (remote band heavier)."""
    idx, row, p, d = aligned_pairs(pairs, idx, cas, convention)
    c = pairs.cols
    tm = np.minimum(c["qtmscore"][idx], c["ttmscore"][idx])
    keep = runs_of(p, d <= 4.0, row=row) & (tm >= BANDS[0][0])[row]
    row, p = row[keep], p[keep]
    w = np.where(tm < 0.6, 1.0, np.where(tm < 0.8, 0.5, 0.2)) * np.where(c["fident"][idx] > 0.6, 0.25, 1.0)
    count = np.maximum(np.bincount(row, minlength=len(idx)), 1).astype(np.float64)
    return {"qs": np.array([names[q] for q in c["query"][idx]], np.int64)[row],
            "ts": np.array([names[t] for t in c["target"][idx]], np.int64)[row],
            "qi": p[:, 0], "tj": p[:, 1], "w": (w / count ** 0.5)[row]}


def rows_by_query(pairs, perm, cas, resample):
    """Each query's rows of the pair table in the order perm puts them, the queries in order of their first row
    there"""
    q = pairs.cols["query"][perm]
    names, code = np.unique(q, return_inverse=True)
    first = np.full(len(names), len(perm))
    np.minimum.at(first, code, np.arange(len(perm)))
    keep = np.ones(len(perm), bool)
    if resample:
        tm = np.minimum(pairs.cols["qtmscore"], pairs.cols["ttmscore"])[perm]
        present = np.array([n in cas for n in names])
        keep = (tm >= BANDS[0][0]) & present[code] & np.array([t in cas for t in pairs.cols["target"][perm]], bool)
    at = np.flatnonzero(keep)
    o = at[np.argsort(code[at], kind="stable")]
    cut = np.searchsorted(code[o], np.arange(len(names) + 1))
    return {names[c]: perm[o[cut[c]:cut[c + 1]]] for c in np.argsort(first) if cut[c + 1] > cut[c]}


# train
class Codes:
    """A step's codes from its residues' states z [N, hidden] at temperature tau: every residue's hard code, and
    the soft terms (agreements of row pairs, the marginals)."""

    def __init__(self, model, z, tau):
        import torch
        self.model, self.tau = model, tau
        # state_norm: the step's residues standardised by their own statistics
        self.z = z = model.standardize(z) if model.state_norm else z
        self.logits = model.head_logits
        self.chunk = max(256, int(PROB_CELLS // sum(model.config["sizes"])))
        self.P = self.soft(z) if len(z) <= self.chunk else None
        with torch.no_grad():   # the argmax of the probabilities, whose ties pick the first letter
            parts = ([self.P] if self.P is not None else
                     [self.soft(z[i:i + self.chunk]) for i in range(0, len(z), self.chunk)])
            self.hard = [torch.cat([part[level].argmax(-1) for part in parts]) for level in range(len(parts[0]))]
        self._marginals = None

    def soft(self, z):
        import torch
        return [torch.softmax(lg.float() / self.tau, -1) for lg in self.logits(z)]

    def probs(self, rows):
        """Each level's soft codes [len(rows), K] at rows."""
        return [p[rows] for p in self.P] if self.P is not None else self.soft(self.z[rows])

    def agreement(self, x, y, levels):
        """The product over levels of <p_x, p_y>, for each row pair."""
        import torch
        from torch.utils.checkpoint import checkpoint

        def part(zx, zy):
            px, py = self.soft(zx), self.soft(zy)
            out = (px[levels[0]] * py[levels[0]]).sum(-1)
            for level in levels[1:]:
                out = out * (px[level] * py[level]).sum(-1)
            return out
        if self.P is not None:
            out = (self.P[levels[0]][x] * self.P[levels[0]][y]).sum(-1)
            for level in levels[1:]:
                out = out * (self.P[level][x] * self.P[level][y]).sum(-1)
            return out
        c = self.chunk
        return torch.cat([checkpoint(part, self.z[x[i:i + c]], self.z[y[i:i + c]], use_reentrant=False)
                          for i in range(0, len(x), c)])

    def marginals(self):
        """Each level's mean soft code over the step's residues."""
        from torch.utils.checkpoint import checkpoint
        if self._marginals is None and self.P is not None:
            self._marginals = [p.mean(0) for p in self.P]
        if self._marginals is None:
            c = self.chunk
            parts = [checkpoint(lambda z: tuple(p.sum(0) for p in self.soft(z)), self.z[i:i + c], use_reentrant=False)
                     for i in range(0, len(self.z), c)]
            self._marginals = [sum(sums) / len(self.z) for sums in zip(*parts)]
        return self._marginals


def train(a) -> None:
    import torch
    from torch.utils.checkpoint import checkpoint
    data = Path(a.data)
    t0 = time.perf_counter()
    pairs = PairTable([data / name for name in a.pairs])
    rng = np.random.default_rng(a.seed)
    mask_mode = getattr(a, "amino_masking", "none")
    mask_seed = a.seed + 1
    mask_rng = np.random.default_rng(mask_seed)
    mask_totals = dict(residues=0, masked_residues=0, chains=0, fully_masked_chains=0)
    torch.manual_seed(a.seed)
    perm = np.arange(len(pairs))
    rng.shuffle(perm)   # the same permutation as shuffling the rows themselves
    wanted = set(pairs.cols["query"]) | set(pairs.cols["target"])
    # --negatives: each query's hard negatives, structures of the pool that join its batches
    negatives = read_negatives(data / a.negatives) if a.negatives else {}
    wanted |= {t for v in negatives.values() for t in v}
    print(f"pairs {len(pairs)} read in {time.perf_counter() - t0:.0f} s", flush=True)
    t0 = time.perf_counter()
    cas, _ss = structures(str(data / "pool-clean"), wanted)
    amino = structure_amino(data / "pool-clean", cas) if a.amino_dim else None
    print(f"structures {len(cas)} read in {time.perf_counter() - t0:.0f} s", flush=True)
    convention = data / "convention.json"
    if getattr(a, "use_stored_convention", False):
        rule = json.loads(convention.read_text())
        conv = rule["insertion_in_query"], rule["move_query"]
    else:
        conv = pick_convention([pairs.row(i) for i in perm[:300]], cas)
        # A linked convention.json is replaced, not written through.
        convention.unlink(missing_ok=True)
        convention.write_text(json.dumps({"insertion_in_query": conv[0], "move_query": conv[1]}))
    # pairs grouped by query in shuffled order, so a batch's structures are few and its residues many
    by_query = rows_by_query(pairs, perm, cas, a.resample)
    if a.resample:   # only the pairs positive_arrays keeps, drawn afresh each step
        print(f"queries with a pair at min-TM >= {BANDS[0][0]}: {len(by_query)}, pairs "
              f"{sum(len(v) for v in by_query.values())}", flush=True)
    queries = list(by_query)
    model = build_model({"hidden": a.hidden, "sizes": a.sizes, "neighbours": a.neighbours, "structure": a.structure,
                         "letter_dim": a.letter_dim, "chain": a.chain, "spatial2": a.spatial2,
                         "state_norm": True, "amino_dim": a.amino_dim, "sequence_radius": a.sequence_radius,
                         "amino_mask_token": mask_mode != "none",
                         "trunk_residue_limit": (8192 if a.hidden >= 384 else 12288)
                             if getattr(a, "checkpoint_trunk", False) and a.hidden >= 192 else 0}).cuda()
    sizes = tuple(a.sizes)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    neighbours = model.config.get("neighbours", K)
    val = validation_set(Path(a.holdout), a.val_rows, with_amino=amino is not None) if a.holdout else None
    t0 = time.perf_counter()
    cas_names = list(cas)
    cas_index = {n: i for i, n in enumerate(cas_names)}
    cache = NeighbourCache([cas[n] for n in cas_names], neighbours)
    print(f"neighbours of {len(cas_names)} structures in {time.perf_counter() - t0:.0f} s", flush=True)
    log = []
    negatives = {q: [t for t in v if t in cas] for q, v in negatives.items()}

    def draw():
        """A step's batch from rng: its structures (cache indices) and lengths, the trunk's chunks, each
        structure's first flat row, the positives; None without positives."""
        qs = rng.choice(len(queries), a.batch_queries, replace=False)
        if a.resample:
            batch = []
            for i in qs:
                v = by_query[queries[i]]
                batch += [v[j] for j in rng.choice(len(v), min(a.per_query, len(v)), replace=False)]
        else:
            batch = [j for i in qs for j in by_query[queries[i]][:a.per_query]]
        extra = set()
        for i in qs if negatives else ():
            v = negatives.get(queries[i], [])
            if v:
                extra |= {v[j] for j in rng.choice(len(v), min(a.negatives_per_query, len(v)), replace=False)}
        names_b = sorted(set(pairs.cols["query"][batch]) | set(pairs.cols["target"][batch]) | extra)
        pos = positive_arrays(pairs, batch, cas, conv, {n: i for i, n in enumerate(names_b)})
        if not len(pos["w"]):
            return None
        lens = np.array([len(cas[n]) for n in names_b])
        chunks = batches_by_length(lens, a.cells, trunk_chunk_residues(model.config))
        # flat residue rows in the chunks' concatenation: each structure's first row
        order = [i for idx in chunks for i in idx]
        start = np.zeros(len(lens), np.int64)
        start[order] = np.r_[0, np.cumsum(lens[order])[:-1]]
        return {"names": names_b, "ids": np.array([cas_index[n] for n in names_b]), "lens": lens, "chunks": chunks,
                "start": start, "pos": pos}

    def trunk_rows(local, nb, nbm, index, mask, aa):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
            z = model.trunk(local, nb, nbm, index=index, mask=mask, amino=aa)
        return z[mask].float()

    def states(ids, chunks, step_amino):
        """The trunk's residue states of structures ids, rows in the chunks' order."""
        zs = []
        for idx in chunks:
            features, M = cache.features(ids[idx], model.needs_index)
            aa = pad_amino(step_amino, idx, M.shape[1], M.device) if step_amino is not None else None
            args = (*features[:3], features[3] if model.needs_index else None, M, aa)
            if getattr(a, "checkpoint_trunk", False):
                zs.append(checkpoint(trunk_rows, *args, use_reentrant=False))
            else:
                zs.append(trunk_rows(*args))
        return torch.cat(zs)

    train_started = time.perf_counter()
    for step in range(a.steps):
        tau = a.tau0 * (a.tau1 / a.tau0) ** (step / max(1, a.steps - 1))
        model.tau = tau
        item = draw()
        if item is None:
            continue
        names_b, ids_b, lens, start, pos = (item[k] for k in ("names", "ids", "lens", "start", "pos"))
        blist = [cas[n] for n in names_b]
        step_amino = masked_amino([amino[n] for n in names_b], mask_mode, mask_rng) if amino is not None else None
        if mask_mode != "none":
            for key,count in amino_mask_counts(step_amino).items():
                mask_totals[key] += count
        codes = Codes(model, states(ids_b, item["chunks"], step_amino), tau)
        gq = torch.as_tensor(start[pos["qs"]] + pos["qi"], device="cuda")
        gt = torch.as_tensor(start[pos["ts"]] + pos["tj"], device="cuda")
        w = torch.as_tensor(pos["w"], device="cuda", dtype=torch.float32)
        w = w / w.sum()
        if a.objective == "collision":
            loss, rec = collision_objective(model, codes, pos, gq, gt, w, start, lens, a, rng)
            if a.crop_weight:
                crop = crop_consistency(model, codes.hard, blist, start, lens, a, rng, step_amino)
                loss = loss + a.crop_weight * crop
                rec["crop"] = round(float(crop), 4)
            step_optimizer(model, opt, loss)
            if val and (step % a.val_every == 0 or step == a.steps - 1):
                print(json.dumps({"step": step, "val_merit": validation_merit(model, val)}), flush=True)
            if step % 50 == 0 or step == a.steps - 1:
                rec = {"step": step, "tau": round(tau, 3), "loss": round(float(loss), 4), **rec,
                       "positives": len(pos["w"]), "residues": len(codes.z)}
                log.append(rec)
                print(json.dumps(rec), flush=True)
            continue
        P = codes.probs(slice(None))   # the small codes of the other objectives, whole
        logm = [torch.log((p[gq] * p[gt]).sum(-1) + 1e-9) for p in P]
        # consecutive residues within a structure: rows start[i] .. start[i] + len - 2
        nxt = np.concatenate([np.arange(start[i], start[i] + lens[i] - 1) for i in range(len(blist))])
        nx = torch.as_tensor(nxt, device="cuda")
        J = P[0]   # the joint code's distribution, factor by factor
        for p in P[1:]:
            J = (J[:, :, None] * p[:, None, :]).reshape(len(P[0]), -1)
        pi2 = J[nx].T @ J[nx + 1] / len(nx)
        if a.objective == "unigram":     # per-position log-odds only
            pi1 = J.mean(0)
            joint = -sum((w * lm).sum() for lm in logm) + torch.log((pi1 ** 2).sum())
        elif a.objective == "contrastive":   # aligned residues agree, residues a few positions away do not
            off = torch.as_tensor(rng.integers(3, 12, len(gq)) * rng.choice([-1, 1], len(gq)), device="cuda")
            neg = (gt + off).clamp(0, len(P[0]) - 1)
            pos_s = sum(lm for lm in logm)
            neg_s = sum(torch.log((p[gq] * p[neg]).sum(-1) + 1e-9) for p in P)
            joint = -(w * (pos_s - torch.logaddexp(pos_s, neg_s))).sum()
        elif a.word_k <= 2:
            joint = -2 * sum((w * lm).sum() for lm in logm) + torch.log((pi2 ** 2).sum())
        else:
            joint = word_log_odds(P, logm, pos, gq, w, start, lens, a.word_k, rng)
        tracks = sum(-2 * (w * lm).sum() + torch.log(((p[nx].T @ p[nx + 1] / len(nx)) ** 2).sum())
                     for p, lm in zip(P, logm))
        # --no-joint: each track's own log-odds only, no joint collision term
        loss = tracks if a.no_joint else joint + 0.25 * tracks
        step_optimizer(model, opt, loss)
        if val and (step % a.val_every == 0 or step == a.steps - 1):
            print(json.dumps({"step": step, "val_merit": validation_merit(model, val)}), flush=True)
        if step % 50 == 0 or step == a.steps - 1:
            with torch.no_grad():
                hard = codes.hard
                match = hard[0][gq] == hard[0][gt]
                jh = hard[0]
                for h, s in zip(hard[1:], sizes[1:]):
                    match = match & (h[gq] == h[gt])
                    jh = jh * s + h
                match = match.float()
                freq = torch.bincount(jh, minlength=math.prod(sizes)).float() / len(jh)
                bits = math.log2(float((w * match).sum()) / float((freq ** 2).sum()) + 1e-12)
                used = [int((torch.bincount(h, minlength=s) > 0).sum()) for h, s in zip(hard, sizes)]
            rec = {"step": step, "tau": round(tau, 3), "loss": round(float(loss), 4), "joint": round(float(joint), 4),
                   "hard_match": round(float((w * match).sum()), 4), "hard_bits": round(bits, 3), "used": used,
                   "positives": len(pos["w"]), "residues": len(P[0])}
            log.append(rec)
            print(json.dumps(rec), flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - train_started
    result = {"config": model.config, "state": model.state_dict(), "log": log, "args": vars(a),
              "train_seconds": seconds, "peak_cuda_bytes": torch.cuda.max_memory_allocated()}
    if mask_mode != "none":
        result["masking"] = dict(mode=mask_mode, seed=mask_seed, probability=.5, **mask_totals)
    torch.save(result, a.out)
    if "masking" in result:
        print("MASKING", json.dumps(result["masking"]), flush=True)
    print("saved", a.out, flush=True)


class NeighbourCache:
    """The structures' CA, their neighbours' positions and distances (inf for none) on the GPU, residues flat: the
    neighbour search runs once, featurize's other features each step from these."""

    def __init__(self, blist, neighbours, device="cuda"):
        import torch
        self.neighbours, self.device = neighbours, device
        self.lens = np.array([len(c) for c in blist], np.int64)
        self.offs = np.r_[0, np.cumsum(self.lens)[:-1]]
        self.X = torch.as_tensor(np.concatenate(blist), device=device)
        self.nbr = torch.zeros((len(self.X), K), dtype=torch.int32, device=device)
        self.dist = torch.full((len(self.X), K), float("inf"), device=device)
        with torch.no_grad():
            for idx in batches_by_length(self.lens):
                X, M = pad(blist, idx, device)
                d, j = neighbour_search(X, M, neighbours)
                rows = torch.as_tensor(np.concatenate([np.arange(self.offs[i], self.offs[i] + self.lens[i])
                                                       for i in idx]), device=device)
                self.nbr[rows, :j.shape[-1]], self.dist[rows, :d.shape[-1]] = j[M].int(), d[M]

    def padded(self, ids):
        """CA [B, L, 3], mask, and the neighbours' distances and positions [B, L, K] of structures ids, padded."""
        import torch
        dev = self.device
        lens = torch.as_tensor(self.lens[ids], device=dev)
        L = int(self.lens[ids].max())
        row = torch.repeat_interleave(torch.arange(len(ids), device=dev), lens)
        col = torch.arange(int(lens.sum()), device=dev) - torch.repeat_interleave(torch.cumsum(lens, 0) - lens, lens)
        src = torch.repeat_interleave(torch.as_tensor(self.offs[ids], device=dev), lens) + col
        X = torch.zeros((len(ids), L, 3), device=dev)
        M = torch.zeros((len(ids), L), dtype=torch.bool, device=dev)
        D = torch.full((len(ids), L, K), float("inf"), device=dev)
        J = torch.zeros((len(ids), L, K), dtype=torch.int32, device=dev)
        X[row, col], M[row, col], D[row, col], J[row, col] = self.X[src], True, self.dist[src], self.nbr[src]
        return X, M, D, J

    def features(self, ids, index):
        """featurize's tensors of structures ids and their mask."""
        X, M, D, J = self.padded(ids)
        return featurize(X, M, self.neighbours, index=index, found=(D, J)), M


def validation_set(data, limit, *, with_amino=False):
    """The first `limit` holdout truth rows' structures and aligned pairs by band, for validation_merit."""
    rows = PairTable([data / "truth.tsv"], limit=limit)
    cas, _ss = structures(str(data / "truth-targets"), set(rows.cols["query"]) | set(rows.cols["target"]))
    names = sorted(cas)
    conv_file = data / "convention.json"
    conv = (tuple(json.loads(conv_file.read_text()).values()) if conv_file.exists()
            else pick_convention([rows.row(i) for i in range(min(300, len(rows)))], cas))
    aligned = aligned_by_band(rows, cas, conv, {n: i for i, n in enumerate(names)})
    print(f"validation: {len(rows)} truth rows, {len(names)} structures", flush=True)
    if with_amino:
        amino = structure_amino(data / "truth-targets", cas)
        return [cas[n] for n in names], aligned, [amino[n] for n in names]
    return [cas[n] for n in names], aligned


def validation_merit(model, val):
    """The full code's merit by band on the validation set (H2 over its structures), as metrics computes it."""
    cas, aligned, *amino = val
    sizes = model.config["sizes"]
    out = band_merit(letters(model, cas, amino=amino[0] if amino else None), sizes, len(sizes), aligned)
    return {"H2": out["H2"], **{b: v["merit"] for b, v in out.items() if b != "H2"}}


def step_optimizer(model, opt, loss):
    """One clipped AdamW step."""
    import torch
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()


def word_log_odds(P, logm, pos, gq, w, start, lens, k, rng, background=200_000):
    """Minus the log-odds of a joint k-letter word match (--word-k >= 3): aligned runs of k residue pairs against
    random k-residue windows of the batch."""
    import torch
    qs, ts, qi, tj = (torch.as_tensor(pos[c], device="cuda") for c in ("qs", "ts", "qi", "tj"))
    lj = logm[0]                                               # log joint match a position
    for lm in logm[1:]:
        lj = lj + lm
    cons = (qs[1:] == qs[:-1]) & (ts[1:] == ts[:-1]) & (qi[1:] == qi[:-1] + 1) & (tj[1:] == tj[:-1] + 1)
    n = len(lj)
    ok = torch.ones(n - k + 1, dtype=torch.bool, device="cuda")
    for t in range(k - 1):
        ok &= cons[t:n - k + 1 + t]
    starts = torch.nonzero(ok).squeeze(1)
    if not len(starts):
        return -2 * (w * lj).sum()
    pos_lw = sum(lj[starts + t] for t in range(k))
    ws = w[starts] / w[starts].sum()
    # random windows: rows with k - 1 successors in their structure
    rows = np.concatenate([np.arange(start[i], start[i] + lens[i] - k + 1) for i in range(len(lens)) if lens[i] >= k])
    u = torch.as_tensor(rows[rng.integers(0, len(rows), background)], device="cuda")
    v = torch.as_tensor(rows[rng.integers(0, len(rows), background)], device="cuda")
    bg = torch.ones(background, device="cuda")
    for t in range(k):
        for p in P:
            bg = bg * (p[u + t] * p[v + t]).sum(-1)
    return -(ws * pos_lw).sum() + torch.log(bg.mean() + 1e-30)


def read_negatives(path) -> dict[str, list[str]]:
    """hard-negatives.tsv (train.collect negatives): each query's non-partners in the screen's order."""
    out: dict[str, list[str]] = {}
    with open(path) as f:
        for line in f:
            q, t = line.split("\t", 2)[:2]
            out.setdefault(q, []).append(t)
    return out


def word_rows(start, lens, k):
    """The batch's rows with k - 1 successors in their structure: the first residues of its k-letter windows."""
    return np.concatenate([np.arange(start[i], start[i] + lens[i] - k + 1) for i in range(len(lens)) if lens[i] >= k])


def positive_words(pos, k):
    """The positives that start k consecutive aligned pairs of one pair of structures."""
    import torch
    qs, ts, qi, tj = (torch.as_tensor(pos[c], device="cuda") for c in ("qs", "ts", "qi", "tj"))
    n = len(qs)
    if n < k:
        return torch.zeros(0, dtype=torch.int64, device="cuda")
    cons = (qs[1:] == qs[:-1]) & (ts[1:] == ts[:-1]) & (qi[1:] == qi[:-1] + 1) & (tj[1:] == tj[:-1] + 1)
    ok = torch.ones(n - k + 1, dtype=torch.bool, device="cuda")
    for t in range(k - 1):
        ok &= cons[t:n - k + 1 + t]
    return torch.nonzero(ok).squeeze(1)


def code_agreement(codes, x, y, levels_at):
    """Whether the windows at rows x and y share their code, position t over the levels levels_at[t]: the hard
    match and the soft agreement (the product of the levels' <p_x, p_y>)."""
    import torch
    H = torch.ones(len(x), device=x.device)
    S = torch.ones(len(x), device=x.device)
    for t, levels in enumerate(levels_at):
        xt, yt = x + t, y + t
        for level in levels:
            H = H * (codes.hard[level][xt] == codes.hard[level][yt]).float()
        S = S * codes.agreement(xt, yt, levels)
    return H, S


def hard_forward(soft, hard):
    """hard's value with soft's gradient."""
    return soft + (hard - soft.detach())


def exact_collision(hard, sizes, rows, levels_at) -> float:
    """The probability that two distinct windows starting at rows share their hard code over levels_at."""
    import torch
    code = torch.zeros(len(rows), dtype=torch.int64, device=rows.device)
    span = 1
    for t, levels in enumerate(levels_at):
        for level in levels:
            code = code * sizes[level] + hard[level][rows + t]
            span *= sizes[level]
    assert span < 2 ** 62, "the word's code does not fit an int64"
    _, cnt = torch.unique(code, return_counts=True)
    n = len(rows)
    return float(((cnt.double() ** 2).sum() - n) / max(1, n * (n - 1)))


def partial_levels(structure, F, rng):
    """A partial code: a random non-empty proper subset of a product's factors, or a prefix of a residual's levels."""
    if structure == "residual":
        return tuple(range(int(rng.integers(1, F))))
    return tuple(sorted(rng.choice(F, int(rng.integers(1, F)), replace=False).tolist()))


def collision_objective(model, codes, pos, gq, gt, w, start, lens, a, rng):
    """--objective collision."""
    import torch
    dev = codes.z.device
    sizes = list(model.config["sizes"])
    F, k = len(sizes), a.word_k
    hard = codes.hard
    every = tuple(range(F))
    wins = torch.as_tensor(word_rows(start, lens, k), device=dev)
    singles = torch.arange(len(codes.z), device=dev)
    first = positive_words(pos, k)
    ws = w[first] / w[first].sum()
    x, y = gq[first], gt[first]
    # background pairs: at most BACKGROUND_CELLS probabilities a gather
    nbg = max(1000, min(a.background, int(BACKGROUND_CELLS // (k * sum(sizes)))))
    u = wins[torch.as_tensor(rng.integers(0, len(wins), nbg), device=dev)]
    v = wins[torch.as_tensor(rng.integers(0, len(wins), nbg), device=dev)]

    def log_odds(levels_at):
        """The word's log-odds per letter: the hard codes' value (the batch's exact collision), the soft gradient."""
        h, sft = code_agreement(codes, x, y, levels_at)
        q = float((ws * h).sum())
        # the soft gradient: each aligned word's log agreement against the log of the background's mean
        background = code_agreement(codes, u, v, levels_at)[1].mean()
        soft = (ws * torch.log(sft + 1e-12)).sum() - torch.log(background + 1e-12)
        exact = max(exact_collision(hard, sizes, wins, levels_at), 1.0 / (len(wins) * max(1, len(wins) - 1)))
        return hard_forward(soft, math.log(max(q, 1e-12) / exact)) / k, q, exact

    word, q_word, c_word = log_odds([every] * k)
    loss = -word
    c1 = exact_collision(hard, sizes, singles, [every])
    rec = {"word_match": round(q_word, 4), "word_bits": round(math.log2(max(q_word, 1e-12) / c_word), 3),
           "H2": round(-math.log2(c1), 3)}
    if F > 1:
        part = partial_levels(a.structure, F, rng)
        pw, q_part, c_part = log_odds([every] * (k - 1) + [part])
        loss = loss - pw
        rec["partial_bits"] = round(math.log2(max(q_part, 1e-12) / c_part), 3)
    if a.balance:
        deficit = sum((math.log(s) + (m * torch.log(m + 1e-12)).sum()) / math.log(s)
                      for m, s in zip(codes.marginals(), sizes)) / F
        loss = loss + a.balance * deficit
    if a.scan_weight and getattr(model, "letters", None) is not None:
        scan = scan_term(model, codes, gq, gt, w, a, rng)
        loss = loss + a.scan_weight * scan
        rec["scan"] = round(float(scan), 4)
    with torch.no_grad():
        m1 = torch.ones(len(gq), dtype=torch.bool, device=dev)
        for h in hard:
            m1 &= h[gq] == h[gt]
        q1 = float((w * m1.float()).sum())
    rec["match"] = round(q1, 4)
    rec["merit"] = round(math.log2(max(q1, 1e-12)) - math.log2(c1), 3)
    rec["used"] = [int((torch.bincount(h, minlength=s) > 0).sum()) for h, s in zip(hard, sizes)]
    return loss, rec


def letter_tables(model):
    """Each factor's letter vectors: its codebook's rows at unit length over sqrt(factors), so a letter's
    concatenated vector has unit length and two letters' inner product lies in [-1, 1]."""
    import torch
    F = len(model.letters)
    return [torch.nn.functional.normalize(emb.weight, dim=-1) / math.sqrt(F) for emb in model.letters]


def scan_term(model, codes, gq, gt, w, a, rng):
    """A sigmoid per-pair loss (SigLIP's) on the letter vectors' scores exp(scale) <v_x, v_y> + bias"""
    import torch
    dev = codes.z.device
    n = len(codes.z)
    pick = torch.as_tensor(rng.choice(len(gq), min(a.scan_anchors, len(gq)), replace=False), device=dev)
    x, y = gq[pick], gt[pick]
    cand = torch.cat((y, torch.as_tensor(rng.integers(0, n, a.scan_anchors), device=dev)))

    def vectors(rows):
        parts = []
        for level, (table, p) in enumerate(zip(letter_tables(model), codes.probs(rows))):
            parts.append(table[codes.hard[level][rows]] + (p - p.detach()) @ table)
        return torch.cat(parts, -1)
    z = torch.exp(model.scan_scale) * vectors(x) @ vectors(cand).T + model.scan_bias
    diag = torch.arange(len(x), device=dev)
    skip = torch.isin(x[:, None] * n + cand[None, :], gq * n + gt) | (cand[None, :] == x[:, None])
    skip[diag, diag] = True
    # the partner's term plus the negatives' mean, so the loss does not grow with the candidates
    negative = torch.nn.functional.softplus(z).masked_fill(skip, 0).sum(1) / (~skip).sum(1).clamp(min=1)
    each = torch.nn.functional.softplus(-z[diag, diag]) + negative
    wa = w[pick] / w[pick].sum()
    return (wa * each).sum()


def crop_consistency(model, hard, blist, start, lens, a, rng, amino=None):
    """Cross-entropy of a crop's codes (a random 50-90 % window of a chain) against the whole chain's hard codes,
    at the crop's residues whose neighbours and local window lie inside it"""
    import torch
    k = model.config.get("neighbours", K)
    pool = [i for i in range(len(blist)) if lens[i] >= 60]
    crops, rows, local_rows, cropped_aa = [], [], [], []
    for c in rng.choice(len(pool), min(a.crop_structures, len(pool)), replace=False):
        i = pool[c]
        L = int(lens[i])
        ell = max(40, int(L * rng.uniform(0.5, 0.9)))
        off = int(rng.integers(0, L - ell + 1))
        X = torch.as_tensor(blist[i], device="cuda")
        idx = torch.arange(L, device="cuda")
        D = torch.cdist(X, X).masked_fill((idx[None, :] - idx[:, None]).abs() < MINSEP, float("inf"))
        inside = torch.ones(L, dtype=torch.bool, device="cuda")
        if k:
            j = torch.topk(D, k, dim=-1, largest=False).indices
            inside = ((j >= off) & (j < off + ell)).all(-1)
        r = torch.arange(off + 2, off + ell - 2, device="cuda")
        r = r[inside[r]]
        crops.append(blist[i][off:off + ell])
        if amino is not None:
            cropped_aa.append(amino[i][off:off + ell])
        rows.append(start[i] + r)
        local_rows.append(r - off)
    total, count = 0.0, 0
    for idx in batches_by_length(np.array([len(c) for c in crops]), a.cells):
        X, M = pad(crops, idx, "cuda")
        aa = pad_amino(cropped_aa, idx, X.shape[1], X.device) if amino is not None else None
        logits = encode(model, X, M, amino=aa)
        for b, ci in enumerate(idx):
            if not len(rows[ci]):
                continue
            for level, lg in enumerate(logits):
                total = total + torch.nn.functional.cross_entropy(lg[b, local_rows[ci]].float() / model.tau,
                                                                  hard[level][rows[ci]], reduction="sum")
            count += len(rows[ci]) * len(logits)
    return total / max(1, count) if count else torch.zeros((), device="cuda")


# evaluation
def holdout_letters(a):
    """The truth rows, the truth targets' names and CA, and their letters under 3di, contact5d and, with --model,
    the learned tracks."""
    from algorithms.sgseek.index import alphabet_eval as ae
    data = Path(a.data)
    rows = read_pairs(data / "truth.tsv")
    with open(data / "truth-targets.lookup") as f:
        names = [line.split("\t")[1] for line in f]
    cas, ss = structures(str(data / "truth-targets"), set(names))
    names = [n for n in names if n in cas]
    from algorithms.sgseek.index.gpu_scan import THREEDI
    lut = np.full(256, len(THREEDI), np.int16)
    for i, c in enumerate(THREEDI):
        lut[ord(c)] = i
    al = {"3di": [lut[np.frombuffer(ss[n].encode(), np.uint8)] for n in names],
          "contact5d": ae.contact5d_codes_batch([cas[n].astype(np.float64) for n in names], "cuda")}
    if a.model:
        t0 = time.perf_counter()
        model = load_model(a.model)
        tracks = letters(model, [cas[n] for n in names])
        print(f"learned letters of {len(names)} structures in {time.perf_counter() - t0:.1f} s", flush=True)
        for name, track, size in zip(track_names(len(tracks)), tracks, model.config["sizes"]):
            al[name] = track
            SIZE_OF[name] = size
    return rows, names, cas, al


SIZE_OF = {"3di": 20, "contact5d": 15}


def audit(a) -> None:
    rows, names, cas, al = holdout_letters(a)
    conv_file = Path(a.data) / "convention.json"
    if not conv_file.exists():
        conv = pick_convention(rows, cas)
        conv_file.write_text(json.dumps({"insertion_in_query": conv[0], "move_query": conv[1]}))
    conv = tuple(json.loads(conv_file.read_text()).values())
    index = {n: i for i, n in enumerate(names)}
    bands = BANDS
    pos = {b: [] for b in bands}
    for r in rows:
        c = correspondences(r, cas, conv)
        if c is None:
            continue
        p, d = c
        keep = runs_of(p, d <= 4.0)
        tm = min(r["qtmscore"], r["ttmscore"])
        for b in bands:
            if b[0] <= tm < b[1] and keep.any():
                pos[b].append((index[r["query"]], index[r["target"]], p[keep]))
    combos = [("3di",), ("contact5d",), ("3di", "contact5d")]
    learned = [n for n in al if n.startswith("learned_")]
    if learned:
        combos += [(n,) for n in learned] + ([tuple(learned)] if len(learned) > 1 else [])
    report = {}
    for combo in combos:
        code = [np.zeros(0)] * len(names)
        for n in range(len(names)):
            c = np.zeros(len(al[combo[0]][n]), np.int64)
            for x in combo:
                c = c * (SIZE_OF[x] + 1) + np.asarray(al[x][n], np.int64)
            code[n] = c
        flat = np.concatenate(code)
        freq = np.bincount(flat) / len(flat)
        c1 = float((freq ** 2).sum())
        big = np.concatenate([c[:-1] * (flat.max() + 1) + c[1:] for c in code if len(c) > 1])
        _, cnt = np.unique(big, return_counts=True)
        c2 = float(((cnt / len(big)) ** 2).sum())
        out = {"collision1": round(c1, 5), "collision2": round(c2, 7)}
        for b in bands:
            m1, m2, n1, n2 = 0.0, 0.0, 0, 0
            for qi, ti, p in pos[b]:
                eq = code[qi][p[:, 0]] == code[ti][p[:, 1]]
                m1 += eq.sum()
                n1 += len(eq)
                consec = (np.diff(p[:, 0]) == 1) & (np.diff(p[:, 1]) == 1)
                m2 += (eq[:-1] & eq[1:] & consec).sum()
                n2 += consec.sum()
            r1, r2 = m1 / max(1, n1), m2 / max(1, n2)
            out[f"{b[0]}-{b[1]}"] = {"pairs": len(pos[b]), "match1": round(r1, 4), "bits1": round(math.log2(r1 / c1), 3),
                                     "match2": round(r2, 4), "bits2": round(math.log2(max(r2, 1e-12) / c2), 3)}
        report["x".join(combo)] = out
        print("x".join(combo), json.dumps(out), flush=True)
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=1))


def words(a) -> None:
    """Word-hit recall of each truth query's partners by band, from the joint word index over the truth targets
    (the one clustering and the graph use)."""
    from algorithms.sgseek.index import scan_mates
    rows, names, _cas, al = holdout_letters(a)
    index = {n: i for i, n in enumerate(names)}
    truth: dict[int, dict[int, float]] = {}
    for r in rows:
        if r["query"] in index and r["target"] in index:
            truth.setdefault(index[r["query"]], {})[index[r["target"]]] = min(r["qtmscore"], r["ttmscore"])
    queries = np.array(sorted(truth), np.int64)
    lens = np.array([len(x) for x in al["3di"]], np.int64)
    # scan_mates reads two learned tracks; metrics measures the other codes
    arms = [("3di", "contact5d")] + ([("learned_a", "learned_b")] if "learned_a" in al else [])
    tops = (10, 30, 100, 300)
    report = {}
    for x, y in arms:
        if x == "3di":
            t, alphabet = {"3di_len": lens, "contact5d_len": lens, "3di_tok": np.concatenate(al[x]).astype(np.int16),
                           "contact5d_tok": np.concatenate(al[y]).astype(np.int16)}, "joint"
        else:   # the learned tracks as scan_mates' "learned" joint alphabet
            t, alphabet = {"learned_a_len": lens, "learned_b_len": lens, "learned_a_tok": np.concatenate(al[x]).astype(np.int16),
                           "learned_b_tok": np.concatenate(al[y]).astype(np.int16),
                           "learned_sizes": (SIZE_OF["learned_a"], SIZE_OF["learned_b"])}, "learned"
        out = {}
        for top in tops:
            wi = scan_mates.GPUAdaptiveWordIndex(t, None, band=4, listed=top, alphabet=alphabet)
            wi.add(np.arange(len(names)))
            lists, read = wi.rank(queries, top)
            rec = {}
            for lo, hi in BANDS:
                need = found = 0
                for q, partners in truth.items():
                    got = set(lists.get(q, []))
                    for tg, tm in partners.items():
                        if lo <= tm < hi:
                            need += 1
                            found += tg in got
                rec[f"{lo}-{hi}"] = [found, need]
            rec["postings_read"] = round(read, 1)
            rec["kmax"] = wi.kmax
            out[top] = rec
        report[f"{x}x{y}"] = out
        print(f"{x}x{y}", json.dumps(out), flush=True)
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=1))


# the code's metrics
def holdout_set(data):
    """The truth rows (a PairTable), the truth targets' names in the lookup's order, and their CA."""
    rows = PairTable([data / "truth.tsv"])
    with open(data / "truth-targets.lookup") as f:
        names = [line.split("\t")[1] for line in f]
    cas, _ss = structures(str(data / "truth-targets"), set(names))
    return rows, [n for n in names if n in cas], cas


def word_lists(codes, sizes, lens, queries, top, m, band=4, partial=False, kmax=5, device="cuda"):
    """Each query structure's first `top` targets by word hits, scan_mates.GPUAdaptiveWordIndex's rule over digits"""
    import torch
    dev = device
    F, n = len(codes), len(lens)
    lens_d = torch.as_tensor(np.asarray(lens, np.int64), device=dev)
    N = int(np.sum(lens))
    C = [torch.as_tensor(np.asarray(c).astype(np.int64), device=dev) for c in codes]
    sid = torch.repeat_interleave(torch.arange(n, device=dev), lens_d)
    offs = torch.cat((torch.zeros(1, dtype=torch.int64, device=dev), torch.cumsum(lens_d, 0)[:-1]))
    pos = torch.arange(N, device=dev) - offs[sid]
    lengths = list(range(2, F * kmax + 1)) if partial else [F * j for j in range(2, kmax + 1)]
    valid = torch.ones(N, dtype=torch.bool, device=dev)
    rank = torch.zeros(N, dtype=torch.int64, device=dev)
    words = {}   # digits -> each window's word id (a dense rank), its occurrences, whether it is whole
    for d in range(1, max(lengths) + 1):
        level, ahead = (d - 1) % F, (d - 1) // F
        valid &= pos + ahead < lens_d[sid]
        digit = C[level][torch.clamp(torch.arange(N, device=dev) + ahead, max=N - 1)]
        code = torch.where(valid, rank * sizes[level] + digit, torch.full_like(rank, -1))
        _u, rank, cnt = torch.unique(code, return_inverse=True, return_counts=True)
        if d in lengths:
            words[d] = (rank, cnt[rank], valid.clone())
    queries = np.asarray(queries, np.int64)
    qmask = torch.zeros(n, dtype=torch.bool, device=dev)
    qmask[torch.as_tensor(queries, device=dev)] = True
    qrows = torch.nonzero(qmask[sid]).squeeze(1)
    chosen = torch.full((len(qrows),), -1, dtype=torch.int64, device=dev)
    read = torch.zeros(len(qrows), dtype=torch.int64, device=dev)
    for li, d in enumerate(lengths):
        _wid, cnt, ok = words[d]
        take = (chosen < 0) & ok[qrows] & (cnt[qrows] <= m)
        chosen[take] = li
        read[take] = cnt[qrows][take]
    row_of = torch.full((n,), -1, dtype=torch.int64, device=dev)
    row_of[torch.as_tensor(queries, device=dev)] = torch.arange(len(queries), device=dev)
    span = 2 * (int(np.max(lens)) // band + 2)
    keys = []
    for li, d in enumerate(lengths):
        sel = qrows[chosen == li]
        if not len(sel):
            continue
        wid, cnt, _ok = words[d]
        order = torch.argsort(wid)
        lo = torch.searchsorted(wid[order], wid[sel])
        c = cnt[sel]
        total = int(c.sum())
        first = torch.cumsum(c, 0) - c
        hit = order[torch.repeat_interleave(lo - first, c) + torch.arange(total, device=dev)]
        qw = torch.repeat_interleave(sel, c)
        tg, qs = sid[hit], sid[qw]
        diag = torch.div(pos[hit] - pos[qw], band, rounding_mode="floor") + span // 2
        keep = tg != qs
        keys.append(((row_of[qs] * n + tg) * span + diag)[keep])
    lists = {int(q): [] for q in queries}
    if keys:
        uk, kc = torch.unique(torch.cat(keys), return_counts=True)
        uk, kc = uk[kc >= 2], kc[kc >= 2]
        pk, inv = torch.unique_consecutive(torch.div(uk, span, rounding_mode="floor"), return_inverse=True)
        best = torch.zeros(len(pk), dtype=kc.dtype, device=dev).scatter_reduce_(0, inv, kc, "amax")
        r, tg = torch.div(pk, n, rounding_mode="floor"), pk % n
        o = torch.sort(-best, stable=True).indices
        r, tg = r[o], tg[o]
        o = torch.sort(r, stable=True).indices
        r, tg = r[o], tg[o]
        sel = torch.arange(len(r), device=dev) - torch.searchsorted(r, r) < top
        r, tg = r[sel].cpu().numpy(), tg[sel].cpu().numpy()
        cut = np.searchsorted(r, np.arange(len(queries) + 1))
        for i, q in enumerate(queries.tolist()):
            lists[q] = tg[cut[i]:cut[i + 1]].tolist()
    per_query = torch.zeros(len(queries), dtype=torch.int64, device=dev).index_add_(0, row_of[sid[qrows]], read)
    return lists, float(per_query.sum()) / max(1, len(queries))


def band_recall(lists, truth):
    out = {}
    for lo, hi in BANDS:
        need = found = 0
        for q, partners in truth.items():
            got = set(lists.get(q, []))
            for tg, tm in partners.items():
                if lo <= tm < hi:
                    need += 1
                    found += tg in got
        out[f"{lo}-{hi}"] = [found, need]
    return out


def ungapped_top(qvecs, tvecs, tlens, top, exclude, device="cuda", budget=8e9):
    """Each query's first `top` targets by the letter scan's score, the best ungapped diagonal segment of
    per-residue scores <q_i, t_j> (cuscan's recurrence h = max(0, h_diagonal + s)), and the scores."""
    import torch
    dev = device
    tv = torch.as_tensor(np.ascontiguousarray(tvecs, np.float32), device=dev)
    T, d = tv.shape
    tl = torch.as_tensor(np.asarray(tlens, np.int64), device=dev)
    nT = len(tlens)
    tid = torch.repeat_interleave(torch.arange(nT, device=dev), tl)
    first = torch.cat((torch.zeros(1, dtype=torch.int64, device=dev), torch.cumsum(tl, 0)[:-1]))
    per = max(1, int(budget // (T * 4 * 4)))
    ids, scores = [], []
    for b0 in range(0, len(qvecs), per):
        group = qvecs[b0:b0 + per]
        g, Lmax = len(group), max(len(q) for q in group)
        Q = torch.zeros((g, Lmax, d), device=dev)
        for r, q in enumerate(group):
            Q[r, :len(q)] = torch.as_tensor(np.asarray(q, np.float32), device=dev)
        # h indexed by diagonal: at query position i, column j of the view at Lmax - i holds h[i - 1, j - 1]
        hd = torch.zeros((g, T + Lmax), device=dev)
        best = torch.zeros((g, T), device=dev)
        s = torch.empty((g, T), device=dev)
        ends = {}   # a query's rows are zero past its end, so its h is zeroed once there and stays zero
        for r, q in enumerate(group):
            ends.setdefault(len(q), []).append(r)
        for i in range(Lmax):
            torch.mm(Q[:, i], tv.T, out=s)
            h = hd[:, Lmax - i:Lmax - i + T].index_fill_(1, first, 0).add_(s).clamp_(min=0)
            if i in ends:
                h.index_fill_(0, torch.as_tensor(ends[i], device=dev), 0)
            torch.maximum(best, h, out=best)
        del hd, h, s
        score = torch.zeros((g, nT), device=dev).scatter_reduce_(1, tid.expand(g, -1), best, "amax")
        del best
        ex = torch.as_tensor(np.asarray(exclude[b0:b0 + per], np.int64), device=dev)
        has = torch.nonzero(ex >= 0).squeeze(1)
        score[has, ex[has]] = -1.0
        v, ix = torch.topk(score, min(top, nT), dim=1)
        ids.append(ix.cpu().numpy())
        scores.append(v.cpu().numpy())
    return np.concatenate(ids), np.concatenate(scores)


def scan_tables(model, blob):
    """Per factor the query and target tables (letter -> vector) whose inner products sum to the scan's score"""
    sizes = model.config["sizes"]
    if getattr(model, "letters", None) is not None:
        root = math.exp(float(model.scan_scale)) ** 0.5
        q = [tab.detach().float().cpu().numpy() * root for tab in letter_tables(model)]
        t = [x.copy() for x in q]
        q.append(np.full((1, 1), float(model.scan_bias)))
        t.append(np.ones((1, 1)))
        return q, t
    if "matrices" not in blob:
        return None
    q, t = [], []
    for name in track_names(len(sizes)):
        e, V = np.linalg.eigh(np.asarray(blob["matrices"][name], np.float64))
        q.append(V * e)
        t.append(V)
    return q, t


def residue_vectors(tables, tracks, i):
    """Structure i's per-residue scan vectors from per-factor tables (a trailing 1-row table is a constant column)."""
    parts = [tab[np.asarray(tr[i], np.int64)] for tab, tr in zip(tables, tracks)]
    if len(tables) > len(tracks):
        parts.append(np.repeat(tables[-1], len(tracks[0][i]), 0))
    return np.concatenate(parts, 1).astype(np.float32)


def aligned_by_band(rows, cas, conv, index, chunk=50000):
    """A PairTable's aligned residue pairs in close runs, by min-TM band: each pair's query and target index and
    the pairs [n, 2]."""
    c = rows.cols
    parts = {b: [] for b in BANDS}
    for lo in range(0, len(rows), chunk):
        idx, row, p, d = aligned_pairs(rows, np.arange(lo, min(lo + chunk, len(rows))), cas, conv)
        keep = runs_of(p, d <= 4.0, row=row)
        tm = np.minimum(c["qtmscore"][idx], c["ttmscore"][idx])[row]
        qi = np.array([index[n] for n in c["query"][idx]], np.int64)[row]
        ti = np.array([index[n] for n in c["target"][idx]], np.int64)[row]
        for b in BANDS:
            sel = keep & (tm >= b[0]) & (tm < b[1])
            parts[b].append((qi[sel], ti[sel], p[sel]))
    return {b: tuple(np.concatenate(x) for x in zip(*v)) if v else (np.zeros(0, np.int64),) * 2 + (np.zeros((0, 2), np.int64),)
            for b, v in parts.items()}


def band_merit(tracks, sizes, j, aligned):
    """The code of the first j factors or levels: its H2 over the structures of tracks, and by band its agreement q
    at the aligned pairs and merit log2 q + H2."""
    lens = np.array([len(tr) for tr in tracks[0]], np.int64)
    offs = np.r_[0, np.cumsum(lens)[:-1]]
    flat = np.zeros(int(lens.sum()), np.int64)
    for level in range(j):
        flat = flat * (sizes[level] + 1) + np.concatenate(tracks[level]).astype(np.int64)
    freq = np.bincount(flat) / len(flat)
    h2 = -math.log2(float((freq ** 2).sum()))
    out = {"H2": round(h2, 3)}
    for b in BANDS:
        qi, ti, p = aligned[b]
        eq = int((flat[offs[qi] + p[:, 0]] == flat[offs[ti] + p[:, 1]]).sum())
        q = eq / max(1, len(p))
        out[f"{b[0]}-{b[1]}"] = {"q": round(q, 4), "merit": round(math.log2(max(q, 1e-12)) + h2, 3)}
    return out


def metrics(a) -> None:
    """The code's holdout metrics"""
    import torch
    data = Path(a.data)
    rows, names, cas = holdout_set(data)
    conv_file = data / "convention.json"
    conv = (tuple(json.loads(conv_file.read_text()).values()) if conv_file.exists()
            else pick_convention([rows.row(i) for i in range(min(300, len(rows)))], cas))
    blob = torch.load(a.model, map_location="cpu", weights_only=False)
    model = load_model(a.model)
    config = model.config
    sizes, F = config["sizes"], len(config["sizes"])
    t0 = time.perf_counter()
    tracks = letters(model, [cas[n] for n in names])
    print(f"letters of {len(names)} structures in {time.perf_counter() - t0:.1f} s", flush=True)
    index = {n: i for i, n in enumerate(names)}
    lens = np.array([len(cas[n]) for n in names], np.int64)
    flat = [np.concatenate(tr).astype(np.int64) for tr in tracks]
    report = {"model": str(a.model), "config": config, "macs_250": encoder_macs(config, 250),
              "macs_1000": encoder_macs(config, 1000)}
    # merit by band, the full code and its prefixes
    aligned = aligned_by_band(rows, cas, conv, index)
    merit = {"full" if j == F else f"prefix{j}": band_merit(tracks, sizes, j, aligned) for j in range(1, F + 1)}
    report["merit"] = merit
    print("merit", json.dumps(merit), flush=True)
    # word hits at a fixed postings budget
    truth: dict[int, dict[int, float]] = {}
    c = rows.cols
    for q, t, tm in zip(c["query"], c["target"], np.minimum(c["qtmscore"], c["ttmscore"]).tolist()):
        if q in index and t in index:
            truth.setdefault(index[q], {})[index[t]] = tm
    queries = np.array(sorted(truth), np.int64)
    t0 = time.perf_counter()
    lists, read = word_lists(flat, sizes, lens, queries, a.top, a.m, partial=F > 1, kmax=a.kmax)
    report["words"] = {"m": a.m, "top": a.top, "kmax": a.kmax, "partial": F > 1, **band_recall(lists, truth),
                       "postings_read": round(read, 1)}
    if F > 1:
        lists, read = word_lists(flat, sizes, lens, queries, a.top, a.m, partial=False, kmax=a.kmax)
        report["words_whole"] = {**band_recall(lists, truth), "postings_read": round(read, 1)}
    print("words", json.dumps(report["words"]), f"({time.perf_counter() - t0:.1f} s)", flush=True)
    if a.reproduce:
        out = {}
        T, L = len(names), float(lens.mean())
        for top in (10, 30, 100, 300):
            m = max(1, int(np.ceil(np.sqrt(2.0 * T * top / (4 * L)))))
            lists, read = word_lists(flat, sizes, lens, queries, top, m, partial=False, kmax=5)
            out[top] = {**band_recall(lists, truth), "postings_read": round(read, 1)}
        report["words_derived"] = out
        print("words_derived", json.dumps(out), flush=True)
    # the inner-product (or matrix) scan
    tables = scan_tables(model, blob)
    if tables is not None:
        t0 = time.perf_counter()
        qt, tt = tables
        tvecs = np.concatenate([residue_vectors(tt, tracks, i) for i in range(len(names))])
        qvecs = [residue_vectors(qt, tracks, int(q)) for q in queries]
        ids, _scores = ungapped_top(qvecs, tvecs, lens, a.scan_top, queries)
        need = found = 0
        for row, q in zip(ids, queries.tolist()):
            got = set(row.tolist())
            for tg, tm in truth[q].items():
                if tm >= 0.5:
                    need += 1
                    found += tg in got
        report["scan"] = {"top": a.scan_top, "found": found, "need": need, "recall": round(found / max(1, need), 4)}
        print("scan", json.dumps(report["scan"]), f"({time.perf_counter() - t0:.1f} s)", flush=True)
    bands = [f"{lo}-{hi}" for lo, hi in BANDS]
    full = merit["full"]
    encoder = "+".join(["neighbour"] + [x for x in ("spatial2", "chain") if config.get(x)])
    scan = report.get("scan", {})
    print(f"RESULT name={a.name or Path(a.model).stem} structure={config.get('structure', 'product')}"
          f" sizes={'x'.join(map(str, sizes))} encoder={encoder} H2={full['H2']}"
          f" merit={'/'.join(str(full[b]['merit']) for b in bands)}"
          f" words_m{a.m}_top{a.top}={'/'.join(str(report['words'][b][0]) for b in bands)}"
          f" postings={report['words']['postings_read']}"
          f" scan{a.scan_top}={scan.get('found', 'na')}/{scan.get('need', 'na')}"
          f" macs={report['macs_250']}", flush=True)
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=1))


# the alignment head
ALIGN_LETTERS = 20   # the coarse kernel's 21-letter slot less its unknown letter
COARSE_UNIT = 4      # score units a bit of the coarse tracks' matrices: quarter bits, the amino acids' at the same


def tm_term(d, L):
    """TM-score's term 1 / (1 + (d / d0(L))^2) of aligned pairs at distance d, d0 TM-align's of length L (arrays)."""
    L = np.asarray(L, np.float64)
    d0 = np.maximum(np.where(L > 21, 1.24 * np.cbrt(np.maximum(L - 15, 0)) - 1.8, 0.5), 0.5)
    return 1.0 / (1.0 + (np.asarray(d, np.float64) / d0) ** 2)


def tm_weighted_pairs(pairs, idx, cas, convention):
    """The aligned residue pairs of a PairTable's rows idx (aligned_pairs) and each pair's TM-score term at its
    row's superposition, d0 of the row's longer chain (min-TM's normalisation)"""
    idx, row, p, d = aligned_pairs(pairs, idx, cas, convention)
    c = pairs.cols
    longer = np.maximum(c["qlen"][idx], c["tlen"][idx])[row]
    return idx, row, p, tm_term(d, longer)


def symmetric_joint(x, y, w, k):
    """The weighted joint distribution of letter pairs (x, y) over k letters, symmetrised (numpy, float64)."""
    J = np.bincount(np.asarray(x, np.int64) * k + np.asarray(y, np.int64), weights=w, minlength=k * k).reshape(k, k)
    J = J + J.T
    return J / max(J.sum(), 1e-300)


def joint_mi_bits(P):
    """The mutual information (bits) of a joint distribution P [k, k] with marginals P's row sums."""
    m = P.sum(1)
    nz = P > 0
    return float((P[nz] * np.log2(P[nz] / np.outer(m, m)[nz])).sum())


def log_odds_matrix(x, y, w, k):
    """The coarse alignment's matrix of a track (one construction for every candidate)"""
    raw = np.bincount(np.asarray(x, np.int64) * k + np.asarray(y, np.int64), weights=w, minlength=k * k).reshape(k, k)
    J = raw + raw.T + 1.0
    P = J / J.sum()
    m = P.sum(1)
    lo = np.log2(P / np.outer(m, m))
    M = np.rint(COARSE_UNIT * lo).astype(np.int16)
    return M, {"mi_bits": round(joint_mi_bits(P), 4), "expected_bits": round(float((np.outer(m, m) * M).sum()) / COARSE_UNIT, 4),
               "diag_bits_mean": round(float(np.diag(M).mean()) / COARSE_UNIT, 3), "max_bits": float(M.max()) / COARSE_UNIT,
               "min_bits": float(M.min()) / COARSE_UNIT, "letters_used": int(((raw + raw.T).sum(1) > 0).sum()),
               "weight": round(float(w.sum()), 1)}


def align_head_class():
    import torch
    from torch import nn

    class AlignHead(nn.Module):
        """The alignment head: the trunk's standardised states through one residual MLP block at the trunk's width,
        then `letters` logits."""

        def __init__(self, hidden, letters=ALIGN_LETTERS, source="trunk"):
            super().__init__()
            self.config = {"hidden": hidden, "letters": letters, "source": source}
            # the neighbour layer's states carry no running statistics: the head normalises them itself
            self.norm = nn.LayerNorm(hidden) if source == "first" else nn.Identity()
            self.fc1 = nn.Linear(hidden, hidden)
            self.fc2 = nn.Linear(hidden, hidden)
            self.out = nn.Linear(hidden, letters)

        def forward(self, z):
            z = self.norm(z)
            return self.out(z + self.fc2(torch.nn.functional.gelu(self.fc1(z))))
    return AlignHead


def standardized(model, z):
    """The trunk's states z [..., hidden] standardised by the model's running statistics (the heads' input)."""
    import torch
    if not model.state_norm:
        raise SystemExit("the alignment head reads a trunk trained with standardised states (state_norm)")
    return (z - model.state_mean.to(z.dtype)) * torch.rsqrt(model.state_var + 1e-5).to(z.dtype)


def trunk_states(model, X, M, bf16=True, first=False, amino=None):
    """The trunk's residue states [B, L, hidden] (float32) of padded CA X with mask M, as encode reads them; first:
    the neighbour layer's."""
    import torch
    features = featurize(X, M, model.config.get("neighbours", K), index=model.needs_index)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=X.is_cuda and bf16):
        z = model.trunk(*features[:3], index=features[3] if model.needs_index else None, mask=M, first=first, amino=amino)
    return z.float()


def head_input(model, head, X, M, bf16=True):
    """The alignment head's input: the trunk's standardised states, or the neighbour layer's (source "first")."""
    if head.config.get("source", "trunk") == "first":
        return trunk_states(model, X, M, bf16, first=True)
    return standardized(model, trunk_states(model, X, M, bf16))


def load_align_head(blob, device="cuda"):
    """The alignment head a model file carries (align-head), in eval mode."""
    if "align_head" not in blob:
        raise SystemExit("the model has no alignment head (learned_letters.py align-head)")
    h = blob["align_head"]
    head = align_head_class()(h["config"]["hidden"], h["config"]["letters"], h["config"].get("source", "trunk")).to(device)
    head.load_state_dict(h["state"])
    head.eval()
    return head


def align_letters(model_path, cas, device="cuda", bf16=True):
    """The alignment head's letters of every structure, one concatenated uint8 array, and the lengths."""
    import torch
    blob = model_blob(model_path)
    model = load_model(model_path, device)
    head = load_align_head(blob, device)
    lens = np.array([len(c) for c in cas], np.int64)
    offs = np.r_[0, np.cumsum(lens)]
    out = np.empty(int(offs[-1]), np.uint8)
    with torch.no_grad():
        for idx in batches_by_length(lens):
            idx = np.asarray(idx)
            X, M = pad(cas, idx, device)
            lg = head(head_input(model, head, X, M, bf16))
            hard = lg.argmax(-1).to(torch.uint8)
            for r, i in enumerate(idx.tolist()):
                out[offs[i]:offs[i + 1]] = hard[r, :lens[i]].cpu().numpy()
    return out, lens


def soft_mi(pq, pt, w):
    """The mutual information (nats) of the soft letters of aligned residue pairs: P = sum_n w_n p_q,n p_t,n^T over
    the pairs, symmetrised, against its marginals (torch)."""
    import torch
    J = (w[:, None] * pq).T @ pt
    P = (J + J.T) / (2 * w.sum())
    m = P.sum(1)
    return (P * (torch.log(P + 1e-12) - torch.log(m[:, None] * m[None, :] + 1e-12))).sum()


def align_head(a) -> None:
    """Trains the alignment head on a frozen trunk (word head and trunk byte-identical)"""
    import torch
    data = Path(a.data)
    blob = model_blob(a.model)
    model = load_model(a.model)
    for p in model.parameters():
        p.requires_grad_(False)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    t0 = time.perf_counter()
    pairs = PairTable([data / name for name in a.pairs])
    perm = np.arange(len(pairs))
    rng.shuffle(perm)
    wanted = set(pairs.cols["query"]) | set(pairs.cols["target"])
    cas, _ss = structures(str(data / "pool-clean"), wanted)
    conv = tuple(json.loads((data / "convention.json").read_text()).values())
    by_query = rows_by_query(pairs, perm, cas, True)
    queries = list(by_query)
    names = list(cas)
    index = {n: i for i, n in enumerate(names)}
    cache = NeighbourCache([cas[n] for n in names], model.config.get("neighbours", K))
    print(f"pairs {len(pairs)}, queries {len(queries)}, structures {len(names)} in {time.perf_counter() - t0:.0f} s",
          flush=True)
    head = align_head_class()(model.config["hidden"], a.letters, a.source).cuda()
    first = a.source == "first"
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    val = align_validation(Path(a.holdout), a.val_rows) if a.holdout else None
    log = []
    for step in range(a.steps):
        qs = rng.choice(len(queries), a.batch_queries, replace=False)
        batch = []
        for i in qs:
            v = by_query[queries[i]]
            batch += [v[j] for j in rng.choice(len(v), min(a.per_query, len(v)), replace=False)]
        idx, row, p, w = tm_weighted_pairs(pairs, batch, cas, conv)
        names_b = sorted(set(pairs.cols["query"][idx]) | set(pairs.cols["target"][idx]))
        local = {n: i for i, n in enumerate(names_b)}
        ids = np.array([index[n] for n in names_b])
        lens = np.array([len(cas[n]) for n in names_b])
        zs, starts = [], np.zeros(len(names_b), np.int64)
        at = 0
        with torch.no_grad():
            for chunk in batches_by_length(lens, a.cells):
                features, M = cache.features(ids[chunk], model.needs_index)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
                    z = model.trunk(*features[:3], index=features[3] if model.needs_index else None, mask=M, first=first)
                zs.append(z[M].float())
                for i in chunk:
                    starts[i] = at
                    at += lens[i]
        z = torch.cat(zs) if first else standardized(model, torch.cat(zs))
        qi = starts[np.array([local[n] for n in pairs.cols["query"][idx]])[row]] + p[:, 0]
        ti = starts[np.array([local[n] for n in pairs.cols["target"][idx]])[row]] + p[:, 1]
        gq, gt = torch.as_tensor(qi, device="cuda"), torch.as_tensor(ti, device="cuda")
        wt = torch.as_tensor(w, device="cuda", dtype=torch.float32)
        prob = torch.softmax(head(z), -1)
        mi = soft_mi(prob[gq], prob[gt], wt)
        loss = -mi
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == a.steps - 1:
            with torch.no_grad():
                hard = prob.argmax(-1)
                P = symmetric_joint(hard[gq].cpu().numpy(), hard[gt].cpu().numpy(), w, a.letters)
                marg = prob.mean(0)
                rec = {"step": step, "soft_mi_bits": round(float(mi) / math.log(2), 4),
                       "hard_mi_bits": round(joint_mi_bits(P), 4),
                       "used": int((torch.bincount(hard, minlength=a.letters) > 0).sum()),
                       "soft_entropy_bits": round(float(-(marg * torch.log2(marg + 1e-12)).sum()), 4),
                       "pairs": len(w), "residues": len(z)}
            if val is not None and (step % a.val_every == 0 or step == a.steps - 1):
                rec["val_hard_mi_bits"] = align_validation_mi(model, head, val)
            log.append(rec)
            print(json.dumps(rec), flush=True)
    after = model.state_dict()
    if set(after) != set(before) or not all(torch.equal(before[k], after[k]) for k in before):
        raise RuntimeError("the trunk or the word head changed while the alignment head trained")
    blob["align_head"] = {"config": head.config, "state": {k: v.cpu() for k, v in head.state_dict().items()},
                          "log": log, "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()
                                               if k != "fn"}}
    torch.save(blob, a.out)
    print("saved", a.out, flush=True)


def align_validation(data, limit):
    """The first `limit` holdout truth rows' structures and their aligned pairs with TM weights (the alignment
    head's monitor)."""
    rows = PairTable([data / "truth.tsv"], limit=limit)
    cas, _ss = structures(str(data / "truth-targets"), set(rows.cols["query"]) | set(rows.cols["target"]))
    conv = tuple(json.loads((data / "convention.json").read_text()).values())
    idx, row, p, w = tm_weighted_pairs(rows, np.arange(len(rows)), cas, conv)
    names = sorted(cas)
    index = {n: i for i, n in enumerate(names)}
    lens = np.array([len(cas[n]) for n in names], np.int64)
    offs = np.r_[0, np.cumsum(lens)[:-1]]
    qi = offs[np.array([index[n] for n in rows.cols["query"][idx]], np.int64)[row]] + p[:, 0]
    ti = offs[np.array([index[n] for n in rows.cols["target"][idx]], np.int64)[row]] + p[:, 1]
    print(f"alignment validation: {len(rows)} truth rows, {len(names)} structures, {len(w)} aligned pairs", flush=True)
    return {"cas": [cas[n] for n in names], "qi": qi, "ti": ti, "w": w}


def align_validation_mi(model, head, val):
    """The hard letters' TM-weighted mutual information (bits) on the validation pairs."""
    import torch
    cas = val["cas"]
    lens = np.array([len(c) for c in cas], np.int64)
    offs = np.r_[0, np.cumsum(lens)]
    flat = np.empty(int(offs[-1]), np.int64)
    head.eval()
    with torch.no_grad():
        for idx in batches_by_length(lens):
            idx = np.asarray(idx)
            X, M = pad(cas, idx, "cuda")
            hard = head(head_input(model, head, X, M)).argmax(-1)
            for r, i in enumerate(idx.tolist()):
                flat[offs[i]:offs[i + 1]] = hard[r, :lens[i]].cpu().numpy()
    head.train()
    return round(joint_mi_bits(symmetric_joint(flat[val["qi"]], flat[val["ti"]], val["w"], head.config["letters"])), 4)


def coarse_matrices(a) -> None:
    """The coarse alignment's matrices of a model's tracks (log_odds_matrix)"""
    import torch
    data = Path(a.data)
    rng = np.random.default_rng(a.seed)
    pairs = PairTable([data / a.pair_file])
    take = np.sort(rng.choice(len(pairs), min(a.rows, len(pairs)), replace=False))
    wanted = set(pairs.cols["query"][take]) | set(pairs.cols["target"][take])
    cas, _ss = structures(str(data / "pool-clean"), wanted)
    conv = tuple(json.loads((data / "convention.json").read_text()).values())
    idx, row, p, w = tm_weighted_pairs(pairs, take, cas, conv)
    names = sorted(cas)
    index = {n: i for i, n in enumerate(names)}
    lens = np.array([len(cas[n]) for n in names], np.int64)
    offs = np.r_[0, np.cumsum(lens)[:-1]]
    qi = offs[np.array([index[n] for n in pairs.cols["query"][idx]], np.int64)[row]] + p[:, 0]
    ti = offs[np.array([index[n] for n in pairs.cols["target"][idx]], np.int64)[row]] + p[:, 1]
    blob = model_blob(a.model)
    t0 = time.perf_counter()
    model = load_model(a.model)
    amino = structure_amino(data / "pool-clean", cas) if model.amino is not None else None
    flat, _lens = letters_flat(model, [cas[n] for n in names], bf16=not getattr(a, "fp32", False),
                               amino=[amino[n] for n in names] if amino else None)
    out = {"word": [], "rows": int(len(idx)), "pairs": int(len(w)), "unit": COARSE_UNIT, "stats": {"word": []}}
    for f, (track, size) in enumerate(zip(flat, blob["config"]["sizes"])):
        m, st = log_odds_matrix(track[qi], track[ti], w, size)
        out["word"].append(m)
        out["stats"]["word"].append(st)
        print(f"word factor {f} ({size} letters): {st}", flush=True)
    if "align_head" in blob:
        al, _lens = align_letters(a.model, [cas[n] for n in names])
        m, st = log_odds_matrix(al[qi], al[ti], w, blob["align_head"]["config"]["letters"])
        out["align"] = [m]
        out["stats"]["align"] = [st]
        print(f"alignment head ({blob['align_head']['config']['letters']} letters): {st}", flush=True)
    print(f"letters and matrices of {len(names)} structures, {len(w)} aligned pairs in {time.perf_counter() - t0:.0f} s",
          flush=True)
    blob["coarse_matrices"] = out
    torch.save(blob, a.out or a.model)
    print("saved", a.out or a.model, flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--hidden", type=int, default=96)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--tau0", type=float, default=1.0)
    t.add_argument("--tau1", type=float, default=0.2)
    t.add_argument("--batch-queries", type=int, default=48)
    t.add_argument("--per-query", type=int, default=8)
    t.add_argument("--cells", type=float, default=CELLS)
    t.add_argument("--seed", type=int, default=20261015)
    t.add_argument("--sizes", type=int, nargs="+", default=list(SIZES),
                   help="each factor's or level's letters (20 15 by default, 3Di's and contact5d's sizes)")
    t.add_argument("--structure", choices=("product", "residual"), default="product",
                   help="independent factors (one: a flat alphabet), or levels each conditioned on the previous")
    t.add_argument("--objective", choices=("bigram", "unigram", "contrastive", "collision"), default="bigram",
                   help="the seed objective: bigram (default), unigram, contrastive or collision")
    t.add_argument("--background", type=int, default=200_000, help="collision: random window pairs a step")
    t.add_argument("--balance", type=float, default=0.0,
                   help="collision: weight of each factor's usage entropy deficit (0: off)")
    t.add_argument("--letter-dim", type=int, default=0, help="each factor's letter vector size for the scan (0: none)")
    t.add_argument("--scan-weight", type=float, default=1.0, help="collision: weight of the scan term")
    t.add_argument("--scan-anchors", type=int, default=2048, help="collision: aligned residues the scan term reads")
    t.add_argument("--chain", action="store_true", help="one attention block along the chain on the neighbour layer")
    t.add_argument("--amino-dim", type=int, default=0, help="optional learned residue embedding concatenated to local features")
    t.add_argument("--amino-masking", choices=("none", "chain", "residue"), default="none",
                   help="optional probability-0.5 learned AA mask during word training")
    t.add_argument("--sequence-radius", type=int, default=0, help="optional local attention radius in residues")
    t.add_argument("--use-stored-convention", action="store_true", help="keep the prepared pair convention read-only")
    t.add_argument("--checkpoint-trunk", action="store_true", help="recompute trunk activations during the backward pass")
    t.add_argument("--spatial2", action="store_true", help="a second message-passing layer over the neighbours' states")
    t.add_argument("--crop-weight", type=float, default=0.0, help="collision: weight of the cropping-consistency term")
    t.add_argument("--crop-structures", type=int, default=16, help="chains cropped a step for the consistency term")
    t.add_argument("--resample", action="store_true",
                   help="each step draws --per-query of a query's pairs at min-TM >= 0.4 afresh (default: its first)")
    t.add_argument("--negatives", help="a negatives table in --data (hard-negatives.tsv) whose structures join batches")
    t.add_argument("--negatives-per-query", type=int, default=2, help="hard negatives drawn per query a step")
    t.add_argument("--neighbours", type=int, default=K, help="non-local neighbours read (16; 1 as 3Di; 0 local alone)")
    t.add_argument("--no-joint", action="store_true", help="the tracks' own log-odds only, no joint collision term")
    t.add_argument("--word-k", type=int, default=2,
                   help="the seed objective's word length: 2 the bigram log-odds (the default), k >= 3 k-letter words")
    t.add_argument("--holdout", help="a truth set (truth.tsv, truth-targets) whose merit is logged during training")
    t.add_argument("--val-rows", type=int, default=20000, help="the holdout's first truth rows the validation reads")
    t.add_argument("--val-every", type=int, default=250, help="steps between validations")
    t.add_argument("--bf16", action="store_true", help="the trunk in bfloat16 autocast, the codes in float32")
    t.add_argument("--pairs", nargs="+", default=["pairs.tsv"],
                   help="the pair tables in --data trained on (train.collect exact's pairs-train.tsv)")
    h = sub.add_parser("align-head", help="the alignment head on a frozen trunk (the coarse alignment's letters)")
    h.add_argument("--data", required=True)
    h.add_argument("--model", required=True, help="the trunk and word head (a trained code)")
    h.add_argument("--out", required=True)
    h.add_argument("--steps", type=int, default=3000)
    h.add_argument("--lr", type=float, default=2e-3)
    h.add_argument("--batch-queries", type=int, default=48)
    h.add_argument("--per-query", type=int, default=8)
    h.add_argument("--cells", type=float, default=CELLS)
    h.add_argument("--seed", type=int, default=20261015)
    h.add_argument("--letters", type=int, default=ALIGN_LETTERS)
    h.add_argument("--pairs", nargs="+", default=["pairs-train.tsv"], help="the pair tables in --data trained on")
    h.add_argument("--source", choices=("trunk", "first"), default="trunk",
                   help="the head's input: the trunk's states, or the neighbour layer's (before the second spatial layer)")
    h.add_argument("--holdout", help="a truth set whose letters' mutual information is logged during training")
    h.add_argument("--val-rows", type=int, default=20000)
    h.add_argument("--val-every", type=int, default=250)
    h.add_argument("--bf16", action="store_true", help="the trunk in bfloat16 autocast, the head in float32")
    h.set_defaults(fn=align_head)
    cm = sub.add_parser("coarse-matrices", help="the coarse alignment's matrices of the word and alignment heads")
    cm.add_argument("--data", required=True)
    cm.add_argument("--model", required=True)
    cm.add_argument("--out", help="the model written with its matrices (default: in place)")
    cm.add_argument("--rows", type=int, default=50000, help="pair rows whose aligned residues are counted")
    cm.add_argument("--pair-file", default="pairs-train.tsv")
    cm.add_argument("--seed", type=int, default=0)
    cm.add_argument("--fp32", action="store_true", help="compute letters without bf16 autocast")
    cm.set_defaults(fn=coarse_matrices)
    sm = sub.add_parser("system-model", help="the system's one model file: trunk, word head, the coarse alignment's matrices and gaps")
    sm.add_argument("--model", required=True, help="a model with coarse_matrices and coarse_gaps (frame_seeds.py fit-gaps)")
    sm.add_argument("--out", required=True)
    sm.set_defaults(fn=system_model)
    vh = sub.add_parser("vector-head", help="the system model with its vector head (segment_vectors.py train) added")
    vh.add_argument("--model", required=True, help="the system model the head was trained on")
    vh.add_argument("--head", required=True, help="segment_vectors.py train's head")
    vh.add_argument("--out", required=True)
    vh.set_defaults(fn=add_vector_head)
    m = sub.add_parser("matrices")
    m.add_argument("--data", required=True)
    m.add_argument("--model", required=True)
    m.add_argument("--pairs", type=int, default=50000)
    m.add_argument("--pair-file", default="pairs.tsv", help="the pair table in --data the matrices are counted on")
    m.set_defaults(fn=matrices)
    e = sub.add_parser("metrics")
    e.add_argument("--data", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--report")
    e.add_argument("--name", help="the configuration's name on the RESULT line (default: the model's file name)")
    e.add_argument("--m", type=int, default=64, help="the postings budget: occurrences a word read may have at most")
    e.add_argument("--top", type=int, default=100, help="targets listed by the word hits")
    e.add_argument("--kmax", type=int, default=6, help="the longest word in letters")
    e.add_argument("--scan-top", type=int, default=500, help="targets listed by the scan")
    e.add_argument("--reproduce", action="store_true", help="also the words at scan_mates' derived budget")
    e.set_defaults(fn=metrics)
    for name, fn in (("audit", audit), ("words", words)):
        s = sub.add_parser(name)
        s.add_argument("--data", required=True)
        s.add_argument("--model")
        s.add_argument("--report")
        s.set_defaults(fn=fn)
    a = p.parse_args(argv)
    if a.cmd == "train":
        train(a)
    else:
        a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
