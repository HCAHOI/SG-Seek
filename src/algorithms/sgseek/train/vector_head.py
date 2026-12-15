#!/usr/bin/env python3
"""Train segment pooling heads and evaluate their retrieval and native implementation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np


MIN_DOMAIN = 40          # the segment index's segment minimum (build_index.py)
BANDS = ((0.3, 0.4), (0.4, 0.5), (0.5, 0.7), (0.7, 1.01))
OVERALL = 0.5            # "all": the partners at min-TM >= OVERALL
PROGRES_BYTES = 128 * 2  # a Progres segment vector: 128 fp16


# sets
def holdout(data):
    """Targets (names, CA), queries (names, CA) and the truth {query name: {target index: min-TM}} of a truth dir."""
    from algorithms.sgseek.index import learned_letters as ll
    rows, names, cas = ll.holdout_set(data)
    qcas, _ = ll.structures(str(data / "truth-queries"), None)
    qnames = sorted(qcas)
    return names, [cas[n] for n in names], qnames, [qcas[n] for n in qnames], truth_of(rows.cols, names)


def train_check(data3, queries=200, targets=20000, seed=0):
    """The holdout's shape on training data: `queries` of data3's pair queries and a random `targets` of the pool
    (the queries included), the truth from pairs-train.tsv (complete above min-TM 0.4 within the pool)."""
    from algorithms.sgseek.index import learned_letters as ll
    pairs = ll.PairTable([data3 / "pairs-train.tsv"])
    rng = np.random.default_rng(seed)
    qnames = sorted(rng.choice(sorted(set(pairs.cols["query"])), queries, replace=False).tolist())
    with open(data3 / "pool-clean.lookup") as f:
        pool = sorted({line.split("\t")[1] for line in f} - set(qnames))
    names = sorted(set(qnames) | set(rng.choice(pool, targets - queries, replace=False).tolist()))
    cas, _ = ll.structures(str(data3 / "pool-clean"), set(names))
    names = [n for n in names if n in cas]
    return names, [cas[n] for n in names], qnames, [cas[n] for n in qnames], truth_of(pairs.cols, names)


def homologue_check(pairs, pool, queries_from, targets=20000, seed=0):
    """Homologues as the truth (the homologs step's pairs.npz"""
    from algorithms.sgseek.index import learned_letters as ll
    name = {}
    with open(pool + ".lookup") as f:
        for line in f:
            k, n = line.split("\t")[:2]
            name[int(k)] = n
    wanted = set(Path(queries_from).read_text().split())
    z = np.load(pairs)
    tm = np.minimum(z["tmq"], z["tmr"])
    rows = [(name[q], name[t], float(m)) for q, t, m in zip(z["q"].tolist(), z["t"].tolist(), tm.tolist())
            if q != t and name.get(q) in wanted and t in name]
    qnames = sorted({q for q, _, _ in rows})
    need = set(qnames) | {t for _, t, _ in rows}
    rng = np.random.default_rng(seed)
    rest = sorted(set(name.values()) - need)
    names = sorted(need | set(rng.choice(rest, max(0, targets - len(need)), replace=False).tolist()))
    cas, _ = ll.structures(pool, set(names))
    names = [n for n in names if n in cas]
    index = {n: i for i, n in enumerate(names)}
    truth: dict[str, dict[int, float]] = {}
    for q, t, m in rows:
        if t in index:
            truth.setdefault(q, {})[index[t]] = max(m, truth.get(q, {}).get(index[t], 0.0))
    return names, [cas[n] for n in names], qnames, [cas[n] for n in qnames], truth


def scop_check(manifest, pool, query_db):
    """SCOP140 as a retrieval diagnostic: its queries against every chain of its database, the evaluator's labels
    as the truth placed in the bands (fold-only members in 0.3–0.4, superfamily in 0.4–0.5, family in 0.5–0.7)."""
    from algorithms.sgseek.index import learned_letters as ll
    man = json.loads(Path(manifest).read_text())
    ev = Path(manifest).parent / "evaluation"
    queries = [l.split()[2] for l in (ev / "scope_140_targets.list").read_text().splitlines() if len(l.split()) >= 3]
    band = {"1": 0.35, "2": 0.45, "3": 0.6}
    cas, _ = ll.structures(pool, None)
    names = sorted(cas)
    index = {n: i for i, n in enumerate(names)}
    qcas, _ = ll.structures(query_db, None)
    qcas = {n.split(".")[0]: c for n, c in qcas.items()}
    truth: dict[str, dict[int, float]] = {}
    for line in (ev / "combinetable.pdb70").read_text().splitlines():
        f = line.split()
        if len(f) < 2 or f[0] not in index:
            continue
        for ix, ch in enumerate(f[1]):
            if ch in band and ix < len(queries):
                truth.setdefault(queries[ix], {})[index[f[0]]] = band[ch]
    qnames = [q for q in queries if q in qcas and q in truth]
    del man
    return names, [cas[n] for n in names], qnames, [qcas[n] for n in qnames], truth


def truth_of(c, names):
    index = {n: i for i, n in enumerate(names)}
    truth: dict[str, dict[int, float]] = {}
    for q, t, tm in zip(c["query"], c["target"], np.minimum(c["qtmscore"], c["ttmscore"]).tolist()):
        if q != t and t in index:
            truth.setdefault(q, {})[index[t]] = tm
    return truth


def recall(lists, qnames, truth):
    """Found / needed partners by band and overall (min-TM >= OVERALL) in each query's list."""
    out = {f"{lo}-{hi}": [0, 0] for lo, hi in BANDS}
    for q, row in zip(qnames, lists):
        got = set(row.tolist())
        for t, tm in truth.get(q, {}).items():
            for lo, hi in BANDS:
                if lo <= tm < hi:
                    out[f"{lo}-{hi}"][1] += 1
                    out[f"{lo}-{hi}"][0] += t in got
    top = [out[f"{lo}-{hi}"] for lo, hi in BANDS if lo >= OVERALL]
    out["all"] = [sum(v[0] for v in top), sum(v[1] for v in top)]
    return out


# segments
def segment_table(cas):
    """The index's segments of each chain: owner, start, end (int64), grouped by chain in input order."""
    from algorithms.sgseek import segment_index as si
    order = np.argsort([len(a) for a in cas], kind="stable")
    ordered = [cas[i] for i in order]
    found = []
    for i, j in si.batches([len(a) for a in ordered], lambda n: n * n, 65536 * 512):
        found += si.split(ordered[i:j], MIN_DOMAIN, 0, fused_contacts=True)
    per = [None] * len(cas)
    for k, i in enumerate(order.tolist()):
        per[i] = found[k]
    owner = np.repeat(np.arange(len(cas)), [len(s) for s in per])
    start = np.array([s for ss in per for s, _ in ss], np.int64)
    end = np.array([e for ss in per for _, e in ss], np.int64)
    return owner, start, end


def segment_rows(offs, owner, start, end, device="cuda"):
    """The flat state rows of segments (owner, start, end) and each row's segment."""
    import torch
    n = torch.as_tensor(end - start, device=device)
    seg = torch.repeat_interleave(torch.arange(len(n), device=device), n)
    first = torch.as_tensor(offs[owner] + start, device=device)
    within = torch.arange(int(n.sum()), device=device) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
    return first[seg] + within, seg


def chunks_of(lengths, rows):
    """[i, j) spans of consecutive segments of at most `rows` residues together (one segment at least)."""
    i, total, out = 0, 0, []
    for j, n in enumerate(lengths.tolist()):
        if total and total + n > rows:
            out.append((i, j))
            i, total = j, 0
        total += n
    out.append((i, len(lengths)))
    return out


# states
def chain_states(model, cas, dtype=None, device="cuda", bf16=True, amino=None):
    """The trunk's standardised residue states of every chain (the trunk in bfloat16 autocast unless bf16=False),
    rows flat in input order, and each chain's first row."""
    from algorithms.sgseek.index import learned_letters as ll
    import torch
    lens = np.array([len(c) for c in cas], np.int64)
    offs = np.r_[0, np.cumsum(lens)[:-1]]
    hidden = model.config["hidden"]
    Z = torch.empty((int(lens.sum()), hidden), device=device, dtype=dtype or torch.float32)
    with torch.no_grad():
        for idx in ll.batches_by_length(lens, residues=ll.trunk_chunk_residues(model.config)):
            X, M = ll.pad(cas, idx, device)
            aa = ll.pad_amino(amino, idx, X.shape[1], X.device) if amino is not None else None
            z = ll.standardized(model, ll.trunk_states(model, X, M, bf16=bf16, amino=aa))
            rows = torch.as_tensor(np.concatenate([np.arange(offs[i], offs[i] + lens[i]) for i in idx]), device=device)
            Z[rows] = z[M].to(Z.dtype)
    return Z, offs


# MUVERA
class FDE:
    """MUVERA's fixed-dimensional encoding (Dhulipala et al."""

    def __init__(self, dim, k_sim, d_proj, reps, final=0, seed=0, device="cuda"):
        import torch
        g = torch.Generator().manual_seed(seed)
        self.dim, self.k, self.d_proj, self.reps, self.B = dim, k_sim, d_proj, reps, 2 ** k_sim
        self.G = torch.randn(reps, dim, max(k_sim, 1), generator=g).to(device)
        self.S = None if d_proj == dim else (
            (torch.randint(0, 2, (reps, dim, d_proj), generator=g) * 2 - 1).float() / math.sqrt(d_proj)).to(device)
        width = reps * self.B * d_proj
        self.F = None if not final or final == width else (
            (torch.randint(0, 2, (width, final), generator=g) * 2 - 1).float() / math.sqrt(final)).to(device)
        self.size = final or width
        self.popcount = torch.tensor([bin(i).count("1") for i in range(self.B)], device=device)
        self.config = {"k_sim": k_sim, "d_proj": d_proj, "reps": reps, "final": final or 0, "seed": seed,
                       "size": self.size}

    def encode(self, x, seg, n, query):
        """x [R, dim] the rows of n sets, seg [R] each row's set -> [n, size]."""
        import torch
        out = []
        for r in range(self.reps):
            if self.k:
                bits = (x @ self.G[r][:, :self.k] > 0).long()
                code = (bits << torch.arange(self.k, device=x.device)).sum(-1)
            else:
                code = torch.zeros(len(x), dtype=torch.long, device=x.device)
            px = x if self.S is None else x @ self.S[r]
            cell = seg * self.B + code
            agg = torch.zeros((n * self.B, px.shape[1]), device=x.device).index_add_(0, cell, px)
            if not query:
                count = torch.bincount(cell, minlength=n * self.B)
                agg /= count.clamp(min=1)[:, None].to(agg.dtype)
                empty = count == 0
                if bool(empty.any()):
                    buckets = torch.arange(self.B, device=x.device)
                    ham = self.popcount[code[:, None] ^ buckets[None, :]]                    # [R, B]
                    key = ham * len(x) + torch.arange(len(x), device=x.device)[:, None]
                    best = torch.full((n * self.B,), torch.iinfo(torch.int64).max, device=x.device)
                    best.scatter_reduce_(0, (seg[:, None] * self.B + buckets[None, :]).reshape(-1), key.reshape(-1),
                                         "amin")
                    agg[empty] = px[best[empty] % len(x)]
            out.append(agg.reshape(n, -1))
        out = torch.cat(out, 1)
        return out if self.F is None else out @ self.F


# the pooling head
def head_class():
    import torch
    from torch import nn

    class PoolHead(nn.Module):
        """Attention pooling of a set's standardised residue states"""

        def __init__(self, hidden=96, width=192, heads=4, out=128):
            super().__init__()
            self.config = {"hidden": hidden, "width": width, "heads": heads, "out": out}
            self.pre = nn.Sequential(nn.Linear(hidden, width), nn.GELU(), nn.Linear(width, width))
            self.att = nn.Linear(width, heads)
            self.proj = nn.Linear(heads * width, out)
            self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

        def forward(self, x, seg, n):
            e = self.pre(x)
            a = self.att(e).float()
            H = a.shape[1]
            top = torch.full((n, H), -float("inf"), device=x.device).scatter_reduce(
                0, seg[:, None].expand(-1, H), a.detach(), "amax")
            w = torch.exp(a - top[seg])
            den = torch.zeros((n, H), device=x.device).index_add(0, seg, w)
            pooled = torch.zeros((n, H, e.shape[1]), device=x.device).index_add(
                0, seg, w[:, :, None] * e.float()[:, None, :]) / den[:, :, None]
            return nn.functional.normalize(self.proj(pooled.reshape(n, -1)), dim=-1)
    return PoolHead


def load_head(path, device="cuda"):
    """A trained head (train's file), or the vector head a model file carries (learned_letters.py vector-head)."""
    import torch
    blob = torch.load(path, map_location=device, weights_only=False)
    blob = blob.get("vector_head", blob)
    head = head_class()(**blob["config"]).to(device)
    head.load_state_dict(blob["state"])
    head.eval()
    return head


# vectors
def set_vectors(Z, offs, owner, start, end, encode, rows=1 << 21, half=True):
    """encode(x, seg, n) of each segment's states, in chunks of about `rows` residues, as fp16 [segments, size]
    (float32 with half=False)."""
    import torch
    out = []
    with torch.no_grad():
        for i, j in chunks_of(end - start, rows):
            r, seg = segment_rows(offs, owner[i:j], start[i:j], end[i:j], Z.device)
            v = encode(Z[r].float(), seg, j - i)
            out.append(v.half() if half else v.float())
    return torch.cat(out)


def progres_targets(weights, tcas, owner, start, end):
    """Progres's segment vectors as the index holds them: each segment embedded standalone in bf16, the segments in
    length order, fp16."""
    import torch
    from algorithms.sgseek import segment_index as si
    items = sorted(range(len(owner)), key=lambda k: end[k] - start[k])
    emb = si.Embedder(weights, "bf16", 65536, fused_contacts=True)
    E = emb.embed_all([tcas[owner[k]][start[k]:end[k]] for k in items]).half()
    T = torch.empty_like(E)
    T[torch.as_tensor(items, dtype=torch.long, device=E.device)] = E
    return T


def progres_queries(weights, qcas, qnames):
    """The queries' vectors as the segment search makes them: whole chains in fp32, embedded by length then name,
    fp16; rows in input order."""
    import torch
    from algorithms.sgseek import segment_index as si
    order = sorted(range(len(qcas)), key=lambda i: (len(qcas[i]), qnames[i]))
    emb = si.Embedder(weights, "fp32", 65536)
    E = emb.embed_all([qcas[i] for i in order]).half()
    Q = torch.empty_like(E)
    Q[torch.as_tensor(order, dtype=torch.long, device=E.device)] = E
    return Q


def top_lists(Q, T, owner, n_targets, top, exclude, scores=None):
    """Each query's first `top` targets by its best segment's score Q @ T (fp16 operands, fp32 scores), or by
    scores [queries, segments], excluding exclude[q] (-1: none)."""
    import torch
    dev = T.device if T is not None else scores.device
    own = torch.as_tensor(owner, device=dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(Q) if Q is not None else len(scores), 16):
            sim = (Q[i:i + 16] @ T.T).float() if scores is None else scores[i:i + 16]
            best = torch.full((sim.shape[0], n_targets), -float("inf"), device=dev)
            best.scatter_reduce_(1, own[None].expand_as(sim), sim, "amax")
            ex = torch.as_tensor(exclude[i:i + 16], device=dev)
            has = torch.nonzero(ex >= 0).squeeze(1)
            best[has, ex[has]] = -float("inf")
            out.append(best.topk(min(top, n_targets), dim=1).indices.cpu().numpy())
    return np.concatenate(out)


def chamfer_scores(Zq, qoffs, qlens, Zt, toffs, owner, start, end, cells=2.5e8):
    """The exact Chamfer similarity sum_q max_p <q, p> of each query chain against each segment, [queries,
    segments]: what MUVERA's encoding approximates (a diagnostic, not a vector)."""
    import torch
    out = torch.zeros((len(qlens), len(owner)), device=Zt.device)
    with torch.no_grad():
        for i, j in chunks_of(end - start, int(cells // max(1, int(np.max(qlens))))):
            rows, seg = segment_rows(toffs, owner[i:j], start[i:j], end[i:j], Zt.device)
            P = Zt[rows].float()
            for k in range(len(qlens)):
                sc = Zq[int(qoffs[k]):int(qoffs[k] + qlens[k])].float() @ P.T
                m = torch.full((len(sc), j - i), -float("inf"), device=Zt.device)
                m.scatter_reduce_(1, seg[None].expand_as(sc), sc, "amax")
                out[k, i:j] = m.sum(0)
    return out


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def run_recall(a) -> None:
    import torch
    t0 = time.perf_counter()
    if a.scop:
        names, tcas, qnames, qcas, truth = scop_check(a.scop, a.pool, a.query_db)
        set_name = f"scop140({len(qnames)} queries, {len(names)} targets; bands = fold / superfamily / family)"
    elif a.homologues:
        names, tcas, qnames, qcas, truth = homologue_check(a.homologues, a.pool, a.queries_from, a.check_targets)
        set_name = f"homologues({len(qnames)} queries, {len(names)} targets)"
    elif a.train_check:
        names, tcas, qnames, qcas, truth = train_check(Path(a.train_check), a.check_queries, a.check_targets)
        set_name = f"train-check({a.check_queries} queries, {len(names)} targets)"
    else:
        names, tcas, qnames, qcas, truth = holdout(Path(a.data))
        set_name = f"holdout({len(qnames)} queries, {len(names)} targets)"
    index = {n: i for i, n in enumerate(names)}
    exclude = np.array([index.get(q, -1) for q in qnames], np.int64)
    print(f"{set_name} read in {time.perf_counter() - t0:.0f} s", flush=True)
    t_res, q_res = int(sum(len(c) for c in tcas)), int(sum(len(c) for c in qcas))
    seconds = {}

    def timed(name, f):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = f()
        torch.cuda.synchronize()
        seconds[name] = round(time.perf_counter() - t, 3)
        return out
    owner, start, end = timed("segments", lambda: segment_table(tcas))
    print(f"{len(owner)} segments of {len(names)} targets ({int((end - start).sum())} segment residues, {t_res} chain "
          f"residues)", flush=True)
    if a.method == "progres":
        T = timed("vectors", lambda: progres_targets(a.weights, tcas, owner, start, end))
        Q = timed("query_vectors", lambda: progres_queries(a.weights, qcas, qnames))
        config = {"weights": a.weights, "md5": md5(a.weights)}
    else:
        from algorithms.sgseek.index.learned_letters import load_model
        model = load_model(a.model)
        for p in model.parameters():
            p.requires_grad_(False)
        unit = (lambda x: torch.nn.functional.normalize(x, dim=-1)) if a.unit else (lambda x: x)   # noqa: E731
        if a.method == "muvera":
            fde = FDE(model.config["hidden"], a.k_sim, a.d_proj, a.reps, a.final, a.seed)
            config = {**fde.config, "unit": a.unit}
            t_enc = lambda x, s, n: fde.encode(unit(x), s, n, query=False)    # noqa: E731
            q_enc = lambda x, s, n: fde.encode(unit(x), s, n, query=True)     # noqa: E731
        elif a.method == "chamfer":
            config = {"unit": a.unit}
        else:
            head = load_head(a.head)
            config = {**head.config, "head": a.head, "head_md5": md5(a.head)}
            t_enc = q_enc = lambda x, s, n: head(x, s, n)               # noqa: E731
        config["model"], config["model_md5"] = a.model, md5(a.model)
        Zt, toffs = timed("target_states", lambda: chain_states(model, tcas))
        Zq, qoffs = timed("query_states", lambda: chain_states(model, qcas))
        qlens = np.array([len(c) for c in qcas], np.int64)
        if a.method == "chamfer":
            S = timed("search", lambda: chamfer_scores(unit(Zq), qoffs, qlens, unit(Zt), toffs, owner, start, end))
            Q = T = None
        else:
            T = timed("vectors", lambda: set_vectors(Zt, toffs, owner, start, end, t_enc))
            Q = timed("query_vectors", lambda: set_vectors(Zq, qoffs, np.arange(len(qcas)),
                                                           np.zeros(len(qcas), np.int64), qlens, q_enc))
        del Zt, Zq
    if a.method == "chamfer":
        lists = top_lists(None, None, owner, len(names), a.top, exclude, scores=S)
    else:
        lists = timed("search", lambda: top_lists(Q, T, owner, len(names), a.top, exclude))
    rec = recall(lists, qnames, truth)
    size = int(T.shape[1]) if T is not None else 0
    report = {"name": a.name, "method": a.method, "set": set_name, "top": a.top, "config": config, "size": size,
              "bytes_per_segment": size * 2, "segments": len(owner), "target_residues": t_res,
              "query_residues": q_res, "seconds": seconds,
              "us_per_target_residue": {k: round(1e6 * v / t_res, 3) for k, v in seconds.items()
                                        if k in ("segments", "target_states", "vectors")},
              "us_per_query_residue": {k: round(1e6 * v / q_res, 3) for k, v in seconds.items()
                                       if k in ("query_states", "query_vectors")},
              "recall": rec}
    print(json.dumps(report), flush=True)
    bands = "/".join(f"{rec[k][0]}/{rec[k][1]}" for k in [f"{lo}-{hi}" for lo, hi in BANDS] + ["all"])
    print(f"RESULT name={a.name} method={a.method} size={size} recall{a.top}={bands} "
          f"overall={rec['all'][0] / max(1, rec['all'][1]):.4f}", flush=True)
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=1) + "\n")
    if a.lists:
        np.save(a.lists, lists)


# check
def native_list(library, query_db, index, keys, top, weights=None):
    """sgseek's segment search (sgseek_segment_list, the search's RunSegmentSearch) of every query of query_db:
    the queries' keys and each one's `top` rows of the key map `keys` (-1 past a short list)."""
    import ctypes
    lib = ctypes.CDLL(str(library))
    call = lib.sgseek_segment_list
    call.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_longlong,
                     ctypes.c_longlong, ctypes.c_void_p, ctypes.c_void_p]
    call.restype = ctypes.c_longlong
    with open(str(query_db) + ".index") as f:
        capacity = sum(1 for _ in f)
    qkeys = np.empty(capacity, np.int64)
    targets = np.empty((capacity, top), np.int64)
    n = call(str(query_db).encode(), str(index).encode(), str(keys).encode(), str(weights).encode() if weights else None,
             top, capacity, qkeys.ctypes.data, targets.ctypes.data)
    if n < 0:
        lib.sgseek_error.restype = ctypes.c_char_p
        lib.sgseek_error.argtypes = [ctypes.c_void_p]
        raise RuntimeError(f"sgseek_segment_list: {lib.sgseek_error(None).decode(errors='replace')}")
    return qkeys[:n], targets[:n]


def run_check(a) -> None:
    """A segment index of a sample of the targets by segment_index.build, searched by the system"""
    import torch
    from algorithms.sgseek import segment_index as si
    data, out = Path(a.data), Path(a.out)
    names, tcas, qnames, qcas, truth = holdout(data)
    rng = np.random.default_rng(0)
    if a.sample:
        qset = set(rng.choice(qnames, a.sample_queries, replace=False).tolist())
        rest = [n for n in names if n not in qset]
        sample = sorted(qset | set(rng.choice(rest, a.sample - len(qset), replace=False).tolist()))
    else:
        sample = list(names)
    pool = a.method == "pool"
    started = time.perf_counter()
    built = si.build(argparse.Namespace(db=str(data / "truth-targets"), out=str(out / "segidx"), min_domain=MIN_DOMAIN,
                                        max_depth=0, weights=a.weights, precision="bf16", tokens=65536,
                                        reference=False, vector_model=a.model if pool else None,
                                        library=a.library), sample)
    build_seconds = time.perf_counter() - started
    np.save(out / "keys.npy", np.arange(len(built), dtype=np.int64))
    keyname = {k: n for buf in si.read(str(data / "truth-queries"), keys=True) for k, n, _ in buf}
    started = time.perf_counter()
    if pool:
        qkeys, rows = native_list(a.library, data / "truth-queries", out / "segidx", out / "keys.npy", a.top + 1)
        line = f"native segment search with the index's vector head: {len(qkeys)} queries"
    else:
        got = {}

        def entrance(qkeys, offsets, targets):
            got.update(qkeys=qkeys, offsets=offsets, targets=targets)
        line = si.search_list(str(data / "truth-queries"), str(out / "segidx"), a.top + 1, a.weights, entrance,
                              str(out / "keys.npy"), "fp32")
        qkeys, rows = got["qkeys"], got["targets"].reshape(len(got["qkeys"]), -1)
    search_seconds = time.perf_counter() - started
    print(line, flush=True)
    # this script's path on the sample
    where = {n: i for i, n in enumerate(names)}
    scas = [tcas[where[n]] for n in built]
    owner, start, end = segment_table(scas)
    idx = np.load(out / "segidx" / "owner.npy"), np.load(out / "segidx" / "start.npy"), np.load(out / "segidx" / "end.npy")
    mine = sorted(zip(owner.tolist(), start.tolist(), end.tolist()))
    theirs = sorted(zip(*(x.tolist() for x in idx)))
    report = {"method": a.method, "sample": len(built), "queries": len(qkeys), "segments_index": len(theirs),
              "segments_here": len(mine), "segments_equal": mine == theirs, "build_seconds": round(build_seconds, 2),
              "search_seconds": round(search_seconds, 2)}
    E = torch.as_tensor(np.load(out / "segidx" / "emb.npy"), device="cuda")
    pos = {s: i for i, s in enumerate(zip(*(x.tolist() for x in idx)))}
    perm = torch.as_tensor([pos[s] for s in zip(owner.tolist(), start.tolist(), end.tolist())], device="cuda")
    # the queries in the order the search lists them
    qorder = [keyname[int(k)] for k in qkeys]
    qmap = {n: c for n, c in zip(qnames, qcas)}
    oq = [qmap[n] for n in qorder]
    qlens = np.array([len(c) for c in oq], np.int64)
    if pool:
        from algorithms.sgseek.index.learned_letters import load_model
        model = load_model(a.model)
        head = load_head(a.model)
        enc = lambda x, s, n: head(x, s, n)   # noqa: E731
        here = {}
        for tag, bf16 in (("fp32", False), ("bf16", True)):
            Zt, toffs = chain_states(model, scas, bf16=bf16)
            Zq, qoffs = chain_states(model, oq, bf16=bf16)
            here[tag] = (set_vectors(Zt, toffs, owner, start, end, enc),
                         set_vectors(Zq, qoffs, np.arange(len(oq)), np.zeros(len(oq), np.int64), qlens, enc))
            del Zt, Zq
        T, Q = here["fp32"]
        T2, Q2 = here["bf16"]   # as recall's pool path runs (the trunk in bfloat16 autocast)
    else:
        T = T2 = progres_targets(a.weights, scas, owner, start, end)
        Q = Q2 = progres_queries(a.weights, oq, qorder)
    for tag, X in (("", T), ("_bf16", T2)):
        cos = torch.nn.functional.cosine_similarity(X.float(), E[perm].float(), dim=1)
        report[f"vector_cosine_min{tag}"] = float(cos.min())
        report[f"vector_cosine_mean{tag}"] = float(cos.mean())
        report[f"vector_equal{tag}"] = float((X == E[perm]).all(1).float().mean())
    # the index's own segment vectors with this script's queries, in this script's segment order
    lists = top_lists(Q, E[perm], owner, len(built), a.top + 1, np.full(len(qorder), -1, np.int64))
    report["lists_equal_ordered"] = float(np.mean([np.array_equal(x, y) for x, y in zip(lists, rows)]))
    report["lists_equal_as_sets"] = float(np.mean([set(x) == set(y) for x, y in zip(lists, rows)]))
    # recall at --top, the query itself excluded, from both lists
    bi = {n: i for i, n in enumerate(built)}
    btruth = {q: {bi[names[t]]: tm for t, tm in v.items() if names[t] in bi} for q, v in truth.items()}

    def cut(rows_):
        return [np.array([t for t in r if t >= 0 and built[t] != q][:a.top]) for r, q in zip(rows_, qorder)]
    report["recall_index"] = recall(cut(rows), qorder, btruth)
    report["recall_here"] = recall(cut(lists), qorder, btruth)
    # this script's own vectors end to end (segments and queries here; for pool the trunk in bfloat16, as recall runs)
    ex = np.array([bi.get(q, -1) for q in qorder], np.int64)
    report["recall_here_own_vectors"] = recall(top_lists(Q2, T2, owner, len(built), a.top, ex), qorder, btruth)
    for k in ("recall_index", "recall_here", "recall_here_own_vectors"):
        report[k + "_overall"] = round(report[k]["all"][0] / max(1, report[k]["all"][1]), 4)
    print(json.dumps(report), flush=True)
    print(f"RESULT check method={a.method} sample={len(built)} queries={len(qkeys)} segments_equal={report['segments_equal']} "
          f"cos_min={report['vector_cosine_min']:.6f} lists_sets={report['lists_equal_as_sets']:.4f} "
          f"recall{a.top} index={report['recall_index_overall']} here={report['recall_here_overall']} "
          f"own={report['recall_here_own_vectors_overall']}", flush=True)
    (out / "check.json").write_text(json.dumps(report, indent=1) + "\n")


def run_engine_check(a) -> None:
    """The engine's vector head (sgseek_segment_vectors) against torch's on --structures holdout structures"""
    import tempfile

    import torch

    from algorithms.sgseek.index import learned_letters as ll
    names, tcas, _qnames, _qcas, _truth = holdout(Path(a.data))
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(len(names), min(a.structures, len(names)), replace=False).tolist())
    cas = [tcas[i] for i in pick]
    owner, start, end = segment_table(cas)
    lens = np.array([len(c) for c in cas], np.int64)
    qo, qs = np.arange(len(cas)), np.zeros(len(cas), np.int64)
    work = Path(tempfile.mkdtemp())
    ll.export_native(a.model, work / "encoder.bin")
    ll.export_vector_head(a.model, work / "vector_head.bin")
    head = load_head(a.model)
    size = head.config["out"]
    ll.native_vectors(a.library, work / "encoder.bin", work / "vector_head.bin", cas[:20], qo[:20], qs[:20], lens[:20], size)
    t = time.perf_counter()
    eT = ll.native_vectors(a.library, work / "encoder.bin", work / "vector_head.bin", cas, owner, start, end, size)
    t_seg = time.perf_counter() - t
    eQ = ll.native_vectors(a.library, work / "encoder.bin", work / "vector_head.bin", cas, qo, qs, lens, size)
    model = ll.load_model(a.model)
    enc = lambda x, s, n: head(x, s, n)   # noqa: E731
    report = {"structures": len(cas), "residues": int(lens.sum()), "segments": len(owner),
              "segment_residues": int((end - start).sum()), "native_seconds_segments": round(t_seg, 3),
              "model": str(a.model), "model_md5": md5(a.model)}
    dev = torch.device("cuda")
    E_T, E_Q = torch.as_tensor(eT, device=dev), torch.as_tensor(eQ, device=dev)
    exclude = np.arange(len(cas))
    lists_e = top_lists(E_Q.half(), E_T.half(), owner, len(cas), a.top, exclude)
    for tag, bf16 in (("fp32", False), ("bf16", True)):
        Z, offs = chain_states(model, cas, bf16=bf16)
        T = set_vectors(Z, offs, owner, start, end, enc, half=False)
        Q = set_vectors(Z, offs, qo, qs, lens, enc, half=False)
        ct = torch.nn.functional.cosine_similarity(T, E_T, dim=1)
        cq = torch.nn.functional.cosine_similarity(Q, E_Q, dim=1)
        lists_t = top_lists(Q.half(), T.half(), owner, len(cas), a.top, exclude)
        report[tag] = {"segment_cosine_min": float(ct.min()), "segment_cosine_mean": float(ct.mean()),
                       "query_cosine_min": float(cq.min()), "query_cosine_mean": float(cq.mean()),
                       "max_abs_diff": float(torch.maximum((T - E_T).abs().max(), (Q - E_Q).abs().max())),
                       f"top{a.top}_equal_ordered": float(np.mean([np.array_equal(x, y) for x, y in zip(lists_e, lists_t)])),
                       f"top{a.top}_equal_as_sets": float(np.mean([set(x) == set(y) for x, y in zip(lists_e, lists_t)]))}
        print(f"RESULT engine-check torch-{tag}: segments {len(owner)} cos min {report[tag]['segment_cosine_min']:.7f} "
              f"mean {report[tag]['segment_cosine_mean']:.7f}; queries {len(cas)} cos min {report[tag]['query_cosine_min']:.7f}; "
              f"top{a.top} lists identical {report[tag][f'top{a.top}_equal_ordered']:.4f} ordered, "
              f"{report[tag][f'top{a.top}_equal_as_sets']:.4f} as sets", flush=True)
        del Z
    print(json.dumps(report), flush=True)
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=1) + "\n")


# train
def run_train(a) -> None:
    """The pooling head on the frozen trunk, label-free"""
    from algorithms.sgseek.index import learned_letters as ll
    import torch
    data = Path(a.data)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    t0 = time.perf_counter()
    offline = getattr(a, "offline", False)
    trunk_md5 = None if offline else md5(a.model)
    pairs = ll.PairTable([data / "pairs-train.tsv"])
    extra = np.zeros(len(pairs), bool)
    if a.extra_pairs:
        more = ll.PairTable([Path(x) for x in a.extra_pairs])
        pairs.cols = {k: np.concatenate((v, more.cols[k])) for k, v in pairs.cols.items()}
        extra = np.r_[extra, np.ones(len(more.cols["query"]), bool)]
    c = pairs.cols
    negatives = ll.read_negatives(data / "hard-negatives.tsv")
    wanted = set(c["query"]) | set(c["target"]) | {t for v in negatives.values() for t in v}
    cas, _ = ll.structures(str(data / "pool-clean"), wanted)
    names = sorted(cas)
    index = {n: i for i, n in enumerate(names)}
    conv = tuple(json.loads((data / "convention.json").read_text()).values())
    print(f"{len(pairs)} pairs, {len(names)} structures read in {time.perf_counter() - t0:.0f} s", flush=True)
    tm = np.minimum(c["qtmscore"], c["ttmscore"])
    qi = np.array([index.get(n, -1) for n in c["query"]], np.int64)
    ti = np.array([index.get(n, -1) for n in c["target"]], np.int64)
    keep = np.flatnonzero(((tm >= 0.4) | extra) & (qi >= 0) & (ti >= 0) & (qi != ti))
    N = len(names)
    partner = np.unique(np.concatenate((qi[keep] * N + ti[keep], ti[keep] * N + qi[keep])))
    by_query: dict[int, np.ndarray] = {}
    order = keep[np.argsort(qi[keep], kind="stable")]
    uq, first = np.unique(qi[order], return_index=True)
    for k, q in enumerate(uq.tolist()):
        by_query[q] = order[first[k]:first[k + 1] if k + 1 < len(first) else len(order)]
    queries = sorted(by_query)
    neg = {index[q]: np.array([index[t] for t in v if t in index], np.int64) for q, v in negatives.items()
           if q in index}
    lens = np.array([len(cas[n]) for n in names], np.int64)
    t0 = time.perf_counter()
    model = ll.load_model(a.model)
    amino = ll.structure_amino(data / "pool-clean", cas) if model.amino is not None else None
    for p in model.parameters():
        p.requires_grad_(False)
    Z, offs = chain_states(model, [cas[n] for n in names], dtype=torch.float16,
                           bf16=not getattr(a, "fp32_trunk", False),
                           amino=[amino[n] for n in names] if amino is not None else None)
    torch.cuda.synchronize()
    print(f"states of {len(names)} structures ({len(Z)} residues) in {time.perf_counter() - t0:.0f} s", flush=True)
    t0 = time.perf_counter()
    split_ids = sorted(set(queries) | {int(t) for v in neg.values() for t in v})
    owner, start, end = segment_table([cas[names[i]] for i in split_ids])
    segs: dict[int, list[tuple[int, int]]] = {}
    for o, s, e in zip(owner.tolist(), start.tolist(), end.tolist()):
        segs.setdefault(split_ids[o], []).append((s, e))
    print(f"segments of {len(split_ids)} queries and negatives in {time.perf_counter() - t0:.0f} s", flush=True)
    head = head_class()(hidden=model.config["hidden"], out=a.size).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    log = []
    t_train = time.perf_counter()
    for step in range(a.steps):
        qs = rng.choice(len(queries), a.batch_queries, replace=False)
        rows = np.concatenate([rng.choice(by_query[queries[k]], min(a.per_query, len(by_query[queries[k]])),
                                          replace=False) for k in qs])
        kept, prow, p, _d = ll.aligned_pairs(pairs, rows, cas, conv)
        anchors, keys = [], []      # (chain, start, end)
        weights = []
        bounds = np.searchsorted(prow, np.arange(len(kept) + 1))
        for k, r in enumerate(kept.tolist()):
            pk = p[bounds[k]:bounds[k + 1]]
            if not len(pk):
                continue
            q, t = int(qi[r]), int(ti[r])
            s, e = 0, int(lens[q])
            if rng.random() < 0.5:
                cand = [(s0, e0) for s0, e0 in segs[q][1:] if ((pk[:, 0] >= s0) & (pk[:, 0] < e0)).any()]
                if cand:
                    s, e = cand[rng.integers(len(cand))]
            inside = pk[(pk[:, 0] >= s) & (pk[:, 0] < e), 1]
            ts, te = int(inside.min()), int(inside.max()) + 1
            need = min(MIN_DOMAIN, int(lens[t]))
            if te - ts < need:   # widened to the segment minimum, centred, within the chain
                ts = max(0, min((ts + te) // 2 - need // 2, int(lens[t]) - need))
                te = ts + need
            anchors.append((q, s, e))
            keys.append((t, ts, te))
            weights.append(tm[r])
        for k in qs:
            v = neg.get(queries[k], np.zeros(0, np.int64))
            for t in rng.choice(v, min(a.negatives_per_query, len(v)), replace=False).tolist():
                s, e = segs[t][rng.integers(len(segs[t]))]
                keys.append((t, s, e))
        na, nk = len(anchors), len(keys)
        sets = np.array(anchors + keys, np.int64)
        r_, seg = segment_rows(offs, sets[:, 0], sets[:, 1], sets[:, 2])
        V = head(Z[r_].float(), seg, len(sets))
        A, K = V[:na], V[na:]
        ac = torch.as_tensor(sets[:na, 0], device="cuda")
        kc = torch.as_tensor(sets[na:, 0], device="cuda")
        pkeys = torch.as_tensor(partner, device="cuda")
        pair = ac[:, None] * N + kc[None, :]
        pos_ = torch.searchsorted(pkeys, pair.reshape(-1)).clamp(max=len(pkeys) - 1)
        mask = (pkeys[pos_] == pair.reshape(-1)).reshape(na, nk) | (kc[None, :] == ac[:, None])
        eye = torch.zeros((na, nk), dtype=torch.bool, device="cuda")
        eye[torch.arange(na), torch.arange(na)] = True
        mask &= ~eye
        scale = head.logit_scale.exp().clamp(max=100)
        logits = (scale * A @ K.T).masked_fill(mask, -float("inf"))
        w = torch.as_tensor(np.array(weights), device="cuda", dtype=torch.float32)
        w = w / w.sum()
        target = torch.arange(na, device="cuda")
        row_ce = torch.nn.functional.cross_entropy(logits, target, reduction="none")
        col_ce = torch.nn.functional.cross_entropy(logits[:, :na].T, target, reduction="none")
        loss = 0.5 * ((w * row_ce).sum() + (w * col_ce).sum())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == a.steps - 1:
            with torch.no_grad():
                sim = A @ K.T
                acc = float((logits.argmax(1) == target).float().mean())
                pos_cos = float(sim.diagonal().mean())
                free = ~(mask | eye)
                neg_cos = float(sim[free].mean())
                spread = float((K @ K.T).mean())
            rec = {"step": step, "loss": round(float(loss.detach()), 4), "acc": round(acc, 4), "pos_cos": round(pos_cos, 4),
                   "neg_cos": round(neg_cos, 4), "key_mean_cos": round(spread, 4), "scale": round(float(scale), 2),
                   "anchors": na, "keys": nk, "seconds": round(time.perf_counter() - t_train, 1)}
            log.append(rec)
            print(json.dumps(rec), flush=True)
    seconds = time.perf_counter() - t_train
    if not offline and md5(a.model) != trunk_md5:
        raise SystemExit("the trunk's file changed")
    torch.save({"config": head.config, "state": head.state_dict(), "log": log, "args": vars(a),
                "trunk_md5": trunk_md5, "train_seconds": seconds}, a.out)
    print(f"saved {a.out} ({seconds:.0f} s of training, trunk {a.model})", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("recall")
    r.add_argument("--data", help="a truth dir (truth.tsv, truth-targets, truth-queries)")
    r.add_argument("--train-check", help="data3: training queries against pool targets instead of --data")
    r.add_argument("--homologues", help="the homologs step's pairs.npz: homologues as the truth (with --pool, --queries-from)")
    r.add_argument("--pool", help="--homologues, --scop: the targets' database prefix")
    r.add_argument("--scop", help="SCOP140's search.json: its labels as the truth (a diagnostic on the evaluation set)")
    r.add_argument("--query-db", help="--scop: the queries' database")
    r.add_argument("--queries-from", help="--homologues: the queries' names (held out of training)")
    r.add_argument("--check-queries", type=int, default=200)
    r.add_argument("--check-targets", type=int, default=20000)
    r.add_argument("--method", choices=("progres", "muvera", "pool", "chamfer"), required=True,
                   help="chamfer: the exact Chamfer similarity MUVERA approximates, a diagnostic")
    r.add_argument("--unit", action="store_true", help="muvera, chamfer: residue states scaled to unit length")
    r.add_argument("--weights", help="progres: Progres's trained_model.pt")
    r.add_argument("--model", help="muvera, pool: the trunk (one_encoder.pt)")
    r.add_argument("--head", help="pool: the trained head")
    r.add_argument("--k-sim", type=int, default=3)
    r.add_argument("--d-proj", type=int, default=16)
    r.add_argument("--reps", type=int, default=1)
    r.add_argument("--final", type=int, default=0, help="muvera: the final projection's size (0: none)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--top", type=int, default=500)
    r.add_argument("--name", default="")
    r.add_argument("--report")
    r.add_argument("--lists", help="an .npy of each query's list")
    c = sub.add_parser("check")
    c.add_argument("--data", required=True)
    c.add_argument("--method", choices=("progres", "pool"), default="progres")
    c.add_argument("--weights", help="progres: Progres's trained_model.pt")
    c.add_argument("--model", help="pool: a model with its vector head (learned_letters.py vector-head)")
    c.add_argument("--library", help="pool: the engine (libsgseek.so)")
    c.add_argument("--out", required=True)
    c.add_argument("--sample", type=int, default=2000, help="targets in the index (0: all)")
    c.add_argument("--sample-queries", type=int, default=100)
    c.add_argument("--top", type=int, default=500)
    g = sub.add_parser("engine-check")
    g.add_argument("--data", required=True)
    g.add_argument("--model", required=True, help="a model with its vector head")
    g.add_argument("--library", required=True)
    g.add_argument("--structures", type=int, default=300)
    g.add_argument("--top", type=int, default=50)
    g.add_argument("--report")
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--model", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--extra-pairs", nargs="+", help="pair tables whose every row is a positive (homologues by sequence evidence)")
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--batch-queries", type=int, default=256)
    t.add_argument("--per-query", type=int, default=2)
    t.add_argument("--negatives-per-query", type=int, default=2)
    t.add_argument("--size", type=int, default=PROGRES_BYTES // 2, help="the vector's size (fp16: Progres's bytes)")
    t.add_argument("--seed", type=int, default=20261015)
    t.add_argument("--offline", action="store_true",
                   help="write a stand-alone diagnostic head; provenance is the frozen source path")
    t.add_argument("--fp32-trunk", action="store_true", help="encode frozen residue states without bf16 autocast")
    a = ap.parse_args(argv)
    if a.cmd == "recall":
        if sum(map(bool, (a.data, a.train_check, a.homologues, a.scop))) != 1:
            ap.error("recall reads one of --data, --train-check, --homologues, --scop")
        if a.scop and not (a.pool and a.query_db):
            ap.error("--scop takes --pool and --query-db")
        if a.homologues and not (a.pool and a.queries_from):
            ap.error("--homologues takes --pool and --queries-from")
        if (a.method == "progres") != bool(a.weights) or (a.method != "progres") != bool(a.model) \
                or (a.method == "pool") != bool(a.head):
            ap.error("progres takes --weights; muvera and pool take --model; pool takes --head")
        run_recall(a)
    elif a.cmd == "check":
        if (a.method == "pool") != bool(a.model and a.library) or (a.method == "progres") != bool(a.weights):
            ap.error("check: progres takes --weights; pool takes --model and --library")
        run_check(a)
    elif a.cmd == "engine-check":
        run_engine_check(a)
    else:
        run_train(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
