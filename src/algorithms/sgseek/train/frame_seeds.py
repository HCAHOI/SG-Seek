#!/usr/bin/env python3
"""Starting superpositions for the refinement from seeds that carry residue frames, against the coarse alignment's,
on held-out pairs."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


BANDS = ((0.4, 0.5), (0.5, 0.7), (0.7, 1.01))
MIN_LENGTH = 80        # as learned_letters.read_pairs: shorter chains score high TM by chance
LISTED = 100           # the clustering's word list (build_index.py, scan_cluster list=100), which sets the words' m
CAP = 256              # correspondences a pair's vote reads at most
HYPOTHESES = 64        # hypotheses a pair's vote scores at most
SUPPRESS = 4           # (c): diagonals within this of a chosen one are not taken again
BOOT = 1000


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def d0_of(length):
    import torch
    return torch.clamp(1.24 * torch.clamp(length - 15.0, min=1.0) ** (1 / 3) - 1.8, min=0.5)


def read_truth(path: Path, names: dict[str, int]) -> dict[str, np.ndarray]:
    """truth.tsv's pairs with both chains of MIN_LENGTH or more and min-TM >= the lowest band: query and target
    keys, TM-align's two TM-scores, and each row's line offset (for its alignment)."""
    q, t, tq, tt, at = [], [], [], [], []
    with open(path, "rb") as f:
        offset = 0
        for line in f:
            r = line.split(b"\t", 12)
            if min(int(r[4]), int(r[7])) >= MIN_LENGTH and min(float(r[10]), float(r[11])) >= BANDS[0][0]:
                q.append(names[r[0].decode()])
                t.append(names[r[1].decode()])
                tq.append(float(r[10]))
                tt.append(float(r[11]))
                at.append(offset)
            offset += len(line)
    return {"q": np.array(q, np.int64), "t": np.array(t, np.int64), "tmq": np.array(tq), "tmt": np.array(tt),
            "offset": np.array(at, np.int64)}


def sample_list(q, t, tmin, per_band, rng):
    """Up to per_band pairs of each band, drawn by rng in band order: their positions in engine.csr's order
    (queries by key, each query's targets by key) and the list (queries, offsets, targets)."""
    from algorithms.sgseek import engine
    chosen = []
    for lo, hi in BANDS:
        inband = np.flatnonzero((tmin >= lo) & (tmin < hi))
        chosen.append(np.sort(rng.choice(inband, min(per_band, len(inband)), replace=False)))
        log(f"band {lo}-{hi}: {len(inband)} pairs, {len(chosen[-1])} sampled")
    sel = np.concatenate(chosen)
    sel = sel[np.lexsort((t[sel], q[sel]))]
    lists: dict[int, list[int]] = {}
    for a_, b_ in zip(q[sel].tolist(), t[sel].tolist()):
        lists.setdefault(a_, []).append(b_)
    queries, offsets, targets = engine.csr(lists)
    assert np.array_equal(targets, t[sel])
    return sel, queries, offsets, targets


def frames(ca, offs):
    """Each residue's frame from its CA trace, columns (bisector, normal, their cross) as learned_letters.featurize
    builds them; an end residue takes its neighbour's."""
    import torch
    n = len(ca)
    lens = offs[1:] - offs[:-1]
    start = torch.repeat_interleave(offs[:-1], lens)
    end = torch.repeat_interleave(offs[1:], lens)
    at = torch.minimum(torch.maximum(torch.arange(n, device=ca.device), start + 1), end - 2).clamp(0, n - 1)
    nx, pv = torch.clamp(at + 1, max=n - 1), torch.clamp(at - 1, min=0)
    vn, vp = ca[nx] - ca[at], ca[pv] - ca[at]
    unit = lambda v: v / (v.norm(dim=-1, keepdim=True) + 1e-6)  # noqa: E731
    b = unit(unit(vn) + unit(vp))
    nrm = unit(torch.cross(vn, vp, dim=-1))
    return torch.stack((b, nrm, torch.cross(b, nrm, dim=-1)), -1)


def kabsch(p, q, w):
    """Weighted superposition of p onto q ([B, C, 3], weights [B, C]): rotations [B, 3, 3] and translations [B, 3]."""
    import torch
    ws = w.sum(-1, keepdim=True).clamp(min=1e-6)
    pc = (w[..., None] * p).sum(1) / ws
    qc = (w[..., None] * q).sum(1) / ws
    h = torch.einsum("bc,bci,bcj->bij", w, p - pc[:, None], q - qc[:, None])
    u, _s, vt = torch.linalg.svd(h)
    d = torch.sign(torch.linalg.det(vt.transpose(1, 2) @ u.transpose(1, 2)))
    e = torch.ones_like(pc)
    e[:, 2] = d
    r = vt.transpose(1, 2) @ torch.diag_embed(e) @ u.transpose(1, 2)
    return r, qc - torch.einsum("bij,bj->bi", r, pc)


def vote(geo, pq, pt, corr, k: int, chunk: int = 1024):
    """Starts [P, k, 12] (NaN where none) and their vote scores [P, k] from correspondences: corr (pair, i, j),
    sorted by pair; geo: the structures' flat CA, frames, offsets and lengths on the device."""
    import torch
    dev = geo["ca"].device
    P = len(pq)
    out = torch.full((P, k, 12), float("nan"), device=dev)
    score = torch.zeros((P, k), device=dev)
    p_all = torch.as_tensor(corr[0], device=dev)
    i_all = torch.as_tensor(corr[1], device=dev)
    j_all = torch.as_tensor(corr[2], device=dev)
    if not len(p_all):
        return out, score
    count = torch.bincount(p_all, minlength=P)
    first = torch.cumsum(count, 0) - count
    for a in range(0, P, chunk):
        b = min(P, a + chunk)
        n = count[a:b]
        B = b - a
        # up to CAP correspondences a pair, evenly spaced over its own
        slot = torch.arange(CAP, device=dev)
        take = torch.minimum(n, torch.full_like(n, CAP))
        pick = first[a:b, None] + (slot[None] * n[:, None]) // take.clamp(min=1)[:, None]
        cm = slot[None] < take[:, None]
        pick = torch.where(cm, pick, torch.zeros_like(pick)).clamp(max=len(p_all) - 1)
        qo = geo["offs"][torch.as_tensor(pq[a:b], device=dev)]
        to = geo["offs"][torch.as_tensor(pt[a:b], device=dev)]
        gi, gj = qo[:, None] + i_all[pick], to[:, None] + j_all[pick]
        xq, xt = geo["ca"][gi], geo["ca"][gj]
        fq, ft = geo["fr"][gi], geo["fr"][gj]
        d0 = d0_of(torch.minimum(geo["lens"][torch.as_tensor(pq[a:b], device=dev)],
                                 geo["lens"][torch.as_tensor(pt[a:b], device=dev)]).float())[:, None, None]
        # hypotheses: up to HYPOTHESES of the pair's correspondences, evenly spaced
        hs = torch.arange(HYPOTHESES, device=dev)
        htake = torch.minimum(take, torch.full_like(take, HYPOTHESES))
        hpick = (hs[None] * take[:, None]) // htake.clamp(min=1)[:, None]
        hm = hs[None] < htake[:, None]
        hpick = torch.where(hm, hpick, torch.zeros_like(hpick))
        rows = torch.arange(B, device=dev)[:, None]
        rot = ft[rows, hpick] @ fq[rows, hpick].transpose(-1, -2)                       # [B, H, 3, 3]
        tr = xt[rows, hpick] - torch.einsum("bhij,bhj->bhi", rot, xq[rows, hpick])
        dist = (torch.einsum("bhij,bcj->bhci", rot, xq) + tr[:, :, None] - xt[:, None]).norm(dim=-1)  # [B, H, C]
        weight = 1.0 / (1.0 + (dist / d0) ** 2)
        avail = cm.clone()
        for s in range(k):
            v = (weight * avail[:, None]).sum(-1)
            ok = hm & avail.gather(1, hpick)
            v = torch.where(ok, v, torch.full_like(v, -1.0))
            best_v, best = v.max(-1)
            has = best_v >= 0
            if not bool(has.any()):
                break
            r0, t0 = rot[rows[:, 0], best], tr[rows[:, 0], best]
            inl = (dist[rows[:, 0], best] < d0[:, 0]) & avail
            r, t = r0, t0
            for _ in range(2):
                fit = inl.sum(-1) >= 3
                rf, tf = kabsch(xq, xt, inl.float())
                r = torch.where(fit[:, None, None], rf, r)
                t = torch.where(fit[:, None], tf, t)
                dd = (torch.einsum("bij,bcj->bci", r, xq) + t[:, None] - xt).norm(dim=-1)
                inl = torch.where(fit[:, None], (dd < d0[:, 0]) & avail, inl)
            tfm = torch.cat((r.reshape(B, 9), t), -1)
            out[a:b, s] = torch.where(has[:, None], tfm, out[a:b, s])
            score[a:b, s] = torch.where(has, best_v, score[a:b, s])
            avail &= ~(inl | (dist[rows[:, 0], best] < d0[:, 0]))
    return out, score


def word_corr(t, query_rows, pair_key, nstruct):
    """(b): every word hit (i, j) of the sampled pairs under the clustering's index, every two-hit target listed."""
    from algorithms.sgseek.index import scan_mates
    wi = scan_mates.GPUAdaptiveWordIndex(t, None, band=4, listed=LISTED, alphabet="learned")
    wi.add(np.arange(nstruct))
    wi.rank(query_rows, nstruct, positions=True, arrays=True)
    h = wi.last_positions
    key = h["query"] * nstruct + h["target"]
    at = np.searchsorted(pair_key, key)
    hit = (at < len(pair_key)) & (pair_key[np.minimum(at, len(pair_key) - 1)] == key)
    del wi
    return at[hit], h["i"][hit], h["j"][hit], {"hits": int(hit.sum()), "postings": len(key)}


def diagonal_corr(letters, offs_np, pq, pt, mats, k, cells=1 << 25):
    """(c): each pair's k best ungapped diagonals (local maximum segment of the two tracks' scores, diagonals
    within SUPPRESS of a chosen one skipped) as k correspondence sets."""
    import torch
    dev = "cuda"
    la = torch.as_tensor(letters[0].astype(np.int64), device=dev)
    lb = torch.as_tensor(letters[1].astype(np.int64), device=dev)
    ma, mb = (torch.as_tensor(m, device=dev, dtype=torch.float32) for m in mats)
    lens = offs_np[1:] - offs_np[:-1]
    lq, lt = lens[pq], lens[pt]
    order = np.lexsort((lt, lq))
    segs = [[] for _ in range(k)]   # per slot: (pair, start, end, j - i) of each batch
    gains = np.zeros((len(pq), k), np.float32)
    s0 = 0
    while s0 < len(order):
        s1 = s0 + 1
        while s1 < len(order):
            Lq, Lt = int(lq[order[s0:s1 + 1]].max()), int(lt[order[s0:s1 + 1]].max())
            if (s1 + 1 - s0) * Lq * (Lq + Lt) > cells:
                break
            s1 += 1
        idx = order[s0:s1]
        s0 = s1
        Lq, Lt = int(lq[idx].max()), int(lt[idx].max())
        B = len(idx)
        qi = torch.arange(Lq, device=dev)
        tj = torch.arange(Lt, device=dev)
        qlen = torch.as_tensor(lq[idx], device=dev)
        tlen = torch.as_tensor(lt[idx], device=dev)
        qa = torch.as_tensor(offs_np[pq[idx]], device=dev)[:, None] + qi.clamp(max=Lq - 1)[None]
        ta = torch.as_tensor(offs_np[pt[idx]], device=dev)[:, None] + tj[None]
        qa = torch.minimum(qa, torch.as_tensor(offs_np[pq[idx] + 1] - 1, device=dev)[:, None])
        ta = torch.minimum(ta, torch.as_tensor(offs_np[pt[idx] + 1] - 1, device=dev)[:, None])
        S = ma[la[qa][:, :, None], la[ta][:, None, :]] + mb[lb[qa][:, :, None], lb[ta][:, None, :]]   # [B, Lq, Lt]
        nd = Lq + Lt - 1
        J = qi[:, None] + torch.arange(nd, device=dev)[None] - (Lq - 1)                          # [Lq, nd]
        G = S.gather(2, J.clamp(0, Lt - 1)[None].expand(B, -1, -1))                              # [B, Lq, nd]
        valid = (J[None] >= 0) & (J[None] < tlen[:, None, None]) & (qi[None, :, None] < qlen[:, None, None])
        G = torch.where(valid, G, torch.zeros_like(G)).transpose(1, 2)                           # [B, nd, Lq]
        del S
        prefix = torch.cat((torch.zeros((B, nd, 1), device=dev), torch.cumsum(G, -1)), -1)
        low, lowat = torch.cummin(prefix, -1)
        gain, end = (prefix - low).max(-1)
        start = lowat.gather(2, end[..., None])[..., 0]
        del G, prefix, low, lowat
        d = torch.arange(nd, device=dev)[None].expand(B, -1)
        g = gain.clone()
        for s in range(k):
            best_g, best_d = g.max(-1)
            st = start.gather(1, best_d[:, None])[:, 0]
            en = end.gather(1, best_d[:, None])[:, 0]
            g = torch.where((d - best_d[:, None]).abs() <= SUPPRESS, torch.full_like(g, -1.0), g)
            st, en, dd, bg = (x.cpu().numpy() for x in (st, en, best_d, best_g))
            gains[idx, s] = bg
            keep = (bg > 0) & (en > st)
            segs[s].append((idx[keep], st[keep], en[keep], dd[keep] - (Lq - 1)))
    out = []
    for s in range(k):
        if not segs[s]:
            out.append((np.zeros(0, np.int64),) * 3)
            continue
        pair, st, en, off = (np.concatenate(x).astype(np.int64) for x in zip(*segs[s]))
        # each segment's residues, at most CAP evenly spaced (all that vote reads of it)
        n = en - st
        take = np.minimum(n, CAP)
        row = np.repeat(np.arange(len(pair)), take)
        within = np.arange(int(take.sum())) - np.repeat(np.cumsum(take) - take, take)
        i = st[row] + within * n[row] // take[row]
        o = np.argsort(pair[row], kind="stable")
        out.append((pair[row][o], i[o], (i + off[row])[o]))
    return out, gains


def states(model_path, cas, device="cuda"):
    """ll1n's residue states before the heads, unit length, float16, one flat array in the structures' order."""
    import torch

    from algorithms.sgseek.index import learned_letters as ll
    model = ll.load_model(model_path, device)
    held = []
    hook = model.heads[0].register_forward_pre_hook(lambda _m, args: held.append(args[0]))
    lens = np.array([len(c) for c in cas], np.int64)
    offs = np.r_[0, np.cumsum(lens)]
    out = torch.empty((int(offs[-1]), model.config["hidden"]), dtype=torch.float16, device=device)
    with torch.no_grad():
        for idx in ll.batches_by_length(lens):
            idx = np.asarray(idx)
            X, M = ll.pad(cas, idx, device)
            features = ll.featurize(X, M, model.config.get("neighbours", ll.K))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                held.clear()
                model(*features)
            z = held[0].float()
            z = z / (z.norm(dim=-1, keepdim=True) + 1e-6)
            for r, i in enumerate(idx.tolist()):
                out[offs[i]:offs[i + 1]] = z[r, :lens[i]].half()
    hook.remove()
    return out


def mutual_corr(z, offs_np, pq, pt, cells=1 << 26):
    """(d): reciprocal nearest neighbours of the pair's residue states, by cosine."""
    import torch
    dev = z.device
    lens = offs_np[1:] - offs_np[:-1]
    lq, lt = lens[pq], lens[pt]
    order = np.lexsort((lt, lq))
    ps, iis, jjs = [], [], []
    s0 = 0
    while s0 < len(order):
        s1 = s0 + 1
        while s1 < len(order) and (s1 + 1 - s0) * int(lq[order[s0:s1 + 1]].max()) * int(lt[order[s0:s1 + 1]].max()) <= cells:
            s1 += 1
        idx = order[s0:s1]
        s0 = s1
        Lq, Lt = int(lq[idx].max()), int(lt[idx].max())
        qa = torch.as_tensor(offs_np[pq[idx]], device=dev)[:, None] + torch.arange(Lq, device=dev)[None]
        ta = torch.as_tensor(offs_np[pt[idx]], device=dev)[:, None] + torch.arange(Lt, device=dev)[None]
        qm = torch.arange(Lq, device=dev)[None] < torch.as_tensor(lq[idx], device=dev)[:, None]
        tm = torch.arange(Lt, device=dev)[None] < torch.as_tensor(lt[idx], device=dev)[:, None]
        zq = z[qa.clamp(max=len(z) - 1)] * qm[..., None]
        zt = z[ta.clamp(max=len(z) - 1)] * tm[..., None]
        S = (zq @ zt.transpose(1, 2)).float()
        S = S.masked_fill(~qm[:, :, None] | ~tm[:, None, :], -2.0)
        jbest = S.argmax(2)                                                          # [B, Lq]
        ibest = S.argmax(1)                                                          # [B, Lt]
        mutual = (ibest.gather(1, jbest) == torch.arange(Lq, device=dev)[None]) & qm
        r, i = torch.nonzero(mutual, as_tuple=True)
        j = jbest[r, i]
        ps.append(idx[r.cpu().numpy()])
        iis.append(i.cpu().numpy())
        jjs.append(j.cpu().numpy())
        del S
    p, i, j = (np.concatenate(x) for x in (ps, iis, jjs))
    o = np.argsort(p, kind="stable")
    return p[o], i[o], j[o]


def bootstrap(delta, groups, rng):
    """Mean of delta and its 95 % interval, queries resampled."""
    u, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=delta, minlength=len(u))
    counts = np.bincount(inv, minlength=len(u)).astype(float)
    pick = rng.integers(0, len(u), size=(BOOT, len(u)))
    means = sums[pick].sum(1) / counts[pick].sum(1)
    return float(delta.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def align_rows(a) -> int:
    """align: the rows of sgseek_align for the list, saved."""
    from algorithms.sgseek.index import scan_cluster
    from algorithms.sgseek import engine
    z = np.load(a.list)
    seconds = []
    with engine.Session(a.library, scan_cluster.session_options(a.db, a.coarse_args or [])) as session:
        for _ in range(a.repeat):
            t0 = time.perf_counter()
            rows = session.align(z["queries"], z["offsets"], z["targets"])
            seconds.append(time.perf_counter() - t0)
    np.save(a.out, rows)
    Path(a.out).with_suffix(".json").write_text(json.dumps({"seconds": seconds[-1], "all": seconds}) + "\n")
    return 0


def cost(a) -> int:
    """cost"""
    from algorithms.sgseek.index import scan_cluster
    from algorithms.sgseek import engine
    from algorithms.sgseek.index import alphabet_eval as ae
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    prefix = str(data / "truth-targets")
    names = {v: k for k, v in ae.read_lookup(prefix + ".lookup").items()}
    truth = read_truth(data / "truth.tsv", names)
    tmin = np.minimum(truth["tmq"], truth["tmt"])
    sel, queries, offsets, targets = sample_list(truth["q"], truth["t"], tmin, a.per_band, np.random.default_rng(a.seed))
    np.savez(work / "list.npz", queries=queries, offsets=offsets, targets=targets)
    keys, _names, cas, ss = database_structures(prefix)
    from algorithms.sgseek.index import learned_letters as ll
    blob = ll.model_blob(a.model)
    # torch's letters before the engine holds the device
    tracks = {arm: candidate_tracks(arm, a.model, cas) for arm in ("b", "c")}
    gaps = {arm: (blob["coarse_gaps"][arm]["gap_open"], blob["coarse_gaps"][arm]["gap_extend"]) for arm in tracks}
    P = len(targets)
    out = {}
    with engine.Session(a.library, scan_cluster.session_options(prefix) + ["--keep-arena"]) as session:
        line = session.coarse_matrices(AA_LINE)
        tracks["3di-tracks"] = candidate_tracks("3di-tracks", None, cas, ss, line)
        gaps["3di-tracks"] = (line["gap_open"], line["gap_extend"])
        for arm in ("3di", "3di-tracks", "b", "c"):
            if arm == "3di":
                session.clear_coarse_tracks()
            else:
                set_tracks(session, keys, cas, tracks[arm], *gaps[arm])
            _rows, starts = session.align_record(queries, offsets, targets)
            rec, ref = [], []
            for _ in range(a.repeat):
                t0 = time.perf_counter()
                _rows, starts = session.align_record(queries, offsets, targets)
                t1 = time.perf_counter()
                session.align_from(queries, offsets, targets, starts)
                rec.append(t1 - t0)
                ref.append(time.perf_counter() - t1)
            r, f = float(np.median(rec)), float(np.median(ref))
            out[arm] = {"record": rec, "refine": ref}
            print(f"COST arm={arm} pairs={P} s_per_1M record={r / P * 1e6:.1f} refine={f / P * 1e6:.1f} "
                  f"coarse={(r - f) / P * 1e6:.1f} record_all={[round(x, 3) for x in rec]} "
                  f"refine_all={[round(x, 3) for x in ref]}", flush=True)
    if a.old_library:
        import subprocess
        sec = {"old": [], "new": []}
        for _ in range(2):
            for tag, lib in (("old", a.old_library), ("new", a.library)):
                subprocess.run([sys.executable, __file__, "align", "--library", lib, "--db", prefix, "--list",
                                str(work / "list.npz"), "--out", str(work / f"align-{tag}.npy"), "--repeat",
                                str(a.repeat)], check=True)
                sec[tag] += json.loads((work / f"align-{tag}.json").read_text())["all"]
        old, new = np.load(work / "align-old.npy"), np.load(work / "align-new.npy")
        out["default"] = sec
        print(f"COST default-path identical={old.tobytes() == new.tobytes()} s_per_1M "
              f"old={np.median(sec['old']) / P * 1e6:.1f} new={np.median(sec['new']) / P * 1e6:.1f} "
              f"old_all={[round(x, 3) for x in sec['old']]} new_all={[round(x, 3) for x in sec['new']]}", flush=True)
    (work / "cost.json").write_text(json.dumps(out, indent=1) + "\n")
    print("DONE", flush=True)
    return 0


def run(a) -> int:
    import torch

    from algorithms.sgseek.index import alphabet_eval as ae
    from algorithms.sgseek.index import learned_letters as ll
    from algorithms.sgseek.index import scan_cluster
    from algorithms.sgseek import coarse_letters, engine
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    prefix = str(data / "truth-targets")
    names = {v: k for k, v in ae.read_lookup(prefix + ".lookup").items()}
    rng = np.random.default_rng(a.seed)

    log("truth")
    truth = read_truth(data / "truth.tsv", names)
    tmin = np.minimum(truth["tmq"], truth["tmt"])
    sel, queries, offsets, targets = sample_list(truth["q"], truth["t"], tmin, a.per_band, rng)
    qk, tk = truth["q"][sel], truth["t"][sel]
    tm_truth = tmin[sel]
    np.savez(work / "list.npz", queries=queries, offsets=offsets, targets=targets)
    P = len(sel)

    log("letters and structures")
    letters = ll.db_letters(prefix, a.model, "cuda", library=a.library)
    keys = np.asarray(letters["keys"], np.int64)
    row_of = {k: i for i, k in enumerate(keys.tolist())}
    cas = {k: np.asarray(ca, np.float32) for k, _n, ca, _s in ae.read_structures(prefix, fast=True)}
    ca_list = [cas[k] for k in keys.tolist()]
    lens = np.array([len(c) for c in ca_list], np.int64)
    if not np.array_equal(lens, letters["learned_a_len"]):
        raise RuntimeError("letters and CA records differ in length")
    offs_np = np.r_[0, np.cumsum(lens)].astype(np.int64)
    pq = np.array([row_of[k] for k in qk.tolist()], np.int64)
    pt = np.array([row_of[k] for k in tk.tolist()], np.int64)
    dev = "cuda"
    ca = torch.as_tensor(np.concatenate(ca_list), device=dev)
    offs = torch.as_tensor(offs_np, device=dev)
    geo = {"ca": ca, "offs": offs, "lens": torch.as_tensor(lens, device=dev), "fr": frames(ca, offs)}

    log("coarse database")
    copy, record = coarse_letters.build(prefix, work, letters, a.model)
    coarse_args = coarse_letters.foldseek_args(work, record)
    np.save(work / "coarse_args.npy", np.array(coarse_args))

    kmax = max(a.starts)
    seeds, seconds, notes = {}, {}, {}
    sync = torch.cuda.synchronize

    z = None
    if "b" in a.arms:
        log("(b) word hits")
        t = {"learned_a_len": lens, "learned_b_len": lens, "learned_a_tok": letters["learned_a_tok"].astype(np.int16),
             "learned_b_tok": letters["learned_b_tok"].astype(np.int16), "learned_sizes": ll.SIZES}
        sync(); t0 = time.perf_counter()
        pair_key = pq * len(keys) + pt
        order = np.argsort(pair_key)
        p_b, i_b, j_b, notes["b"] = word_corr(t, np.unique(pq), pair_key[order], len(keys))
        p_b = order[p_b]
        o = np.argsort(p_b, kind="stable")
        sync(); t1 = time.perf_counter()
        seeds["b"], _vb = vote(geo, pq, pt, (p_b[o], i_b[o], j_b[o]), kmax)
        sync(); t2 = time.perf_counter()
        seconds["b"] = {"words": t1 - t0, "vote": t2 - t1}
        log(f"(b) {notes['b']} hits; pairs with a hit {len(np.unique(p_b))} of {P}; {seconds['b']}")

    if "c" in a.arms or "ec" in a.arms:
        log("(c) diagonals")
        blob = torch.load(a.model, map_location="cpu", weights_only=False)
        mats = [np.asarray(blob["matrices"][n]) for n in ("learned_a", "learned_b")]
        sync(); t0 = time.perf_counter()
        sets, _gains = diagonal_corr((letters["learned_a_tok"], letters["learned_b_tok"]), offs_np, pq, pt, mats, kmax)
        sync(); t1 = time.perf_counter()
        seeds["c"] = torch.cat([vote(geo, pq, pt, s, 1)[0] for s in sets], 1)
        sync(); t2 = time.perf_counter()
        seconds["c"] = {"diagonals": t1 - t0, "vote": t2 - t1}
        log(f"(c) {seconds['c']}")

    if "d" in a.arms:
        log("(d) reciprocal neighbours")
        sync(); t0 = time.perf_counter()
        z = states(a.model, ca_list)
        sync(); t1 = time.perf_counter()
        p_d, i_d, j_d = mutual_corr(z, offs_np, pq, pt)
        sync(); t2 = time.perf_counter()
        seeds["d"], _vd = vote(geo, pq, pt, (p_d, i_d, j_d), kmax)
        sync(); t3 = time.perf_counter()
        seconds["d"] = {"states": t1 - t0, "neighbours": t2 - t1, "vote": t3 - t2}
        notes["d"] = {"correspondences": len(p_d)}
        log(f"(d) {len(p_d)} mutual pairs; {seconds['d']}")

    starts = {arm: s.cpu().numpy() for arm, s in seeds.items()}
    del seeds, z, geo, ca, offs
    torch.cuda.empty_cache()
    np.savez(work / "starts.npz", **starts)

    # the default path against the old build, each in a process of its own
    if a.old_library:
        import subprocess
        for tag, lib in (("old", a.old_library), ("new", a.library)):
            subprocess.run([sys.executable, __file__, "align", "--library", lib, "--db", copy, "--list",
                            str(work / "list.npz"), "--out", str(work / f"align-{tag}.npy"),
                            "--coarse-args", *coarse_args], check=True)
        old, new = np.load(work / "align-old.npy"), np.load(work / "align-new.npy")
        print(f"CHECK default-path rows={len(new)} old={len(old)} identical={old.tobytes() == new.tobytes()}", flush=True)

    log("session")
    identity = np.array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], np.float32)
    results, timing = {}, {}
    with engine.Session(a.library, scan_cluster.session_options(copy, coarse_args) + ["--keep-arena"]) as session:
        t0 = time.perf_counter()
        rows_a, start_a = session.align_record(queries, offsets, targets)
        timing["a"] = {"coarse+refine": time.perf_counter() - t0}
        results["a"] = rows_a
        t0 = time.perf_counter()
        rows_c, _slots = session.align_from(queries, offsets, targets, start_a)
        refine_only = time.perf_counter() - t0
        ra, rc = np.sort(rows_a, order=["q", "t"]), np.sort(rows_c, order=["q", "t"])
        same = ra.tobytes() == rc.tobytes()
        moved = "" if same or len(ra) != len(rc) else \
            f" rows differing {int(((ra['tmq'] != rc['tmq']) | (ra['tmr'] != rc['tmr'])).sum())}"
        print(f"CHECK reproduce rows={len(rows_a)} given={len(rows_c)} identical={same}{moved} "
              f"started={int((~np.isnan(start_a[:, 0])).sum())} of {P} refine-only {refine_only:.2f} s", flush=True)
        timing["a"]["refine"] = refine_only
        # the starts' direction: the truth alignment's residues lie close under the coarse alignment's start as x_t =
        # R x_q + t
        conv = tuple(json.loads((data / "convention.json").read_text()).values())
        dist = {"R": [], "R^T": []}
        with open(data / "truth.tsv") as f:
            for k in rng.choice(P, min(300, P), replace=False).tolist():
                if np.isnan(start_a[k, 0]):
                    continue
                f.seek(int(truth["offset"][sel[k]]))
                r = _row(f.readline())
                c = ll.correspondences(r, {r["query"]: cas[qk[k]], r["target"]: cas[tk[k]]}, conv)
                if c is None:
                    continue
                pairs_ = c[0]
                R, tr = start_a[k, :9].reshape(3, 3), start_a[k, 9:]
                xq, xt = cas[qk[k]][pairs_[:, 0]], cas[tk[k]][pairs_[:, 1]]
                dist["R"].append(np.median(np.linalg.norm(xq @ R.T + tr - xt, axis=1)))
                dist["R^T"].append(np.median(np.linalg.norm(xq @ R + tr - xt, axis=1)))
        med = {k: float(np.median(v)) for k, v in dist.items()}
        print(f"CHECK direction median distance of the truth's aligned residues under the coarse alignment's starts: "
              f"x_t = R x_q + t {med['R']:.2f} A, R^T {med['R^T']:.2f} A", flush=True)
        if not med["R"] < med["R^T"]:
            raise RuntimeError("the starts' direction is not x_t = R x_q + t")
        for arm in [x for x in ("b", "c", "d") if x in a.arms]:
            s = starts[arm].copy()
            none = np.isnan(s[:, 0, 0])
            s[none, 0] = identity
            notes.setdefault(arm, {})["seeded"] = int((~none).sum())
            for k in a.starts:
                t0 = time.perf_counter()
                rows, slots = session.align_from(queries, offsets, targets, s[:, :k])
                timing[f"{arm}{k}"] = dict(seconds[arm], refine=time.perf_counter() - t0)
                results[f"{arm}{k}"] = rows
                if k > 1:
                    notes[f"{arm}{k}"] = {"slot_counts": np.bincount(slots, minlength=k).tolist()}
        if "e" in a.arms or "ec" in a.arms:
            t0 = time.perf_counter()
            results["e1"] = session.align_free(queries, offsets, targets)
            timing["e1"] = {"refine": time.perf_counter() - t0}
        if "ec" in a.arms and "c3" not in results:
            s = starts["c"].copy()
            s[np.isnan(s[:, 0, 0]), 0] = identity
            t0 = time.perf_counter()
            results["c3"], _slots = session.align_from(queries, offsets, targets, s[:, :3])
            timing["c3"] = dict(seconds["c"], refine=time.perf_counter() - t0)
    # (e) at more convergence tests, each in a session of its own
    for n in [x for x in a.convergence if x != 1] if "e" in a.arms else ():
        argv = [x if x != "--convergence=1" else f"--convergence={n}" for x in
                scan_cluster.session_options(copy, coarse_args) + ["--keep-arena"]]
        with engine.Session(a.library, argv) as session:
            t0 = time.perf_counter()
            results[f"e{n}"] = session.align_free(queries, offsets, targets)
            timing[f"e{n}"] = {"refine": time.perf_counter() - t0}
    # (e)+(c3): each pair's better row of the free start and the three diagonals, the engine's rule (the greater of
    # the two TM-scores, the free start on a tie)
    if "ec" in a.arms:
        both = {}
        for name in ("c3", "e1"):
            for r in results[name].tolist():
                old = both.get(r[:2])
                better = old is None or max(r[2], r[3]) > max(old[2], old[3])
                if better or (name == "e1" and max(r[2], r[3]) == max(old[2], old[3])):
                    both[r[:2]] = r
        results["ec3"] = np.array(list(both.values()), dtype=results["e1"].dtype)
        timing["ec3"] = {**{k: v for k, v in timing["c3"].items() if k != "refine"},
                         "refine": timing["c3"]["refine"] + timing["e1"]["refine"]}
    if "e" not in a.arms:
        results.pop("e1", None)
        timing.pop("e1", None)
    if "c" not in a.arms:
        results.pop("c3", None)
        timing.pop("c3", None)
    np.savez(work / "rows.npz", **results)

    # per pair: min-TM of each arm's refined row (0 where none), TM-align's, the band
    index = {(q, t): n for n, (q, t) in enumerate(zip(qk.tolist(), tk.tolist()))}
    tm = {}
    for arm, rows in results.items():
        v = np.zeros(P)
        for q, t, x, y in zip(rows["q"].tolist(), rows["t"].tolist(), rows["tmq"].tolist(), rows["tmr"].tolist()):
            if (q, t) in index:
                v[index[(q, t)]] = min(x, y)
        tm[arm] = v
    np.savez(work / "tm.npz", truth=tm_truth, q=qk, t=tk, **tm)
    (work / "timing.json").write_text(json.dumps(timing, indent=1) + "\n")
    print_results(tm, tm_truth, qk, starts, timing, a.seed)
    if a.exact:
        exact_rows(a, data, truth, sel, qk, tk, cas, tm, tm_truth)
    print("NOTES " + json.dumps(notes), flush=True)
    print("DONE", flush=True)
    return 0


def _exact_one(job):
    """TM-align's exact min-TM of a truth row's aligned pairs (exact_tm.tm_search, both normalisations)."""
    from algorithms.sgseek.train import exact_tm
    p, A, B = job
    X, Y = B[p[:, 1]].astype(float), A[p[:, 0]].astype(float)
    out = []
    for L in (len(A), len(B)):
        d0 = exact_tm.d0_final(L)
        out.append(exact_tm.tm_search(X, Y, L, d0, exact_tm.d0_search_of(d0))[0])
    return min(out)


def exact_rows(a, data, truth, sel, qk, tk, cas, tm, tm_truth) -> None:
    """Per band, on up to --exact sampled pairs"""
    from algorithms.sgseek.index import learned_letters as ll
    from multiprocessing import Pool
    conv = tuple(json.loads((data / "convention.json").read_text()).values())
    rng = np.random.default_rng(a.seed + 2)
    picks, jobs = [], []
    with open(data / "truth.tsv") as f:
        for lo, hi in BANDS:
            m = np.flatnonzero((tm_truth >= lo) & (tm_truth < hi))
            for k in np.sort(rng.choice(m, min(a.exact, len(m)), replace=False)).tolist():
                f.seek(int(truth["offset"][sel[k]]))
                r = _row(f.readline())
                c = ll.correspondences(r, {r["query"]: cas[qk[k]], r["target"]: cas[tk[k]]}, conv)
                if c is not None and len(c[0]) >= 3:
                    picks.append(k)
                    jobs.append((c[0], cas[qk[k]], cas[tk[k]]))
    with Pool(a.exact_processes) as pool:
        exact = np.array(pool.map(_exact_one, jobs, chunksize=8))
    picks = np.array(picks)
    for lo, hi in BANDS:
        m = (tm_truth[picks] >= lo) & (tm_truth[picks] < hi)
        k, e = picks[m], exact[m]
        within = " ".join(f"{arm}={float((tm[arm][k] >= e - 0.01).mean()):.3f}" for arm in tm)
        print(f"RESULT exact band={lo}-{hi} n={int(m.sum())} label={tm_truth[k].mean():.4f} exact={e.mean():.4f} "
              f"within0.01_of_exact {within} mean_minus_exact " +
              " ".join(f"{arm}={float((tm[arm][k] - e).mean()):+.4f}" for arm in tm), flush=True)


def print_results(tm, tm_truth, qk, starts, timing, seed) -> None:
    """RESULT lines per arm and band"""
    boot = np.random.default_rng(seed + 1)
    P = len(tm_truth)
    for arm in [x for x in tm if x != "a"] + ["a"]:
        base = arm.rstrip("0123456789")
        sec = timing[arm] if timing else {}
        for lo, hi in BANDS:
            m = (tm_truth >= lo) & (tm_truth < hi)
            delta = tm[arm][m] - tm["a"][m]
            mean, low, high = bootstrap(delta, qk[m], boot)
            star = lambda lo_, hi_: "*" if lo_ > 0 or hi_ < 0 else ""  # noqa: E731
            seeded = ""
            if base in starts:
                has = ~np.isnan(starts[base][m, 0, 0])
                seeded = f" seeded={float(has.mean()):.3f}"
                if has.any() and not has.all():
                    sm, sl, sh = bootstrap(delta[has], qk[m][has], boot)
                    seeded += f" seeded_delta={sm:+.4f} ci=[{sl:+.4f},{sh:+.4f}]{star(sl, sh)}"
            cost = f" s_per_1M={sum(sec.values()) / P * 1e6:.1f} (" + \
                ", ".join(f"{k} {v / P * 1e6:.1f}" for k, v in sec.items()) + ")" if sec else ""
            print(f"RESULT arm={arm} band={lo}-{hi} n={int(m.sum())}{seeded} tm={tm[arm][m].mean():.4f} "
                  f"a_tm={tm['a'][m].mean():.4f} delta={mean:+.4f} ci=[{low:+.4f},{high:+.4f}]{star(low, high)} "
                  f"within0.01={float((tm[arm][m] >= tm_truth[m] - 0.01).mean()):.3f} "
                  f"a_within0.01={float((tm['a'][m] >= tm_truth[m] - 0.01).mean()):.3f}{cost}", flush=True)


def report(a) -> int:
    """report: the RESULT lines again from a run's work directory (its timing where it saved one)."""
    work = Path(a.work)
    z = np.load(work / "tm.npz")
    tm = {k: z[k] for k in z.files if k not in ("truth", "q", "t")}
    starts = dict(np.load(work / "starts.npz"))
    timing = json.loads((work / "timing.json").read_text()) if (work / "timing.json").is_file() else None
    print_results(tm, z["truth"], z["q"], starts, timing, a.seed)
    return 0


COLUMNS = ("query", "target", "qstart", "qend", "qlen", "tstart", "tend", "tlen", "cigar")


def _row(line: str) -> dict:
    """A truth.tsv line's fields that learned_letters.correspondences reads."""
    r = dict(zip(COLUMNS, line.rstrip("\n").split("\t")))
    for c in ("qstart", "qend", "qlen", "tstart", "tend", "tlen"):
        r[c] = int(r[c])
    f = line.rstrip("\n").split("\t")
    r["u"], r["t"] = [float(x) for x in f[14].split(",")], [float(x) for x in f[15].split(",")]
    return r


# the coarse alignment's letters
AA_LINE = 1.4          # the amino acids' factor under Foldseek's 3Di+AA line (structurealign's)
FIT_OPEN = (4, 8, 12, 16, 24, 32, 40, 48, 64)   # gap open and extend grids of fit-gaps, quarter bits (the tracks'
FIT_EXTEND = (1, 2, 4, 6, 8, 12, 16)            # unit); extensions above the open are skipped


def database_structures(prefix, wanted=None):
    """A Foldseek database's entries in its CA index's order (wanted: names): keys, names, CA (float32), 3Di."""
    from algorithms.sgseek.index import alphabet_eval as ae
    keys, names, cas, ss = [], [], [], []
    for k, n, ca, s in ae.read_structures(prefix, wanted=wanted, fast=True):
        keys.append(k)
        names.append(n)
        cas.append(np.asarray(ca, np.float32))
        ss.append(s)
    return np.array(keys, np.int64), names, cas, ss


def candidate_tracks(arm, model_path, cas, ss=None, line=None):
    """An arm's coarse tracks over structures cas: letters [F, residues], sizes, matrices, biases, the amino acids'
    factor, the letters' seconds."""
    import torch

    from algorithms.sgseek.index import learned_letters as ll
    t0 = time.perf_counter()
    if arm in ("b", "c"):
        blob = ll.model_blob(model_path)
        if "coarse_matrices" not in blob:
            raise SystemExit(f"{model_path}: no coarse_matrices (learned_letters.py coarse-matrices)")
        if arm == "b":
            flat, _lens = ll.letters_flat(ll.load_model(model_path), cas)
            mats = blob["coarse_matrices"]["word"]
        else:
            flat, _lens = ll.align_letters(model_path, cas)
            flat = [flat]
            mats = blob["coarse_matrices"]["align"]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        letters = np.stack([np.asarray(f, np.uint8) for f in flat])
        sizes = [int(np.asarray(m).shape[0]) for m in mats]
        return {"letters": letters, "sizes": sizes, "matrices": [np.asarray(m, np.int16) for m in mats],
                "bias": [0] * len(sizes), "aa_factor": float(ll.COARSE_UNIT), "seconds": time.perf_counter() - t0}
    if arm != "3di-tracks":
        raise ValueError(arm)
    letters = line["code3di"][np.frombuffer("".join(ss).encode(), np.uint8)][None]
    return {"letters": letters, "sizes": [21], "matrices": [line["3di"]], "bias": [1],
            "aa_factor": AA_LINE, "seconds": time.perf_counter() - t0}


def split_tracks(tracks, sizes):
    """One track as len(sizes) tracks of its letters whose matrices (padded to sizes) sum to its own, its bias on
    the first: every cell's score unchanged (the kernels' paths of more tracks and wider alphabets)."""
    M = np.asarray(tracks["matrices"][0], np.int32)
    k0 = M.shape[0]
    cut = [M // len(sizes)] * (len(sizes) - 1)
    cut.append(M - sum(cut))
    mats = []
    for part, k in zip(cut, sizes):
        wide = np.zeros((k, k), np.int16)
        wide[:k0, :k0] = part
        mats.append(wide)
    return {**tracks, "letters": np.repeat(tracks["letters"], len(sizes), 0), "sizes": list(sizes), "matrices": mats,
            "bias": tracks["bias"] + [0] * (len(sizes) - 1)}


def set_tracks(session, keys, cas, tracks, gap_open, gap_extend) -> float:
    """The tracks in the session for entries keys (lengths of cas); the call's seconds."""
    t0 = time.perf_counter()
    lens = np.array([len(c) for c in cas], np.int64)
    session.coarse_tracks(keys, np.r_[0, np.cumsum(lens)], tracks["letters"], tracks["sizes"], tracks["matrices"],
                          tracks["bias"],
                          tracks["aa_factor"], gap_open, gap_extend)
    return time.perf_counter() - t0


def min_tm(rows, qk, tk):
    """Each listed pair's refined min-TM (0 where the arm has no row)."""
    index = {(q, t): n for n, (q, t) in enumerate(zip(qk.tolist(), tk.tolist()))}
    v = np.zeros(len(qk))
    for q, t, x, y in zip(rows["q"].tolist(), rows["t"].tolist(), rows["tmq"].tolist(), rows["tmr"].tolist()):
        if (q, t) in index:
            v[index[(q, t)]] = min(x, y)
    return v


def same_rows(a, b) -> bool:
    return np.sort(a, order=["q", "t"]).tobytes() == np.sort(b, order=["q", "t"]).tobytes()


def coarse_arm(session, queries, offsets, targets, label):
    """An arm's coarse alignment and refinement (align_record) and its starts refined again (align_from): the rows,
    the starts, the seconds of each, and whether the two give the same rows."""
    t0 = time.perf_counter()
    rows, starts = session.align_record(queries, offsets, targets)
    t1 = time.perf_counter()
    again, _slots = session.align_from(queries, offsets, targets, starts)
    t2 = time.perf_counter()
    same = same_rows(rows, again)
    print(f"CHECK reproduce arm={label} rows={len(rows)} given={len(again)} identical={same} "
          f"started={int((~np.isnan(starts[:, 0])).sum())} of {len(targets)}", flush=True)
    return rows, starts, {"coarse+refine": t1 - t0, "refine": t2 - t1}, same


def fit_gaps(a) -> int:
    """fit-gaps"""
    import torch

    from algorithms.sgseek.index import learned_letters as ll
    from algorithms.sgseek.index import scan_cluster
    from algorithms.sgseek import engine
    data = Path(a.data)
    prefix = str(data / "pool-clean")
    from algorithms.sgseek.index import alphabet_eval as ae
    key_of = {v: k for k, v in ae.read_lookup(prefix + ".lookup").items()}
    pairs = ll.PairTable([data / a.pairs])
    c = pairs.cols
    qk = np.array([key_of[n] for n in c["query"]], np.int64)
    tk = np.array([key_of[n] for n in c["target"]], np.int64)
    # a structure with itself is never listed (the coarse alignment refuses it in one database)
    tmin = np.where(qk == tk, -1.0, np.minimum(c["qtmscore"], c["ttmscore"]))
    sel, queries, offsets, targets = sample_list(qk, tk, tmin, a.per_band, np.random.default_rng(a.seed))
    wanted = set(c["query"][sel]) | set(c["target"][sel])
    keys, _names, cas, _ss = database_structures(prefix, wanted)
    tracks = candidate_tracks(a.candidate, a.model, cas)
    band = np.digitize(tmin[sel], [b[1] for b in BANDS[:-1]])
    grid, best = [], None
    with engine.Session(a.library, scan_cluster.session_options(prefix) + ["--keep-arena"]) as session:
        for go in a.open:
            for ge in a.extend:
                if ge > go:
                    continue
                set_tracks(session, keys, cas, tracks, go, ge)
                t0 = time.perf_counter()
                rows, _starts = session.align_record(queries, offsets, targets)
                seconds = time.perf_counter() - t0
                v = min_tm(rows, qk[sel], tk[sel])
                # bands the pair table does not reach (no pairs sampled) take no part in the objective
                means = [float(v[band == b].mean()) for b in range(len(BANDS)) if (band == b).any()]
                point = {"gap_open": go, "gap_extend": ge, "objective": float(np.mean(means)),
                         "bands": [round(m, 4) for m in means], "seconds": round(seconds, 2)}
                grid.append(point)
                print(f"FIT candidate={a.candidate} open={go} extend={ge} objective={point['objective']:.4f} "
                      f"bands={point['bands']} seconds={seconds:.2f}", flush=True)
                if best is None or point["objective"] > best["objective"]:
                    best = point
    edge = best["gap_open"] in (min(a.open), max(a.open)) or best["gap_extend"] in (min(a.extend), max(a.extend))
    print(f"FIT-BEST candidate={a.candidate} open={best['gap_open']} extend={best['gap_extend']} "
          f"objective={best['objective']:.4f} pairs={len(sel)} on_grid_edge={edge}", flush=True)
    blob = ll.model_blob(a.model)
    blob.setdefault("coarse_gaps", {})[a.candidate] = {**best, "grid": grid, "pairs": int(len(sel)), "seed": a.seed,
                                                      "per_band": a.per_band, "data": str(data), "pair_file": a.pairs}
    torch.save(blob, a.model)
    print("DONE", flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--library", required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--old-library")
    r.add_argument("--per-band", type=int, default=20000)
    r.add_argument("--starts", type=int, nargs="+", default=[1, 3])
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--arms", nargs="+", default=["b", "c", "d"], choices=["b", "c", "d", "e", "ec"],
                   help="the arms beside (a): e the free start, ec the free start and the three diagonals, best of")
    r.add_argument("--convergence", type=int, nargs="+", default=[1], help="(e)'s convergence tests, a session each")
    r.add_argument("--exact", type=int, default=0, help="pairs a band rescored by TM-align's exact search (0: none)")
    r.add_argument("--exact-processes", type=int, default=os.cpu_count())
    al = sub.add_parser("align")
    al.add_argument("--library", required=True)
    al.add_argument("--db", required=True)
    al.add_argument("--list", required=True)
    al.add_argument("--out", required=True)
    al.add_argument("--repeat", type=int, default=1, help="calls in the session, the last one's rows saved")
    al.add_argument("--coarse-args", nargs=argparse.REMAINDER)
    co = sub.add_parser("cost", help="the coarse alignment's seconds under each arm, and the default path's under two builds")
    co.add_argument("--data", required=True)
    co.add_argument("--model", required=True)
    co.add_argument("--library", required=True)
    co.add_argument("--work", required=True)
    co.add_argument("--old-library")
    co.add_argument("--per-band", type=int, default=20000)
    co.add_argument("--seed", type=int, default=0)
    co.add_argument("--repeat", type=int, default=5)
    fg = sub.add_parser("fit-gaps", help="a candidate's gaps on training pairs, into its model")
    fg.add_argument("--data", required=True, help="the training data (pool-clean, the pair table)")
    fg.add_argument("--model", required=True)
    fg.add_argument("--library", required=True)
    fg.add_argument("--candidate", required=True, choices=["b", "c"])
    fg.add_argument("--pairs", default="pairs-train.tsv")
    fg.add_argument("--per-band", type=int, default=1500)
    fg.add_argument("--seed", type=int, default=1)
    fg.add_argument("--open", type=int, nargs="+", default=list(FIT_OPEN))
    fg.add_argument("--extend", type=int, nargs="+", default=list(FIT_EXTEND))
    rp = sub.add_parser("report")
    rp.add_argument("--work", required=True)
    rp.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    try:
        return {"run": run, "align": align_rows, "report": report, "fit-gaps": fit_gaps,
                "cost": cost}[a.cmd](a)
    except Exception as e:
        if a.cmd in ("run", "fit-gaps", "cost"):
            print(f"STOPPED {type(e).__name__}: {e}", flush=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
