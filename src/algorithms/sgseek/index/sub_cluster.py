#!/usr/bin/env python3
"""Build and update the representative hierarchy used for member nomination."""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, Mapping

import numpy as np


TAU, K = 0.8, 10

Align = Callable[[dict[int, list[int]]], Mapping[tuple[int, int], tuple[float, float]]]


def join_tm(clu: np.ndarray, edges: np.ndarray) -> dict[int, float]:
    """Each member's min-TM to its representative from the clustering's join (edges' rows (query, candidate,
    tm_query, tm_candidate, joined) with joined 1 whose candidate is the query's representative in clu)"""
    from algorithms.sgseek.index.scan_cluster import as_rows
    if edges.dtype.names:
        joined = as_rows(edges[edges["joined"] == 1])
    else:
        joined = edges[edges[:, 4] == 1] if edges.size else np.zeros((0, 5))
    q, c = joined[:, 0].astype(np.int64), joined[:, 1].astype(np.int64)
    if not len(q):
        return {}
    # a member's representative by key (-1 for a representative or a key clu lacks)
    rep_of = np.full(int(max(clu.max(initial=0), q.max())) + 1, -1, np.int64)
    rep_of[clu[:, 1]] = np.where(clu[:, 0] != clu[:, 1], clu[:, 0], -1)
    keep = rep_of[q] == c
    return dict(zip(q[keep].tolist(), np.minimum(joined[keep, 2], joined[keep, 3]).tolist()))


def sub_cluster(clu: np.ndarray, join: Mapping[int, float], lengths, tau: float, k: int, align: Align,
                placed: Mapping[int, int] | None = None) -> tuple[dict[int, int], dict]:
    """The second level of clu's (representative key, member key) rows (see the module's docstring): every entry's
    sub-representative (itself for a representative or a sub-representative) and the counts."""
    groups: dict[int, list[int]] = {}
    for r, m in clu.tolist():
        groups.setdefault(int(r), [])
        if m != r:
            groups[int(r)].append(int(m))
    sub_of: dict[int, int] = {r: r for r in groups}
    pending: dict[int, list[int]] = {}
    stats = {"tau": tau, "k": k, "representatives": len(groups), "members": 0, "joined_by_the_join_tm": 0,
             "without_join_tm": 0, "rounds": 0, "pairs": 0, "align_seconds": 0.0, "sub_representatives": 0,
             "round_seconds": []}
    # every TM-score the rounds were given, in round and key order: two runs' digests equal when every score is
    digest = hashlib.sha256()
    for r, members in groups.items():
        members.sort(key=lambda m: (-int(lengths[m]), m))
        stats["members"] += len(members)
        for m in members:
            if placed is not None and m in placed:
                sub_of[m] = placed[m]
                stats["placed"] = stats.get("placed", 0) + 1
                continue
            t = join.get(m)
            if t is not None and t >= tau:
                sub_of[m] = r
                stats["joined_by_the_join_tm"] += 1
            else:
                stats["without_join_tm"] += t is None
                pending.setdefault(r, []).append(m)
    subs: dict[int, list[int]] = {r: [] for r in pending}
    outside = 0  # the placed sub-representative of clusters with no member to place
    if placed is not None:
        for r, members in groups.items():
            for m in members:
                if placed.get(m) == m:
                    if r in subs:
                        subs[r].append(m)
                    else:
                        outside += 1

    def candidates(m: int, r: int) -> list[int]:
        t = join.get(m)

        def key(s: int):
            u = join.get(s)
            return (abs(t - u) if t is not None and u is not None else 1.0, abs(int(lengths[m]) - int(lengths[s])), s)
        chosen = heapq.nsmallest(k, subs[r], key=key)
        return chosen if t is not None else [r, *chosen[:max(0, k - 1)]]

    for p in range(max(map(len, pending.values()), default=0)):
        pairs: dict[int, list[int]] = {}
        clusters: dict[int, int] = {}
        for r, members in pending.items():
            if p < len(members):
                m = members[p]
                clusters[m] = r
                listed = candidates(m, r)
                if listed:
                    pairs[m] = listed
        started = time.perf_counter()
        tm = align(pairs) if pairs else {}
        stats["round_seconds"].append(round(time.perf_counter() - started, 3))
        stats["align_seconds"] += time.perf_counter() - started
        digest.update(repr(sorted(tm.items())).encode())
        stats["pairs"] += sum(map(len, pairs.values()))
        stats["rounds"] += 1
        for m, r in clusters.items():
            best, chosen = tau, None
            for s in pairs.get(m, ()):
                score = tm.get((m, s))
                if score is not None and min(score) >= best and (chosen is None or min(score) > best):
                    best, chosen = min(score), s
            if chosen is None:
                sub_of[m] = m
                subs[r].append(m)
            else:
                sub_of[m] = chosen
    stats["sub_representatives"] = sum(map(len, subs.values())) + outside
    stats["inheriting"] = stats["members"] - stats["sub_representatives"]
    stats["aligned_at_query_time_per_cluster"] = round((len(groups) + stats["sub_representatives"]) / max(1, len(groups)), 4)
    stats["align_seconds"] = round(stats["align_seconds"], 1)
    stats["tm_digest"] = digest.hexdigest()
    return sub_of, stats


def rows_of(clu: np.ndarray, sub_of: Mapping[int, int]) -> np.ndarray:
    """sub<tau>.tsv's rows: clu.tsv's entries in its order, each (its sub-representative, it)."""
    sub = np.fromiter((sub_of[m] for m in clu[:, 1].tolist()), np.int64, len(clu))
    return np.column_stack([sub, clu[:, 1].astype(np.int64)])


def database_of(index: Path) -> str:
    """The index's lndb copy of the build's database (<name>-sclu_seq), its keys clu.tsv's."""
    found = [p for p in index.glob("*-sclu_seq.lookup") if "-sclu-gpu" not in p.name]
    if len(found) != 1:
        raise SystemExit(f"{index}: no single <name>-sclu_seq database ({[p.name for p in found]}); give --db")
    return str(found[0])[:-len(".lookup")]


def lengths_of(db: str) -> np.ndarray:
    """Residues by key from the database's index (an entry is its sequence, a newline and a null)."""
    index = np.loadtxt(db + ".index", dtype=np.int64, ndmin=2)
    out = np.zeros(int(index[:, 0].max()) + 1, dtype=np.int64)
    out[index[:, 0]] = index[:, 2] - 2
    return out


def replace(path: Path, text: str) -> None:
    """path's content as text, written beside it and renamed over it: a link at path is replaced, never written
    through (an index may link its clu/ files to another's)."""
    replace_lines(path, [text])


def replace_lines(path: Path, lines) -> None:
    """replace() with the text given as an iterable of strings, written as they come."""
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w") as handle:
        handle.writelines(lines)
    os.replace(partial, path)


def name_lines(rows: np.ndarray, names: Mapping[int, str], part: int = 1 << 20):
    """sub<tau>-names.tsv's lines: each row's two names, the rows whose sub-representative is another entry."""
    take = getattr(names, "take", None)  # alphabet_eval.NameTable's, many at once
    for at in range(0, len(rows), part):
        block = rows[at:at + part]
        block = block[block[:, 0] != block[:, 1]]
        if take:
            yield from map("{}\t{}\n".format, take(block[:, 0]), take(block[:, 1]))
        else:
            yield from (f"{names[s]}\t{names[m]}\n" for s, m in block.tolist())


def chunked(rows: np.ndarray, part: int = 1 << 20):
    """rows' Python lists a part at a time."""
    for at in range(0, len(rows), part):
        yield from rows[at:at + part].tolist()


def level(clu_dir: Path, clu: np.ndarray, names: Mapping[int, str], join: Mapping[int, float], db: str, lib: str,
          tau: float = TAU, k: int = K, gpu_lock: str | None = None, began: float | None = None,
          keep_arena: bool = True, coarse_args=(), coarse_tracks: dict | None = None,
          carried: Mapping[int, int] | None = None, refinement: str | None = None) -> dict:

    from algorithms.sgseek.index import scan_cluster
    from algorithms.sgseek import engine
    began = time.perf_counter() if began is None else began
    lengths = lengths_of(db)
    read = time.perf_counter() - began
    made = clu
    if carried is not None:
        known = np.isin(clu[:, 1], np.fromiter(carried, np.int64, len(carried)))
        # the clusters whose every entry is carried
        kept = ~np.isin(clu[:, 0], clu[~known, 0])
        made = clu[~kept]
    refinement = refinement or scan_cluster.INDEX_REFINEMENT
    options = scan_cluster.session_options(db, coarse_args, refinement) + (["--keep-arena"] if keep_arena else [])
    with engine.Session(lib, options) as session:
        if coarse_tracks:
            session.coarse_tracks(**coarse_tracks)
        sub_of, stats = sub_cluster(made, join, lengths, tau, k,
                                    lambda pairs: scan_cluster.align(session, pairs, gpu_lock)[0], placed=carried)
    if carried is not None:
        sub_of.update((m, carried[m]) for m in clu[kept, 1].tolist())
        made_reps = np.unique(made[:, 0])
        appended = int(np.isin(made_reps, np.fromiter(carried, np.int64, len(carried))).sum())
        stats.update(carried_clusters=len(np.unique(clu[kept, 0])), appended_clusters=appended,
                     made_clusters=len(made_reps) - appended, carried_entries=int(kept.sum()))
    name = f"sub{float(tau)!r}"
    rows = rows_of(clu, sub_of)
    replace_lines(clu_dir / f"{name}.tsv", (f"{s}\t{m}\n" for s, m in chunked(rows)))
    replace_lines(clu_dir / f"{name}-names.tsv", name_lines(rows, names))
    stats.update(db=db, refinement=refinement, keep_arena=keep_arena, read_seconds=round(read, 1), seconds=round(time.perf_counter() - began, 1))
    replace(clu_dir / f"{name}.json", json.dumps(stats, indent=1) + "\n")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("index")
    parser.add_argument("library", help="the engine: its build's libsgseek.so")
    parser.add_argument("--tau", type=float, default=TAU, help="the sub-representative's join threshold, min-TM")
    parser.add_argument("--k", type=int, default=K, help="the sub-representative a member is aligned against, at most")
    parser.add_argument("--gpu-lock", help="a lock file held around each round's sgseek call")
    parser.add_argument("--db", help="the database clu.tsv's keys are of (default: the index's <name>-sclu_seq)")
    parser.add_argument("--into", help="the directory the level's files are written in (default: <index>/clu)")
    parser.add_argument("--no-keep-arena", action="store_true", help="the device arena allocated every round")
    args = parser.parse_args(argv)
    from algorithms.sgseek.index import alphabet_eval as ae
    began = time.perf_counter()
    index, clu_dir = Path(args.index), Path(args.index) / "clu"
    db = args.db or database_of(index)
    clu = np.fromfile(clu_dir / "clu.tsv", dtype=np.int64, sep=" ").reshape(-1, 2)
    names = ae.read_lookup(str(clu_dir / "db.lookup"))
    db_names = ae.read_lookup(db + ".lookup")
    if wrong := [k for k in names if db_names.get(k) != names[k]][:3]:
        raise SystemExit(f"{db}: keys {wrong} name other structures than {clu_dir / 'db.lookup'}")
    from algorithms.sgseek.index import scan_cluster
    join = join_tm(clu, scan_cluster.read_edges(scan_cluster.edges_of(clu_dir)))
    into = Path(args.into) if args.into else clu_dir
    into.mkdir(parents=True, exist_ok=True)
    # an index with learned coarse letters: its matrix and gaps; with a model's tracks: the database's letters by the
    # model's encoder, its matrices and gaps
    from algorithms.sgseek import coarse_letters
    coarse = coarse_letters.record_of(index)
    tracks = coarse is not None and coarse.get("letters") == coarse_letters.TRACKS
    coarse_tracks = None
    if tracks:
        from algorithms.sgseek.index import learned_letters
        letters = learned_letters.db_letters(db, coarse["model"], library=args.library)
        keys, offsets, flat = coarse_letters.track_letters(letters)
        coarse_tracks = {"keys": keys, "offsets": offsets, "letters": flat,
                         **coarse_letters.session_tracks(index, coarse)}
    stats = level(into, clu, names, join, db, args.library, args.tau, args.k, args.gpu_lock, began,
                  keep_arena=not args.no_keep_arena,
                  coarse_args=coarse_letters.foldseek_args(index, coarse) if coarse and not tracks else (),
                  coarse_tracks=coarse_tracks)
    print(json.dumps(stats), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
