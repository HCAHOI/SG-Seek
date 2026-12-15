"""A query set disjoint from SCOP140's, drawn from its own 15,211 target chains, for fitting a constant the
benchmark must not supply (the ranking key's stretch coefficient)."""
from __future__ import annotations

from collections import defaultdict

LEVEL = {3: "3", 2: "2", 1: "1", 0: "-"}


# One query SCOP code against one target chain's codes
def label(query: str, target: list[str]) -> str:
    q = query.split(".")
    best, undefined = 0, False
    for code in target:
        t = code.split(".")
        if q == t:
            best = 3
        elif q[:3] == t[:3]:
            if t[3] == "0":
                undefined = True
            else:
                best = max(best, 2)
        elif q[:2] == t[:2]:
            best = max(best, 1)
    return "." if undefined and best < 2 else LEVEL[best]


# combinetable rows -> chain -> its SCOP codes (the third column).
def target_codes(rows: list[str]) -> dict[str, list[str]]:
    return {fields[0]: fields[2].split() for fields in (row.rstrip("\n").split("\t") for row in rows) if len(fields) >= 3}


# The rule above.
def select(targets: dict[str, list[str]], cla: dict, folds: set[str]) -> tuple[list[tuple[str, str, str]], dict[str, int]]:
    counts: dict[str, int] = {}
    single = []
    for chain, codes in sorted(targets.items()):
        pdb, letter = chain[:4], chain[4:]
        domains = [d for d in cla.get(pdb, ()) if any(part.split(":")[0] == letter for part in d[1].split(","))]
        if len(codes) == 1 and len(domains) == 1 and domains[0][1] == f"{letter}:" and domains[0][2] == codes[0]:
            single.append((chain, codes[0], domains[0][0]))
    counts["whole-chain single domain"] = len(single)
    kept = [s for s in single if s[1][0] in "abcd" and s[1].split(".")[3] != "0"]
    counts["class a-d, family defined"] = len(kept)
    kept = [s for s in kept if ".".join(s[1].split(".")[:2]) not in folds]
    counts["fold-disjoint"] = len(kept)
    byfold: dict[str, list[str]] = defaultdict(list)
    for chain, codes in targets.items():
        for fold in {".".join(code.split(".")[:2]) for code in codes}:
            byfold[fold].append(chain)
    positive = []
    for chain, sccs, sid in kept:
        levels = {label(sccs, targets[other]) for other in byfold[".".join(sccs.split(".")[:2])] if other != chain}
        if "3" in levels and levels & {"2", "1"}:
            positive.append((chain, sccs, sid))
    counts["family and superfamily-or-fold positives"] = len(positive)
    chosen: dict[str, tuple[str, str, str]] = {}
    for chain, sccs, sid in positive:
        chosen.setdefault(".".join(sccs.split(".")[:3]), (chain, sccs, sid))
    counts["one per superfamily"] = len(chosen)
    return sorted(chosen.values()), counts


# The evaluator's two files for these queries: the combinetable (one row per target chain, one symbol per query in
# list order, the chain's codes kept as the third column) and the query list (query id, sccs, sid).
def tables(targets: dict[str, list[str]], queries: list[tuple[str, str, str]]) -> tuple[str, str]:
    rows = []
    for chain, codes in targets.items():
        symbols = "".join("." if chain == query else label(sccs, codes) for query, sccs, _ in queries)
        rows.append(f"{chain}\t{symbols}\t{' '.join(codes)} \n")
    return "".join(rows), "".join(f"{query}\t{sccs}\t{sid}\n" for query, sccs, sid in queries)
