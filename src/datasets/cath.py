
from __future__ import annotations

from collections import Counter
from pathlib import Path

LEVELS = (("3", 5), ("2", 4), ("1", 3))   # symbol, the number of code fields that must agree


def label(query: tuple[str, ...], target: tuple[str, ...]) -> str:
    for symbol, depth in LEVELS:
        if query[:depth] == target[:depth]:
            return symbol
    return "-"


# domain -> (C, A, T, H, S35) for the S40 domains, from cath-domain-list.txt and the S40 list.
def read_codes(domain_list: Path, s40_list: Path) -> dict[str, tuple[str, ...]]:
    s40 = {line.strip() for line in s40_list.read_text().splitlines() if line.strip()}
    codes = {}
    with domain_list.open() as handle:
        for line in handle:
            if not line.startswith("#") and (f := line.split()) and f[0] in s40:
                codes[f[0]] = tuple(f[1:6])
    if missing := s40 - codes.keys():
        raise ValueError(f"{len(missing)} S40 domains without a CATH code, e.g. {sorted(missing)[:3]}")
    return codes


# The rule above; excluded: lower-case PDB ids. Returns [(domain, code)] by name and the count after each step.
def select(codes: dict[str, tuple[str, ...]], excluded: set[str]) -> tuple[list[tuple[str, tuple[str, ...]]], dict[str, int]]:
    count = {depth: Counter(code[:depth] for code in codes.values()) for _, depth in LEVELS}
    counts = {"S40 domains": len(codes)}
    kept = sorted(d for d, code in codes.items() if code[0] in "123")
    counts["class 1-3"] = len(kept)
    kept = [d for d in kept if d[:4].lower() not in excluded]
    counts["not a SCOP140 or fold-disjoint query's PDB entry"] = len(kept)

    def positives(code):   # targets at each level: same code at depth d, less those deeper (and itself at 5)
        return [count[5][code[:5]] - 1, count[4][code[:4]] - count[5][code[:5]], count[3][code[:3]] - count[4][code[:4]]]
    kept = [d for d in kept if all(positives(codes[d]))]
    counts["a target at each level"] = len(kept)
    chosen: dict[tuple[str, ...], str] = {}
    for d in kept:
        chosen.setdefault(codes[d][:4], d)
    counts["one per superfamily"] = len(chosen)
    return sorted((d, codes[d]) for d in chosen.values()), counts


# The evaluator's two files: combinetable (target, one symbol per query in list order, its code) and the query list
# (query, code, query), the targets being every domain that is not a query.
def tables(codes: dict[str, tuple[str, ...]], queries: list[tuple[str, tuple[str, ...]]]) -> tuple[str, str]:
    names = {q for q, _ in queries}
    rows = [f"{t}\t{''.join(label(qc, code) for _, qc in queries)}\t{'.'.join(code)}\n"
            for t, code in sorted(codes.items()) if t not in names]
    return "".join(rows), "".join(f"{q}\t{'.'.join(code)}\t{q}\n" for q, code in queries)
