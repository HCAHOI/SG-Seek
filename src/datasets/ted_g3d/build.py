"""Build TED-G3D 1M (`ted-g3d`) or 5M (`ted-g3d-5m`), each step resumable from its receipt.

1M: TED domains of the AFDB Swiss-Prot chains (domains), their Gene3D labels (gene3d), the >= 95 % identity pairs to
the CATH34k queries (identity), the stock Foldseek database and the domains as PDB files (database), the
manifest (queries).
Needs data/processed/cath34k (the queries) and the AFDB Swiss-Prot database (`--dataset afdb590k-top1000`).
"""
from . import common as c, database, domains, gene3d, identity, queries, scale


def build_1m():
    domains.build()
    confirmed = gene3d.build()
    pairs = identity.build(c.DOMAINS, c.TED)
    searched = database.build(c.DOMAINS, c.TED)   # the Foldseek database with 3Di (_ss) that the searches read
    structures = database.structures(c.TED)
    return queries.build(confirmed, pairs, searched, structures)


def build(name):
    return {"ted-g3d": build_1m, "ted-g3d-5m": scale.build}[name]()
