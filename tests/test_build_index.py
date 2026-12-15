"""python -m algorithms.sgseek.index.build_index: the index build in one process, each step's arrays handed to the next in memory. The GPU's
parts are faked (the letters, the word index, the segment index), sgseek is the stub library and Foldseek's tools
write only the padded database's lookup; what is checked is what the build writes and what it hands on."""
import copy
import json
import sys
import types
from pathlib import Path

import numpy as np

from algorithms.sgseek.index import alphabet_eval as ae  # noqa: E402
from algorithms.sgseek.index import build_index
from algorithms.sgseek.index import index_layout  # noqa: E402
from algorithms.sgseek.index import scan_cluster  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def letters_3di(monkeypatch):
    """These builds fake 3Di and contact5d letters, so they build with --learned-letters none."""
    monkeypatch.setattr(build_index, "LEARNED_LETTERS", "none")


def _listed(lists: dict, queries, arrays: bool):
    """A fake word index's lists as rank() returns them: by query id, or with arrays as (offsets, targets)."""
    if not arrays:
        return lists
    out = [lists[int(q)] for q in queries]
    return (np.r_[0, np.cumsum([len(x) for x in out])].astype(np.int64),
            np.array([t for x in out for t in x], dtype=np.int64))

def test_one_process_writes_the_index_and_no_file_between_its_steps(tmp_path, monkeypatch, capsys):
    import engine_stub
    db = tmp_path / "db"
    keys = np.arange(1, 6)
    names = [f"d{k}" for k in keys]
    (tmp_path / "db.lookup").write_text("".join(f"{k}\t{n}\t{k}\n" for k, n in zip(keys, names)))
    lengths = np.array([40, 35, 30, 25, 20])
    # the database's index: an entry is its sequence, a newline and a null (the sub level reads the lengths from it)
    (tmp_path / "db.index").write_text("".join(f"{k}\t0\t{n + 2}\n" for k, n in zip(keys, lengths)))
    letters = {"keys": keys, "names": np.array(names), "3di_len": lengths, "contact5d_len": lengths,
               "3di_tok": np.zeros(lengths.sum(), np.int16), "contact5d_tok": np.zeros(lengths.sum(), np.int16)}
    monkeypatch.setattr(build_index.gpu_scan, "tokens", lambda prefix, alphabets, device=None, **kwargs: dict(letters))

    class WordIndex:  # GPUAdaptiveWordIndex: every allowed target but the query, in index order
        last: dict = {}

        def __init__(self, t, m, band=4, listed=100):
            self.n = len(t["keys"])

        def add(self, ids):
            pass

        def rank(self, queries, top, allowed=None, arrays=False):
            ok = allowed if allowed is not None else np.ones(self.n, bool)
            return _listed({int(q): [j for j in range(self.n) if ok[j] and j != int(q)][:top] for q in queries}, queries, arrays), 0.0
    monkeypatch.setattr(scan_cluster.scan_mates, "GPUAdaptiveWordIndex", WordIndex)

    def finalize(db_, work, out, foldseek, threads):  # Foldseek's tools: the padded copy renumbers (key + 100)
        Path(out + "-gpu.lookup").write_text("".join(f"{r + 100}\td{r}\t0\n" for r in map(int, Path(work / "reps.keys").read_text().split())))
    monkeypatch.setattr(scan_cluster.afdb_cluster_db, "finalize", finalize)

    def build(args, names=None):
        Path(args.out).mkdir(parents=True)
        return sorted(names)
    fake = types.SimpleNamespace(build=build)
    import algorithms.sgseek
    monkeypatch.setitem(sys.modules, "algorithms.sgseek.segment_index", fake)
    monkeypatch.setattr(algorithms.sgseek, "segment_index", fake, raising=False)
    executable = engine_stub.build(tmp_path / "build")
    # 3 joins 1 (TM 0.9 and 0.85, so it takes 1's row at the sub level, no structural alignment) and 4 joins 2 (0.55 and 0.6, so it is a
    # subcluster representative: its cluster has no other); 5 aligns nothing above 0.5
    monkeypatch.setenv("STUB_SGSEEK_TM", str(engine_stub.tm_table(tmp_path / "tm.bin", {
        (2, 1): (0.4, 0.45), (3, 1): (0.9, 0.85), (3, 2): (0.35, 0.3), (4, 1): (0.2, 0.25), (4, 2): (0.55, 0.6),
        (5, 1): (0.1, 0.2)})))
    out = tmp_path / "idx"
    assert build_index.main([str(db), str(out), str(executable), "foldseek", "w.pt", "--word-index", "torch", "--batch", "2"]) == 0
    assert (out / "clu" / "clu.tsv").read_text() == "1\t1\n1\t3\n2\t2\n2\t4\n5\t5\n"
    assert not (out / "clu" / "edges.tsv").exists()
    assert scan_cluster.read_edges(out / "clu" / "edges.npy")[:, :2].astype(int).tolist() == [
        [2, 1], [3, 1], [3, 2], [4, 1], [4, 2], [5, 1]]
    reps = out / "clu" / "reps"
    assert np.load(reps / "names.npy").tolist() == ["d1", "d2", "d5"] and np.load(reps / "3di_tok.npy").dtype == np.uint8
    graph = np.load(out / "graph.npz")
    assert graph["names"].tolist() == ["d1", "d2", "d5"]
    # the graph connects representatives aligned during clustering at TM >= 0.3: d1-d2 at 0.4 (2 aligned to 1); d5 aligned 1 at 0.1 only,
    # so it has no edge, and no word-hit edge is added; the graph is kept once
    assert (graph["ptr"].tolist(), graph["dst"].tolist()) == ([0, 1, 2, 2], [1, 0])
    assert np.allclose(graph["w"], [0.4, 0.4])
    assert not (out / "graph-kmer-hop.npz").exists() and not (out / "graph-aligned-hop.npz").exists()
    assert np.load(out / "graph.beam" / "aligned.npy").tolist() == [1, 1]
    assert np.load(reps / "keys-idx-sclu-gpu.npy").tolist() == [101, 102, 105]
    assert np.load(out / "segidx" / "keys-idx-sclu-gpu.npy").tolist() == [101, 102, 105]
    assert np.load(out / "graph.beam" / "keys-idx-sclu-gpu.npy").tolist() == [101, 102, 105]
    # nothing passed between the steps as a file: no letters file, no packed-letters archive, no seed graph
    written = {str(p.relative_to(out)) for p in out.rglob("*")}
    assert not {"tokens.npz", "clu/reps.npz", "seed"} & written and not any(w.startswith("seed/") for w in written)
    assert json.loads((out / "clu" / "build.json").read_text())["representatives"] == 3
    # the sub level at 0.8 from the clustering rows and join TMs handed over: 3 takes 1's row, 4 is 2's subcluster representative
    assert (out / "clu" / "sub0.8.tsv").read_text() == "1\t1\n1\t3\n2\t2\n4\t4\n5\t5\n"
    assert (out / "clu" / "sub0.8-names.tsv").read_text() == "d1\td3\n"
    level = json.loads((out / "clu" / "sub0.8.json").read_text())
    assert (level["members"], level["joined_by_the_join_tm"], level["sub_representatives"], level["pairs"]) == (2, 1, 1, 0)
    lines = capsys.readouterr().out
    for step in ("tokens", "hierarchy", "graph", "segment index", "search caches", "sub level"):
        assert f"-- {step}: " in lines and "peak RSS" in lines


LENGTHS = {1: 40, 2: 35, 3: 30, 4: 25, 5: 20, 6: 15}


def _segments_of(names):
    """The toy segment index's rows: two segments per representative, from its name alone (a representative's rows are its own)."""
    idx = [int(n[1:]) for n in names]
    return {"names": np.array(names), "owner": np.repeat(np.arange(len(names)), 2).astype(np.int32),
            "start": np.array([[0, i] for i in idx], np.int32).reshape(-1),
            "end": np.array([[i + 5, i + 9] for i in idx], np.int32).reshape(-1),
            "emb": np.array([[[i, -i], [2 * i, 0.5]] for i in idx], np.float16).reshape(-1, 2)}


def _toy_case(tmp_path, monkeypatch, tm: dict, dbs: dict[str, list[int]]):
    """Toy databases (dbs: each one's keys; key k is d<k> of LENGTHS[k] residues, in key order), the GPU's and Foldseek's
    fakes (each database's letters; a word index listing every allowed target but the query in id order; the padded
    lookup; the toy segment index, _segments_of) and the stub engine answering tm; returns the stub library."""
    import engine_stub
    for db, keys in dbs.items():
        (tmp_path / f"{db}.lookup").write_text("".join(f"{k}\td{k}\t{k}\n" for k in keys))
        # the database's index: an entry is its sequence, a newline and a null (the sub level reads the lengths)
        (tmp_path / f"{db}.index").write_text("".join(f"{k}\t0\t{LENGTHS[k] + 2}\n" for k in keys))

    def tokens(prefix, alphabets, device=None, **kwargs):
        keys = np.array(sorted(ae.read_lookup(prefix + ".lookup")))
        lengths = np.array([LENGTHS[k] for k in keys.tolist()])
        return {"keys": keys, "names": np.array([f"d{k}" for k in keys]), "3di_len": lengths, "contact5d_len": lengths,
                "3di_tok": np.zeros(lengths.sum(), np.int16), "contact5d_tok": np.zeros(lengths.sum(), np.int16)}
    monkeypatch.setattr(build_index.gpu_scan, "tokens", tokens)

    class WordIndex:
        """Lists the allowed targets it holds (or the queries not stored) but the query, in id order, all of score 2;
        a slab holds what it adds of what its index lacks."""
        last: dict = {}
        part, chunk = 1 << 20, 1 << 27

        def __init__(self, t, m, band=4, listed=100):
            self.n, self.m = len(t["keys"]), m
            self.stored, self.own = np.zeros(self.n, bool), np.zeros(self.n, bool)

        def add(self, ids):
            ids = np.asarray(ids, np.int64)
            ids = ids[~self.stored[ids]]
            self.stored[ids] = self.own[ids] = True

        def slab(self):
            out = copy.copy(self)
            out.stored, out.own = self.stored.copy(), np.zeros(self.n, bool)
            return out

        def window_bytes(self):
            return 18

        def derived_m(self, allowed, new):
            return 1

        def word_counts(self, queries, cap):
            return np.zeros((1, len(queries)), np.int64)

        def rank(self, queries, top, allowed=None, arrays=False, scores=False, totals=None):
            ok = (allowed if allowed is not None else np.ones(self.n, bool)) & self.own
            ok[np.asarray(queries, np.int64)[~self.stored[queries]]] = True
            lists = {int(q): [j for j in range(self.n) if ok[j] and j != int(q)][:top] for q in queries}
            listed = _listed(lists, queries, arrays)
            if scores:
                listed += (np.full(len(listed[1]), 2, np.int64),)
            return listed, 0.0
    monkeypatch.setattr(scan_cluster.scan_mates, "GPUAdaptiveWordIndex", WordIndex)

    def finalize(db, work, out, fs, threads):  # the padded database's lookup: the representatives, renumbered
        reps = map(int, (Path(work) / "reps.keys").read_text().split())
        Path(out + "-gpu.lookup").write_text("".join(f"{r + 100}\td{r}\t0\n" for r in reps))
    monkeypatch.setattr(scan_cluster.afdb_cluster_db, "finalize", finalize)

    def build(args, names=None):
        out = Path(args.out)
        out.mkdir(parents=True)
        for name, array in _segments_of(sorted(names)).items():
            np.save(out / f"{name}.npy", array)
        (out / "encoder.bin").write_bytes(b"encoder")
        return sorted(names)
    import algorithms.sgseek
    fake = types.SimpleNamespace(build=build)
    monkeypatch.setitem(sys.modules, "algorithms.sgseek.segment_index", fake)
    monkeypatch.setattr(algorithms.sgseek, "segment_index", fake, raising=False)
    executable = engine_stub.build(tmp_path / "build")
    monkeypatch.setenv("STUB_SGSEEK_TM", str(engine_stub.tm_table(tmp_path / "tm.bin", tm)))
    return executable


# the timing records, and the update's own record
TIMINGS = {"graph-build.json", "clu/build.json", "clu/sub0.8.json", "tokens-build.json", "segidx/build.json",
           "update.json"}


def _same_files(a: Path, b: Path) -> None:
    """Two indexes' files equal, their own names normalised, the timing records aside."""
    files = lambda root: {str(p.relative_to(root)).replace(root.name, "*") for p in root.rglob("*") if p.is_file()}
    assert files(a) - TIMINGS == files(b) - TIMINGS - {"update.json"}
    for name in sorted(files(a) - TIMINGS):
        x, y = a / name.replace("*", a.name), b / name.replace("*", b.name)
        if name.endswith(".npz"):  # the archive's members, not its dates
            zx, zy = np.load(x), np.load(y)
            assert sorted(zx) == sorted(zy) and all(np.array_equal(zx[k], zy[k]) for k in zx), name
        else:
            assert x.read_bytes() == y.read_bytes(), name


def test_an_update_whose_new_entries_come_last_is_the_full_build(tmp_path, monkeypatch):
    """--update with the new entries all after the earlier ones in the build's order, one structure a batch: the build
    from scratch visits the earlier entries as the earlier index did, so the update (retained clusters and edges, the forward
    pass, no backward query, the segment index merged, the earlier entries' sub level kept and the new members placed after
    them, as a build visits them) writes its files byte for byte. d5 joins d2 (a cluster that gained a member: d4 keeps
    its subcluster representative row, d5 is placed against it), d6 a new representative (no representative within twice its length)."""
    executable = _toy_case(tmp_path, monkeypatch, {
        (2, 1): (0.4, 0.45), (3, 1): (0.9, 0.85), (3, 2): (0.35, 0.3), (4, 1): (0.2, 0.25), (4, 2): (0.55, 0.6),
        (5, 1): (0.1, 0.2), (5, 2): (0.6, 0.65)}, {"db": [1, 2, 3, 4, 5, 6], "old": [1, 2, 3, 4]})
    lib = str(executable)
    earlier, full, updated = tmp_path / "earlier", tmp_path / "full", tmp_path / "updated"
    assert build_index.main([str(tmp_path / "old"), str(earlier), lib, "foldseek", "w.pt", "--word-index", "torch", "--batch", "1"]) == 0
    assert build_index.main([str(tmp_path / "db"), str(full), lib, "foldseek", "w.pt", "--word-index", "torch", "--batch", "1"]) == 0
    assert build_index.main([str(tmp_path / "db"), str(updated), lib, "foldseek", "w.pt", "--word-index", "torch", "--batch", "1",
                             "--update", str(earlier)]) == 0
    assert (full / "clu" / "clu.tsv").read_text() == "1\t1\n1\t3\n2\t2\n2\t4\n2\t5\n6\t6\n"
    _same_files(full, updated)
    record = json.loads((updated / "update.json").read_text())
    assert record["structures"] == {"carried": 4, "new": 2} and record["representatives"] == {"carried": 2, "new": 1}
    assert record["backward"]["queries"] == 0 and record["edges"] == {"carried": 5, "added": 2}
    assert record["forward"]["pairs"] == 2 and record["segments"] == {"representatives": 3, "built": 1}
    assert record["sub_level"] == {"carried_clusters": 1, "appended_clusters": 1, "made_clusters": 1, "pairs": 1}
    assert {"tokens", "hierarchy", "graph", "segment index", "search caches", "sub level"} <= set(record["seconds"])


def test_the_backward_pass_aligns_earlier_entries_to_a_new_longer_representative(tmp_path, monkeypatch):
    """A new entry longer than every earlier one (d1) becomes a representative with nothing to join; the backward pass ranks d1
    against the earlier entries it precedes and is at most twice as long as and aligns its first k, kept as edges
    (earlier entry, d1) never joined: d3 stays with d2 though its TM with d1 is higher. The graph gets d1's edges through
    the members; both earlier clusters' sub level is carried."""
    executable = _toy_case(tmp_path, monkeypatch, {
        (3, 2): (0.9, 0.9), (4, 2): (0.3, 0.3), (5, 2): (0.2, 0.2), (5, 4): (0.6, 0.6),
        (2, 1): (0.5, 0.45), (3, 1): (0.95, 0.9), (4, 1): (0.1, 0.1), (5, 1): (0.35, 0.4)},
        {"db": [1, 2, 3, 4, 5], "old": [2, 3, 4, 5]})
    lib = str(executable)
    earlier, updated = tmp_path / "earlier", tmp_path / "updated"
    assert build_index.main([str(tmp_path / "old"), str(earlier), lib, "foldseek", "w.pt", "--word-index", "torch"]) == 0
    assert (earlier / "clu" / "clu.tsv").read_text() == "2\t2\n2\t3\n4\t4\n4\t5\n"
    assert build_index.main([str(tmp_path / "db"), str(updated), lib, "foldseek", "w.pt", "--word-index", "torch", "--update", str(earlier)]) == 0
    assert (updated / "clu" / "clu.tsv").read_text() == "1\t1\n2\t2\n2\t3\n4\t4\n4\t5\n"
    rows = scan_cluster.read_edges(updated / "clu" / "edges.npy")
    assert np.array_equal(rows[:-4], scan_cluster.read_edges(earlier / "clu" / "edges.npy"))
    assert rows[-4:].tolist() == [[2, 1, 0.5, 0.45, 0], [3, 1, 0.95, 0.9, 0], [4, 1, 0.1, 0.1, 0], [5, 1, 0.35, 0.4, 0]]
    graph = np.load(updated / "graph.npz")
    edges = {(str(graph["names"][a]), str(graph["names"][b])): round(float(w), 4) for a, b, w in
             zip(np.repeat(np.arange(len(graph["ptr"]) - 1), np.diff(graph["ptr"])), graph["dst"], graph["w"])}
    assert edges == {("d1", "d2"): 0.9, ("d2", "d1"): 0.9, ("d1", "d4"): 0.35, ("d4", "d1"): 0.35,
                     ("d2", "d4"): 0.3, ("d4", "d2"): 0.3}
    for name, array in _segments_of(["d1", "d2", "d4"]).items():
        got = np.load(updated / "segidx" / f"{name}.npy")
        if name == "emb":  # stored as int8 with a scale a segment
            want, scale = index_layout.int8_vectors(array)
            assert np.array_equal(got, want) and np.array_equal(np.load(updated / "segidx" / "emb-scale.npy"), scale)
            continue
        assert np.array_equal(got, array) and got.dtype == array.dtype, name
    assert not (updated / "segidx-new").exists() and (updated / "segidx" / "encoder.bin").read_bytes() == b"encoder"
    assert np.load(updated / "segidx" / "keys-updated-sclu-gpu.npy").tolist() == [101, 102, 104]
    assert (updated / "clu" / "sub0.8.tsv").read_text() == (
        "1\t1\n" + (earlier / "clu" / "sub0.8.tsv").read_text())
    record = json.loads((updated / "update.json").read_text())
    assert {k: record["backward"][k] for k in ("queries", "targets", "pairs", "edges")} == {
        "queries": 1, "targets": 4, "pairs": 4, "edges": 4}
    assert record["sub_level"] == {"carried_clusters": 2, "appended_clusters": 0, "made_clusters": 1, "pairs": 0}


def test_an_update_whose_backward_index_is_in_slabs_writes_the_same_index(tmp_path, monkeypatch):
    """The backward pass's word index in slabs of what free memory holds (here one carried member a slab: d3, d5)
    lists what one index lists: the update's files are the one-slab update's."""
    executable = _toy_case(tmp_path, monkeypatch, {
        (3, 2): (0.9, 0.9), (4, 2): (0.3, 0.3), (5, 2): (0.2, 0.2), (5, 4): (0.6, 0.6),
        (2, 1): (0.5, 0.45), (3, 1): (0.95, 0.9), (4, 1): (0.1, 0.1), (5, 1): (0.35, 0.4)},
        {"db": [1, 2, 3, 4, 5], "old": [2, 3, 4, 5]})
    lib = str(executable)
    earlier = tmp_path / "earlier"
    assert build_index.main([str(tmp_path / "old"), str(earlier), lib, "foldseek", "w.pt", "--word-index", "torch"]) == 0
    single, slabbed = tmp_path / "single", tmp_path / "slabbed"
    assert build_index.main([str(tmp_path / "db"), str(single), lib, "foldseek", "w.pt", "--word-index", "torch", "--update", str(earlier)]) == 0
    sizes = []
    monkeypatch.setattr(scan_cluster, "device_free", lambda: 1 << 40)
    monkeypatch.setattr(scan_cluster, "slab_residues", lambda free, window, part: sizes.append(free) or 30)
    assert build_index.main([str(tmp_path / "db"), str(slabbed), lib, "foldseek", "w.pt", "--word-index", "torch", "--update", str(earlier)]) == 0
    assert sizes == [1 << 40]
    backward = json.loads((slabbed / "update.json").read_text())["backward"]
    assert (backward["pending"], backward["slabs"], backward["slab_sizes"]) == (2, 2, [30, 20])
    assert json.loads((single / "update.json").read_text())["backward"]["slabs"] == 1
    _same_files(single, slabbed)


def test_the_engine_s_word_index_is_opened_on_the_session_and_an_update_takes_no_spare(tmp_path, monkeypatch):
    """--word-index native: the clustering's word index is the engine's (engine.WordIndex), opened on the clustering's session with
    the build's library, and an update's session gets no --device-spare (the session sizes its arena beside the index);
    its lists being the torch index's (faked alike here), the files are the torch build's."""
    executable = _toy_case(tmp_path, monkeypatch, {
        (3, 2): (0.9, 0.9), (4, 2): (0.3, 0.3), (5, 2): (0.2, 0.2), (5, 4): (0.6, 0.6),
        (2, 1): (0.5, 0.45), (3, 1): (0.95, 0.9), (4, 1): (0.1, 0.1), (5, 1): (0.35, 0.4)},
        {"db": [1, 2, 3, 4, 5], "old": [2, 3, 4, 5]})
    lib = str(executable)
    opened = []

    def native(library, tok, lens, sizes, kmax, head, m, band=4, listed=100, session=None):
        opened.append((library, session is not None, len(lens), kmax, listed))
        return scan_cluster.scan_mates.GPUAdaptiveWordIndex({"keys": np.zeros(len(lens))}, m, band=band, listed=listed)
    monkeypatch.setattr(scan_cluster.engine, "WordIndex", native)
    argv = tmp_path / "argv.log"
    monkeypatch.setenv("STUB_SGSEEK_ARGV", str(argv))
    earlier = tmp_path / "earlier"
    assert build_index.main([str(tmp_path / "old"), str(earlier), lib, "foldseek", "w.pt", "--word-index", "torch"]) == 0
    assert opened == []
    outs = {}
    for kind in ("torch", "native"):
        argv.write_text("")
        outs[kind] = tmp_path / kind
        assert build_index.main([str(tmp_path / "db"), str(outs[kind]), lib, "foldseek", "w.pt", "--word-index", "torch", "--update",
                                 str(earlier), "--word-index", kind]) == 0
        spare = [w for line in argv.read_text().splitlines() for w in line.split("\t") if w.startswith("--device-spare")]
        assert bool(spare) == (kind == "torch"), (kind, spare)
    assert opened == [(lib, True, 5, 5, 100)]
    _same_files(outs["torch"], outs["native"])


def test_an_update_needs_every_earlier_entry_in_the_database(tmp_path, monkeypatch):
    executable = _toy_case(tmp_path, monkeypatch, {(2, 1): (0.2, 0.2), (4, 1): (0.2, 0.2), (4, 2): (0.2, 0.2)},
                           {"db": [1, 2, 3], "old": [1, 2, 4]})
    earlier = tmp_path / "earlier"
    assert build_index.main([str(tmp_path / "old"), str(earlier), str(executable), "foldseek", "w.pt", "--word-index", "torch"]) == 0
    with pytest.raises(SystemExit, match="lacks entries"):
        build_index.main([str(tmp_path / "db"), str(tmp_path / "u"), str(executable), "foldseek", "w.pt", "--word-index", "torch",
                          "--update", str(earlier)])


def test_backward_queries_are_the_earlier_entries_a_new_representative_could_list():
    # the order is position's; lengths 50 (new representative), 40, 30 (new representative), 24, 14, 10 (new, not a representative)
    position = np.array([0, 1, 2, 3, 4, 5])
    lengths = np.array([50, 40, 30, 24, 14, 10])
    carried = np.array([False, True, False, True, True, False])
    new_reps = np.array([True, False, True, False, False, False])
    # 40 and 24 follow a new representative at most twice as long; 14 follows only longer than 28
    assert scan_cluster.backward_queries(position, lengths, carried, new_reps).tolist() == [1, 3]
    # in the order, not by index
    shuffled = np.array([5, 4, 3, 2, 1, 0])
    assert scan_cluster.backward_queries(shuffled, lengths[::-1].copy(), carried[::-1].copy(),
                                         new_reps[::-1].copy()).tolist() == [4, 2]


def test_backward_pairs_are_each_new_representative_s_first_k_it_precedes_within_twice_its_length():
    # the order is position's; lengths 50 (new representative, id 0), 40, 30 (new representative, id 2), 24, 14, 10
    position = np.array([0, 1, 2, 3, 4, 5])
    lengths = np.array([50, 40, 30, 24, 14, 10])
    # 0 lists 4 (too short: 14 < 25), 2, 1, 3 (too short: 24 < 25); 2 lists 1 and 0 (before it), 5 and 4 (too short:
    # 10, 14 < 15), 3
    qidx = np.array([0, 2])
    offsets = np.array([0, 4, 9])
    targets = np.array([4, 2, 1, 3, 1, 0, 5, 4, 3])
    row, target = scan_cluster.backward_pairs(qidx, offsets, targets, position, lengths, 2)
    assert (row.tolist(), target.tolist()) == ([0, 0, 1], [2, 1, 3])
    row, target = scan_cluster.backward_pairs(qidx, offsets, targets, position, lengths, 1)
    assert (row.tolist(), target.tolist()) == ([0, 1], [2, 3])


def test_edges_read_back_as_written_in_either_format(tmp_path):
    """The edges rows through the text (an index built before edges.npy) and through EDGE_RECORD rows read back equal;
    a TM-score of more than four decimals is refused rather than rounded."""
    rows = np.array([[3, 1, 0.1, 0.2678, 1], [12, 7, 1.0, 0.0001, 0], [5, 2, 0.0, 0.3333, 0], [9, 4, 0.95, 0.5, 1]],
                    np.float64)
    for name in ("old.tsv", "edges.npy"):
        sink = scan_cluster.EdgeFile(tmp_path / name)
        sink.write(rows[:2])
        sink.write(rows[2:])
        sink.close()
        read = scan_cluster.read_edges(tmp_path / name)
        assert np.array_equal(read, rows) and read.dtype == np.float64, name
        assert np.array_equal(scan_cluster.as_rows(sink.rows()), rows), name
    # the file written a batch at a time is the one np.save writes of the concatenation
    np.save(tmp_path / "saved.npy", np.concatenate([scan_cluster.edge_records(rows[:2]),
                                                    scan_cluster.edge_records(rows[2:])]))
    assert (tmp_path / "edges.npy").read_bytes() == (tmp_path / "saved.npy").read_bytes()
    assert scan_cluster.edges_of(tmp_path) == tmp_path / "edges.npy"
    (tmp_path / "edges.npy").unlink()
    (tmp_path / "edges.tsv").write_text("")
    assert scan_cluster.edges_of(tmp_path) == tmp_path / "edges.tsv"
    assert scan_cluster.read_edges(tmp_path / "edges.tsv").shape == (0, 5)
    with pytest.raises(SystemExit, match="four decimals"):
        scan_cluster.EdgeFile(tmp_path / "bad.npy").write(np.array([[1, 2, 0.12345, 0.5, 0]]))


def test_copy_rows_copies_each_entry_and_runs_of_them():
    src = np.arange(2 * 12, dtype=np.uint8).reshape(2, 12)
    dst = np.zeros((2, 10), np.uint8)
    # entries of lengths 2, 3, 1, 0, 4: the first two follow one another in both, then a jump in src, then in dst
    dst_starts, src_starts, lengths = [0, 2, 5, 6, 6], [4, 6, 0, 1, 8], [2, 3, 1, 0, 4]
    build_index.copy_rows(dst, dst_starts, src, src_starts, lengths)
    want = np.zeros_like(dst)
    for d, s_, n in zip(dst_starts, src_starts, lengths):
        want[:, d:d + n] = src[:, s_:s_ + n]
    assert np.array_equal(dst, want)
    build_index.copy_rows(dst, [], src, [], [])


def test_merge_segments_orders_the_representatives_by_name_and_keeps_each_one_s_rows(tmp_path):
    a, b, out = tmp_path / "a", tmp_path / "b", tmp_path / "out"
    for part, names in ((a, ["d2", "d7"]), (b, ["d10", "d5"])):
        part.mkdir()
        for name, array in _segments_of(names).items():
            np.save(part / f"{name}.npy", array)
        (part / "encoder.bin").write_bytes(b"same")
        np.save(part / "keys-x-sclu-gpu.npy", np.arange(2))
    # one part already int8, as an earlier index is: the merge stores every vector as int8 with its scale
    q, scale = index_layout.int8_vectors(np.load(a / "emb.npy"))
    np.save(a / "emb.npy", q)
    np.save(a / "emb-scale.npy", scale)
    assert build_index.merge_segments([a, b], out) == ["d10", "d2", "d5", "d7"]
    for name, array in _segments_of(["d10", "d2", "d5", "d7"]).items():
        got = np.load(out / f"{name}.npy")
        if name == "emb":
            want, wscale = index_layout.int8_vectors(array)
            assert np.array_equal(got, want) and got.dtype == np.int8
            assert np.array_equal(np.load(out / "emb-scale.npy"), wscale)
            continue
        assert np.array_equal(got, array) and got.dtype == array.dtype, name
    assert sorted(p.name for p in out.iterdir()) == ["build.json", "emb-scale.npy", "emb.npy", "encoder.bin", "end.npy",
                                                     "names.npy", "owner.npy", "start.npy"]
    (b / "encoder.bin").write_bytes(b"other")
    with pytest.raises(SystemExit, match="another model"):
        build_index.merge_segments([a, b], tmp_path / "again")


def test_carried_sub_level_keeps_every_earlier_entry_s_sub_representative_under_the_new_keys(tmp_path):
    # earlier: 1 {2, 3}; 4 {5}; its sub level: 2 a subcluster representative, 3 under it, 5 with its representative; here every key moved by 10
    earlier_names = {k: f"d{k}" for k in range(1, 6)}
    key_of = {f"d{k}": k + 10 for k in range(1, 10)}
    new_of = build_index.key_map(earlier_names, key_of)
    assert new_of.tolist() == [-1, 11, 12, 13, 14, 15]
    sub = np.array([[1, 1], [2, 2], [2, 3], [4, 4], [4, 5]])
    assert build_index.carried_sub_level(sub, new_of) == {11: 11, 12: 12, 13: 12, 14: 14, 15: 14}


def test_carried_letters_reuses_the_stored_and_computes_the_new(tmp_path, monkeypatch):
    """The tracks path keeps every entry's letters keyed to the padded database: an update reads the earlier entries'
    from there and computes the new ones' and a sample of the earlier ones' (checked equal), in the database's
    _ca.index order; another encoder or a sample that differs gives None and the reason."""
    from algorithms.sgseek.index import learned_letters
    from algorithms.sgseek import coarse_letters
    truth = {"dA": [[1, 2, 3], [4, 5, 6]], "dB": [[7, 8], [9, 10]], "dC": [[11], [12]], "dX": [[13, 14, 15, 16], [0, 1, 2, 3]]}
    earlier = tmp_path / "e"
    (earlier / "coarse").mkdir(parents=True)
    (earlier / "clu" / "reps").mkdir(parents=True)
    (earlier / "coarse" / "coarse.json").write_text(json.dumps({"letters": "tracks"}))
    (earlier / "clu" / "reps" / coarse_letters.ENCODER).write_bytes(b"M")
    (earlier / "e-sclu-gpu_seq.lookup").write_text("100\tdA\t0\n101\tdB\t0\n102\tdC\t0\n")
    stored = [truth[n] for n in ("dA", "dB", "dC")]
    np.save(earlier / "coarse" / "keys-e-sclu-gpu.npy", np.array([100, 101, 102]))
    np.save(earlier / "coarse" / "offsets-e-sclu-gpu.npy", np.r_[0, np.cumsum([len(s[0]) for s in stored])])
    np.save(earlier / "coarse" / "letters-e-sclu-gpu.npy", np.concatenate([np.array(s, np.uint8) for s in stored], 1))
    db = str(tmp_path / "db")
    (tmp_path / "db.lookup").write_text("1\tdB\t1\n2\tdX\t2\n3\tdA\t3\n4\tdC\t4\n")
    (tmp_path / "db_ca.index").write_text("3\t0\t9\n1\t0\t9\n2\t0\t9\n4\t0\t9\n")   # the read order: dA, dB, dX, dC
    monkeypatch.setattr(learned_letters, "export_native", lambda model, path: Path(path).write_bytes(b"M"))
    asked = []

    def tokens(prefix, alphabets, device=None, wanted=None, stats=None, **kwargs):
        asked.append(set(wanted))
        order = [(k, n) for k, n in ((3, "dA"), (1, "dB"), (2, "dX"), (4, "dC")) if n in wanted]
        out = {"keys": np.array([k for k, _ in order]), "names": np.array([n for _, n in order]),
               "learned_sizes": np.array([76, 76])}
        for f, track in enumerate(("learned_a", "learned_b")):
            out[f"{track}_len"] = np.array([len(truth[n][f]) for _, n in order])
            out[f"{track}_tok"] = np.array([x for _, n in order for x in truth[n][f]], np.uint8)
        return out
    monkeypatch.setattr(build_index.gpu_scan, "tokens", tokens)
    report = {}
    letters = build_index.carried_letters(db, earlier, "m.pt", "lib.so", report)
    assert asked == [{"dX", "dA", "dB", "dC"}]   # the new entry and the sample (here every earlier one)
    assert letters["keys"].tolist() == [3, 1, 2, 4] and letters["names"].tolist() == ["dA", "dB", "dX", "dC"]
    for f, track in enumerate(("learned_a", "learned_b")):
        assert letters[f"{track}_len"].tolist() == [3, 2, 4, 1]
        assert letters[f"{track}_tok"].tolist() == [x for n in ("dA", "dB", "dX", "dC") for x in truth[n][f]]
        assert letters[f"{track}_tok"].dtype == np.uint8
    assert letters["learned_sizes"].tolist() == [76, 76]
    assert (report["carried"], report["computed"], report["checked"], report["check_differ"]) == (3, 1, 3, 0)
    truth["dB"] = [[7, 7], [9, 10]]
    report = {}
    assert build_index.carried_letters(db, earlier, "m.pt", "lib.so", report) is None
    assert report["computed_all"].startswith("1 of 3 entries' letters differ")
    monkeypatch.setattr(learned_letters, "export_native", lambda model, path: Path(path).write_bytes(b"N"))
    report = {}
    assert build_index.carried_letters(db, earlier, "m.pt", "lib.so", report) is None
    assert "encoder" in report["computed_all"]


def test_update_refuses_what_is_not_a_whole_build(tmp_path):
    for flags in (["--batches", "1"], ["--join", "words"], ["--tokens-only"]):
        with pytest.raises(SystemExit):
            build_index.main(["db", str(tmp_path / "o"), "lib.so", "foldseek", "w.pt", "--word-index", "torch", "--update", "e", *flags])


def test_replay_runs_the_first_batches_alone(tmp_path, monkeypatch, capsys):
    """--batches 1 with --batch 2: the first clustering batch alone (structures 1 and 2, the longest), its clu.tsv, edges.tsv
    and build.json; no cluster-search database, graph or segment index; the profiler bracket is no call without a GPU."""
    import engine_stub
    keys = np.arange(1, 6)
    names = [f"d{k}" for k in keys]
    (tmp_path / "db.lookup").write_text("".join(f"{k}\t{n}\t{k}\n" for k, n in zip(keys, names)))
    lengths = np.array([40, 35, 30, 25, 20])
    letters = {"keys": keys, "names": np.array(names), "3di_len": lengths, "contact5d_len": lengths,
               "3di_tok": np.zeros(lengths.sum(), np.int16), "contact5d_tok": np.zeros(lengths.sum(), np.int16)}
    monkeypatch.setattr(build_index.gpu_scan, "tokens", lambda prefix, alphabets, device=None, **kwargs: dict(letters))

    class WordIndex:  # GPUAdaptiveWordIndex: every allowed target but the query, in index order
        last: dict = {}

        def __init__(self, t, m, band=4, listed=100):
            self.n = len(t["keys"])

        def add(self, ids):
            pass

        def rank(self, queries, top, allowed=None, arrays=False):
            return _listed({int(q): [j for j in range(self.n) if allowed[j] and j != int(q)][:top] for q in queries}, queries, arrays), 0.0
    monkeypatch.setattr(scan_cluster.scan_mates, "GPUAdaptiveWordIndex", WordIndex)

    def finalize(*a):
        raise AssertionError("a replay writes no cluster-search database")
    monkeypatch.setattr(scan_cluster.afdb_cluster_db, "finalize", finalize)
    executable = engine_stub.build(tmp_path / "build")
    monkeypatch.setenv("STUB_SGSEEK_TM", str(engine_stub.tm_table(tmp_path / "tm.bin", {
        (2, 1): (0.4, 0.45), (3, 1): (0.7, 0.6)})))
    out = tmp_path / "idx"
    assert build_index.main([str(tmp_path / "db"), str(out), str(executable), "foldseek", "w.pt", "--word-index", "torch", "--batch", "2",
                             "--batches", "1"]) == 0
    assert (out / "clu" / "clu.tsv").read_text() == "1\t1\n2\t2\n"
    assert scan_cluster.read_edges(out / "clu" / "edges.npy").tolist() == [[2, 1, 0.4, 0.45, 0]]
    summary = json.loads((out / "clu" / "build.json").read_text())
    assert len(summary["batches"]) == 1 and summary["entries"] == 2 and summary["pairs_verified"] == 1
    assert sorted(p.name for p in out.iterdir()) == ["clu", "tokens-build.json"]
    assert "-- replay: 1 batches, 2 structures, 2 representatives" in capsys.readouterr().out






def test_segments_are_built_in_bf16_unless_told_otherwise(tmp_path, monkeypatch):
    import algorithms.sgseek
    source = tmp_path / "source"
    (source / "clu/reps").mkdir(parents=True)
    np.save(source / "clu/reps/names.npy", ["r"])
    (source / "source-sclu-gpu.lookup").write_text("17\tr\t0\n")
    seen = []

    def build(args, names):
        Path(args.out).mkdir()
        seen.append((args.precision, getattr(args, "reference", False), names))
        return names

    fake = types.SimpleNamespace(build=build)
    monkeypatch.setitem(sys.modules, "algorithms.sgseek.segment_index", fake)
    monkeypatch.setattr(algorithms.sgseek, "segment_index", fake, raising=False)
    for arm, flags in (("default", []), ("fp32", ["--segment-precision", "fp32"])):
        assert build_index.main(["db", str(tmp_path / arm), "lib.so", "foldseek", "weights",
                                 "--segments-from", str(source), *flags]) == 0
        assert np.load(tmp_path / arm / "segidx/keys-source-sclu-gpu.npy").tolist() == [17]
    assert seen == [("bf16", False, ["r"]), ("fp32", False, ["r"])]


def test_sclu_dir_links_the_cluster_search_databases_and_changes_no_file(tmp_path, monkeypatch):
    """--sclu-dir: the cluster-search databases written there and linked into <out>; every file the build makes is
    the build's without it, the timings' files aside (graph-build.json, build.json, sub0.8.json, tokens-build.json)."""
    executable = _toy_case(tmp_path, monkeypatch, {(4, 2): (0.6, 0.6), (4, 1): (0.2, 0.2), (5, 1): (0.1, 0.2),
                                                   (5, 2): (0.3, 0.3), (5, 4): (0.3, 0.3)}, {"db": [1, 2, 3, 4, 5]})
    db, full, linked = str(tmp_path / "db"), tmp_path / "full", tmp_path / "linked"
    assert build_index.main([db, str(full), str(executable), "foldseek", "w.pt", "--word-index", "torch"]) == 0
    assert build_index.main([db, str(linked), str(executable), "foldseek", "w.pt", "--word-index", "torch", "--sclu-dir", str(tmp_path / "sclu")]) == 0
    assert (linked / "linked-sclu-gpu.lookup").is_symlink() and not (full / "full-sclu-gpu.lookup").is_symlink()
    files = lambda root: {str(p.relative_to(root)).replace(root.name, "*") for p in root.rglob("*") if p.is_file()}
    timings = {"graph-build.json", "clu/build.json", "clu/sub0.8.json", "tokens-build.json"}
    assert files(full) - timings == files(linked) - timings
    for name in sorted(files(full) - timings):
        a, b = full / name.replace("*", full.name), linked / name.replace("*", linked.name)
        if name.endswith(".npz"):  # the archive's members, not its dates
            za, zb = np.load(a), np.load(b)
            assert sorted(za) == sorted(zb) and all(np.array_equal(za[k], zb[k]) for k in za), name
        else:
            assert a.read_bytes() == b.read_bytes(), name


def write_matrices(model, directory):
    """learned_letters.write_matrices's files: the encoder, and a matrix for each track the packed letters hold."""
    (Path(directory) / "learned_model.bin").write_bytes(b"")
    for tok in Path(directory).glob("learned_?_tok.npy"):
        np.save(Path(directory) / tok.name.replace("_tok", "_matrix"), np.zeros((2, 2), np.int32))


@pytest.mark.parametrize("scan, cluster", [("learned", "3di"), ("3di", "learned")])
def test_each_stage_reads_its_own_letters(tmp_path, monkeypatch, scan, cluster):
    """--scan-letters and --cluster-letters: the clustering gets its own letters and words, the packed letters are the
    scan's, and the search's auto tracks resolve to them."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from algorithms.sgseek.run import auto_scan_tracks
    from algorithms.sgseek.index import learned_letters
    keys, lengths = np.arange(1, 4), np.array([30, 20, 10])

    def tokens(prefix, alphabets, device=None, learned=None, **kwargs):
        assert (learned is not None) == (alphabets == build_index.ALPHABETS["learned"])
        return {"keys": keys, "names": np.array([f"d{k}" for k in keys]),
                **{f"{a}_{x}": lengths if x == "len" else np.full(lengths.sum(), i, np.uint8)
                   for i, a in enumerate(alphabets) for x in ("len", "tok")}}
    monkeypatch.setattr(build_index.gpu_scan, "tokens", tokens)
    seen = {}

    def build_hierarchy(args, letters, extend):
        seen["cluster"] = (args.tracks, args.word_hits)
        return {"representatives": 2, "entries": 3}, {"reps": scan_cluster.subset(letters, np.array([0, 1]))}
    monkeypatch.setattr(build_index.scan_cluster, "build_hierarchy", build_hierarchy)
    monkeypatch.setattr(learned_letters, "write_matrices", write_matrices)
    monkeypatch.setattr(learned_letters, "carries_vector_head", lambda m: False)

    class Stop(Exception):
        pass

    def graph_stage(hierarchy, out, **kwargs):
        raise Stop
    monkeypatch.setattr(build_index, "graph_stage", graph_stage)
    out = tmp_path / "idx"
    with pytest.raises(Stop):
        build_index.main([str(tmp_path / "db"), str(out), "lib.so", "foldseek", "w.pt", "--word-index", "torch", "--learned-letters", "m.pt",
                          "--coarse-letters", "3di", "--scan-letters", scan, "--cluster-letters", cluster])
    tracks = {s: build_index.ALPHABETS[s] for s in ("learned", "3di")}
    hits = {"learned": build_index.WORD_HITS + ":learned", "3di": build_index.WORD_HITS}
    assert seen["cluster"] == (",".join(f"{a}:1" for a in tracks[cluster]), hits[cluster])
    reps = out / "clu" / "reps"
    assert sorted(p.stem for p in reps.glob("*_tok.npy")) == sorted(f"{a}_tok" for a in tracks[scan])
    assert (reps / "learned_model.bin").exists() == (scan == "learned")
    assert auto_scan_tracks(reps) == ",".join(f"{a}:1" for a in tracks[scan])


def test_a_product_code_model_gets_its_factors_everywhere(tmp_path, monkeypatch):
    """A model of three factors (18 x 18 x 18) with no flag but --learned-letters: the clustering's words and the packed
    letters read its three tracks, their sizes and its word rule, the coarse alignment stays on 3Di (a model
    without counted matrices), and the search's auto tracks are the three."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from algorithms.sgseek.run import auto_scan_tracks
    from algorithms.sgseek.index import learned_letters
    keys, lengths = np.arange(1, 4), np.array([30, 20, 10])
    names = ("learned_a", "learned_b", "learned_c")

    def tokens(prefix, alphabets, device=None, learned=None, **kwargs):
        assert learned == "m.pt"
        return {"keys": keys, "names": np.array([f"d{k}" for k in keys]), "learned_sizes": np.array([18, 18, 18]),
                "learned_partial": np.array(True), **{f"{a}_{x}": lengths if x == "len" else np.full(lengths.sum(), i, np.uint8)
                   for i, a in enumerate(names) for x in ("len", "tok")}}
    monkeypatch.setattr(build_index.gpu_scan, "tokens", tokens)
    monkeypatch.setattr(learned_letters, "coarse_reads", lambda m: False)
    monkeypatch.setattr(learned_letters, "coarse_kind", lambda m: "3di")
    monkeypatch.setattr(learned_letters, "carries_vector_head", lambda m: False)
    seen = {}

    def build_hierarchy(args, letters, extend):
        seen["cluster"] = (args.tracks, args.word_hits, args.coarse_args)
        return {"representatives": 2, "entries": 3}, {"reps": scan_cluster.subset(letters, np.array([0, 1]))}
    monkeypatch.setattr(build_index.scan_cluster, "build_hierarchy", build_hierarchy)
    monkeypatch.setattr(learned_letters, "write_matrices", write_matrices)

    class Stop(Exception):
        pass

    def graph_stage(hierarchy, out, **kwargs):
        raise Stop
    monkeypatch.setattr(build_index, "graph_stage", graph_stage)
    out = tmp_path / "idx"
    with pytest.raises(Stop):
        build_index.main([str(tmp_path / "db"), str(out), "lib.so", "foldseek", "w.pt", "--word-index", "torch", "--learned-letters", "m.pt"])
    hits = build_index.WORD_HITS + ":learned"
    assert seen["cluster"] == (",".join(f"{a}:1" for a in names), hits, [])
    assert (out / "clu" / "reps" / "learned_partial.npy").exists()
    reps = out / "clu" / "reps"
    assert sorted(p.stem for p in reps.glob("*_tok.npy")) == [f"{a}_tok" for a in names]
    assert list(np.load(reps / "learned_sizes.npy")) == [18, 18, 18]
    assert auto_scan_tracks(reps) == ",".join(f"{a}:1" for a in names)
    assert not (out / "coarse").exists()


def test_scan_letters_beside_the_coarse_tracks_are_not_written(tmp_path, monkeypatch):
    """A model that carries the coarse alignment's tracks: clu/reps keeps the scan's matrices and encoder but no letters, which the
    engine's scan takes from the coarse letters by key; its auto tracks are still the model's factors."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from algorithms.sgseek import coarse_letters
    from algorithms.sgseek.run import auto_scan_tracks
    from algorithms.sgseek.index import learned_letters
    keys, lengths = np.arange(1, 4), np.array([30, 20, 10])
    names = ("learned_a", "learned_b")

    def tokens(prefix, alphabets, device=None, learned=None, **kwargs):
        return {"keys": keys, "names": np.array([f"d{k}" for k in keys]),
                **{f"{a}_{x}": lengths if x == "len" else np.full(lengths.sum(), i, np.uint8)
                   for i, a in enumerate(names) for x in ("len", "tok")}}
    monkeypatch.setattr(build_index.gpu_scan, "tokens", tokens)
    monkeypatch.setattr(learned_letters, "coarse_kind", lambda m: "tracks")
    monkeypatch.setattr(learned_letters, "carries_vector_head", lambda m: False)
    monkeypatch.setattr(coarse_letters, "tracks_build", lambda out, m: {"letters": "tracks"})
    monkeypatch.setattr(coarse_letters, "session_tracks", lambda out, record=None: {})
    monkeypatch.setattr(coarse_letters, "targets_build", lambda *a, **k: {})

    def build_hierarchy(args, letters, extend):
        return {"representatives": 2, "entries": 3}, {"reps": scan_cluster.subset(letters, np.array([0, 1]))}
    monkeypatch.setattr(build_index.scan_cluster, "build_hierarchy", build_hierarchy)
    monkeypatch.setattr(learned_letters, "write_matrices", lambda m, d: [
        np.save(Path(d) / f"{a}_matrix.npy", np.zeros((2, 2), np.int32)) for a in names])

    class Stop(Exception):
        pass

    def graph_stage(hierarchy, out, **kwargs):
        raise Stop
    monkeypatch.setattr(build_index, "graph_stage", graph_stage)
    out = tmp_path / "idx"
    with pytest.raises(Stop):
        build_index.main([str(tmp_path / "db"), str(out), "lib.so", "foldseek", "w.pt", "--word-index", "torch",
                          "--learned-letters", "m.pt"])
    reps = out / "clu" / "reps"
    assert not list(reps.glob("*_tok.npy")) and not list(reps.glob("*_len.npy"))
    assert (reps / "names.npy").exists()
    assert auto_scan_tracks(reps) == ",".join(f"{a}:1" for a in names)
