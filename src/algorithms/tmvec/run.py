"""Native TM-Vec inference, streamed one sequence at a time exactly as authors' encode().

No sequence truncation, splitting, sliding windows, altered precision or model substitution.
Frozen representation input packs supply the structures' own CA-residue sequences.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


class Pack:
    def __init__(self, path):
        self.path = Path(path)
        self.ids = np.load(self.path / "ids.npy")
        self.offsets = np.load(self.path / "offsets.npy")
        self.aa = np.load(self.path / "aa-ascii.npy", mmap_mode="r")
        self.lengths = np.diff(self.offsets)

    def seq(self, i):
        return self.aa[self.offsets[i]:self.offsets[i + 1]].tobytes().decode().upper()

    def name(self, i):
        x = self.ids[i]
        return x.decode() if isinstance(x, bytes) else str(x)


class NativeEncoder:
    def __init__(self, assets, threads=64):
        import torch
        from transformers import T5EncoderModel, T5Tokenizer
        from tm_vec.embed_structure_model import trans_basic_block, trans_basic_block_Config
        from tm_vec.tm_vec_utils import featurize_prottrans, embed_tm_vec
        self.torch = torch
        torch.set_num_threads(threads)
        self.device = torch.device("cuda:0")
        self.assets = Path(assets)
        self.tokenizer = T5Tokenizer.from_pretrained(self.assets / "prot_t5_xl_uniref50",
                                                   do_lower_case=False, legacy=True, local_files_only=True)
        self.lm = T5EncoderModel.from_pretrained(self.assets / "prot_t5_xl_uniref50",
                                                local_files_only=True).to(self.device).eval()
        cfg = trans_basic_block_Config.from_json(self.assets / "tm_vec_swiss_model_large_params.json")
        self.head = trans_basic_block.load_from_checkpoint(self.assets / "tm_vec_swiss_model_large.ckpt",
                       config=cfg, map_location=self.device).to(self.device).eval()
        self.featurize, self.embed = featurize_prottrans, embed_tm_vec
        self.dimension = cfg.out_dim

    def one(self, seq):
        feat = self.featurize([seq], self.lm, self.tokenizer, self.device)
        # Keep the authors' grad-mode for the head: no_grad would enable a different
        # Transformer fast path. embed_tm_vec already detaches its returned NumPy output.
        out = self.embed(feat, self.head, self.device)
        return out[0]

    def many(self, seqs):
        """The vectors of several sequences in one padded batch, one() for each up to rounding: ProtT5 under its
        attention mask, each sequence's residue states without </s> (as featurize_prottrans), and the head's
        layers under a key-padding mask. trans_basic_block.forward sums the encoder output over every position, so
        its steps are taken here with the padded positions zeroed before the mean over each sequence's residues."""
        import re
        torch = self.torch
        spaced = [re.sub(r"[UZOB]", "X", " ".join(s)) for s in seqs]
        ids = self.tokenizer.batch_encode_plus(spaced, add_special_tokens=True, padding=True)
        input_ids = torch.tensor(ids["input_ids"]).to(self.device)
        mask = torch.tensor(ids["attention_mask"]).to(self.device)
        with torch.no_grad():
            hidden = self.lm(input_ids=input_ids, attention_mask=mask).last_hidden_state
        lengths = mask.sum(1) - 1
        width = int(lengths.max())
        pad = torch.arange(width, device=self.device)[None, :] >= lengths[:, None]
        feat = hidden[:, :width].clone()
        feat[pad] = 0
        h = self.head   # grad mode, as one()
        x = h.encoder(feat, mask=None, src_key_padding_mask=pad).masked_fill(pad[:, :, None], 0)
        x = x.sum(dim=1) / lengths[:, None].float()
        out = h.mlp(h.dropout(x))
        return out.detach().cpu().numpy()

    def aligner(self):
        from deepblast.utils import load_model
        return load_model(self.assets / "deepblast-v3.ckpt", lm=self.lm, tokenizer=self.tokenizer,
                          alignment_mode="needleman-wunsch", device="cuda")


def batches(lengths, budget):
    """Positions in order of length, grouped so that a batch's count times its longest length stays within budget
    residues (a longer sequence alone)."""
    order = np.argsort(lengths, kind="stable")
    group = []
    for k in order:
        if group and (len(group) + 1) * int(lengths[k]) > budget:
            yield group
            group = []
        group.append(int(k))
    if group:
        yield group


def encode(pack, out, assets, threads, positions=None, batch_residues=0):
    """batch_residues > 0: padded batches of that many residues (NativeEncoder.many) instead of one sequence at a
    time (the authors' encode)."""
    if batch_residues:
        return encode_batched(pack, out, assets, threads, positions, batch_residues)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    p = Pack(pack)
    indices = np.arange(len(p.ids)) if positions is None else np.asarray(positions)
    started = time.monotonic()
    model = NativeEncoder(assets, threads)
    loaded = time.monotonic() - started
    model.one(p.seq(int(indices[0])))  # context warm-up outside the encoding measurement
    model.torch.cuda.synchronize()
    vectors = np.lib.format.open_memmap(out / "vectors.npy", mode="w+", dtype=np.float32,
                                       shape=(len(indices), model.dimension))
    np.save(out / "ids.npy", p.ids[indices])
    nres = 0
    began = time.monotonic()
    for j, i in enumerate(indices):
        i = int(i)
        try:
            vectors[j] = model.one(p.seq(i))
        except Exception as error:
            save(out / "failed.json", dict(index=i, id=p.name(i), length=int(p.lengths[i]), error=str(error)))
            raise
        nres += int(p.lengths[i])
        if (j + 1) % 100 == 0 or j + 1 == len(indices):
            vectors.flush()
            elapsed = time.monotonic() - began
            info = dict(completed=j + 1, total=len(indices), residues=nres, encoding_seconds=elapsed,
                        seconds_per_residue=elapsed / nres, projected_encoding_seconds=elapsed * len(indices) / (j + 1))
            save(out / "progress.json", info)
            print(json.dumps(info), flush=True)
    model.torch.cuda.synchronize()
    elapsed = time.monotonic() - began
    vectors.flush()
    long = [p.name(int(i)) for i in indices if p.lengths[i] > 1000]
    save(out / "encoding.json", dict(status="complete", structures=len(indices), residues=nres,
         encoding_seconds=elapsed, model_load_seconds=loaded, seconds_per_residue=elapsed / nres,
         dimension=model.dimension, vector_bytes=(out / "vectors.npy").stat().st_size,
         sequences_over_1000=len(long), sequences_over_1000_ids=long,
         long_chain_handling="authors native full sequence; no truncation or windows",
         source_pack=str(p.path), selected_positions=None if positions is None else indices.tolist(),
         source_tree=str(Path(__file__).resolve().parents[3])))


def encode_batched(pack, out, assets, threads, positions, budget):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    p = Pack(pack)
    indices = np.arange(len(p.ids)) if positions is None else np.asarray(positions)
    started = time.monotonic()
    model = NativeEncoder(assets, threads)
    loaded = time.monotonic() - started
    model.one(p.seq(int(indices[0])))
    model.torch.cuda.synchronize()
    vectors = np.lib.format.open_memmap(out / "vectors.npy", mode="w+", dtype=np.float32,
                                       shape=(len(indices), model.dimension))
    np.save(out / "ids.npy", p.ids[indices])
    lengths = p.lengths[indices]
    nres = done = 0
    began = time.monotonic()
    for group in batches(lengths, budget):
        try:
            vectors[group] = model.many([p.seq(int(indices[j])) for j in group])
        except Exception as error:
            save(out / "failed.json", dict(indices=[int(indices[j]) for j in group], error=str(error)))
            raise
        done += len(group)
        nres += int(lengths[group].sum())
        if done // 1000 != (done - len(group)) // 1000 or done == len(indices):
            vectors.flush()
            elapsed = time.monotonic() - began
            info = dict(completed=done, total=len(indices), residues=nres, encoding_seconds=elapsed,
                        seconds_per_residue=elapsed / nres, batch_residues=budget)
            save(out / "progress.json", info)
            print(json.dumps(info), flush=True)
    model.torch.cuda.synchronize()
    elapsed = time.monotonic() - began
    vectors.flush()
    long = [p.name(int(i)) for i in indices if p.lengths[i] > 1000]
    save(out / "encoding.json", dict(status="complete", structures=len(indices), residues=nres,
         encoding_seconds=elapsed, model_load_seconds=loaded, seconds_per_residue=elapsed / nres,
         dimension=model.dimension, vector_bytes=(out / "vectors.npy").stat().st_size,
         sequences_over_1000=len(long), sequences_over_1000_ids=long,
         long_chain_handling="authors native full sequence; no truncation or windows",
         batching=f"padded batches of at most {budget} residues (NativeEncoder.many)",
         source_pack=str(p.path), selected_positions=None if positions is None else indices.tolist(),
         source_tree=str(Path(__file__).resolve().parents[3])))


def merge(pack, shards, out):
    """One target database from encodings of parts of the pack (encode --positions): vectors and IDs in the pack's
    order; the parts must cover every entry once."""
    p, out = Pack(pack), Path(out)
    parts = []
    for d in map(Path, shards):
        info = json.loads((d / "encoding.json").read_text())
        positions = np.asarray(info["selected_positions"])
        parts.append((positions, d, info))
    positions = np.concatenate([x[0] for x in parts])
    if not np.array_equal(np.sort(positions), np.arange(len(p.ids))):
        raise ValueError("the parts do not cover the pack's entries exactly once")
    out.mkdir(parents=True, exist_ok=True)
    dim = parts[0][2]["dimension"]
    vectors = np.lib.format.open_memmap(out / "vectors.npy", mode="w+", dtype=np.float32, shape=(len(p.ids), dim))
    for pos, d, _ in parts:
        if not np.array_equal(np.load(d / "ids.npy"), p.ids[pos]):
            raise ValueError(f"IDs of {d} differ from the pack's")
        vectors[pos] = np.load(d / "vectors.npy")
    vectors.flush()
    np.save(out / "ids.npy", p.ids)
    save(out / "encoding.json", dict(status="complete", structures=len(p.ids), dimension=dim,
         residues=sum(x[2]["residues"] for x in parts), encoding_seconds=sum(x[2]["encoding_seconds"] for x in parts),
         parts=[dict(directory=str(d), structures=int(len(pos)), batching=info.get("batching", "one at a time"))
                for pos, d, info in parts], source_pack=str(p.path),
         source_tree=str(Path(__file__).resolve().parents[3])))


def reorder(database, source_pack, pack, out):
    """The database in the order of another pack of the same targets (the same IDs and sequences, e.g. a copy of the
    dataset's Foldseek database in another order): each vector is moved to its target's position in the pack."""
    src, dst, db, out = Pack(source_pack), Pack(pack), Path(database), Path(out)
    if not np.array_equal(np.load(db / "ids.npy"), src.ids):
        raise ValueError("database IDs differ from its source pack")
    where = {src.name(i): i for i in range(len(src.ids))}
    if len(where) != len(dst.ids) or any(dst.name(j) not in where for j in range(len(dst.ids))):
        raise ValueError("the packs do not hold the same targets")
    order = np.array([where[dst.name(j)] for j in range(len(dst.ids))])
    for j in range(len(order)):
        if src.seq(int(order[j])) != dst.seq(j):
            raise ValueError(f"sequence of {dst.name(j)} differs between the packs")
    out.mkdir(parents=True, exist_ok=True)
    vectors = np.load(db / "vectors.npy", mmap_mode="r")
    moved = np.lib.format.open_memmap(out / "vectors.npy", mode="w+", dtype=np.float32, shape=vectors.shape)
    for start in range(0, len(order), 100000):
        moved[start:start + 100000] = vectors[order[start:start + 100000]]
    moved.flush()
    np.save(out / "ids.npy", dst.ids)
    info = json.loads((db / "encoding.json").read_text())
    save(out / "encoding.json", dict(info, source_pack=str(dst.path), reordered_from=dict(database=str(db),
         pack=str(src.path))))


def search(args):
    from tm_vec.tm_vec_utils import load_database, query
    import faiss
    faiss.omp_set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    qp, tp = Pack(args.query_pack), Pack(args.target_pack)
    cache, db = Path(args.query_cache), Path(args.database)
    if not (cache / "encoding.json").exists():
        encode(qp.path, cache, args.assets, args.threads)
    if not np.array_equal(np.load(cache / "ids.npy"), qp.ids):
        raise ValueError("query cache IDs differ from frozen input pack")
    if not np.array_equal(np.load(db / "ids.npy"), tp.ids):
        raise ValueError("database IDs differ from frozen target input pack")
    started = time.monotonic()
    index = load_database(str(db / "vectors.npy"))  # native normalization and IndexFlatIP
    qv = np.load(cache / "vectors.npy")
    scores, indices = query(index, qv, min(args.k, len(tp.ids)))
    with (out / "hits.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        for qi in range(len(qp.ids)):
            for rank, (score, ti) in enumerate(zip(scores[qi], indices[qi])):
                if ti >= 0:
                    writer.writerow((qp.name(qi), tp.name(ti), float(score), rank + 1))
    search_seconds = time.monotonic() - started
    alignment_seconds, failed, attempted, native_calls, unsupported = 0., [], 0, 0, 0
    native_limit = None
    if args.align:
        from deepblast.dataset.utils import states2alignment
        from .adapter import alignment_cigar, native_target_supported
        from deepblast.nw_cuda import max_cols
        native_limit = int(max_cols) - 1
        model = NativeEncoder(args.assets, args.threads)
        aligner = model.aligner()
        began = time.monotonic()
        save(out / "native-capacity.json", dict(source="deepblast.nw_cuda.max_cols", column_capacity=int(max_cols),
             max_supported_target_residues=native_limit, handling="unsupported hit gets no alignment/score0; no truncation/windows"))
        with (out / "alignments.tsv").open("w", newline="") as f, (out / "alignment-failures.jsonl").open("w") as errors:
            writer = csv.writer(f, delimiter="\t")
            for qi in range(len(qp.ids)):
                for score, ti in zip(scores[qi], indices[qi]):
                    if ti < 0:
                        continue
                    x, y = qp.seq(qi), tp.seq(int(ti))
                    attempted += 1
                    try:
                        if not native_target_supported(len(y), int(max_cols)):
                            unsupported += 1
                            raise ValueError(f"authors CUDA decoder column capacity: target {len(y)} exceeds {native_limit}")
                        native_calls += 1
                        state = aligner.align(x, y)
                        aq, at = states2alignment(state, x, y)
                        if aq.replace("-", "") != x or at.replace("-", "") != y:
                            raise ValueError("DeepBLAST rows do not reconstruct input sequences")
                        alignment_cigar(aq, at)  # invalid correspondence is a failed hit, scored zero downstream
                        writer.writerow((qp.name(qi), tp.name(ti), float(score), aq, at))
                    except Exception as error:
                        failure = dict(query=qp.name(qi), target=tp.name(ti), query_length=len(x), target_length=len(y), error=str(error))
                        failed.append(failure)
                        errors.write(json.dumps(failure) + "\n")
                        errors.flush()
                        try:
                            model.torch.cuda.synchronize()
                        except Exception as fatal:
                            save(out / "fatal-context.json", dict(trigger=failure, fatal=str(fatal), attempted=attempted))
                            raise RuntimeError("native CUDA context failed; stop before cascading failures") from fatal
                    if attempted % 100 == 0:
                        save(out / "alignment-progress.json", dict(attempted=attempted, failed=len(failed),
                             seconds=time.monotonic() - began))
                        print("DEEPBLAST", attempted, "failed", len(failed), flush=True)
        model.torch.cuda.synchronize()
        alignment_seconds = time.monotonic() - began
    save(out / "search.json", dict(k=args.k, queries=len(qp.ids), targets=len(tp.ids),
         search_seconds=search_seconds, alignment_seconds=alignment_seconds, alignment_attempts=attempted,
         native_alignment_calls=native_calls, native_unsupported_hits=unsupported, native_target_residue_limit=native_limit,
         alignment_failures=failed, query_encoding=json.loads((cache / "encoding.json").read_text()),
         source_tree=str(Path(__file__).resolve().parents[3])))


def capacity_pilot(args):
    from deepblast.dataset.utils import states2alignment
    from deepblast.nw_cuda import max_cols
    from .adapter import alignment_cigar, native_target_supported
    qp, tp = Pack(args.query_pack), Pack(args.target_pack)
    qindex = {qp.name(i): i for i in range(len(qp.ids))}
    tindex = {tp.name(i): i for i in range(len(tp.ids))}
    case = Path(args.reference_case)
    with (case / "tmvec/alignments.tsv").open() as f:
        prior = list(csv.reader(f, delimiter="\t"))
    with (case / "tmvec/hits.tsv").open() as f:
        hits = list(csv.reader(f, delimiter="\t"))
    previous, other = prior[-1], prior[0]
    have = {(r[0], r[1]) for r in prior}
    bad = next(r for r in hits if (r[0], r[1]) not in have)
    assert not native_target_supported(int(tp.lengths[tindex[bad[1]]]), int(max_cols))
    model = NativeEncoder(args.assets, args.threads)
    aligner = model.aligner()
    checks = []
    for j, row in enumerate((previous, other, previous)):
        q, target, score, old_q, old_t = row
        x, y = qp.seq(qindex[q]), tp.seq(tindex[target])
        assert native_target_supported(len(y), int(max_cols))
        aq, at = states2alignment(aligner.align(x, y), x, y)
        assert (aq, at) == (old_q, old_t), "supported native correspondence changed"
        alignment_cigar(aq, at)
        model.torch.cuda.synchronize()
        checks.append(dict(query=q, target=target, exact_saved_correspondence=True))
        if j == 0:
            # The oversized hit is rejected before entering CUDA; supported calls then remain healthy.
            assert not native_target_supported(len(tp.seq(tindex[bad[1]])), int(max_cols))
            model.torch.cuda.synchronize()
    unsupported_hits = [r for r in hits if not native_target_supported(int(tp.lengths[tindex[r[1]]]), int(max_cols))]
    result = dict(status="passed", column_capacity=int(max_cols), max_supported_target_length=int(max_cols) - 1,
        source="authors nw_cuda.py V[2,max_cols] and j=0..M inclusive", supported_checks=checks,
        triggering_hit=dict(query=bad[0], target=bad[1], target_length=int(tp.lengths[tindex[bad[1]]])),
        total_hits=len(hits), native_supported_hits=len(hits) - len(unsupported_hits), unsupported_hits=len(unsupported_hits),
        target_entries_outside_capacity=int((tp.lengths >= int(max_cols)).sum()),
        unsupported_targets=sorted({r[1] for r in unsupported_hits}), reference_case=str(case),
        handling="preserve native supported outputs; unsupported hit score0, no truncation/windows/kernel changes")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save(out, result)
    print("NATIVE_CAPACITY_PILOT_PASSED", json.dumps(result), flush=True)


def pilot(args):
    from tm_vec.tm_vec_utils import encode as author_encode
    from deepblast.dataset.utils import states2alignment
    from .adapter import alignment_cigar
    from datasets.reference_free import pairs
    p = Pack(args.pack)
    selected = np.argsort(p.lengths, kind="stable")[[10, 30]]
    model = NativeEncoder(args.assets, args.threads)
    comparisons = []
    for i in selected:
        seq = p.seq(int(i))
        a = model.one(seq)
        b = author_encode([seq], model.head, model.lm, model.tokenizer, model.device)[0]
        if not np.array_equal(a, b):
            raise ValueError("streaming wrapper differs from authors' encode values")
        comparisons.append(dict(id=p.name(int(i)), length=len(seq), exact_values_equal=True,
                                max_abs_difference=float(np.max(np.abs(a - b)))))
    aligner = model.aligner()
    alignment_checks = []
    x, y = [p.seq(int(i)) for i in selected]
    for a, b in ((x, x), (x, y)):
        aq, at = states2alignment(aligner.align(a, b), a, b)
        if aq.replace("-", "") != a or at.replace("-", "") != b:
            raise ValueError("native DeepBLAST alignment does not reconstruct sequences")
        qi, ti = pairs(*alignment_cigar(aq, at))
        expectq, expectt, qpos, tpos = [], [], 0, 0
        for qa, ta in zip(aq, at):
            if qa != "-" and ta != "-":
                expectq.append(qpos)
                expectt.append(tpos)
            qpos += qa != "-"
            tpos += ta != "-"
        if qi != expectq or ti != expectt:
            raise ValueError("DeepBLAST correspondence conversion mismatch")
        alignment_checks.append(dict(query_length=len(a), target_length=len(b),
                                     matched_pairs=len(qi), correspondence_exact=True))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save(out, dict(status="passed", encoder_parity=comparisons, native_alignments=alignment_checks,
                   source_tree=str(Path(__file__).resolve().parents[3])))
    print("NATIVE_PILOT_PASSED", flush=True)


def positions(value):
    """encode --positions: a .npy file of pack positions, or START:END for that range of them."""
    if value is None:
        return None
    if value.endswith(".npy"):
        return np.load(value)
    start, end = map(int, value.split(":"))
    return np.arange(start, end)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    enc = sub.add_parser("encode")
    for name in ("pack", "out", "assets"):
        enc.add_argument("--" + name, required=True)
    enc.add_argument("--positions", help="the entries to encode: a .npy file of pack positions, or START:END")
    enc.add_argument("--threads", type=int, default=64)
    enc.add_argument("--batch-residues", type=int, default=0,
                     help="padded batches of at most this many residues; 0: one sequence at a time (the authors')")
    mrg = sub.add_parser("merge")
    mrg.add_argument("--pack", required=True)
    mrg.add_argument("--out", required=True)
    mrg.add_argument("shards", nargs="+")
    reo = sub.add_parser("reorder")
    for name in ("database", "source-pack", "pack", "out"):
        reo.add_argument("--" + name, required=True)
    check = sub.add_parser("pilot")
    for name in ("pack", "out", "assets"):
        check.add_argument("--" + name, required=True)
    check.add_argument("--threads", type=int, default=64)
    limit = sub.add_parser("capacity-pilot")
    for name in ("query-pack", "target-pack", "reference-case", "out", "assets"):
        limit.add_argument("--" + name, required=True)
    limit.add_argument("--threads", type=int, default=64)
    run = sub.add_parser("search")
    for name in ("query-pack", "target-pack", "query-cache", "database", "out", "assets"):
        run.add_argument("--" + name, required=True)
    run.add_argument("--k", type=int, default=1000)
    run.add_argument("--threads", type=int, default=64)
    run.add_argument("--align", action="store_true")
    args = p.parse_args()
    if args.mode == "encode":
        encode(args.pack, args.out, args.assets, args.threads, positions(args.positions), args.batch_residues)
    elif args.mode == "merge":
        merge(args.pack, args.shards, args.out)
    elif args.mode == "reorder":
        reorder(args.database, args.source_pack, args.pack, args.out)
    elif args.mode == "pilot":
        pilot(args)
    elif args.mode == "capacity-pilot":
        capacity_pilot(args)
    else:
        search(args)


if __name__ == "__main__":
    main()
