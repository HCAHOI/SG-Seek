"""TM-Vec cosine retrieval and optional authors' DeepBLAST correspondences."""
import csv
import subprocess
from pathlib import Path

from ..base import Adapter, SearchBatch, structure_id


def alignment_cigar(query, target):
    """Authors' two gapped full-sequence rows -> framework 1-based MID correspondence."""
    if len(query) != len(target):
        raise ValueError("unequal DeepBLAST alignment rows")
    runs = []
    for q, t in zip(query, target):
        if q == "-" and t == "-":
            raise ValueError("double gap in DeepBLAST alignment")
        op = "D" if q == "-" else ("I" if t == "-" else "M")
        if runs and runs[-1][1] == op:
            runs[-1] = (runs[-1][0] + 1, op)
        else:
            runs.append((1, op))
    if not any(op == "M" for _, op in runs):
        raise ValueError("DeepBLAST alignment has no matched residues")
    return 1, 1, "".join(f"{n}{op}" for n, op in runs)


def options(args):
    out = {}
    for token in args:
        key, sep, value = token.partition("=")
        if not key.startswith("--"):
            raise ValueError("TM-Vec options use --name=value")
        out[key[2:]] = value if sep else True
    return out


def native_target_supported(length, column_capacity):
    # Authors' nw_cuda V[2,max_cols] indexes every j in 0..M inclusive.
    return 0 < length < column_capacity


class TMVecAdapter(Adapter):
    def build_index(self, item, directory):
        opts = options(self.config.get("args", []))
        self.database = Path(opts.get("database", directory / "database"))
        if (self.database / "encoding.json").exists():
            return False
        cmd = [self.executable, "-m", "algorithms.tmvec.run", "encode", "--pack", opts["target-pack"],
               "--out", str(self.database), "--assets", opts["assets"],
               "--threads", str(self.config["cpu_threads"])]
        subprocess.run(cmd, check=True)
        return True

    def command(self, item, artifact_dir):
        if not isinstance(item, SearchBatch):
            raise ValueError("TM-Vec supports directory search")
        opts = options(self.config.get("args", []))
        cmd = [self.executable, "-m", "algorithms.tmvec.run", "search", "--database", str(self.database),
               "--query-pack", opts["query-pack"], "--target-pack", opts["target-pack"],
               "--query-cache", opts.get("query-cache", str(artifact_dir / "tmvec-queries")), "--assets", opts["assets"],
               "--out", str(artifact_dir / "tmvec"), "--k", str(opts.get("k", 1000)),
               "--threads", str(self.config["cpu_threads"])]
        if self.config.get("alignments") or opts.get("align"):
            cmd.append("--align")
        return cmd

    def native_outputs(self, artifact_dir):
        return [artifact_dir / "tmvec/hits.tsv", artifact_dir / "tmvec/alignments.tsv"]

    def parse(self, item, artifact_dir):
        opts = options(self.config.get("args", []))
        k = int(opts.get("k", 1000))
        cap = min(k, int(self.config.get("max_hits_per_query", k)))
        counts, rows = {}, []
        with (artifact_dir / "tmvec/hits.tsv").open() as f:
            for q, t, score, rank in csv.reader(f, delimiter="\t"):
                q, t = structure_id(q), structure_id(t)
                if counts.get(q, 0) < cap:
                    rows.append((q, t, float(score)))
                    counts[q] = counts.get(q, 0) + 1
        out = self.write_hits(rows, artifact_dir, cap)
        if self.config.get("alignments") or opts.get("align"):
            dest = artifact_dir / "alignments.tsv"
            with dest.open("w", newline="") as f:
                writer = csv.writer(f, delimiter="\t")
                with (artifact_dir / "tmvec/alignments.tsv").open() as raw:
                    for q, t, score, aq, at in csv.reader(raw, delimiter="\t"):
                        writer.writerow((structure_id(q), structure_id(t), float(score), *alignment_cigar(aq, at)))
            out["alignments"] = str(dest)
        out["query_outputs"] = len(counts)
        return out
