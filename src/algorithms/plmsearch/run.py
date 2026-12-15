"""PLMSearch's two stages on Foldseek-format structure databases (the structures' own residue sequences).

    python -m algorithms.plmsearch.run build  --targets DB --out DIR  [common options]
    python -m algorithms.plmsearch.run search --queries DB --index DIR --out DIR [--no-pfam] [common options]

build: the targets' ESM-1b embeddings (embedding_generate.py) and Pfam annotations (PfamScan on --shards FASTA shards
at once, then pfam_generate.txt_to_json). search: the queries' embeddings and Pfam annotations, main_pfam.py -c (the
PfamClan prefilter; a query without a clan hit gets every target, as main_similarity.py does) and main_similarity.py
with the SS-predictor on its pairs; --no-pfam runs the SS-predictor on every pair.
Common options: --repo (PLMSearch checkout with plmsearch_data), --python (its environment), --pfam-env (HMMER and
PfamScan's Perl modules), --pydeps, --shards.
"""
import argparse
import os
import re
import subprocess
from pathlib import Path


def fasta(db, out):
    """>name\\nsequence for every entry of a Foldseek-format database, in ESM-1b's alphabet."""
    names = {int(r.split("\t")[0]): r.split("\t")[1] for r in Path(str(db) + ".lookup").read_text().splitlines()}
    with Path(db).open("rb") as data, Path(str(db) + ".index").open() as index, Path(out).open("w") as f:
        for line in index:
            key, offset, size = map(int, line.split())
            data.seek(offset)
            seq = data.read(size).rstrip(b"\0\n").decode().upper()
            name = Path(names[key]).name
            for suffix in (".gz", ".pdb", ".ent", ".cif"):
                name = name[:-len(suffix)] if name.endswith(suffix) else name
            f.write(f">{name}\n{re.sub('[^ACDEFGHIKLMNPQRSTVWYXBUZO]', 'X', seq)}\n")
    return Path(out)


class PLMSearch:
    def __init__(self, a):
        self.repo = Path(a.repo)
        self.data = self.repo / "plmsearch_data"
        self.python = a.python
        self.shards = a.shards
        self.env = dict(os.environ, PYTHONPATH=a.pydeps, PATH=f"{a.pfam_env}:{os.environ['PATH']}",
                        PERL5LIB=f"{self.data / 'PfamScan'}:{Path(a.pydeps).parent / 'perl-stub'}")

    def script(self, name, *args):
        subprocess.run([self.python, f"plmsearch/{name}", *map(str, args)], cwd=self.repo, env=self.env, check=True)

    def embed(self, fa, out):
        self.script("embedding_generate.py", "-emp", self.data / "model/esm/esm1b_t33_650M_UR50S.pt", "-f", fa, "-e", out)

    def pfam(self, fa, out_json, work):
        """PfamScan on the shards at once (pfam_generate.py runs one process; same per-sequence output)."""
        work.mkdir(parents=True, exist_ok=True)
        records = Path(fa).read_text().split(">")[1:]
        shards = [work / f"shard{i}.fa" for i in range(self.shards)]
        for i, path in enumerate(shards):
            path.write_text("".join(">" + r for r in records[i::self.shards]))
        procs = [subprocess.Popen(["perl", str(self.data / "PfamScan/pfam_scan.pl"), "-fasta", str(p), "-dir",
                                   str(self.data / "Pfam_db"), "-outfile", str(p) + ".out"], cwd=self.repo, env=self.env)
                 for p in shards if p.stat().st_size]
        if any(p.wait() for p in procs):
            raise RuntimeError("pfam_scan.pl failed")
        with (work / "tmp.txt").open("w") as sink:
            for p in shards:
                if Path(str(p) + ".out").exists():
                    sink.write(Path(str(p) + ".out").read_text())
        subprocess.run([self.python, "-c", "import sys; sys.path.insert(0, 'plmsearch'); from pfam_generate import "
                        f"txt_to_json; txt_to_json({str(fa)!r}, {str(work / 'tmp.txt')!r}, {str(out_json)!r})"],
                       cwd=self.repo, env=self.env, check=True)

    def build(self, targets, out):
        out.mkdir(parents=True, exist_ok=True)
        fa = fasta(targets, out / "targets.fasta")
        self.embed(fa, out / "embedding.pkl")
        self.pfam(fa, out / "pfam_result.json", out / "pfam-work")

    def search(self, queries, index, out, use_pfam=True):
        out.mkdir(parents=True, exist_ok=True)
        fa = fasta(queries, out / "queries.fasta")
        self.embed(fa, out / "embedding.pkl")
        model = ["-smp", self.data / "model/plmsearch.sav"]
        if use_pfam:
            self.pfam(fa, out / "pfam_result.json", out / "pfam-work")
            self.script("main_pfam.py", "-qpr", out / "pfam_result.json", "-tpr", index / "pfam_result.json", "-c",
                        "-opr", out / "pfamclan")
            model += ["-isr", out / "pfamclan"]
        # main_similarity.py holds every target embedding on the GPU, plus a normalised copy; when that cannot fit
        # (TED-G3D 5M: 27 GB of embeddings on a 32 GB V100), its own CPU mode (-d with no device) computes the
        # same similarities
        if 2 * (index / "embedding.pkl").stat().st_size > gpu_memory_bytes():
            model += ["-d"]
        self.script("main_similarity.py", "-iqe", out / "embedding.pkl", "-ite", index / "embedding.pkl", *model,
                    "-osr", out / "search_result")


def gpu_memory_bytes():
    """Total memory of the first visible GPU (nvidia-smi), or 0 without one."""
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
    try:
        r = subprocess.run(["nvidia-smi", "-i", dev, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=True)
        return int(r.stdout.split()[0]) * 2**20
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return 0


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stage", choices=("build", "search"))
    p.add_argument("--targets")
    p.add_argument("--queries")
    p.add_argument("--index")
    p.add_argument("--out", required=True)
    p.add_argument("--no-pfam", action="store_true")
    p.add_argument("--repo", required=True)
    p.add_argument("--python", required=True)
    p.add_argument("--pfam-env", required=True)
    p.add_argument("--pydeps", required=True)
    p.add_argument("--shards", type=int, default=64)
    a = p.parse_args()
    tool = PLMSearch(a)
    if a.stage == "build":
        tool.build(a.targets, Path(a.out))
    else:
        tool.search(a.queries, Path(a.index), Path(a.out), use_pfam=not a.no_pfam)


if __name__ == "__main__":
    main()
