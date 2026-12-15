"""PLMSearch as a search. Index build: the targets' ESM-1b embeddings and Pfam annotations (run.py build); search:
the queries' embeddings and Pfam annotations, the clan prefilter and the SS-predictor (run.py search). The hit
score is the predicted similarity; a pair listed more than once keeps its highest score.

Config: executable (the PLMSearch checkout), python (its environment), pfam_env, pydeps; args --no-pfam runs the
SS-predictor alone. --arg=--index=DIR names a target index built beforehand (embedding.pkl, pfam_result.json).
"""
import subprocess
import sys
from pathlib import Path

from ..base import Adapter, SearchBatch


class PLMSearchAdapter(Adapter):
    def common(self):
        c = self.config
        return ["--repo", self.executable, "--python", str(c["python"]), "--pfam-env", str(c["pfam_env"]),
                "--pydeps", str(c["pydeps"]), "--shards", str(c["cpu_threads"])]

    def _database(self, target: Path, directory: Path) -> Path:
        if Path(str(target) + ".dbtype").exists():
            return target
        db = directory / "targets-db" / "targets"
        db.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(self.config["foldseek"]), "createdb", str(target), str(db)], check=True,
                       stdout=subprocess.DEVNULL)
        return db

    def build_index(self, item, directory):
        prebuilt = [arg.split("=", 1)[1] for arg in self.config.get("args", []) if arg.startswith("--index=")]
        if prebuilt:
            self.index = Path(prebuilt[-1])
            return False
        directory.mkdir(parents=True, exist_ok=True)
        self.index = directory / "plmsearch"
        subprocess.run([sys.executable, "-m", "algorithms.plmsearch.run", "build", "--targets",
                        str(self._database(Path(item.target_dir), directory)), "--out", str(self.index),
                        *self.common()], check=True)
        return True

    def command(self, item, artifact_dir):
        if not isinstance(item, SearchBatch):
            raise ValueError("PLMSearch adapter supports directory search")
        queries = artifact_dir / "queries-db" / "queries"
        no_pfam = "--no-pfam" in self.config.get("args", [])
        # the queries' database is part of the search, as their FASTA, embeddings and Pfam annotations are
        return ["bash", "-c", f"mkdir -p {queries.parent} && {self.config['foldseek']} createdb {item.query_dir} "
                f"{queries} >/dev/null && {sys.executable} -m algorithms.plmsearch.run search --queries {queries} "
                f"--index {self.index} --out {artifact_dir / 'plmsearch'} {'--no-pfam ' if no_pfam else ''}"
                + " ".join(self.common())]

    def native_outputs(self, artifact_dir):   # the embeddings are kept with the run
        return [artifact_dir / "plmsearch" / "pfam-work", artifact_dir / "queries-db"]

    def parse(self, item, artifact_dir):
        best = {}
        with (artifact_dir / "plmsearch" / "search_result").open() as f:
            for line in f:
                q, t, s = line.rstrip("\n").split("\t")
                best[q, t] = max(best.get((q, t), -1e9), float(s))
        rows = [(q, t, s) for (q, t), s in best.items()]
        return self.write_hits(rows, artifact_dir, self.config.get("max_hits_per_query"))
