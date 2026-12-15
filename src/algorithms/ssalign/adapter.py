from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from benchmark.config import path as config_path
from benchmark.core import run_command

from ..base import Adapter, PairCase, SearchBatch, structure_id


class SSAlignAdapter(Adapter):
    REQUIRED_ENVIRONMENT = (
        "SSALIGN_PYTHON",
        "SSALIGN_MODEL",
        "SSALIGN_FOLDSEEK",
        "SSALIGN_UPSTREAM",
    )

    @staticmethod
    def asset_defaults() -> dict[str, str]:
        """The SSALIGN_* assets under paths.toml's ssalign (and its foldseek); a set variable takes precedence."""
        assets = config_path("ssalign")
        return {"SSALIGN_PYTHON": str(assets / "env/bin/python"),
                "SSALIGN_MODEL": str(assets / "model/SaProt_650M_AF2.pt"),
                "SSALIGN_FOLDSEEK": str(config_path("foldseek")),
                "SSALIGN_UPSTREAM": str(assets / "upstream")}

    @property
    def executable(self) -> str:
        return os.environ.get("SSALIGN_PYTHON") or self.asset_defaults()["SSALIGN_PYTHON"]

    def prepare(self, workload: str) -> None:
        super().prepare(workload)
        for name, value in self.asset_defaults().items():
            os.environ.setdefault(name, value)
        missing = [name for name in self.REQUIRED_ENVIRONMENT if not os.environ.get(name)]
        if missing:
            raise FileNotFoundError("SSAlign assets are not configured: " + ", ".join(missing))
        for name in self.REQUIRED_ENVIRONMENT:
            if not Path(os.environ[name]).exists():
                raise FileNotFoundError(f"SSAlign asset is missing: {name}={os.environ[name]}")

    def build_index(self, item: SearchBatch, directory: Path) -> bool:
        self.index_environment: dict[str, str] = {}
        if os.environ.get("SSALIGN_INDEX"):
            for name in ("SSALIGN_INDEX", "SSALIGN_ID_SEQS", "SSALIGN_WHITENING_MU", "SSALIGN_WHITENING_W"):
                if not os.environ.get(name) or not Path(os.environ[name]).is_file():
                    raise FileNotFoundError(f"SSAlign index asset is missing: {name}")
            return False
        directory.mkdir(parents=True, exist_ok=True)
        index = directory / "ssalign-index"
        result = run_command(
            self._run_argv(item, directory, index, index_only=True),
            directory / "prepare", cwd=self.root,
            env=self.config.get("environment"),
            timeout_seconds=self.config.get("timeout_seconds", 3600))
        if result.status != "ok":
            raise RuntimeError(f"SSAlign index build failed: {result.stderr_path}")
        built = index / "models" / "SSAlignDB" / "SCOPe40"
        dimension = self._argument("--dim", "512")
        self.index_environment = {
            "SSALIGN_INDEX": str(built / f"SCOPe40_IndexFlatIP_{dimension}_faiss.index"),
            "SSALIGN_ID_SEQS": str(built / "ids-seqs.npz"),
            "SSALIGN_WHITENING_MU": str(built / "mu.npy"),
            "SSALIGN_WHITENING_W": str(built / "W.npy"),
        }
        for path in self.index_environment.values():
            if not Path(path).exists():
                raise RuntimeError(f"SSAlign index build produced no {path}")
        return True

    def _argument(self, name: str, default: str) -> str:
        arguments = list(self.config.get("args", []))
        return arguments[arguments.index(name) + 1] if name in arguments else default

    def _run_argv(self, item: SearchBatch, artifact_dir: Path, output: Path, *, index_only=False) -> list[str]:
        query_args = (["--index-only"] if index_only else
                      ["--queries", ",".join(sorted(str(path) for path in item.query_dir.glob("*") if path.is_file()))])
        # a search on a prebuilt index without the structure files (AFDB590k, TED-G3D) takes the targets from the index
        targets = ["--targets", str(item.target_dir)] if Path(item.target_dir).is_dir() or index_only else []
        return [
            self.executable, str(self.root / "src" / "algorithms" / "ssalign" / "run.py"),
            *query_args,
            *targets,
            "--out-dir", str(output),
            *self.arguments(item, artifact_dir),
        ]

    def command(self, item: PairCase | SearchBatch, artifact_dir: Path) -> list[str]:
        assert isinstance(item, SearchBatch)
        argv = self._run_argv(item, artifact_dir, artifact_dir / "ssalign")
        # env, as the GTalign adapter does it: the run records the variables in its argv.
        prefix = ["env", *(f"{name}={value}" for name, value in self.index_environment.items())]
        return [*prefix, *argv] if self.index_environment else argv

    def parse(self, item: PairCase | SearchBatch, artifact_dir: Path) -> dict:
        assert isinstance(item, SearchBatch)
        completion = json.loads((artifact_dir / "ssalign/complete.json").read_text())
        if completion != {"query_count": item.metadata["query_count"], "target_count": item.metadata["target_count"]}:
            raise ValueError("SSAlign processed counts differ from the requested dataset")
        expected = {path.name + ".ssalign" for path in item.query_dir.iterdir() if path.is_file()}
        files = list((artifact_dir / "ssalign").glob("*.ssalign"))
        if {path.name for path in files} != expected:
            raise ValueError("SSAlign query outputs are incomplete")
        # Preserve the author's native order: high-cosine hits first by prefilter score, followed
        # by the low-cosine tail reranked by SAligner. SS_score is only a linear transform of the
        # prefilter score and sorting on it here would silently discard the second-stage ranking.
        rows: list[tuple[str, str, float]] = []
        scores = artifact_dir / "ssalign_scores.tsv"
        cap = self.config.get("max_hits_per_query")
        with scores.open("w", newline="") as score_handle:
            writer = csv.writer(score_handle, delimiter="\t")
            writer.writerow(("query", "target", "native_rank", "prefilter_score", "Score", "SS_score"))
            for path in sorted(files):
                with path.open() as handle:
                    for rank, row in enumerate(csv.DictReader(handle)):
                        if row["query_pdb"] + ".ssalign" != path.name:
                            raise ValueError("SSAlign output query differs from its filename")
                        if cap is not None and rank >= cap:
                            continue
                        q, t = structure_id(row["query_pdb"]), structure_id(row["target_id"])
                        rows.append((q, t, -float(rank)))
                        # Keep the author's cross-query SS_score separately: homology must
                        # retain the native two-segment order, not re-sort on cosine.
                        writer.writerow((q, t, rank + 1, row["prefilter_score"], row["Score"], row["SS_score"]))
        return {**self.write_hits(rows, artifact_dir, cap), "ssalign_scores": str(scores), "query_outputs": len(files),
                "accepted_targets": completion["target_count"]}

    def native_outputs(self, artifact_dir: Path) -> list[Path]:
        return [artifact_dir / "ssalign"]
