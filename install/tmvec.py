"""TM-Vec and DeepBLAST (the authors' code, its Swiss-large model, DeepBLAST v3 and ProtT5) in their own environment
under {paths.tmvec}: env/ and models/.

    python install/tmvec.py      (python -m benchmark build --algorithm tmvec)
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

from benchmark.config import path

B = path("tmvec")
TM_COMMIT = "49df71a718c3a119e20a7b56548ea206f546a38a"
DB_COMMIT = "ec661fa4c63d6acdef0f2854c7284814a26111a4"


def run(argv):
    print(time.strftime("%FT%TZ", time.gmtime()), argv, flush=True)
    subprocess.run([str(x) for x in argv], check=True)


def main():
    B.mkdir(exist_ok=True)
    gh = "gh"
    for repo, name, rev in [("tymor22/tm-vec", "tm-vec", TM_COMMIT),
                            ("flatironinstitute/deepblast", "deepblast", DB_COMMIT)]:
        clone = B / name
        if not (clone / ".git").exists():
            run([gh, "repo", "clone", repo, clone])
        run(["git", "-C", clone, "checkout", "--detach", rev])
    uv = "uv"
    py = B / "env/bin/python"
    if not py.exists():
        run([uv, "venv", "--python", "python3.11", B / "env"])
    run([uv, "pip", "install", "--python", py, "torch==2.5.1", "--index-url",
         "https://download.pytorch.org/whl/cu121"])
    run([uv, "pip", "install", "--python", py, "numpy==1.26.4", "scipy==1.13.1",
         "pandas==2.2.3", "pytorch-lightning==1.9.5", "torchmetrics==0.11.4",
         "transformers==4.38.2", "sentencepiece==0.2.0", "faiss-cpu==1.8.0.post1",
         "biopython==1.83", "numba==0.60.0", "scikit-learn", "matplotlib", "pillow",
         "pysam", "tensorboard", "edlib", "pytest", "nvidia-ml-py", "setuptools==80.9.0"])
    run([uv, "pip", "install", "--python", py, "--no-deps", B / "deepblast", B / "tm-vec"])
    models = B / "models"
    models.mkdir(exist_ok=True)
    files = [("tm_vec_swiss_model_large.ckpt", 409544459, "49181530"),
             ("tm_vec_swiss_model_large_params.json", 181, "49181515"),
             ("deepblast-v3.ckpt", 142636039, "46296316")]
    for name, size, number in files:
        out = models / name
        if not out.exists() or out.stat().st_size != size:
            run(["curl", "-fL", "--retry", "3", "--max-time", "1200", "-o", out,
                 "https://ndownloader.figshare.com/files/" + number])
        if out.stat().st_size != size:
            raise ValueError(f"unexpected byte count for {out}: {out.stat().st_size} != {size}")
    # Public Hugging Face weights, downloading just PyTorch encoder inputs; no credential inspection.
    run([py, "-c", "from huggingface_hub import snapshot_download; "
         "snapshot_download('Rostlab/prot_t5_xl_uniref50', revision='973be27c52ee6474de9c945952a8008aeb2a1a73', "
         f"local_dir={str(models / 'prot_t5_xl_uniref50')!r}, "
         "allow_patterns=['config.json','pytorch_model.bin','spiece.model',"
         "'tokenizer_config.json','special_tokens_map.json'])"])
    run([py, "-c", "import torch,transformers,tm_vec,deepblast,faiss; "
         "from deepblast.utils import load_model; print('IMPORTS_OK',torch.__version__,transformers.__version__)"])
    versions = subprocess.check_output([str(uv), "pip", "freeze", "--python", str(py)], text=True)
    (B / "versions.txt").write_text(versions)
    (B / "installation.json").write_text(json.dumps(dict(tmvec_commit=TM_COMMIT, deepblast_commit=DB_COMMIT,
           model="tm_vec_swiss_model_large",
           python=str(py), files=[dict(name=n, bytes=(models / n).stat().st_size) for n, _, _ in files],
           prot_t5=str(models / "prot_t5_xl_uniref50"), status="installed"), indent=1) + "\n")
    print("SETUP-DONE", flush=True)


if __name__ == "__main__":
    main()
