#!/bin/bash
# SSAlign (Ma et al.; ISYSLAB-HUST/SSAlign 5fe2fb9) under {paths.ssalign}, in the layout the adapter and the grid read:
#   upstream/  the authors' code at the pinned commit, its SAligner extension compiled here (SAligner/build_saligner.py)
#   model/     the SaProt 650M AF2 weights (Hugging Face westlake-repl/SaProt_650M_AF2, checked by SHA-256)
#   env/       SSAlign's Python 3.10 environment (algorithms/ssalign/run.py; PLMSearch's scripts run in it too,
#              install/plmsearch.sh)
#   harness/   a venv of this environment's Python with numpy and nvidia-ml-py alone, which runs the grid's SSAlign
#              cells (`benchmark run`)
# The versions are those of the environment that produced the paper's numbers.
#   bash install/ssalign.sh      (python -m benchmark build --algorithm ssalign; needs git, uv and a C compiler, and
#                                 the activated environment of the README)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
B=$(cd "$ROOT" && PYTHONPATH=src python3 -c 'from benchmark.config import path; print(path("ssalign"))')
HOST_PYTHON=$(python3 -c 'import sys; print(sys.executable)')
REV=5fe2fb92f352be64ae9a1a052e47d7d3c76485d2
SAPROT_REV=d9b9ad00ef61c0990e611b2b43f2231c7de24b38
SAPROT_SHA256=bc110567bc75511c7f46eb3e7d109fd6e81051baad471e22c5306ed71653cd52
mkdir -p "$B"
cd "$B"

echo "[1] code $REV"
[ -d upstream/.git ] || git clone -q https://github.com/ISYSLAB-HUST/SSAlign.git upstream
git -C upstream checkout -q --detach $REV

echo "[2] env: Python 3.10, torch 1.13.1+cu117 and the other packages at their recorded versions"
[ -x env/bin/python ] || uv venv -q --python 3.10.21 env
uv pip install -q --python env/bin/python torch==1.13.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
uv pip install -q --python env/bin/python \
  biopython==1.84 certifi==2026.10.23 charset-normalizer==3.5.2 colorama==0.4.6 fair-esm==2.0.0 faiss-cpu==1.7.4 \
  filelock==4.1.0 fsspec==2026.9.0 huggingface-hub==0.25.1 idna==3.20 llvmlite==0.43.0 numba==0.60.0 numpy==1.26.4 \
  nvidia-ml-py==12.560.30 packaging==26.3 pandas==2.2.3 python-dateutil==3.0.0 pytz==2026.6 pyyaml==6.0.3 \
  requests==2.34.2 setuptools==75.1.0 six==1.17.0 threadpoolctl==3.5.0 tomli==2.0.1 tqdm==4.70.1 \
  typing-extensions==4.16.0 tzdata==2026.6 urllib3==2.8.0

echo "[3] SAligner extension (numba pycc, the authors' build script; written beside it)"
(cd upstream && PYTHONPATH="$B/upstream" "$B/env/bin/python" SAligner/build_saligner.py > "$B/saligner-build.log" 2>&1) ||
  { tail -20 "$B/saligner-build.log"; exit 1; }

echo "[4] SaProt 650M AF2 weights"
[ -s model/SaProt_650M_AF2.pt ] || env/bin/python -c "from huggingface_hub import hf_hub_download
hf_hub_download('westlake-repl/SaProt_650M_AF2', 'SaProt_650M_AF2.pt', revision='$SAPROT_REV', local_dir='model')"
echo "$SAPROT_SHA256  model/SaProt_650M_AF2.pt" | sha256sum -c -

echo "[5] harness: $HOST_PYTHON"
[ -x harness/bin/python ] || uv venv -q --python "$HOST_PYTHON" harness
uv pip install -q --python harness/bin/python numpy==1.26.4 nvidia-ml-py==12.560.30

echo "[6] check"
(cd upstream && ../env/bin/python -c "import torch, esm, faiss, numba, pandas, Bio
from SAligner.saligner import saligner
print('IMPORTS_OK', torch.__version__, torch.cuda.is_available())")
uv pip freeze --python env/bin/python > versions.txt
echo SETUP-DONE
