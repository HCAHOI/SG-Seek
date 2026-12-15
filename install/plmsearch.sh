#!/bin/bash
# PLMSearch (Liu et al. 2024): pinned code, its released data (model, Pfam, PfamScan; plmsearch_data.tar.gz from the
# authors' Zenodo record 11480660, downloaded into {paths.plmsearch}),
# ESM-1b weights, a Pfam environment (HMMER + PfamScan's Perl modules) and the two Python packages its scripts import
# beyond the SSAlign environment's torch / fair-esm / biopython / pandas.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
confpath() { PYTHONPATH="$ROOT/src" python3 -c "from benchmark.config import path; print(path('$1'))"; }
B=$(confpath plmsearch)
mkdir -p "$B"
cd $B
P=mnt/data/lw/plmsearch_new/plmsearch_data
echo "[1] code d6df1dc"
[ -d repo/.git ] || git clone -q https://github.com/maovshao/PLMSearch.git repo
git -C repo checkout -q --detach d6df1dc11fbdabb1365f183ac05f509e2d758636
echo "[2] data members: model, Pfam_db, PfamScan, train (its training sets, for the overlap analysis)"
# the authors' data release, Zenodo record 11480660 (12,995,086,677 bytes, md5 1955ac3c33520f140d5c131078cb7414)
[ -d $P/Pfam_db ] && [ -d $P/train ] || [ -s plmsearch_data.tar.gz ] ||
  curl -fL --retry 3 -o plmsearch_data.tar.gz https://zenodo.org/api/records/11480660/files/plmsearch_data.tar.gz/content
[ -d $P/Pfam_db ] || tar -xzf plmsearch_data.tar.gz $P/model $P/Pfam_db $P/PfamScan
[ -d $P/train ] || tar -xzf plmsearch_data.tar.gz $P/train
ln -sfn $B/$P repo/plmsearch_data
echo "[3] python deps (logzero) beside the SSAlign env"
E=$(confpath ssalign)/env/bin/python
[ -d pydeps/logzero ] || $E -m pip install -q --target pydeps logzero
echo "[4] ESM-1b weights"
C=~/.cache/torch/hub/checkpoints; mkdir -p $C
for f in esm1b_t33_650M_UR50S.pt esm1b_t33_650M_UR50S-contact-regression.pt; do
  [ -s $C/$f ] || aria2c -q -x 16 -s 16 -d $C -o $f https://dl.fbaipublicfiles.com/fair-esm/models/$f || \
  aria2c -q -x 16 -s 16 -d $C -o $f https://dl.fbaipublicfiles.com/fair-esm/regression/$f
done
ls -la $C
echo "[5] Pfam env"
M=micromamba
[ -d $B/pfam-env ] || $M create -q -y -p $B/pfam-env -c conda-forge -c bioconda \
  hmmer perl perl-moose perl-ipc-run perl-rlib
$B/pfam-env/bin/hmmscan -h | head -2
[ -s $P/Pfam_db/Pfam-A.hmm.h3m ] || $B/pfam-env/bin/hmmpress $P/Pfam_db/Pfam-A.hmm
echo "[6] pfam_scan.pl's 'use rlib' stub"
mkdir -p perl-stub && [ -s perl-stub/rlib.pm ] || printf 'package rlib;\nsub import {}\n1;\n' > perl-stub/rlib.pm
echo SETUP-DONE
