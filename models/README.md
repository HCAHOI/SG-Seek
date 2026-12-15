# models

`one_encoder.pt` is SG-Seek's encoder: the per-residue structural letters (a 76 x 76 product code over a trunk with a
neighbour layer and a second spatial layer at width 96), the coarse alignment's substitution matrices and gap costs,
and the vector head that gives each segment its 128-dimensional vector (attention pooling of the standardised trunk
states, 4 heads at width 192, projected to 128 and normalised). The index and the search read only this file; no 3Di
and no Progres. md5 `3a787400ddfe8198451691817ee9db51` (the encoder of every SG-Seek number in the paper).

## Training data

The training archive on Zenodo holds the encoder's training data: 302,912 AFDB50 v6 structures in the training pool
and 14,053 in the holdout (`pool-clean` and `holdout/truth-targets`, Foldseek databases). No entry is the same protein
as an entry of the TED-G3D or AFDB Swiss-Prot search databases, and none has a Foldseek hit at E <= 1e-3 or TM-score
>= 0.5 to any structure of SCOP140, CATH S40, PDB20 or HOMSTRAD or to any AFDB590k or TED-G3D query. Training pairs come
from an exhaustive search of 1,000 queries within the training pool (a GPU screen, then TM-align: `pairs-train.tsv`,
`hard-negatives.tsv`) and from sequence-evidenced homologues in it (`homologues/`); the holdout's truth (`holdout/`) is
only logged during training. No evaluation label is used.

## Training

```bash
python -m datasets.zenodo fetch training      # into {paths.data}/training
D=$(python -c "from benchmark.config import path; print(path('data') / 'training')"); H=$D/homologues
LIB=build/method/sgseek-gpu/stage/lib/libsgseek.so; FS=build/third_party/foldseek-gpu/stage/bin/foldseek
```

The pairs, hard negatives and homologue pairs are in the archive. They are regenerated from the pool by:

```bash
python -m algorithms.sgseek.train.collect pairs --data $D --library $LIB   # 1,000 queries x pool: pairs-exhaustive.tsv
python -m algorithms.sgseek.train.collect exact --data $D          # exact TM-scores: pairs-exact.tsv, pairs-train.tsv
python -m algorithms.sgseek.train.collect negatives --data $D      # hard-negatives.tsv, 32 a query
python -m algorithms.sgseek.train.homologs mine  --db $D/pool-clean --library $LIB --work $H --queries 10000
python -m algorithms.sgseek.train.homologs split --db $D/pool-clean --work $H
python -m algorithms.sgseek.train.homologs label --db $D/pool-clean --foldseek $FS --work $H \
    --queries-from $H/train-queries.txt                            # homolog-pairs-train-queries.tsv
```

The encoder:

```bash
python -m algorithms.sgseek.index.learned_letters train --data $D --out trunk.pt --objective collision \
    --letter-dim 16 --balance 0.1 --structure product --sizes 76 76 --hidden 96 --spatial2 \
    --pairs pairs-train.tsv --resample --negatives hard-negatives.tsv --holdout $D/holdout --steps 3000
P=$H/homolog-pairs-train-queries.tsv
python -m algorithms.sgseek.index.learned_letters coarse-matrices --data $D --model trunk.pt --pair-file $P
python -m algorithms.sgseek.train.gaps fit-gaps --data $D --model trunk.pt --library $LIB --candidate b --pairs $P
python -m algorithms.sgseek.index.learned_letters system-model --model trunk.pt --out system.pt
python -m algorithms.sgseek.train.vector_head train --data $D --model system.pt --out head.pt --extra-pairs $P
python -m algorithms.sgseek.index.learned_letters vector-head --model system.pt --head head.pt --out one_encoder.pt
```

Retraining gives an equivalent encoder, not a bit-identical one: the random streams differ.
