# SG-Seek

SG-Seek is a GPU method for protein structure database search. It indexes a database as a superposition graph:
superpositions computed once during indexing group similar structures into clusters and connect the cluster
representatives by edges. A query enters the graph at representatives found by a learned embedding search, a graph
walk aligns their neighbours, and representatives that match the query nominate the members of their clusters. Along
these edges a query reaches remote homologues whose letters or embeddings do not resemble its own. An amino-acid
sequence bypass adds close homologues, and all hits are ranked together.

This repository contains SG-Seek and the code that reproduces every figure and table of the paper *SG-Seek: Sensitive
and Efficient Protein Structure Search through a Superposition Graph*. See [Quick start](#quick-start) to run SG-Seek
alone and [CITATION.cff](CITATION.cff) to cite the software.

## Method summary

![Overview of SG-Seek](docs/overview.png)

① A learned encoder maps each structure to two letter strings and embeddings. ② Index construction superposes each
new structure onto candidate representatives found by k-mer matches between letter strings; the structure joins the
cluster of the best one or starts a new cluster. ③ The same superpositions connect representatives by edges. ④ A
query enters the graph at the representatives closest to it by embedding, the graph walk aligns their neighbours, and
representatives that match the query nominate their cluster members; the amino-acid (AA) bypass adds sequence hits.
⑤ Structural and sequence hits are ranked together.

The code is organised as follows:

- `method/sgseek/`: the GPU aligner (C++/CUDA), built as `libsgseek.so`;
- `src/algorithms/sgseek/`: the encoder and index construction (`index/`), the encoder's training data (`train/`),
  the search with its graph walk and AA bypass (`run.py`) and the interface to `libsgseek.so` (`engine.py`);
- `src/algorithms/<method>/`: one adapter per compared method;
- `src/datasets/`: building and evaluating the datasets;
- `src/benchmark/`: runs, the timing protocol and the measurement grid;
- `scripts/`: the analyses and figures; `install/`: the compared methods' installers; `models/one_encoder.pt`: the
  trained encoder.

## Requirements

- Linux on an AVX2-capable CPU, an NVIDIA GPU with CUDA (`nvcc` on the path) and conda. The environment installs
  GCC 12. SG-Seek requires GCC 11 or newer.
- The full benchmark needs about 1 TB for datasets and indexes. The quick start uses just one dataset.

## Quick start

Run the following from the repository root. Build in the activated environment so that Foldseek and SG-Seek can
use its zlib to read `.gz` structures.

```bash
conda env create -f environment.yml && conda activate protein-alignment-benchmark
pip install -e .
export PYTHONPATH=$PWD/src
```

Build just SG-Seek and Foldseek. Foldseek supplies the structure database tools.

```bash
python -m benchmark build --algorithm sgseek-gpu
python -m benchmark build --algorithm foldseek-gpu
```

For one search at the paper's standard setting, use SCOP140 from the
[Zenodo data record](https://doi.org/10.5281/zenodo.24297843). The fetch command requires the record to be public.
If you have already prepared SCOP140 from its source files as described below, skip the fetch.
Set `GPU` to the device you want to use for both indexing and search. The grid's `--gpu` option overrides
`CUDA_VISIBLE_DEVICES` for the search.

```bash
GPU=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"
python -m datasets.zenodo fetch scop140
DB=$(python -c "from datasets.manifest import read; print(read('scop140')['target_dir'])")
I=$(python -c "from benchmark.config import path; print(path('index'))")
python -m benchmark index-build --db "$DB" --out "$I/scop140" --learned-letters models/one_encoder.pt
python -m benchmark grid run --methods sg --datasets scop140 --settings 1000 --gpu "$GPU" --no-wait
find results/sg-scop140-1000 -name normalized_hits.tsv
python -m benchmark grid evaluate --methods sg --datasets scop140 --settings 1000
```

The hit table lists the ranked targets for each query. The first evaluation prints mean $F_{\max}$ at the fold,
superfamily and family levels (0.384, 0.794 and 0.969 in the paper). Build the index only once. By default,
the grid requires 100 GB free on the filesystem holding `results/`.

`--no-wait` skips the idle-machine checks. To reproduce the paper's timings, omit `--no-wait` from the first
run. The grid skips completed searches, so rerunning the command without this flag will not retime them.

## Full benchmark setup

Start with the environment and the two builds in [Quick start](#quick-start). The remaining tools are only
needed for the comparisons and analyses below.

**Paths.** Set the locations in `configs/paths.toml` (or override one with `SGSEEK_PATH_<NAME>`, e.g.
`SGSEEK_PATH_WORKSPACE=/scratch/sgseek`). `workspace` holds tools (`tools/`), SG-Seek indexes (`index`) and the
measurement grid (`grid`: runs, target builds, analyses); `data` holds the datasets, each in `data/processed/<dataset>/`
(a manifest `search.json` with relative paths, `queries/`, `db/` (Foldseek database), `structures/`, labels).

**Tools**

```bash
python -m benchmark build --algorithm gtalign-original-gpu    # GTalign v1.0.1
python -m benchmark build --algorithm reseek                  # Reseek v3.01
python -m benchmark build --algorithm dalilite                # DaliLite.v5
python -m benchmark build --algorithm tmvec                   # TM-Vec and DeepBLAST
python -m benchmark build --algorithm ssalign                 # SSAlign 5fe2fb9, SaProt 650M AF2 and its environment
python -m benchmark build --algorithm plmsearch               # PLMSearch and its authors' data (Zenodo 11480660); after SSAlign, whose environment it uses
```

DaliLite requires `patch`, GNU Make, GCC and gfortran. The installer downloads the
[upstream distribution](http://ekhidna2.biocenter.helsinki.fi/dali/DaliLite.v5.tar.gz), verifies its SHA-256,
applies [our patch](install/dalilite.patch) and rebuilds the binaries under `{paths.dalilite}`. Check the bundled
DSSP terms before use and do not redistribute the installation. Hierarchical search also needs BLAST and CD-HIT
under `blast_env`.

TM-align is US-align's `TMalign`, built from `USalign/TMalign.cpp` with `g++ -O3 -ffast-math` and kept with that
source beside it; point `tmalign` in `configs/paths.toml` to it. Progres's v0.2.0 trained model (one ablation,
Table S8) is downloaded to the `progres` path on first use.

**Datasets** (Table S2). The processed datasets are on Zenodo; each unpacks to
`data/processed/<dataset>/`:

```bash
for d in scop140 cath34k pdb20 afdb590k-top1000 ted-g3d ted-g3d-5m homstrad; do python -m datasets.zenodo fetch $d; done
```

The TED-G3D archives store the domain PDB files in `structures/domains-*.tar`. Foldseek reads the shard tars directly.
The grid unpacks the shards once before starting timed builds for tools that read individual structures. On TED-G3D
5M, Reseek builds its BCB database with `reseek -convert <unpacked PDB directory> -bcb <output> -nochainchar -threads 64`.

Or built from their sources (construction work in `data/raw/`):

```bash
python -m datasets.process_datasets --dataset scop140            # benchmark files extracted in data/raw/SCOP140
python -m datasets.process_datasets --dataset cath34k            # CATH v4.4.0 S40 files in data/raw/cath
python -m datasets.process_datasets --dataset pdb20
python -m datasets.process_datasets --dataset afdb590k-top1000   # its queries/ from the Zenodo archive in data/raw/afdb590k
python -m datasets.process_datasets --dataset ted-g3d
python -m datasets.process_datasets --dataset ted-g3d-5m
python -m datasets.process_datasets --dataset homstrad           # GTalign's HOMSTRAD archive, downloaded
```

Each command downloads what it needs (PDB entries, GTalign's PDB20 list, the AFDB Swiss-Prot and AFDB50 Foldseek
databases, the TED domain table, the Gene3D HMM library) and can be rerun to resume. TED-G3D (the paper's
Methods and Supplementary Section S2; `src/datasets/ted_g3d`) also needs HMMER's `hmmsearch` and `cath-resolve-hits`
(keys `hmmsearch` and `cath_resolve_hits`). AFDB590k's 200 queries exist only in its Zenodo archive. Sources:
`configs/datasets.toml`. Either way, SSAlign then needs its own copies of the targets:

```bash
for d in scop140 cath34k pdb20; do python -m algorithms.ssalign.inputs $d; done
```

**SG-Seek indexes.** One per dataset, registered in `configs/indexes.toml`, and the ablations' variants:

```bash
I=$(python -c "from benchmark.config import path; print(path('index'))")   # {paths.index} of configs/paths.toml
python -m benchmark index-build --db TARGET_FOLDSEEK_DB --out $I/DATASET --learned-letters models/one_encoder.pt
for v in singleton 3di progres empty; do python -m benchmark index-build --variant $v --dataset DATASET; done
```

`models/one_encoder.pt` is the trained encoder; [models/README.md](models/README.md) describes its training data and
the commands that train it.

## Reproducing the experiments

Every search of the paper is one cell of the measurement grid (`configs/grid.toml`): a method at one setting on one
dataset, SG-Seek and its ablations included. `grid run` runs the cells as timed jobs (one at a time, all CPU threads,
GPU 0), `grid evaluate` scores them and `grid report` writes `{paths.grid}/summary.json`. `--methods` and
`--datasets` restrict any of them. A rerun skips finished cells.

```bash
python -m benchmark grid prebuild   # untimed: the prebuilt target builds (below)
python -m benchmark grid run
python -m benchmark grid evaluate
python -m benchmark grid report
```

### Prebuilt target builds

The target builds listed as `prebuilt` in `configs/grid.toml` (SSAlign, TM-Vec and PLMSearch on the large datasets)
are made beforehand and untimed. An interrupted build resumes where it stopped:

```bash
python -m benchmark grid prebuild --methods ssalign tmvec plmsearch --datasets ted-g3d afdb590k-top1000 ted-g3d-5m
```

Until a build is in place, `grid run` skips its cells and runs the others.

### Figure 2 and Figure 3

```bash
python scripts/figures/figure_data.py                         # the plotted points, from the grid's summary.json, into results/figures
python scripts/figures/make_figures.py homology geometry      # homology.pdf (Fig. 2), geometry.pdf (Fig. 3)
```

### Numbers in the text

Foldseek's and SG-Seek's losses on TED-G3D 1M:

```bash
python scripts/analysis/stage_losses.py --runs fs-ted-g3d-2000
python scripts/analysis/sg_stage_losses.py --run sg-ted-g3d-1000
```

### Table S1: training data in the evaluation sets

```bash
O=$(python -c "from benchmark.config import path; print(path('grid') / 'analysis' / 'overlap')")
python -c "from benchmark.config import path; from algorithms.sgseek.sequence_bypass import make_tokens; \
d = path('data') / 'training'; make_tokens('build/method/sgseek-gpu/stage/lib/libsgseek.so', str(d / 'pool-clean'), \
str(d / 'homologues/tokens'))"   # the pool's token pack (also made by models/README.md's homologs mine)
python scripts/analysis/tmvec_training.py && python scripts/analysis/tmvec_overlap.py   # TM-Vec's training accessions and their UniProt sequences
python scripts/analysis/pool_sequences.py --out $O/pool
python scripts/analysis/pool_sequences.py --out $O/pool --retry      # repeat until no entry resolves
python scripts/analysis/overlap_uniform.py --out $O/full --workers 4
python scripts/analysis/sgseek_ted_pairs.py --run $O/full --pool $O/pool   # SG-Seek pool / TED-G3D pairs
```

The training-set sizes of PLMSearch and the SCOP140 queries in Reseek's training input (Section S1.3):

```bash
python scripts/representations/inputs.py small        # the test sets' packed sequences, read by the two scripts below
python scripts/analysis/plmsearch_overlap.py
python scripts/analysis/scop140_unseen.py
```

### Table S2: datasets

The query and target counts of each dataset's manifest (`query_count`, `target_count` in
`data/processed/<dataset>/search.json`).

### Table S3: software settings

Each method's arguments are in `configs/algorithms.toml`; its settings and standard setting in `configs/grid.toml`.

### Table S4: every method at its standard setting

The grid's standard-setting cells (`standard_settings` in its summary.json). Paired differences (each later run minus
the first), e.g. SG-Seek minus Foldseek on SCOP140:

```bash
python scripts/analysis/paired.py scop140 results/fs-scop140-2000 results/sg-scop140-1000 --out S4-scop140.json
```

The marks of Tables S4 and S5 (bold, underlined, *: the highest against the second highest, paired bootstrap):

```bash
python scripts/analysis/best_vs_second.py results/figures/homology.csv S4-S5-marks.json
```

### Table S5: sensitivity up to the first false positive

```bash
python scripts/analysis/first_fp.py
python scripts/analysis/first_fp_table.py S5.json
```

### Table S6: index construction

Build times are the grid's builds (`builds` in its summary.json) and the SG-Seek index builds
(`results/index-<name>/index-build/execution.json`).

```bash
python scripts/analysis/graded_timing.py   # the graded-edge step of each SG-Seek index
python scripts/analysis/index_sizes.py
python scripts/analysis/sg_needed.py
```

### Table S7, Figure S1 and Section S4.5: construction cost of the superposition graph

```bash
for v in nc10 nc20 nc50 nc100 grid; do python -m benchmark index-build --variant $v --dataset ted-g3d; done
python -m benchmark grid run --methods sg-nc10 sg-nc20 sg-nc50 sg-nc100 sg-grid --datasets ted-g3d
python scripts/analysis/construction_cost.py S7.json                 # Table S7; the fragment-grid comparison of Section S4.5
python scripts/figures/figure_data.py --construction S7.json         # nc-sweep.csv, into results/figures
python scripts/figures/make_figures.py nc_sweep                      # nc-sweep.pdf (Fig. S1)
```

### Table S8: component ablations

From the grid's `sg-<variant>` cells:

```bash
python scripts/analysis/ablation_effects.py S8.json
```

### Table S9: alignment quality (HOMSTRAD)

The grid's `[alignment.homstrad]` cells; `grid evaluate` writes each pair's scores to `homstrad_pairs.tsv` and the
summaries to `homstrad.json` beside each cell's hits.

```bash
python -m benchmark index-build --db data/processed/homstrad/db/targets --out $I/homstrad --learned-letters models/one_encoder.pt
python -m benchmark grid run --datasets homstrad
python -m benchmark grid evaluate --datasets homstrad
```

## Notes

- Reseek orders tied hits differently from run to run, so its F_max varies by up to about 0.0006 between runs.
- Search time covers loading the model and index, processing the queries and writing the tool's own results
  (`preparation_seconds + process_seconds` in each run's `batch.json`).

## License

Copyright 2026 Chiyu Hao, Ziting Wang and Qiong Luo, The Hong Kong University of Science and Technology.

SG-Seek as a whole is distributed under the [GNU General Public License, version 3 only](LICENSE)
(`GPL-3.0-only`), without warranty. Third-party components retain their own licences and copyright notices.

## Third-party software

- SG-Seek's alignment engine builds on [GTalign v1.0.1](https://github.com/minmarg/gtalign_alpha/tree/e72b928a0dc099af917bd0f9dcff44fb5d4bde0c)
  by Mindaugas Margelevičius. The original code is licensed under the
  [Apache License 2.0](LICENSES/GTalign-Apache-2.0.txt). Modified files are marked in `method/sgseek`.
- SG-Seek links to [Foldseek](https://github.com/steineggerlab/foldseek/tree/e28c8d2045b2603f192f20ffdc81b6084b53cc5d)
  ([GPLv3](third_party/foldseek/LICENSE.md)) and its bundled [MMseqs2](third_party/foldseek/lib/mmseqs/LICENSE.md)
  (MIT). The bundled Foldseek source files match commit `e28c8d2`. We omit the three upstream submodules
  and include the [kerasify MIT licence](third_party/foldseek/lib/kerasify/LICENSE) as plain text instead of
  the saved GitHub page.
- The [DaliLite patch](install/dalilite.patch) is licensed under `GPL-3.0-or-later`. DaliLite and its copy of
  DSSP are not included. See [Full benchmark setup](#full-benchmark-setup) for installation and usage restrictions.
