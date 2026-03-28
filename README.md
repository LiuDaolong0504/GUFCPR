# GUFCPR

Generate-and-fuse cross-platform regression framework for NIR spectral transfer and quantitative prediction.

![Graphic abstract](assets/graphic_for_manuscript.svg)

> Data will be made available on request.
>
> For discussion and data requests, please contact the author at `liudaolong0504@qq.com`.

## Overview

GUFCPR consists of three main stages:

1. `P2PGAN`
   Generate Bruker-like spectra from raw portable Optosky spectra.
2. `Attention Fusion`
   Fuse raw Optosky spectra with generated Bruker-like spectra.
3. `CNN Regression`
   Predict one compound at a time from the fused representation.

## Repository Layout

- `src/gufcpr/`
  Reusable Python package code.
- `scripts/`
  Command-line entry points for training, ablation, plotting, and benchmarking.
- `data/`
  Private data placeholder only. Raw CSV files are intentionally excluded.


## Package Layout

- `src/gufcpr/p2pgan/`
  Generator, discriminator, trainer, metrics, evaluation, plotting.
- `src/gufcpr/fusion/`
  Attention-fusion data pipeline, model, trainer, and metrics.
- `src/gufcpr/regression/`
  Single-target raw-regression baselines, including CNN and other reference models.
- `src/gufcpr/benchmarks/`
  Comparison baselines, including generative, traditional, and fusion-regression transfer methods.

## Installation

Recommended environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

Or:

```bash
pip install -r requirements.txt
```

Conda environment aligned with the current development setup:

```bash
conda env create -f environment.yml
conda activate gufcpr
```

## Expected Data Layout

Put your private files under:

- `data/trainval/ATP8000_A-C.csv`
- `data/trainval/Bruker_A-C.csv`
- `data/trainval/Labels_A-C.csv`
- `data/test/ATP8000_D.csv`
- `data/test/Bruker_D.csv`
- `data/test/Labels_D.csv`

For fusion regression and fusion benchmarks, provide generated spectra explicitly via:

- `--generated-train path/to/generated_bruker_A-C.csv`
- `--generated-test path/to/generated_bruker_D.csv`


## Quick Start

Train `P2PGAN`:

```bash
python scripts/train_p2pgan.py --epochs 1000 --batch-size 32
```

Run `P2PGAN` ablation:

```bash
python scripts/run_p2pgan_ablation.py
python scripts/plot_p2pgan_ablation.py
```

Train GUFCPR attention-fusion regression:

```bash
python scripts/train_fusion_regression.py \
  --target Naringin \
  --generated-train artifacts/p2pgan/generated_bruker_A-C.csv \
  --generated-test artifacts/p2pgan/generated_bruker_D.csv
```

Run a fusion benchmark:

```bash
python scripts/run_fusion_benchmark.py \
  --method af \
  --target Naringin \
  --generated-train artifacts/p2pgan/generated_bruker_A-C.csv \
  --generated-test artifacts/p2pgan/generated_bruker_D.csv
```

Run single-target raw regression baselines:

```bash
python scripts/run_raw_regression.py --sensor atp8000 --model cnn --target Naringin
python scripts/run_raw_regression_batch.py
python scripts/summarize_raw_regression.py
```

## Scripts

- `scripts/train_p2pgan.py`
- `scripts/run_p2pgan_ablation.py`
- `scripts/plot_p2pgan_ablation.py`
- `scripts/train_fusion_regression.py`
- `scripts/run_fusion_benchmark.py`
- `scripts/run_raw_regression.py`
- `scripts/run_raw_regression_batch.py`
- `scripts/summarize_raw_regression.py`

## Reproducibility Notes

- The repository assumes paired Optosky and Bruker spectra with aligned `Series` identifiers.
- All private raw CSV files are excluded from version control.
- Training outputs are written to `artifacts/`, which is ignored by git.
- Benchmark fusion baselines reconstructed from `04_RawRegression/fusion_base` are available under `src/gufcpr/benchmarks/fusion/`.

## Current Limitations Before Public Release

- Since raw data are private, public users will need either the original data or a small sanitized example dataset to fully reproduce end-to-end runs.
- If you need bitwise-stable reproducibility across machines, add a stricter lockfile on top of `environment.yml`.
