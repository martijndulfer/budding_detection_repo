# Experiments Overview

This directory contains experiment frameworks used to tune and operationalize the budding + mother-assignment pipeline.

## What This Code Is For

- `bud_detection_sweep/`: phased Optuna sweeps for Step 1/3/5 bud preprocessing + annotation/tracking behavior.
- `tap_residual_sweep/`: phased TAP residual sweep (baseline masks, TrackPy relink, size-aware postfilter, dual winners).
- `cell_segmentation_sweep/`: Optuna sweep for Step 4 cell segmentation/tracking with a frozen bud anchor.

Both frameworks are designed for multi-movie evaluation (`mov1..mov6`) with sweep outputs that feed downstream lineage and mother-assignment workflows.

## Directory Map

- `bud_detection_sweep/`
  - `run_sweep.py`: main phased sweep entrypoint (`rescue`, `joint`, `trackpy`, `trackpy_mo`, `postfilter`, `baseline`)
  - `evaluate_trial.py`: per-trial multi-movie evaluation wrapper
  - `trial_params.py`: parameter spaces per phase
  - `objective.py`: scalar trial objective + guardrails
  - `summarize_sweep.py`: trial table export, best-trial selection, best artifacts
  - `apply_winner.py`: build winner-overlaid YAMLs, invalidate eval outputs, apply postfilter to production eval dirs
  - `postfilter.py`: postfilter-only trial evaluation from cached `regions.csv`
  - `parallelism.py`: CPU budget splitting for Optuna/movie/frame workers
- `cell_segmentation_sweep/`
  - `run_sweep.py`: sweep driver for Step 4 (cell segmentation)
  - `evaluate_trial.py`: per-trial segmentation run + candidate/coverage metrics
  - `ensure_frozen_bud.py`: phase-0 bud anchor preparation (trackpy+postfilter winner or rescue preprocess)
  - `trial_params.py`: Step 4 search space (`cellpose`, `cell_tracking`)
  - `frame_coverage.py`: early-frame manual-mother mask coverage metrics
  - `objective.py`: recall/coverage objective

## How To Run (Python CLI)

From repo root:

- Bud detection sweep:
  - `python -m pipeline.experiments.bud_detection_sweep.run_sweep --help`
- Cell segmentation sweep:
  - `python -m pipeline.experiments.cell_segmentation_sweep.run_sweep --help`

## Related SLURM Jobs

Core sweep jobs:

- `slurm/experiments/bud_detection/detection_sweep.sh`
  - Runs phased bud sweep flow and writes winners.
- `slurm/experiments/cell_segmentation/sweep.sh`
  - Runs Step 4 sweep using frozen bud anchor.

Sweep-winner operational jobs:

- `slurm/pipeline/end_to_end/sweep_winner_inference_lomo.sh`
  - Uses bud sweep winners to run Steps 1-5, postfilter, inference (6-8), and LOMO model training/validation.
- `slurm/pipeline/end_to_end/budseg_then_lomo_splits.sh`
  - Runs bud/seg first, then LOMO split experiments and Step 8 metrics.
- `slurm/pipeline/end_to_end/thesis_experiments_both_models.sh`
  - Builds interpretable candidate tables, trains both model families, runs validation matrix.

## Typical Dependency Chain

1. Run `bud_detection_sweep` to select winner configs.
2. (Optional) run `cell_segmentation_sweep` to tune Step 4 with frozen bud anchor.
3. Apply winner configs/postfilter and run lineage + mother-assignment evaluation/training jobs.

See subdirectory READMEs for concrete commands and artifacts.
