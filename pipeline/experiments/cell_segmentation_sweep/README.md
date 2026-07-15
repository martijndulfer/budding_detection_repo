# Cell Segmentation Sweep

Optuna sweep framework for Step 4 cell segmentation/tracking quality under a frozen bud-detection anchor.

## Goal

Tune segmentation/tracking parameters so downstream mother-candidate generation improves on:

- initial candidate recall (`manual mother in initial shortlist`)
- early-frame mother mask coverage after bud birth

## Main Entrypoint

- `python -m pipeline.experiments.cell_segmentation_sweep.run_sweep`

Core inputs:

- `--experiment-dir`: eval root used by movie configs
- `--movie-config-dir`: per-movie pipeline YAML folder
- `--out`: output root
- `--bud-anchor-mode`: `trackpy_postfilter` or `rescue_preprocess`

Example:

```bash
python -m pipeline.experiments.cell_segmentation_sweep.run_sweep \
  --base-config configs/pipeline_config_delta_1_base.yaml \
  --experiment-dir /scratch/$USER/runtime_data/yeast/experiments/delta_1_27206857 \
  --movie-config-dir configs \
  --movies mov1 mov2 mov3 mov4 mov5 mov6 \
  --n-trials 18 \
  --out /scratch/$USER/runtime_data/yeast/cell_segmentation_sweep/mov16_trackpy_postfilter_v1 \
  --bud-anchor-mode trackpy_postfilter
```

## Workflow

1. **Phase 0 (anchor prep)** via `ensure_frozen_bud.py`
   - refreshes bud outputs so Step 4 sweeps run against fixed bud conditions
   - modes:
     - `trackpy_postfilter`: apply trackpy winner + postfilter winner
     - `rescue_preprocess`: use rescue preprocess winner only
2. **Trial evaluation** via `evaluate_trial.py`
   - runs Step 4 segmentation for each movie
   - builds candidate feature table
   - computes:
     - initial candidate recall
     - frame-wise mother coverage stats
3. **Study summary**
   - writes `trials.csv`
   - exports best params/summary to phase dir and output root

## Important Modules

- `run_sweep.py`
  - study orchestration, dry-run/smoke options, best-artifact writing
- `ensure_frozen_bud.py`
  - clears/rebuilds budding + annotation caches and applies winner sections
- `evaluate_trial.py`
  - per-trial execution and metric aggregation
- `trial_params.py`
  - search space for `cellpose` + `cell_tracking`
- `frame_coverage.py`
  - event-level and macro frame coverage utilities
- `objective.py`
  - weighted objective with recall/coverage floors and warnings
- `config.py`
  - trial config merge/write helpers

## Outputs

Under `<out>/phase_cell_seg/`:

- `study.sqlite3`
- `trials.csv`
- `trials/trial_*/trial_metrics.json`
- `best_params.json`
- `best_trial_summary.json`

Also mirrored at `<out>/` for convenience:

- `best_params.json`
- `best_trial_summary.json`

## Related SLURM Scripts

- `scripts/slurm_cell_segmentation_sweep.sh`
  - primary batch wrapper for this sweep.
- `scripts/slurm_run_sweep_winner_inference_lomo.sh`
  - consumes winner outputs and runs full inference/LOMO evaluation flow.

Examples:

```bash
sbatch scripts/slurm_cell_segmentation_sweep.sh
sbatch scripts/slurm_run_sweep_winner_inference_lomo.sh delta_1
```

## Typical Usage Pattern

1. Produce bud winner configs (from bud sweep).
2. Run this sweep with frozen bud anchor.
3. Re-run inference + LOMO with selected winners.
