# Bud Detection Sweep

Phased Optuna sweep framework for bud detection quality (steps tied to feature preprocessing + bud event annotation/tracking).

## Goal

Tune bud-detection behavior across movies while balancing:

- recall of manual budding events
- precision / false-positive control
- robustness guardrails (per-movie collapse, event-count inflation)

## Main Entrypoint

- `python -m pipeline.experiments.bud_detection_sweep.run_sweep`

Key arguments:

- `--phase`: one of `rescue`, `joint`, `trackpy`, `trackpy_mo`, `postfilter`, `baseline`
- `--experiment-dir`: root containing movie eval outputs
- `--movie-config-dir`: per-movie pipeline YAML folder
- `--out`: sweep output root

Example (single phase):

```bash
python -m pipeline.experiments.bud_detection_sweep.run_sweep \
  --base-config configs/pipeline_config_delta_1_base.yaml \
  --experiment-dir /scratch/$USER/runtime_data/yeast/experiments/delta_1_27206857 \
  --movie-config-dir configs \
  --movies mov1 mov2 mov3 mov4 mov5 mov6 \
  --phase trackpy_mo \
  --n-trials 40 \
  --out /scratch/$USER/runtime_data/yeast/bud_detection_sweep/mov16_v1
```

## Phase Semantics

- `rescue`
  - tunes multistage rescue/linking around fixed Stage-1 anchors
- `joint`
  - tunes Stage-1 and (optionally) rescue together; can seed/freeze rescue
- `trackpy` / `trackpy_mo`
  - tunes annotation/tracking parameters (trackpy-like stage)
  - `trackpy_mo` is multi-objective (recall + precision Pareto)
- `postfilter`
  - post-annotation filtering only (cheap eval from cached `annotations/regions.csv`)
- `baseline`
  - evaluate one fixed config (no sampling)

## Important Modules

- `run_sweep.py`
  - orchestrates study creation, objective execution, dry-run/smoke behavior
  - writes `trials.csv` and best artifacts
- `evaluate_trial.py`
  - runs one trial across movies and emits compact metrics
- `trial_params.py`
  - defines search spaces for each phase
- `objective.py`
  - computes scalar objective with warnings/penalties
- `summarize_sweep.py`
  - best-trial selection and artifact export
- `postfilter.py`
  - postfilter-only suggestion/evaluation
- `apply_winner.py`
  - operational utilities:
    - build winner-overlaid movie configs
    - invalidate stale eval outputs
    - apply postfilter to existing eval dirs

## Outputs

Per phase (under `<out>/phase_<phase>/`):

- `trials.csv`
- `trials/trial_*/trial_metrics.json`
- `study.sqlite3`
- best artifacts (`best_params.json`, `best_config.json`, `best_metrics.json`)
- for multi-objective: Pareto + role-based best directories (`best_recall`, `best_precision`, `best_joint`)

## Related SLURM Script

- `scripts/slurm_bud_detection_sweep.sh`
  - production wrapper for phased execution and chaining between phases.

Example:

```bash
sbatch scripts/slurm_bud_detection_sweep.sh
```

## Common Operational Flow

1. Run `trackpy_mo` (or full phased sweep) to get winner JSONs.
2. Use `apply_winner.py build-configs` to overlay winner sections onto movie YAMLs.
3. Use `apply_winner.py apply-postfilter` on target eval dirs.
4. Run downstream inference / LOMO scripts.
