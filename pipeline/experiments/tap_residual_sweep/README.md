# TAP Residual Bright Threshold Sweep

Phased grid sweep for TAP residual bud extraction with precision tuning.

## Phases

| Phase | What it does |
|-------|----------------|
| `baseline` | Mask grid: 4 sigmas × 2 threshold modes → preprocess + TrackPy |
| `threshold` | Re-threshold cached blurred stacks only (no Gaussian re-blur) |
| `trackpy` | Re-link from anchor masks with varied `max_area_ratio`, `max_dist` |
| `postfilter` | Filter cached `regions.csv` with size/stability gates |
| `refine` | `threshold` + `trackpy` + `postfilter` on `--prior-sweep-dir` (no baseline) |
| `all` | Baseline, or refine when `--prior-sweep-dir` is set |

## Precision tooling

- **TP/FP labels**: `pipeline_event_labels.csv` per trial (`export_event_labels`)
- **Size analysis**: `size_distribution_summary.csv`, `size_distribution_histogram.csv`, `size_analysis.json`
- **Adaptive `min_mean_area`**: `min_mean_area_factor × TP_median_mean_area`
- **Winners**: `best_winners.json` with `recall_optimum`, `precision_optimum` (P≥0.88 target), `joint_optimum`

## Grids

**Baseline v2** (18 trials): σ ∈ {5.53, 5.78, 6.03} × `stack_percentile` top {0.05…0.10}%

**TrackPy** (8 trials): `max_area_ratio` 4/6/8/none × `max_dist` 7/9

**Postfilter** (18 trials): `min_mean_area_factor` 0/0.6/0.8 × `max_area_cv` 1.5/1.0/0.8 × `min_duration` 2/3

## Refine on finished v1 sweep (recommended after initial mask sweep)

```bash
# Reuses v1 best sigma=4.78 blur cache; sweeps threshold + trackpy + postfilter
sbatch slurm/experiments/tap_residual/refine_v1.sh
```

```bash
python -m pipeline.experiments.tap_residual_sweep.run_sweep \
  --phase refine \
  --prior-sweep-dir /scratch/$USER/runtime_data/yeast/tap_residual_sweep/v1 \
  --out /scratch/$USER/runtime_data/yeast/tap_residual_sweep/v1_refine
```

## Usage

```bash
# Full phased sweep
sbatch slurm/experiments/tap_residual/sweep.sh

# Masks only
PHASE=baseline sbatch slurm/experiments/tap_residual/sweep.sh

# Postfilter on existing best trial
PHASE=postfilter ANCHOR_TRIAL_DIR=/path/to/trial_002 sbatch slurm/experiments/tap_residual/sweep.sh
```

```bash
python -m pipeline.experiments.tap_residual_sweep.run_sweep \
  --out /scratch/$USER/tap_residual_sweep/v1 \
  --phase all
```

## Outputs

```
$OUT/
  sweep_summary.json
  trials_all_phases.csv
  best_winners.json
  phase_baseline/trial_*/mov*/budding_regions/, annotations/
  phase_baseline/trial_*/pipeline_event_labels.csv
  phase_trackpy/trackpy_*/
  phase_postfilter/postfilter_*/
  phase_postfilter/tp_size_reference.json
```
