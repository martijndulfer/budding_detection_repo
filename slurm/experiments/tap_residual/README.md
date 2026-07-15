# TAP residual experiments

TAP residual bud extraction sweeps and filter comparisons.

| Script | Description |
|--------|-------------|
| `sweep.sh` | v1 σ/threshold grid + TrackPy + postfilter |
| `sweep_v2.sh` | v2 ImageJ-aligned threshold grid |
| `refine_v1.sh` | Threshold refine on finished v1 sweep |
| `rescore.sh` | Rescore trials with bud-annotation metrics |
| `trackpy_v2_joint_recall.sh` | Submit TrackPy sweeps for v2 joint |
| `tap_v2_joint_trackpy_lomo_tests.sh` | v2 winner → LOMO + bundle inference |
| `run_tap_residual_seeded_detail_sweep.sh` | Legacy pre-track seeded-detail grid |
| `run_tap_residual_tophat_overlay.sh` | TAP residual + top-hat (step 3+5 only) |
| `run_tap_residual_tophat_vs_crop_detail.sh` | Top-hat vs crop-detail comparison |

**Examples:**
```bash
sbatch slurm/experiments/tap_residual/sweep_v2.sh
sbatch slurm/experiments/tap_residual/run_tap_residual_tophat_overlay.sh
```

See also [`docs/tap_residual_seeded_detail_experiment.md`](../../docs/tap_residual_seeded_detail_experiment.md).
