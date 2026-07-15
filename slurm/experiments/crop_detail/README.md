# Crop-detail threshold experiments

Compare post-track local thresholding on production TAP + TrackPy baselines.
See `pipeline/experiments/crop_detail_threshold/`.

| Script | Description |
|--------|-------------|
| `run_crop_detail_threshold.sh` | Baseline + 4 approaches (percentile, otsu, sauvola, local_mean) |
| `run_crop_detail_lineage_infer.sh` | Steps 6–8 with pretrained bundle on experiment trees |
| `run_crop_detail_train_validate.sh` | Event-split train/val/test per approach |
| `run_crop_detail_lomo_stable_v3.sh` | LOMO with `stable_features_v3` |
| `run_crop_detail_lomo_thesis13.sh` | LOMO with `thesis_final_13` |
| `run_crop_detail_train_fraction.sh` | Varying train fraction sensitivity |
| `run_crop_detail_baseline_bundle.sh` | Train production-style bundle on crop baseline |
| `run_crop_detail_boundary_band.sh` | Boundary-band anchor experiment |
| `run_boundary_band_preflight.sh` | Preflight for boundary-band run |
| `feature_subset_search.sh` | Beam search for compact feature subsets |

**Example:**
```bash
sbatch slurm/experiments/crop_detail/run_crop_detail_threshold.sh
CROP_RUN_ROOT=/scratch/$USER/.../run_29497240 \
  sbatch slurm/experiments/crop_detail/run_crop_detail_lineage_infer.sh
```
