# Mother-assignment inference jobs

Re-score or validate **without** retraining rankers (uses existing step 6 outputs
or pretrained bundles).

| Script | Description |
|--------|-------------|
| `run_step8_validation.sh` | Re-run step 8 validation only (mov1–6) |

Crop-detail lineage inference lives in
[`../../experiments/crop_detail/run_crop_detail_lineage_infer.sh`](../../experiments/crop_detail/run_crop_detail_lineage_infer.sh).

```bash
sbatch slurm/mother_assignment/inference/run_step8_validation.sh delta_1
```
