# Bud-detection experiment jobs

| Script | Description |
|--------|-------------|
| `detection_sweep.sh` | Layered sweep: baseline → TrackPy MO → postfilter (mov1–6) |
| `extraction_overlay.sh` | Steps 3+5 overlay experiment on cached features |
| `optimize_preprocess_mov123.sh` | Hyperopt on mov1–3 bud preprocess params |

```bash
sbatch slurm/experiments/bud_detection/detection_sweep.sh
```

See [`pipeline/experiments/bud_detection_sweep/README.md`](../../pipeline/experiments/bud_detection_sweep/README.md).
