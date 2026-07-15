# Visualization / QC SLURM jobs

Offline rendering — no pipeline re-run required beyond feature table build.

| Script | Description |
|--------|-------------|
| `build_feature_qc_gallery.sh` | Motion/neck/deformation QC gallery |
| `build_stable_v3_visuals_mov1.sh` | Full stable_v3 thesis panels (mov1) |
| `build_stable_v3_focused_visuals_mov1.sh` | Focused thesis_final_13 panels (mov1) |
| `build_event_feature_movies_mov1.sh` | Per-event feature MP4 clips (mov1) |

```bash
sbatch slurm/visuals/build_feature_qc_gallery.sh
sbatch slurm/visuals/build_stable_v3_visuals_mov1.sh
```

Batch submit both stable_v3 visual jobs: `scripts/submit_all_stable_v3_visual_jobs.sh`
