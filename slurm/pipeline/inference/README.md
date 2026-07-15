# Pipeline inference jobs

Inference-only production runs. Does **not** retrain TArrow or mother-ranker bundles
unless artifacts are missing and the config allows fallback training.

| Script | Description |
|--------|-------------|
| `run_all_per_movie.sh` | Steps 1–8 for mov1..mov6 with `mode: inference` |
| `run_all_per_movie_cpu.sh` | CPU wrapper (no GPU Slurm request) delegating to above |
| `run_steps6_8_mov1.sh` | Lineage + validation only for mov1 |
| `test_steps6_8_inference.sh` | Smoke test: fresh candidates + steps 6–8 |
| `tap_v2_intersect_masks_infer.sh` | TAP v2 tracks + production mask intersection → steps 6–8 |

**Examples:**
```bash
sbatch slurm/pipeline/inference/run_all_per_movie.sh delta_1
MOVIE_PARALLEL_JOBS=3 sbatch --cpus-per-task=12 slurm/pipeline/inference/run_all_per_movie.sh delta_1
sbatch slurm/pipeline/inference/run_steps6_8_mov1.sh delta_1
```
