# Pipeline training jobs

Full production pipeline runs that may train TArrow and/or mother-assignment bundles.

| Script | Description |
|--------|-------------|
| `full_training.sh` | Single config from `--job-name` → `configs/pipeline_config_<job_name>.yaml` |
| `run_all_movies.sh` | Sequential `pipeline.main` for mov1..mov6 configs |

**Examples:**
```bash
sbatch --job-name=delta_1 slurm/pipeline/training/full_training.sh
sbatch slurm/pipeline/training/run_all_movies.sh delta_1
sbatch slurm/pipeline/training/run_all_movies.sh delta_4_8 _edges_found
```
