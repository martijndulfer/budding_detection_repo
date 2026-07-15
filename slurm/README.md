# SLURM job scripts

All batch entrypoints live under `slurm/`, grouped by purpose. Submit from the
repository root unless a script header says otherwise.

```bash
cd /path/to/budding_detection
sbatch slurm/pipeline/inference/run_all_per_movie.sh delta_1
```

Logs default to `/scratch/$USER/runtime_data/yeast/slurm_logs/%x_%j.log`.

**Backward compatibility:** thin wrappers in `scripts/slurm_*.sh` forward to the
new paths (deprecated — prefer `slurm/...` paths in new work).

## Layout

| Folder | Purpose |
|--------|---------|
| [`pipeline/inference/`](pipeline/inference/README.md) | Production **inference-only** runs (steps 1–8, `mode: inference`) |
| [`pipeline/training/`](pipeline/training/README.md) | Production **training / full** pipeline (`pipeline.main`) |
| [`pipeline/mother_assignment/`](pipeline/mother_assignment/README.md) | **Mother-ranker train + steps 6–8 infer** (`main_mother_assignment_train`, `main_lineage_assignment`) |
| [`pipeline/end_to_end/`](pipeline/end_to_end/README.md) | Multi-phase workflows (bud/seg → LOMO, sweep winners → infer+LOMO) |
| [`experiments/crop_detail/`](experiments/crop_detail/README.md) | Post-track crop-detail threshold experiments |
| [`experiments/tap_residual/`](experiments/tap_residual/README.md) | TAP residual sweeps, top-hat, seeded detail |
| [`experiments/bud_detection/`](experiments/bud_detection/README.md) | Bud-detection optimization sweeps |
| [`experiments/cell_segmentation/`](experiments/cell_segmentation/README.md) | Cellpose segmentation sweeps |
| [`mother_assignment/inference/`](mother_assignment/inference/README.md) | Step 8 / validation on existing lineage outputs |
| [`mother_assignment/training/`](mother_assignment/training/README.md) | LOMO training, feature search, thesis suites |
| [`thesis_results/`](thesis_results/README.md) | Final thesis results suite (crop × track, held-out inference, scratch experiment dir) |
| [`neural_sector/`](neural_sector/README.md) | Neural-sector mother ranker smoke + LOMO |
| [`visuals/`](visuals/README.md) | Thesis QC galleries and feature visualizations |

## Quick start

**Inference all movies (pretrained bundle, no retraining):**
```bash
sbatch slurm/pipeline/inference/run_all_per_movie.sh delta_1
```

**Full training pipeline (single config via job name):**
```bash
sbatch --job-name=delta_1 slurm/pipeline/training/full_training.sh
```

**End-to-end bud/seg + LOMO split evaluation:**
```bash
sbatch slurm/pipeline/end_to_end/budseg_then_lomo_splits.sh delta_1
```

## Environment

- Virtualenv: `/scratch/$USER/venv/budding_detection`
- Override repo root: `BUDDING_DETECTION_ROOT=/path/to/repo`
- Shared helpers: [`_common.sh`](_common.sh) (`slurm_resolve_repo_root`, `slurm_path`)
