# Production mother-assignment SLURM (main pipeline only)

Thin wrappers around the production pipeline for thesis-aligned mother-ranker
training and steps 6–8 inference. Settings come from
`configs/pipeline_config_delta_1_base.yaml` (`mother_assignment` section), which
is merged into `lineage` at config load time.

## Scripts

| Script | Purpose |
|--------|---------|
| [`train_mother_bundles.sh`](train_mother_bundles.sh) | Train pseudo/supervised/LOMO bundles; publish to `{experiment_dir}/{model_id}/` |
| [`infer_steps6_8.sh`](infer_steps6_8.sh) | Run `main_lineage_assignment` (steps 6–8) for mov1–mov6 |
| [`compare_edge_preprocess_mov1.sh`](compare_edge_preprocess_mov1.sh) | A/B ImageJ vs Python `edge_2` on mov1 (steps 1–8 + comparison report) |
| [`_common.sh`](_common.sh) | Shared env + config verification |

## Defaults

From `configs/pipeline_config_delta_1_base.yaml`:

- **Inference model:** `pseudo_extra_trees_q50_ee6`
- **Feature set:** `ee_teacher_curated6` / `ee_teacher_curated6_normalized`
- **Training regime:** `pseudo` (self-supervised pseudo-label ExtraTrees)
- **Post-track bud detail:** `crop_otsu` (production); thesis LOMO grid uses
  `crop_percentile` via `thesis_results_suite.yaml` / `experiment_30039765`
- **ExtraTrees weighting:** event-balanced `sample_weight` (not sklearn `class_weight`)

## Quick start

```bash
# 1. Train production bundle (pseudo, ee6) and publish to tarrow.experiment_dir
sbatch slurm/pipeline/mother_assignment/train_mother_bundles.sh

# 2. Run inference + Step 7 figures (requires steps 1–5 outputs)
sbatch slurm/pipeline/mother_assignment/infer_steps6_8.sh
```

### Supervised training (optional)

```bash
TRAINING_REGIME=supervised TRAIN_MODEL=pairwise_logreg \
  sbatch slurm/pipeline/mother_assignment/train_mother_bundles.sh
```

### LOMO folds + production bundle

```bash
TRAINING_REGIME=lomo sbatch slurm/pipeline/mother_assignment/train_mother_bundles.sh
```

## Step 7 outputs (per movie)

Under `eval_<movie>/visualizations/`:

- `representative_15_cell_raster_pred_only.png` — predicted budding timeline (no GT)
- `predictions_by_confidence_bin.png` — events grouped by margin/confidence
- `mother_assignment_metrics/` — bud/cell pipeline metrics + margin summary

## CLI (without SLURM)

```bash
python -m pipeline.main_mother_assignment_train \
  --config configs/pipeline_config_delta_1_base.yaml \
  --out-root /scratch/$USER/runtime_data/yeast/mother_assignment_train/test

python -m pipeline.main_lineage_assignment \
  --config configs/pipeline_config_delta_1_mov1.yaml
```

### Edge preprocessing A/B (mov1)

Configs: `configs/edge_preprocess_ab/mov1_{imagej,python}.yaml`

```bash
# Full A/B on SLURM (GPU; ~hours depending on Cellpose)
sbatch slurm/pipeline/mother_assignment/compare_edge_preprocess_mov1.sh

# Compare existing eval dirs only
python scripts/compare_edge_preprocess_outcomes.py \
  --imagej-experiment /scratch/$USER/runtime_data/yeast/experiments/edge_preprocess_ab_imagej_mov1 \
  --python-experiment /scratch/$USER/runtime_data/yeast/experiments/edge_preprocess_ab_python_mov1 \
  --movie mov1 \
  --output-dir /scratch/$USER/runtime_data/yeast/edge_preprocess_ab_mov1_report
```

## Related

- Full pipeline inference: [`../inference/`](../inference/README.md)
- Thesis results suite (multi-crop evaluation): [`../../thesis_results/`](../../thesis_results/README.md)
- Legacy phase scripts: [`../../mother_assignment_phases/`](../../mother_assignment_phases/README.md)
