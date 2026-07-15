# Mother-assignment phase SLURM scripts

Self-contained SLURM entry points for mother-assignment **Phase 1** (research inference) and **Phase 2** (model training). Run settings are read from pipeline YAML configs; submit-time environment variables only override when needed.

## Scripts

| Script | Phase | Purpose |
|--------|-------|---------|
| [`phase1_research_inference.sh`](phase1_research_inference.sh) | 1 | Score mother assignment; biological + error metrics |
| [`phase2_train_models.sh`](phase2_train_models.sh) | 2 | Train LOMO bundles for all model families |
| [`e2e_single_movie.sh`](e2e_single_movie.sh) | E2E | Single movie: TArrow → budseg → inference + metrics |
| [`_common.sh`](_common.sh) | — | Load YAML settings, resolve paths, write job manifest |

Configuration loader: [`phase_slurm_config.py`](../../pipeline/experiments/crop_detail_threshold/phase_slurm_config.py)  
Input preparation: [`phase_slurm_prepare.py`](../../pipeline/experiments/crop_detail_threshold/phase_slurm_prepare.py)  
E2E orchestration: [`e2e_single_movie/run.py`](../../pipeline/experiments/e2e_single_movie/run.py)

## E2E single movie (`e2e_single_movie.sh`)

Configs: `pipeline_config_e2e_base.yaml` + `pipeline_config_e2e_mov1.yaml` (override with `E2E_BASE_CONFIG` / `E2E_MOVIE_CONFIG`).

| Phase | Description |
|-------|-------------|
| 1 | **TArrow** — train when `tarrow.train: true`, else load from `tarrow.experiment_dir` |
| 2 | **Budseg** — steps 0–5 with Python edge preprocessing + fixed TAP params + `crop_otsu` |
| 3 | **Research inference** — `pseudo_extra_trees_q50` unless `model_bundle_path` set |
| 4 | **Metrics / validation** when manual ROI files exist |

Set `tarrow.train: true` in `pipeline_config_e2e_base.yaml` (or movie YAML) to train TArrow on a fresh movie. TAP σ / percentile are **not** re-swept.

```bash
SMOKE_TEST=1 sbatch slurm/mother_assignment_phases/e2e_single_movie.sh   # input/output verification only
sbatch slurm/mother_assignment_phases/e2e_single_movie.sh                # full run
```

Outputs under `/scratch/$USER/runtime_data/yeast/experiments/e2e_single_movie/mov1_<JOBID>/`.

## Configuration sources

### Base YAML — `configs/pipeline_config_delta_1_base.yaml`

| Section / field | Used for |
|-----------------|----------|
| `mother_assignment.movies` | *(discovered)* all `pipeline_config_delta_1_mov*.yaml` stems |
| `mother_assignment.training_scheme` | Phase 2 scheme (**default: `lomo`**) |
| `mother_assignment.models` | Phase 2 model groups (**default: `all`**) |
| `mother_assignment.inference_model` | Phase 1 ranker (**default: `pseudo_extra_trees_q50`**) |
| `mother_assignment.feature_set` | Raw interpretable columns for pairwise models (**default: `ee_teacher_curated6`**) |
| `mother_assignment.normalized_feature_set` | Train-fold RobustScaler policy for ExtraTrees/pseudo/hybrid (**default: `ee_teacher_curated6_normalized`**) |
| `mother_assignment.tap_crop_run_root` | Existing crop-detail run (skips rebuild) |
| `mother_assignment.tap_train_movie` | Build fresh crop run when `tap_crop_run_root` is null |
| `bud_extraction.tap_residual_detail_crop_threshold_mode` | Crop-detail approach (**default: `crop_otsu`**) |
| `tarrow.experiment_dir` | TArrow / TAP baseline experiment |
| `seed` | Training + inference seed |

### Per-movie YAML — `configs/pipeline_config_delta_1_movN.yaml`

| Field | Role |
|-------|------|
| `input_data` | Raw fluorescence stack (TAP + bud branch) |
| `segmentation_preprocess` | Phase 0: builds `movN_edge_2.tif` when `enabled: true` (production default) |
| `input_data_segmentation` | Optional override when phase 0 disabled; else generated under `preprocessed/` |
| `lineage.mother_image_movie` | Mother-cue image; defaults to phase 0 output when omitted |

## Defaults (verified)

```bash
python -m pipeline.experiments.crop_detail_threshold.phase_slurm_prepare --phase verify
```

Expected:

- **Movies:** mov1–mov6 (all per-movie configs)
- **Crop approach:** `crop_otsu` (from `bud_extraction.tap_residual_detail_crop_threshold_mode`)
- **Training:** `lomo` scheme, `all` model groups
- **Inference:** `pseudo_extra_trees_q50` (self-supervised pseudo-label ExtraTrees Q50 hard)

## Minimal submit

With defaults in the base YAML (including `tap_crop_run_root`):

```bash
sbatch slurm/mother_assignment_phases/phase2_train_models.sh
sbatch slurm/mother_assignment_phases/phase1_research_inference.sh
```

## Optional submit-time overrides

| Variable | Overrides |
|----------|-----------|
| `MOVIES` | Subset of movies (default: all mov* configs) |
| `TAP_MODEL_PATH` | `mother_assignment.tap_crop_run_root` |
| `TAP_TRAIN_MOVIE` | `mother_assignment.tap_train_movie` |
| `MOTHER_MODEL` | `mother_assignment.inference_model` |
| `MODELS` / `TRAINING_SCHEME` | Phase 2 YAML training settings |
| `BUNDLE_ROOT` / `PHASE2_OUT_ROOT` | Phase 1 trained bundles |
| `CONFIG_DIR` / `DELTA_PATTERN` | Config file set |
| `OUT_ROOT`, `OVERWRITE`, `SMOKE_TEST` | Output / run mode |

## Outputs

**Phase 1:** `REPORT.md`, `biological_metrics/`, `validation_metrics/`, `run_manifest.json`  
**Phase 2:** `REPORT.md`, `bundles/`, `tables_tex/`, `validation/`

Job manifest: `/scratch/$USER/runtime_data/yeast/mother_assignment_phases/job_<JOBID>/inputs.json`

## Chain Phase 2 → Phase 1

```bash
export PHASE2_OUT_ROOT=/scratch/$USER/runtime_data/yeast/mother_assignment_phases/phase2_models_<JOBID>
export BUNDLE_ROOT="$PHASE2_OUT_ROOT"
sbatch slurm/mother_assignment_phases/phase1_research_inference.sh
```
