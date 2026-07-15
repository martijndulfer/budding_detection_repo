# Thesis results suite

Final thesis-grade aggregation aligned with the **main pipeline** (Steps 6–8
training/inference validation) plus thesis extensions (track metrics, budding
intervals, combinatorial held-out bundles).

**Canonical archived run:** `experiment_30039765` on scratch  
(`/scratch/$USER/runtime_data/yeast/thesis_results/experiment_30039765`).

**Headline thesis condition (Results chapter):**

| Setting | Value |
|---------|--------|
| Crop detail | `crop_percentile` |
| Tracks | `merged` |
| Shortlist | `fair_adult_disk_pm1` |
| Daughter inference | `shortlist_colocalization` |
| Deployed ranker | `pseudo_extra_trees_q50` |
| Best validated LOMO | `pseudo_extra_trees_q75` |

Production bud pipeline (`delta_1_python_edge`) defaults to post-track **`crop_otsu`**
(`configs/pipeline_config_delta_1_base.yaml`). The suite evaluates three crop-detail
trees from `run_29497240`; headline mother-assignment numbers use **`crop_percentile`**.

## Scope (6 conditions)

| | `tracks_unmerged` | `tracks_merged` |
|---|---|---|
| **baseline** | Fragmented cell tracks | Stitched `likely_same_cell_split` + `ambiguous_handoff` |
| **crop_otsu** | Otsu crop detail, unmerged | Otsu crop detail, merged tracks |
| **crop_percentile** | Percentile crop detail, unmerged | Percentile crop detail, merged tracks |

Data roots: `run_29497240/{baseline,crop_otsu,crop_percentile}/` (same tree as `crop_run_root`).

Merged-track candidates are built on first run into `features_merged/` when missing.

## Metrics per model family

**Main pipeline (training + held-out inference)**

- Top-1/2/3 accuracy (labelled events), per-movie + pooled
- Candidate recall (geometric + anchor shortlist when available)
- Bud recall / precision / F1 (Step-8 budding validation matcher)
- End-to-end recall: `bud_recall × candidate_recall × top-k`
- Single- vs multi-candidate breakdown
- `pipeline_metrics_summary.json` — Step-8-aligned training/inference table

**Thesis extensions**

- Hungarian mother–bud timeline matching (precision/recall/F1)
- Inter-budding interval distributions (`begin_begin`, summary JSON)
- Per-cell track metrics (`cell_track_metrics.csv`)
- Confidence margin stats

**Cross-model (condition level)**

- `metrics/per_model_results.csv`, `per_model_per_movie_results.csv`
- `metrics/bud_recall.csv` (shared budding detection, condition-level)
- Suite-wide `per_model_results_all_conditions.csv`

## Model families

Default suite (`thesis_results_suite.yaml`) trains and evaluates:

- **label_free**: equal-energy teacher
- **supervised**: pairwise logistic regression and ExtraTrees (manual labels, LOMO)
- **pseudo**: ExtraTrees Q50 / Q75 / Q90 (equal-energy pseudo-labels)
- **hybrid**: ExtraTrees Q75 — manual rows weight **1.0**, Q75 pseudo rows weight **0.5**
  (`hybrid_extra_trees_q75_w05`)

### ExtraTrees row weighting

All ExtraTrees families (supervised, pseudo, hybrid) train with **event-balanced
`sample_weight`** so each budding event contributes equally regardless of shortlist
size (`event_balanced_weights` in `mother_assignment.models.feature_normalization`).

They do **not** use sklearn `class_weight='balanced'`. The `model.class_weight`
key in YAML applies to **pairwise logistic / logreg / SVM** paths only.

Pseudo-labelled rows additionally use margin-scaled weights in **[0.25, 1.0]** from
the equal-energy teacher. Hybrid rows multiply event balance by manual=1.0 or
pseudo=0.5.

All trained families use train-fold `ee_teacher_curated6_normalized` when
`thesis_results_suite.yaml` is used (see per-family `feature_set` /
`normalized_feature_set` in that file). Legacy thesis13 runs use
`thesis_final_13_normalized`.

## Feature policy

Per-family columns are declared in `thesis_results_suite.yaml` under `models:`:

| Family kind | `feature_set` (teacher / raw) | `normalized_feature_set` (student) |
|-------------|------------------------------|-------------------------------------|
| `label_free` | `ee_teacher_curated6` | (not used for scoring) |
| `supervised` | `ee_teacher_curated6` | `ee_teacher_curated6_normalized` |
| `pseudo` / `hybrid` | `ee_teacher_curated6` | `ee_teacher_curated6_normalized` |

Train-fold **RobustScaler** is fit on train-movie rows only for each LOMO split.
Bundle metadata and `metrics/feature_set_audit.csv` verify column counts match
the YAML policy.

**Main pipeline:** `configs/pipeline_config_delta_1_base.yaml` →
`mother_assignment.feature_set` / `normalized_feature_set` feed Phase 2 training
(`slurm/mother_assignment_phases/phase2_train_models.sh`) and production bundle
training (`slurm/pipeline/mother_assignment/train_mother_bundles.sh` via
`train_model: pseudo_extra_trees_q50_ee6`).

**Standalone LOMO scripts** (`run_pseudo_label_lomo.py`, `run_hybrid_pseudo_label_lomo.py`)
accept `--teacher-feature-set` and `--extra-trees-feature-set` (defaults remain
thesis13 for backward compatibility).

See `suite/feature_set_audit_all_conditions.csv` after each run.

## Design

- **Features**: consumed from existing `interpretable_candidates.csv` (or
  `candidates_labelled.csv`); optional rebuild with segmentation/TAP symlinks.
- **Models**: `mother_assignment.models.*` training and ranking only.
- **Inference**: strict held-out bundles only (no same-movie leakage).

## Local run

```bash
export PYTHONPATH=pipeline/lineages:$PYTHONPATH
export OUT=/scratch/$USER/runtime_data/yeast/thesis_results/experiment_30039765

python scripts/run_thesis_results_suite.py \
  --config pipeline/lineages/mother_assignment/thesis_results/thesis_results_suite.yaml \
  --out "$OUT/suite" \
  --experiment-root "$OUT" \
  --dry-run

# Smoke test (subset of splits, headline condition)
python -m mother_assignment.thesis_results.cli \
  --config pipeline/lineages/mother_assignment/thesis_results/thesis_results_suite.yaml \
  --out "$OUT/suite" \
  --experiment-root "$OUT" \
  --max-combinations 2 \
  --only-crop-detail crop_percentile \
  --only-track-version merged
```

## SLURM

See [`slurm/thesis_results/README.md`](../../../slurm/thesis_results/README.md).

## Symlinks

When `build_candidates_if_missing: true`, existing **cell segmentation** and **TAP
feature extraction** trees are symlinked from `production_experiment_dir` rather
than recomputed. Controlled by `symlink_segmentation` and `symlink_tap_features`.
