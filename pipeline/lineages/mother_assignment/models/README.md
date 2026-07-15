# `mother_assignment.models`

Trainable model infrastructure for interpretable mother-cell assignment.

This package is deliberately isolated from feature generation. It consumes an already-generated candidate-feature table, usually:

```text
interpretable_candidates.csv
```

and never loads:

```text
bud masks
cell masks
NPZ files
TIFF images
segmentation outputs
raw movie data
```

That separation is intentional:

```text
mother_assignment.features
    raw masks/images/regions -> interpretable_candidates.csv

mother_assignment.models
    interpretable_candidates.csv -> trained ranker + predictions + metrics
```

---

## Files

```text
mother_assignment/models/
    __init__.py
    feature_sets.py
    data.py
    rankers.py
    evaluate.py
    train.py
    model_config.yaml
    README.md
```

### `feature_sets.py`

Defines named feature sets for training.

Important feature sets:

```text
full_v2
    contact_geometry + motion + mother_plausibility + image_neck

compact_v2
    contact_geometry + mother_plausibility + image_neck

contact_plausibility_v2
    contact_geometry + mother_plausibility

contact_motion_plausibility_v2
    contact_geometry + motion + mother_plausibility

no_motion_v2
    contact_geometry + mother_plausibility + image_neck

no_image_neck_v2
    contact_geometry + motion + mother_plausibility
```

The module can import feature-family constants from `mother_assignment.features.interpretable_v2`, but it does not import any feature-extraction code or raw-data loading code.

---

### `data.py`

Handles model-side table operations:

```python
load_candidate_table(path)
validate_candidate_table(df, feature_cols=None)
labelled_events(df)
apply_candidate_filter(df, filter_name)
candidate_recall_stats(original, filtered)
clean_feature_matrix(df, feature_cols)
```

Candidate filters are post-hoc filters applied to candidate rows:

```text
none
top8
top4
top3
top4_area_plaus_ge_0.50
top4_area_plaus_ge_0.75
top4_age_norm_ge_0.25
top4_age_norm_ge_0.50
top4_not_too_young_penalty_le_0.50
top4_age_ge_0.25_area_plaus_ge_0.50
```

These filters operate on existing columns such as:

```text
candidate_generation_rank
candidate_area_plausibility
mother_age_norm
candidate_too_young_penalty
```

They do not regenerate candidates.

---

### `rankers.py`

Implements trainable candidate rankers.

Available models:

```text
logreg_classifier
linear_svm
pairwise_logreg
extra_trees              # NormalizedExtraTreesRanker
extra_trees_normalized   # alias for extra_trees
```

#### ExtraTrees row weighting

`NormalizedExtraTreesRanker` and thesis-suite `StandardExtraTreesRanker` set
`ExtraTreesClassifier(class_weight=None)` and fit with **`sample_weight` from
`event_balanced_weights(df)`** so each budding event contributes equally
regardless of shortlist size.

The `class_weight` field in `model_config.yaml` / suite YAML applies to
**logreg_classifier** and **linear_svm** only (pairwise logistic also sets
`class_weight=None`). Pseudo- and hybrid-training paths in the thesis suite add
margin-scaled or manual/pseudo hybrid multipliers on top of event balance.

#### `CandidateLogisticClassifier`

A row-wise logistic regression baseline.

Training target:

```text
is_manual_mother = 1 for the manual mother row
is_manual_mother = 0 for competitor rows
```

At inference, candidates are ranked by the model decision score.

#### `CandidateLinearSVM`

A row-wise LinearSVC baseline.

This reproduces the original LinearSVC-style experiments while keeping the code model-side.

#### `PairwiseLogisticRanker`

A ranking-oriented logistic model.

For every labelled event:

```text
manual mother m
competitor j
```

it creates:

```text
x_m - x_j -> 1
x_j - x_m -> 0
```

The model learns a linear utility such that:

```text
score(manual mother) > score(competitor)
```

At inference:

```text
score(candidate) = w · x_candidate + b
```

and candidates are ranked within the event.

This is the recommended next model because the real biological task is event-wise ranking, not independent row classification.

---

### `evaluate.py`

Contains event-wise evaluation utilities:

```python
score_and_rank(df, ranker, feature_cols)
summarize_ranked_predictions(...)
evaluate_lomo(...)
coefficient_summary(coefficients)
margin_calibration_table(predictions)
```

Metrics:

```text
top1_accuracy
top2_accuracy
top3_accuracy
mean_candidates_per_event
candidate_recall
strict_top1_estimate
```

`evaluate_lomo` performs leave-one-movie-out evaluation and optional inner leave-one-movie-out C tuning.

---

### `train.py`

CLI entry point.

Example:

```bash
python -m mother_assignment.models.train \
  --candidates results/thesis_experiments/interpretable_features_v2/interpretable_candidates.csv \
  --model pairwise_logreg \
  --feature-set full_v2 \
  --candidate-filter none \
  --out results/thesis_experiments/interpretable_ranker_v2
```

With the YAML config:

```bash
python -m mother_assignment.models.train \
  --candidates results/thesis_experiments/interpretable_features_v2/interpretable_candidates.csv \
  --config mother_assignment/models/model_config.yaml \
  --out results/thesis_experiments/interpretable_ranker_v2
```

Useful experiments:

```bash
# Current strongest style: full feature set
python -m mother_assignment.models.train \
  --candidates results/thesis_experiments/interpretable_features_v2/interpretable_candidates.csv \
  --model logreg_classifier \
  --feature-set full_v2 \
  --candidate-filter none \
  --out results/thesis_experiments/interpretable_ranker_v2/logreg_full_none

# Pairwise ranker
python -m mother_assignment.models.train \
  --candidates results/thesis_experiments/interpretable_features_v2/interpretable_candidates.csv \
  --model pairwise_logreg \
  --feature-set full_v2 \
  --candidate-filter none \
  --out results/thesis_experiments/interpretable_ranker_v2/pairwise_full_none

# Fast top-4 model
python -m mother_assignment.models.train \
  --candidates results/thesis_experiments/interpretable_features_v2/interpretable_candidates.csv \
  --model pairwise_logreg \
  --feature-set compact_v2 \
  --candidate-filter top4_area_plaus_ge_0.50 \
  --out results/thesis_experiments/interpretable_ranker_v2/pairwise_compact_top4_area
```

---

## Outputs

`train.py` writes:

```text
lomo_predictions.csv
lomo_summary.csv
coefficients_by_fold.csv
coefficient_summary.csv
margin_calibration.csv
candidate_recall.json
model_metadata.json
model_bundle.joblib
```

### `lomo_predictions.csv`

Candidate-level predictions with:

```text
model_score
pred_rank
test_movie
best_C
```

### `lomo_summary.csv`

Per-fold and overall evaluation.

Important columns:

```text
top1_accuracy
top2_accuracy
top3_accuracy
candidate_recall
strict_top1_estimate
```

### `coefficients_by_fold.csv`

Feature coefficients per leave-one-movie-out fold.

### `coefficient_summary.csv`

Mean/stability of coefficients across folds.

Useful for checking biological interpretability:

```text
positive expected:
    contact_support
    early_boundary_distance_min_norm
    birth_boundary_distance_norm
    birth_band_overlap
    early_band_overlap_mean
    neck_corridor_ease_max
    candidate_area_plausibility
    mother_age_norm

negative expected:
    relative_inward_motion_contradiction
    candidate_too_young_penalty
    line_of_sight_blocked_fraction
    neck_corridor_cost_mean
```

### `margin_calibration.csv`

Shows coverage and accuracy as a function of top1-top2 margin.

This supports an automatic/manual-review workflow:

```text
high margin -> automatic mother assignment
low margin  -> manual review
```

---

## Recommended workflow

### 1. Generate features once

```bash
python -m mother_assignment.features.interpretable_v2 \
  --config thesis_svm_feature_analysis_config.json \
  --out results/thesis_experiments/interpretable_features_v2
```

### 2. Train/evaluate model infrastructure

```bash
python -m mother_assignment.models.train \
  --candidates results/thesis_experiments/interpretable_features_v2/interpretable_candidates.csv \
  --model pairwise_logreg \
  --feature-set full_v2 \
  --candidate-filter none \
  --out results/thesis_experiments/interpretable_ranker_v2/pairwise_full_none
```

### 3. Compare to row-wise logistic regression

```bash
python -m mother_assignment.models.train \
  --candidates results/thesis_experiments/interpretable_features_v2/interpretable_candidates.csv \
  --model logreg_classifier \
  --feature-set full_v2 \
  --candidate-filter none \
  --out results/thesis_experiments/interpretable_ranker_v2/logreg_full_none
```

### 4. Test top-4 speed mode

```bash
python -m mother_assignment.models.train \
  --candidates results/thesis_experiments/interpretable_features_v2/interpretable_candidates.csv \
  --model pairwise_logreg \
  --feature-set compact_v2 \
  --candidate-filter top4_area_plaus_ge_0.50 \
  --out results/thesis_experiments/interpretable_ranker_v2/pairwise_compact_top4_area
```

---

## Notes

- Keep feature generation and model training separate.
- Freeze `interpretable_v2` feature definitions before comparing many model variants.
- Use `top4` or `top4_area_plaus_ge_0.50` for speed-sensitive experiments.
- Avoid hard age filtering as a default; track age can underestimate biological age.
- Treat motion as weak auxiliary evidence unless pairwise models show stable benefit.
- Inspect coefficient signs before making biological claims.
