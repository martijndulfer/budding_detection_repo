# Thesis experiments: mother-assignment validation matrix

This package runs the thesis-grade validation suite for interpretable mother assignment.

It keeps responsibilities separated:

- `mother_assignment.features.*`: candidate-feature table generation.
- `mother_assignment.models.*`: training/ranking/evaluation.
- `mother_assignment.experiments.*`: stage orchestration and statistical summaries.

## When to use this

Use this matrix when you need formal answers about:

- cross-movie generalization (LOMO),
- model-family comparisons (pairwise/logreg/svm),
- feature-set robustness (`stable_features_v3` vs alternatives),
- end-to-end held-out behavior without label leakage,
- statistical confidence/significance of observed gains.

For day-to-day production runs, use the main pipeline entrypoints instead.

## Main entrypoint

```bash
python -m mother_assignment.experiments.run_matrix \
  --matrix mother_assignment/experiments/stable_v3_validation_matrix.yaml \
  --stage all
```

Useful variants:

```bash
# single stage
python -m mother_assignment.experiments.run_matrix \
  --matrix mother_assignment/experiments/stable_v3_validation_matrix.yaml \
  --stage 01_lomo

# dry run (plan only)
python -m mother_assignment.experiments.run_matrix \
  --matrix mother_assignment/experiments/stable_v3_validation_matrix.yaml \
  --stage all \
  --dry-run

# reuse existing artifacts where supported
python -m mother_assignment.experiments.run_matrix \
  --matrix mother_assignment/experiments/stable_v3_validation_matrix.yaml \
  --stage 03_end_to_end \
  --reuse
```

## Stage guide (what each stage answers)

### `01_lomo`

Runs model/feature/filter combinations via `mother_assignment.models.train`.

Answers:

- Which model+feature set generalizes best movie-to-movie?
- Are improvements consistent across held-out movies?

### `02_combinatorial_holdout`

Runs `scripts/lineage_experiments/analyze_heldout_movie_combinations.py`.

Answers:

- How sensitive are results to specific train/held-out movie subsets?
- Do conclusions hold for k-heldout (k=1..5)?

### `03_end_to_end`

Runs `scripts/lineage_experiments/end_to_end_train_infer_eval.py`.

Answers:

- Does the full train->infer->evaluate path remain valid on held-out movies?
- Are hidden labels only joined post-inference (no leakage)?

### `05_candidate_sparsity`

Focused robustness checks for final model/feature set under candidate constraints.

Answers:

- How accuracy changes when candidate sets are sparse/dense.
- Whether final selection is robust to shortlist behavior.

### `07_statistical_tests`

Post-hoc inference on existing prediction tables.

Answers:

- What are CI bounds on top-k metrics?
- Are pairwise model differences statistically significant?

Implemented tests include bootstrap CIs, paired bootstrap deltas, McNemar, and permutation tests.

### `08_error_audit`

Collects top-1 failure events from end-to-end outputs.

Answers:

- Which event types dominate residual errors?
- Where model/candidate pipeline should be improved next.

## Inputs

- Matrix YAML: `pipeline/lineages/mother_assignment/experiments/stable_v3_validation_matrix.yaml`.
- Base config JSON referenced by matrix (for raw movie paths/features config).
- Candidate table (`candidates_v3`) and associated eval artifacts.

## Expected outputs

Typical root:

```text
results/thesis_experiments/stable_v3_validation/
```

Typical layout:

```text
01_lomo/
02_combinatorial_holdout/
03_end_to_end/
05_candidate_sparsity/
07_statistical_tests/
08_error_audit/
collected_model_summaries.csv
validation_config_resolved.json
```

You should expect:

- per-stage CSV/JSON summaries,
- scored prediction tables for downstream analysis,
- significance/CI reports for thesis claims,
- consolidated model-summary tables.

## How this relates to SLURM scripts

- Full thesis orchestration on cluster:
  - `scripts/slurm_run_thesis_experiments_both_models.sh`
- Combined bud/seg refresh + LOMO thesis flow:
  - `scripts/slurm_run_budseg_then_lomo_splits.sh`

See:

- `scripts/README.md` for SLURM usage.
- `scripts/results_questions_map.md` for question-to-artifact mapping.

## Notes on planned extensions

The matrix already includes temporal sweep placeholders (`early_window_frames`, `motion_future_frames`, `neck_window_post_frames`). These are intentionally not auto-mutated yet by the runner until feature-extractor knobs are fully stabilized.
