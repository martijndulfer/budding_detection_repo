# Feature-set choice (label-free vs manual validation)

Experiments asking whether **per-feature top-1/top-2 margins** can replace
manual labels when choosing the mother-assignment feature set, and whether
`ee_teacher_curated6` generalizes across movie subsets.

## Questions addressed

1. Do large within-event margins (label-free) correlate with manual top-1 accuracy?
2. Does picking features by margin translate to equal-energy (EE) ranking quality?
3. Does that translate to pseudo-label ExtraTrees (ET Q50 / Q75 LOMO)?
4. Can ee6 be recovered from greedy EE on only two movies, and does it hold on the other four?

Manual labels are used **only** in validation columns (accuracy, GT-favoured fraction).
Label-free selectors never read `is_manual_mother`.

## Run

From repo root (with `pipeline/lineages` on `PYTHONPATH` or via `-m`):

```bash
python3.11 -m mother_assignment.experiments.feature_set_choice \
  --out-dir figures/mother_assignment_feature_families/generated/feature_set_choice
```

Quick run without 15×2-movie subset loops:

```bash
python3.11 -m mother_assignment.experiments.feature_set_choice --skip-movie-subsets
```

## Outputs

| File | Content |
|------|---------|
| `per_feature_margin_vs_accuracy.csv` | Label-free margin stats + labelled validation per feature |
| `margin_accuracy_correlations.csv` | Spearman correlations (margin vs accuracy) |
| `feature_set_comparison.csv` | ee6 vs margin-top6 vs greedy EE (label-free / labelled) |
| `movie_subset_selection.csv` | Features chosen per 2-movie pair |
| `movie_subset_holdout_eval.csv` | EE / ET on 4 held-out movies |
| `movie_subset_feature_frequency.csv` | How often each feature is picked across pairs |
| `SUMMARY.md` | Thesis discussion bullets |

## Feature sets compared

- `ee_teacher_curated6` — current production set (manual validation)
- `margin_top6_relative` / `margin_top6_raw` — top-6 by label-free margin
- `greedy_ee_label_free_all` — greedy EE maximizing median margin (no labels)
- `greedy_ee_labelled_all` — greedy EE maximizing top-1 accuracy (leaky baseline)
- `greedy_ee_*_family_pool` — same, starting from one feature per family

## Data

Uses thesis built features (`experiment_30039765`, **`crop_percentile`/unmerged** for
standalone ee6 tables; headline LOMO uses **`crop_percentile`/merged**),
`fair_adult_disk_pm1` shortlist — same tables as `evaluate_margin_best_six.py`.
