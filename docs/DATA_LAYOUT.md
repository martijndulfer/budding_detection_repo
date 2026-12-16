# Data layout for reproduction

## Movies

Place six time-lapse TIFF stacks at:

```
$BUDDING_DATA_ROOT/mov1.tif
$BUDDING_DATA_ROOT/mov2.tif
…
$BUDDING_DATA_ROOT/mov6.tif
```

These are the same raw inputs used in the thesis (`delta_1` mov1–6).

## Manual annotations

Create or edit annotations in Fiji/ImageJ using the macros in `scripts/imagej/` (see `scripts/imagej/README.md` for the five-step workflow).

For a full reconstruction of that workflow and an assessment of a unified annotation app, see `docs/manual_annotation_current_workflow.md` and `docs/manual_annotation_app_assessment.md`.

Per-movie folders under the validation root (defaults to the same directory as movies):

```
$BUDDING_VALIDATION_DATA_ROOT/
  mov_1/
    early_manual_buds.csv
    bud_mother_rois_propagated_long.csv
  mov_2/
    …
  mov_6/
    …
```

### `early_manual_buds.csv`

Manual budding events used for validation and recall metrics. Legacy alias: `manual_bud_events.csv`.

### `bud_mother_rois_propagated_long.csv`

Propagated ROI-based mother labels (one row per candidate). Legacy alias: `anchored_mother_roi_long.csv`.

### Optional

- `manual_bud_like_exclusions.csv` — exclude bud-like false positives from evaluation.

## TArrow model

If `$TARROW_MODEL_EXPERIMENT_DIR/model_state.pt` already exists, it is reused.

Otherwise the E2E bootstrap job **trains TArrow automatically on mov1** (thesis default: `delta_1` on `mov1.tif`) using hyperparameters from `configs/pipeline_config_repro_base.yaml`:

- train split: frames 10–100%
- validation split: frames 0–10%
- 200 epochs, batch size 152, UNet backbone (see `TArrowConfig` in the pipeline)

To skip auto-training (fail if missing): set `SKIP_TARROW_TRAIN=1` and provide a checkpoint.

To retrain: remove `$TARROW_MODEL_EXPERIMENT_DIR` or run `python scripts/ensure_tarrow_model.py --force`.

## What the pipeline generates

From movies alone (steps 1–5):

- Python edge-preprocessed stacks
- Cellpose segmentation + cell tracks
- TAP bud features, bud tracks, budding annotations

From annotations + generated features (thesis suite):

- Candidate tables per crop-detail condition
- LOMO / combinatorial holdout training
- Metrics JSON + figure inputs under `thesis_results/experiment_<id>/suite/`

## Fixture smoke data

`fixtures/smoke/` contains minimal placeholders for offline validation (`bin/smoke_test.sh`). It is **not** sufficient for full metric reproduction.
