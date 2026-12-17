# Fiji annotation macros

Frame labels are **1-based** everywhere: first movie slice = frame 1. This matches
`bud_annotation.ijm`, `pipeline/regions.csv`, and `t_birth` in lineage features.

Workflow map and standalone-app assessment (ImageJ scripts unchanged):
`docs/manual_annotation_current_workflow.md`, `docs/manual_annotation_app_assessment.md`.

Optional Napari frontends (do not replace these macros):

- `manual_annotation/` — earlier review-style prototype
- `manual_annotation_v2/` — **manual-only** 4-stage GT workflow
  See `manual_annotation_v2/README.md` and `docs/manual_annotation_v2_plan.md`.

## Recommended: locked single-macro workflow

**`manual_budding_gt_locked.ijm`** consolidates the five historical macros into one
locked pipeline (original `.ijm` files are left untouched):

0. **Setup BF** — choose brightfield channel; duplicate it to `<movie>_brightfield`
1. **Buds only** — click / `[a]` budding events (no cytokinesis/death/washed); optional `[n]` not-a-bud
2. **Mothers** — unlocks only after Stage 1 is finished (`[f]`)
3. **Propagate** — sequential ROI review over `[t−3, t+5]`
4. **QC** — mother-ranker scope (`mother_anchored` / `out_of_scope_mother_ranker`)

Stage 1: select **Locked GT Bud Tool**, then **click** or **Ctrl+click** to store bud `x,y,t` only (first frame + location). Stage 2/3 follow the original mother and propagate macros on the brightfield copy.

Install that one file, then run **Locked GT: 0 Start / resume workflow**.

Outputs (same filenames as the historical macros):

- `early_manual_buds.csv`
- `mother_centroid_annotations.csv`
- `bud_mother_rois_propagated_long.csv`
- `manual_bud_like_exclusions.csv`

## Historical separate macros (unchanged)

1. **`bud_annotation.ijm`** — click bud sites → `early_manual_buds.csv` (`t` = 1-based).
2. **`annotate_mother_centroids_from_bud_csv.ijm`** — one mother ROI per bud →
   `mother_centroid_annotations.csv`.
3. **`propagate_existing_bud_mother_rois.ijm`** — propagate bud + mother ROIs over
   `[t−3, t+5]` → `bud_mother_rois_propagated_long.csv` (pipeline training input).
4. **`mark_mother_ranker_scope_from_propagated_long.ijm`** — review propagated anchors
   and set `annotation_status` on the long CSV (in scope vs out of scope for ranker).
5. **`bud_like_exclusion_annotation.ijm`** — click bud-like false positives to forgive
   in Step 8 bud precision → `manual_bud_like_exclusions.csv`.

Alternative: **`annotate_mother_centroids_multiframe_from_bud_csv.ijm`** writes mother
points only (`mother_centroid_points_long.csv`); use the propagate macro for the
full bud+mother schema.

## Propagated long CSV columns

| Column | Meaning |
|--------|---------|
| `t` / `anchor_t` | Bud birth frame (1-based) |
| `annotated_frame` | Frame of this row (1-based; equals `annotated_slice`) |
| `annotated_slice` | ImageJ stack slice (1-based; same as pipeline `frame`) |
| `bud_status` | `bud_roi` from birth onward; `not_saved_pre_birth` before (locked macro still preloads/saves bud geometry pre-birth for sequential tracking) |
| `mother_status_frame` | `mother_roi` when saved on that frame |
| `annotation_status` | Review scope for Step 8 ranker (`mother_anchored` or `out_of_scope_mother_ranker`) |

The pipeline resolves lookups via `annotated_slice` when present (legacy exports
used 0-based `annotated_frame` with `annotated_slice = annotated_frame + 1`).

## Mother-ranker scope review

Use **`mark_mother_ranker_scope_from_propagated_long.ijm`** after propagation.
It opens `bud_mother_rois_propagated_long.csv`, walks each anchor at its birth frame,
and writes `annotation_status` on all rows for that anchor:

| Choice | `annotation_status` | Step 8 effect |
|--------|---------------------|---------------|
| keep in scope | `mother_anchored` | Included in mother-ranker accuracy |
| out of scope for mother ranker | `out_of_scope_mother_ranker` | Excluded from ranker accuracy |

Save back to `$BUDDING_VALIDATION_DATA_ROOT/mov_N/bud_mother_rois_propagated_long.csv`.

## Bud-like precision exclusions (`manual_bud_like_exclusions.csv`)

Use **`bud_like_exclusion_annotation.ijm`** for detector false positives that look
bud-like but are not real buds. Shortcut `n` marks `not_a_bud`; Step 8 forgives
matching pipeline events in bud precision.

Save under `$BUDDING_VALIDATION_DATA_ROOT/mov_N/manual_bud_like_exclusions.csv`. Columns:
leading id, `Event`, `Category`, `x`, `y`, `t`.

## Installing in Fiji

1. **Plugins > Macros > Install...** — select each `.ijm` file (or the whole `scripts/imagej/` folder).
2. Open the raw movie stack (`movN.tif`, channel 0 / transmitted light).
3. Run macros from **Plugins > Macros** in workflow order (steps 1–5 above).
4. Copy the exported CSVs into `$BUDDING_VALIDATION_DATA_ROOT/mov_N/` before running `validate_user_inputs.py`.

## Settings

All mother/propagate macros use `zeroBasedFrames = false`. Do not change unless you
also change `bud_annotation.ijm` and re-export all CSVs.
