# Locked ImageJ budding GT workflow

File: `manual_budding_gt_locked.ijm`

This is a **separate** macro. It does not modify:

- `bud_annotation.ijm`
- `annotate_mother_centroids_from_bud_csv.ijm`
- `propagate_existing_bud_mother_rois.ijm`
- `mark_mother_ranker_scope_from_propagated_long.ijm`
- `bud_like_exclusion_annotation.ijm`

## Why

The historical workflow is five separate macros. This file runs the same
scientific steps in one place with **hard stage locks**:

```text
0 Setup BF  →  1 Buds  →  2 Mothers  →  3 Propagate  →  4 QC
```

You cannot open mother / propagate / QC actions until the previous stage is
finished. Stage 1 keeps **only budding-event** annotation (the cytokinesis /
death / washed hotkeys from `bud_annotation.ijm` are omitted).

## Install (local Ubuntu / Fiji)

1. Open Fiji.
2. **Plugins → Macros → Install…**
3. Select  
   `…/budding_detection_repo/scripts/imagej/manual_budding_gt_locked.ijm`
4. Open your multi-channel (or single-channel) movie stack.
5. **Plugins → Macros → Locked GT: 0 Start / resume workflow**

## Stage 0 — Brightfield setup

Before annotation, the macro asks which channel holds brightfield, then
**duplicates only that channel** into a working stack named
`<movie>_brightfield`. All later stages use this copy; the original movie
is left unchanged.

| Setting | Meaning |
|---------|---------|
| Stack layout | Hyperstack (C), interleaved TC pages, or already single-channel |
| Number of channels | Confirmed by you |
| Brightfield channel | **1-based** ImageJ index (channel 1 = pipeline index 0) |
| Z-plane | For hyperstacks with Z |
| Save TIFF | Optional write of `<movie>_brightfield.tif` into the output dir |

You can also run **Locked GT: Setup brightfield channel** on its own.

## Stage 1 — Buds

**Only** assign the bud’s location and first frame (same as `bud_annotation.ijm`).
No ROI drawing in this stage.

Select the blue **Locked GT Bud Tool** in the toolbar. Scrub to the first frame
where the bud appears, then click it.

| Action | How |
|--------|-----|
| Add bud | **Click** or **Ctrl+click** → stores `x,y,t` |
| Add bud (alt) | Press **`a`** at the cursor |
| Undo last bud | **`u`** |
| Not a bud (exclusion) | **`n`** |
| Settings (Cell, radii, out dir) | **`s`** |
| Finish buds → unlock mothers | **`f`** |

Writes:

- `early_manual_buds.csv` — `Event,Cell,x,y,t` (Event always `Bud`)
- `manual_bud_like_exclusions.csv` — optional precision exclusions

## Stage 2 — Mothers

Guided loop matching `annotate_mother_centroids_from_bud_csv.ijm`:

- `setSlice` to birth frame on the brightfield working copy
- Overlay oval at the Stage-1 bud click `(x, y)`
- Draw mother oval; **Enter / OK**; no ROI → `skipped`

Writes: `mother_centroid_annotations.csv`

## Stage 3 — Propagate

Guided loop matching `propagate_existing_bud_mother_rois.ijm` over **`[t−3, t+5]`**:

- Mother ROI every frame; **bud ROI from birth onward only**
- Sequential `lastBud*` / `lastMother*` after each accept
- **Enter / OK** to save the frame

Writes: `bud_mother_rois_propagated_long.csv`

## Stage 4 — QC

Same scope dialog as `mark_mother_ranker_scope_from_propagated_long.ijm`:

- keep in scope → `annotation_status=mother_anchored`
- out of scope → `out_of_scope_mother_ranker`

Updates the long CSV in place.

## Resume

If you interrupt after a stage CSV exists, run **Start / resume** and set the
stage number to continue (2, 3, or 4). Stage locks still apply for shortcuts.
