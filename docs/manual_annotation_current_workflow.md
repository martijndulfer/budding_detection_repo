# Current ImageJ/Fiji manual annotation workflow

**Source of truth:** `scripts/imagej/*.ijm` and `scripts/imagej/README.md`, cross-checked against
pipeline consumers (`pipeline/validation_paths.py`, `pipeline/propagated_roi_anchors.py`,
`pipeline/mother_centroid_validation.py`, `pipeline/compare_annotations_to_tracks.py`).

**Important:** This document describes the **existing ground-truth creation workflow**, not a
review-of-automatic-detections workflow. The ImageJ macros do **not** load pipeline budding
events, cell masks, or TAP residuals. Mother **cell IDs** are assigned later in Python by
spatial ROI → `segmentation/regions.csv` lookup.

---

## A. Script inventory

### 1. `scripts/imagej/bud_annotation.ijm`

| Field | Detail |
|-------|--------|
| **Purpose** | Click budding sites (and optional other life-cycle events) into an ImageJ Results table. |
| **Inputs** | Open movie TIFF stack already loaded in Fiji (README: transmitted-light / channel 0). No file dialogs. |
| **Outputs** | ImageJ **Results** table columns: `Event`, `Cell`, `x`, `y`, `t`. User is expected to export this as `early_manual_buds.csv` (macro does **not** write the CSV itself). Shortcut `[e]` only prints a human-readable log, it does not save a file. |
| **Interactive actions** | Click with Cell Selector tool or press `[a]` at cursor to mark `Bud`; `[n]`/`[p]` change `Cell` counter; `[s]` settings (channels, current cell); optional `[c]`/`[d]`/`[w]` for Cytokinesis / Death / Washed. |
| **Automatic** | Sort Results by `t` then `Cell` after each add. |
| **Dependencies** | None. Standalone tool macros. |

### 2. `scripts/imagej/annotate_mother_centroids_from_bud_csv.ijm`

| Field | Detail |
|-------|--------|
| **Purpose** | For each `Bud` row in the early buds CSV, jump to birth frame, show bud oval overlay, wait for user to draw mother ROI; write one mother centroid/ROI per bud. |
| **Inputs** | Movie TIFF (dialog); `early_manual_buds.csv`-like CSV with at least `x,y,t` (optional `Event`; rows with `Event` ≠ `Bud` skipped). |
| **Outputs** | `mother_centroid_annotations.csv` (default next to input CSV). Appends: `anchor_index`, `mother_x`, `mother_y`, `mother_frame`, `mother_roi_x/y/w/h`, `mother_radius_px`, `mother_status` (`mother_anchored` or `skipped`). Incremental save after each row. |
| **Interactive actions** | Per bud: draw oval ROI around mother (or leave empty = skip); may move stack slider; press OK on `waitForUser`. |
| **Automatic** | `setSlice` to birth frame; overlay bud oval radius 8 px; compute mother centroid from selection bounds; radius = max(10, 0.5·max(w,h)). |
| **Dependencies** | Output of step 1. Setting `zeroBasedFrames = false`. |

### 3. `scripts/imagej/annotate_mother_centroids_multiframe_from_bud_csv.ijm` *(alternative)*

| Field | Detail |
|-------|--------|
| **Purpose** | Same bud CSV, but annotate mother ROI separately on each frame in `[t−3, t+5]`. |
| **Inputs** | Movie TIFF; `early_manual_buds.csv`. |
| **Outputs** | `mother_centroid_points_long.csv` — one row per saved mother point (`point_index`, `anchor_t`, `annotated_frame`, `annotated_slice`, mother ROI fields, `mother_point_status=mother_point`). Skipped frames write nothing. |
| **Interactive actions** | Per (event × frame): draw ROI or leave empty; OK. |
| **Automatic** | Frame window clamp to stack; bud overlay; incremental CSV save. |
| **Dependencies** | Step 1. **Not** the primary training path; README says use propagate macro for full bud+mother schema. |

### 4. `scripts/imagej/propagate_existing_bud_mother_rois.ijm`

| Field | Detail |
|-------|--------|
| **Purpose** | Take single-frame mother anchors and walk `[t−3, t+5]`, preloading bud+mother ovals so the annotator can adjust them; write long-format per-frame ROI table used by the pipeline. |
| **Inputs** | Movie TIFF; `mother_centroid_annotations.csv` (needs `x,y,t` and either `mother_roi_*` or `mother_x/y`). Only rows with `mother_status=mother_anchored` by default. |
| **Outputs** | `bud_mother_rois_propagated_long.csv` — original columns plus per-frame bud/mother ROI fields and statuses. Incremental save. |
| **Interactive actions** | Per (event × frame): adjust ROI Manager entries (`bud` from birth onward, `mother` every frame); press OK. |
| **Automatic** | Preload ovals from last saved position (propagates adjustments forward); bud ROI only for `f >= anchor_t` (`bud_status=bud_roi` vs `not_saved_pre_birth`); mother `mother_status_frame=mother_roi` or `missing`. |
| **Dependencies** | Step 2. Primary pipeline training/validation mother label source. |

### 5. `scripts/imagej/mark_mother_ranker_scope_from_propagated_long.ijm`

| Field | Detail |
|-------|--------|
| **Purpose** | Review each propagated anchor at birth frame; set `annotation_status` for Step 8 mother-ranker inclusion. |
| **Inputs** | Movie TIFF; `bud_mother_rois_propagated_long.csv`. |
| **Outputs** | Same CSV updated in place (default): adds/updates `annotation_status` on **all rows** of that anchor. Values: `mother_anchored` (in scope) or `out_of_scope_mother_ranker`. |
| **Interactive actions** | Per unique anchor: dialog choice keep in scope / out of scope / skip unchanged. |
| **Automatic** | Group by `source_row_index` (preferred) else `anchor_t`/`t`; show birth-frame bud+mother rectangles from ROI columns; save after each change. |
| **Dependencies** | Step 4. |

### 6. `scripts/imagej/bud_like_exclusion_annotation.ijm`

| Field | Detail |
|-------|--------|
| **Purpose** | Click detector-looking false positives that should be forgiven in Step 8 **bud precision** (not mother ranking). |
| **Inputs** | Open movie stack. |
| **Outputs** | `manual_bud_like_exclusions.csv` via `[w]`: columns ` ` (id), `Event`, `Category`, `x`, `y`, `t` with `Category=not_a_bud`. |
| **Interactive actions** | Click / `[n]` mark exclusion; `[u]` undo; `[s]` settings; `[w]` write CSV; `[h]` help. |
| **Automatic** | Sort by `t`; incrementing id. |
| **Dependencies** | Independent of mother macros; used when evaluating pipeline detections. |

---

## B. Execution order

Documented and code-aligned primary path:

```text
1. Open movN.tif in Fiji (brightfield / channel-0 stack)
2. bud_annotation.ijm
      → export Results as early_manual_buds.csv
3. annotate_mother_centroids_from_bud_csv.ijm
      → mother_centroid_annotations.csv
4. propagate_existing_bud_mother_rois.ijm
      → bud_mother_rois_propagated_long.csv
5. mark_mother_ranker_scope_from_propagated_long.ijm
      → updates annotation_status on the long CSV
6. (optional) bud_like_exclusion_annotation.ijm
      → manual_bud_like_exclusions.csv
7. Copy CSVs into $BUDDING_VALIDATION_DATA_ROOT/mov_N/
```

Alternative branch after step 2:

```text
annotate_mother_centroids_multiframe_from_bud_csv.ijm
  → mother_centroid_points_long.csv
  (does not replace step 4 for the pipeline’s preferred schema)
```

Reconstructed end-to-end sequence (**actual**, from code):

```text
open movie TIFF stack
→ click bud sites into Results (manual GT creation)
→ export early_manual_buds.csv
→ for each Bud row: jump to t, show bud oval, draw mother oval
→ save mother_centroid_annotations.csv
→ for each anchored mother: walk frames t−3…t+5 with preloaded bud/mother ROIs; adjust; save
→ bud_mother_rois_propagated_long.csv
→ review each anchor: in-scope vs out-of-scope for mother ranker
→ optional: click bud-like non-buds for precision forgiveness
→ [later, outside ImageJ] Python maps mother ROIs → cell_id via regions.csv
```

This is **not** the candidate-review loop
`load detections → YES/NO → click mother cell id`. That would be a new frontend mode
(see assessment doc).

---

## C. Data flow

```text
movN.tif
   │
   ▼
bud_annotation.ijm ──export──► early_manual_buds.csv
   (Event,Cell,x,y,t)                 │
                                      ▼
              annotate_mother_centroids_from_bud_csv.ijm
                                      │
                                      ▼
                        mother_centroid_annotations.csv
                        (+ mother_x/y, mother_roi_*, mother_status)
                                      │
                                      ▼
              propagate_existing_bud_mother_rois.ijm
                                      │
                                      ▼
                   bud_mother_rois_propagated_long.csv
                   (per-frame bud_* / mother_* ROI columns)
                                      │
                                      ▼
         mark_mother_ranker_scope_from_propagated_long.ijm
                                      │
                                      ▼
                   same CSV + annotation_status
                                      │
                                      ▼
         $BUDDING_VALIDATION_DATA_ROOT/mov_N/
                                      │
                    ┌─────────────────┴─────────────────┐
                    ▼                                   ▼
         Step 8 bud recall/precision          Step 6/8 mother labels
         (early_manual_buds.csv)              (propagated long → cell_id
                                              via mother_centroid_validation /
                                              label_candidates_from_centroid_anchors)
```

Optional side channel:

```text
movN.tif → bud_like_exclusion_annotation.ijm → manual_bud_like_exclusions.csv
         → Step 8 bud precision FP forgiveness
```

Intermediate files:

| File | Role |
|------|------|
| `early_manual_buds.csv` | Manual bud GT points |
| `mother_centroid_annotations.csv` | Intermediate single-frame mother ROIs |
| `mother_centroid_points_long.csv` | Alt multi-frame mother points (not primary) |
| `bud_mother_rois_propagated_long.csv` | **Canonical** mother training/validation spatial labels |
| `manual_bud_like_exclusions.csv` | Optional precision exclusions |

Legacy aliases consumed by pipeline (not written by these macros):
`manual_bud_events.csv`, `anchored_mother_roi_long.csv`.

---

## D. Manual actions

### Bud annotation (`bud_annotation.ijm`)

- Navigate to the birth frame with the stack slider.
- Place cursor on the bud site.
- Click tool or press `[a]` to record `Bud`.
- Optionally change cell counter `[n]`/`[p]` (stored in `Cell`; not used as pipeline `event_id` by the mother macros, which use CSV row index as `anchor_index`).
- Manually **File → Save As…** (or equivalent) the Results table to `early_manual_buds.csv`.

### Mother centroid (single-frame)

- Confirm dialog path prompts (movie, CSV, output).
- For each bud: inspect overlay; draw oval around mother; OK (or OK with no ROI to skip).

### Propagation

- For each event and each frame in the window: inspect preloaded ROIs; move/resize if needed; OK.
- High click count: ~9 frames × N events of `waitForUser`.

### Mother-ranker scope

- For each anchor: choose keep in scope / out of scope / skip.

### Bud-like exclusions

- Click non-bud lookalikes; `[w]` write CSV.

There is **no** ImageJ step that asks “is this automatic detection a real bud?” or “click the labelled cell mask.”

---

## E. Hidden assumptions

| Topic | Assumption (from code/docs) | Notes / ambiguity |
|-------|-----------------------------|-------------------|
| Frame numbering | **1-based** everywhere in current macros (`zeroBasedFrames=false`); first slice = frame 1 | Matches pipeline `regions.csv` / `t_birth`. Legacy exports had 0-based `annotated_frame` with `annotated_slice = annotated_frame + 1` (`align_legacy_annotation_frames.py`). |
| ImageJ slice vs CSV `t` | Bud marks use `getCursorLoc` stack index **`t+1`** | ImageJ cursor `t` is 0-based; CSV stores 1-based. |
| Channels | README: open brightfield channel as the stack being annotated | `bud_annotation.ijm` default `channels=3`; **Bud** uses `t+1`, but Cytokinesis/Death/Washed use `t/channels+1` — inconsistent. |
| Axis / TIFF layout | Macros treat the open image as a **flat stack of slices** (`nSlices`, `setSlice`) | No hyperstack C/Z/T handling in macros. Pipeline loaders accept `(T,Y,X)` or `(T,C,Y,X)` with channel index 0. |
| ROI coordinates | ImageJ selection bounds; centroid = `rx + rw/2`, `ry + rh/2` | Pixel space of the open image; oval vs rectangle (scope macro uses rectangles). |
| Bud overlay radius | 8 px default | Display only / seed size. |
| Mother radius | ≥10 px (centroid macro) or ≥12 px (propagate default) | From ROI size or fallback. |
| Propagation window | `frameBefore=3`, `frameAfter=5` → `[t−3, t+5]` | Hardcoded in macros. |
| Event filter | Mother macros skip rows where `Event` present and ≠ `Bud` | Other event types in Results are ignored for mother labeling. |
| Anchor identity | `anchor_index` = **CSV line index** `i` (1-based file line, including header offset as used in the loop) | Not the `Cell` column. |
| Mother cell ID | **Not stored in ImageJ outputs** | Derived later by ROI overlap / centroid-in-ROI / radius fallback against `segmentation/regions.csv` at birth frame. |
| `annotation_status` (ImageJ) | `mother_anchored` vs `out_of_scope_mother_ranker` | Scope for mother-ranker accuracy — **not** “real bud yes/no/uncertain.” |
| Bud CSV ↔ pipeline loader | `_load_manual_bud_points` wants a **numeric** event id column | ImageJ Results use categorical `Event=Bud`. Loader prefers `event_id` / numeric `Event` / leading unnamed index. **Ambiguous** how row index from a plain `Event,Cell,x,y,t` export is obtained unless ImageJ adds a leading index column on save. |
| Smoke fixtures | `fixtures/smoke/mov_*/early_manual_buds.csv` is `movie,frame,event_id` without `x,y` | Placeholder for smoke tests — **not** ImageJ export shape. |
| Coordinate / index bases | ImageJ macros: 1-based frames; Python arrays: 0-based internally when indexing stacks | Pipeline tables stay 1-based for frames. |

---

## Problems / limitations of the current workflow

Findings grounded in the scripts:

1. **Multi-script, multi-dialog** — same movie path re-selected repeatedly; easy to mismatch movie vs CSV.
2. **No single project session** — no built-in resume of “next unannotated event” beyond incremental CSV rewrite in later macros.
3. **`bud_annotation.ijm` has no CSV writer** — export step is undocumented in the macro itself; `[e]` is misleading as “export.”
4. **Extremely interactive propagate loop** — OK per frame per event; dominant time cost is human, not compute.
5. **No cell-mask / ID feedback while annotating** — mother is a freehand oval; wrong cell only discovered after Python derivation.
6. **Does not review automatic detections** — bud GT is created independently; linking to pipeline `event_id` is a later matching step.
7. **Channel handling inconsistency** inside `bud_annotation.ijm` for non-Bud events.
8. **Two scientific questions are only partially represented** — “is bud?” is implicit (clicked = yes); “which mother?” is spatial ROI, not cell id; ranker scope is a third orthogonal label.

---

## Reusable logic vs UI-specific logic

| UI-specific (ImageJ) | Scientific / data logic (reusable outside ImageJ) |
|----------------------|-----------------------------------------------------|
| `waitForUser`, dialogs, ROI Manager display | Parse early buds / mother / propagated CSV schemas |
| `makeOval` / overlay / stack slider | 1-based frame convention; `[t−3,t+5]` window |
| Keyboard tool macros | Mother centroid from ROI bounds; status enums |
| Manual Results export | Filter `Event==Bud`; `anchor_index` assignment |
| | Incremental serialization of annotation tables |
| | Later: ROI → `cell_id` (`derive_cell_id_at_birth_frame`) — already Python |

Neutral Python module candidates (proposed, not implemented here): event/table IO, frame convention helpers, ROI geometry, status enums, schema validation — keeping GUI separate.
