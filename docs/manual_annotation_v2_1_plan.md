# Manual annotation v2.1 — implementation plan

Stabilization of `manual_annotation_v2/` (no rewrite of ImageJ / v1 / pipeline).

## Confirmed P0 issues (from code)

| ID | Location | Problem |
|----|----------|---------|
| 2.1 | `viewer.set_mother_present` | Invents mother near bud if no ROI |
| 2.2 | `mark_current_absent` uses `prop_frame_index` | Ignores Napari slider |
| 2.3 | birth ROI edit vs `events.bud_centroid_*` | Dual source of truth |
| 2.4 | `capture_bud_from_layer_and_add` | Last shape may be saved event → duplicates |
| 2.5 | `assign_mother(ABSENT)` | Only clears birth mother ROI |
| 2.6 | `change_birth_frame` | Does not rebuild windows |
| 2.7 | `refresh()` clears shapes | Can drop unsaved edits |
| 6.3 | `create_demo_store` | Overwrites existing project |

## Approach

1. **Regression tests first** for each P0 bug against current behaviour where needed, then fix.
2. Extend schema backward-compatibly: `roi_source`, `review_status`, `frame_review.csv`, movie config in `project.json`.
3. **Authoritative ROI geometry** = birth-frame row in `rois.csv`; event centroids are derived/synced.
4. **Displayed Napari frame** is authoritative for frame ops.
5. **Temp drawing layers** separate from saved annotation layers.
6. Persistence: **atomic multi-file snapshot** (write to `.tmp/` then rename) — justified vs SQLite for this scale; document SQLite as optional future.
7. Stage-filtered dock controls; then P1 review/export/movie loader.

## Delivery

Branch `cursor/manual-annotation-v2-1-stabilization-3abe`, PR, local Ubuntu launch commands for `~/PycharmProjects/bud_detection`.
