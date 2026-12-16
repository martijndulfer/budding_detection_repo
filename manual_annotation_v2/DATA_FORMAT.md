# Manual annotation v2.1 — data format

Schema `manual_annotation_v2.1.1`. See also
`docs/imagej_to_manual_annotation_v2_1_comparison.md` for ImageJ mappings.

## Frame and coordinate conventions

| Field | Convention |
|-------|------------|
| On-disk / CSV `t_birth`, `frame` | **1-based** (first movie slice = 1) |
| NumPy / Napari time index | **0-based** = `frame - 1` |
| ROI geometry | `x, y, w, h` ellipse bounds; `cx, cy` centroids |
| NumPy image coords | row, column |
| Napari shape coords | `y, x` (helpers in `geometry.py`) |

Helpers: `frames.py` (`pipeline_frame_to_index`, `index_to_pipeline_frame`).

## Project layout

```text
<project>/
  project.json
  events.csv
  rois.csv
  frame_review.csv
  exclusions.csv            # bud-like negatives (not mother workflow)
  exports/                  # optional, from CLI export
```

Atomic saves use `.save_tmp` / `.save_bak` transiently. Interrupted saves are
recovered on open (prefer complete `.save_tmp`, else complete `.save_bak`).

### `project.json`

```json
{
  "schema_version": "manual_annotation_v2.1.0",
  "app_version": "0.2.1",
  "movie_path": "/path/to/movie.tif",
  "movie_name": "mov1",
  "stage": "events",
  "n_frames": 400,
  "manual_only": true,
  "no_model_inputs": true,
  "annotator_id": "",
  "movie_config": {
    "resolved_axes": "TCYX",
    "selected_channel": 0,
    "selected_z": 0,
    "fingerprint": "mov1.tif:..."
  },
  "ui_state": {
    "current_frame": 1,
    "current_event_id": null,
    "prop_object": "bud"
  }
}
```

Reopening always reloads with the stored channel/axes. Fingerprint mismatches raise.

### `events.csv`

| column | meaning |
|--------|---------|
| movie | movie stem |
| event_id | stable integer ID |
| t_birth | birth frame (1-based) |
| bud_centroid_x / bud_centroid_y | **derived** from birth-frame bud ROI |
| mother_status | `unassigned` \| `present` \| `absent` |
| confidence | `unassigned` \| `confident` \| `ambiguous` |
| suspicious | boolean (independent of completion) |
| notes | free text |
| deleted | soft-delete flag |
| created_at / updated_at | ISO UTC |
| mother_anchor_frame / _x / _y | Mother may be anchored off `t_birth` |
| mother_evaluation_scope | `unreviewed` \| `in_scope` \| `out_of_scope` \| `not_applicable` |
| mother_evaluation_reason | optional free text |
| legacy_cell | ImageJ `Cell` (manual; not auto = event_id) |
| legacy_source_row_index | ImageJ CSV row / `anchor_index` |

Authoritative birth geometry is the present birth-frame row in `rois.csv`.
If that ROI is absent, centroids are cleared (`NA`) and early exports skip the event.

Mother ROI geometry lives on `mother_anchor_frame`, not silently on `t_birth`.

### `rois.csv`

| column | meaning |
|--------|---------|
| movie | |
| event_id | |
| object_type | `bud` \| `mother` |
| frame | 1-based |
| present | true/false |
| roi_type | `ellipse` |
| x,y,w,h / cx,cy | geometry (empty when absent) |
| roi_source | `manual` \| `copied` |
| review_status | `pending` \| `confirmed` \| `corrected` \| `absent` \| `not_applicable` |
| updated_at | ISO UTC |

Copied propagation seeds start as `roi_source=copied`, `review_status=pending`.
Event-level mother ABSENT uses `review_status=not_applicable` (not seven independent absences).

### `frame_review.csv`

| column | meaning |
|--------|---------|
| movie | |
| frame | 1-based |
| reviewed | explicit human confirmation |
| reviewed_at | ISO UTC when reviewed |

Browsing frames does **not** auto-mark reviewed.

## Temporal windows

| object | frames |
|--------|--------|
| bud | `[t_birth .. t_birth+3]` clipped |
| mother | `[t_birth-3 .. t_birth+3]` clipped |

## Migration from v2.0 projects

Opening an older project fills missing `roi_source` / `review_status` columns with
defaults (`manual` / `pending`) and creates an empty `frame_review.csv` if absent.
Centroids are re-synced from birth-frame ROIs. Movie channel defaults to 0 unless
`movie_config` is present — re-open with `--channel` / recreate if needed.

## Persistence choice (v2.1)

**Atomic CSV/JSON snapshots** (not SQLite). Justification: small tables, easy
scientific inspection in Excel/R, no DB dependency; transactional consistency via
temp directory + swap. SQLite remains a future option if projects grow large.
