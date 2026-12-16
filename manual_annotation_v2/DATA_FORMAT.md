# Manual annotation v2 — data format

## Frame convention

| Field | Convention |
|-------|------------|
| `t_birth`, `frame` in CSV | **1-based** (first movie slice = 1) |
| Numpy / Napari time index | **0-based** = `frame - 1` |

No silent conversion of stored frames. Helpers live in `frames.py`.

## Project layout

```text
<project>/
  project.json
  events.csv
  rois.csv
```

### `project.json`

```json
{
  "schema_version": "manual_annotation_v2.1",
  "movie_path": "/path/to/movie.tif",
  "movie_name": "mov1",
  "stage": "events",
  "n_frames": 400,
  "manual_only": true,
  "no_model_inputs": true
}
```

### `events.csv` (event-level)

| column | meaning |
|--------|---------|
| movie | movie stem |
| event_id | stable integer ID |
| t_birth | birth frame (1-based) |
| bud_centroid_x / bud_centroid_y | convenience denormalization |
| mother_status | `unassigned` \| `present` \| `absent` |
| confidence | `unassigned` \| `confident` \| `ambiguous` |
| suspicious | boolean |
| notes | free text |
| deleted | soft-delete flag |
| updated_at | ISO UTC |

### `rois.csv` (frame-level)

| column | meaning |
|--------|---------|
| movie | |
| event_id | |
| object_type | `bud` \| `mother` |
| frame | 1-based |
| present | **true/false** (explicit absence) |
| roi_type | `ellipse` |
| x,y,w,h | ImageJ-style bounds |
| cx,cy | centroid |
| updated_at | ISO UTC |

Absence is `present=false` with empty geometry — **not** a zero-area ROI.

## Temporal windows

| object | frames |
|--------|--------|
| bud | `[t_birth, t_birth+1, t_birth+2, t_birth+3]` clipped |
| mother | `[t_birth-3 … t_birth+3]` clipped |

## ROI representation

Axis-aligned **ellipse** bounds, matching Fiji oval selections used by
`scripts/imagej/`. Polygon/JSON masks are out of scope for v2.1.
