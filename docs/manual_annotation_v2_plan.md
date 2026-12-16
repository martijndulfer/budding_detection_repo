# Manual annotation v2 — implementation plan

**Status:** plan locked for implementation in `manual_annotation_v2/`  
**Constraint:** leave `scripts/imagej/` and existing `manual_annotation/` untouched.

---

## 1. What we inspected

| Source | Relevant findings |
|--------|-------------------|
| Fiji macros | GT authoring: click buds → mother oval → propagate `[t−3,t+5]` → optional scope/exclusions. Frames **1-based**. ROIs are oval bounds → centroid. |
| `manual_annotation/` (v1 Napari) | Review-style prototype: loads **candidate events**, YES/NO/UNCERTAIN, single mother click, **no** frame ROI propagation. Not the requested 4-stage workflow. |
| Pipeline CSVs | Prefer numeric `event_id`, `x,y,t` (1-based), mother ROI bounds, long propagated table with per-frame statuses. |
| Indexing | ImageJ cursor `t` is 0-based → CSV stores `t+1`. Python arrays 0-based. On-disk / display frames stay **1-based**. |

### Frame convention (locked)

| Name | Meaning |
|------|---------|
| `frame` / `t_birth` (on disk) | **1-based** (first movie slice = 1), same as Fiji / pipeline |
| `frame_index` (numpy / napari) | **0-based** = `frame - 1` |
| Conversion | `pipeline_frame_to_index` / `index_to_pipeline_frame` only at array boundaries — never rewrite stored frames silently |

### Window difference vs Fiji (explicit)

| Object | **v2 (this app)** | Fiji propagate macro |
|--------|-------------------|----------------------|
| Bud | `[t_birth … t_birth+3]` (4 frames) | bud from `t` onward within `[t−3,t+5]` |
| Mother | `[t_birth−3 … t_birth+3]` (≤7 frames) | `[t−3,t+5]` (≤9 frames) |

v2 does **not** silently match Fiji windows. Exporters may note the difference.

---

## 2. Reuse vs change

### Reuse (copy/adapt into v2 — do not mutate v1)

- TIFF → `(T,Y,X)` loader pattern (`channel_index=0`)
- 1-based frame helpers
- Mock stack generator idea
- Napari+magicgui packaging approach

### Do **not** reuse as product behaviour

- Loading automatic candidate event lists as the primary Step 1 path
- YES/NO/UNCERTAIN over proposed detections
- Mother cell-ID picking from segmentation/TAP
- Any pipeline feature / ranker / lineage import

### New work

- Four explicit stages with gated progression
- Event creation by human drawing on the movie
- Event table + ROI table persistence
- Copy-based ROI propagation with per-frame `present`
- Confidence + suspicious flags
- Autosave after every mutation + resume

---

## 3. Proposed data schema

Project directory (example `annotation_project/`):

```text
project.json          # movie path, movie name, schema_version, stage
events.csv            # one row per budding event
rois.csv              # one row per (event, object_type, frame)
```

### `events.csv`

| column | type | notes |
|--------|------|-------|
| movie | str | |
| event_id | int | stable, monotonic |
| t_birth | int | **1-based** |
| mother_status | `present` \| `absent` \| `unassigned` | Step 2 |
| confidence | `confident` \| `ambiguous` \| `unassigned` | Step 2; human only |
| suspicious | bool | Step 4; default false |
| notes | str | free text |
| deleted | bool | soft-delete keeps ID stable |
| updated_at | ISO UTC | |

Birth-frame bud geometry is **not** only on the event row — it lives in `rois.csv` (`object_type=bud`, `frame=t_birth`, `present=true`). Event row may denormalize `bud_centroid_x/y` for convenience/export.

### `rois.csv`

| column | type | notes |
|--------|------|-------|
| movie | str | |
| event_id | int | |
| object_type | `bud` \| `mother` | |
| frame | int | **1-based** |
| present | bool | explicit absence |
| roi_type | `ellipse` | v1 geometry = Fiji-like oval |
| x, y, w, h | float | ImageJ-style bounds |
| cx, cy | float | centroid (= x+w/2, y+h/2) |
| updated_at | ISO UTC | |

**Absence:** `present=false` with empty/NaN geometry — **not** zero-area ROI.  
Deleted ROI instances stay as `present=false` rows so reload does not recreate them.

**ROI serialization choice:** axis-aligned ellipse bounds (CSV columns), matching Fiji macros. Polygon/JSON deferred; enough for later analysis and Fiji export.

---

## 4. UI sequence

```text
Open project (movie TIFF + empty/existing project dir)
  → Stage tabs / buttons: 1 Events | 2 Mothers | 3 Propagate | 4 Review
STEP 1  scrub frames; draw bud ellipse; event list sidebar; edit/delete
STEP 2  walk events; draw mother or ABSENT; set CONFIDENT/AMBIGUOUS
STEP 3  per event: seed windows by copy; edit/move/resize/delete per frame
STEP 4  toggle suspicious + notes; finish
```

Keyboard (proposed):

| Key | Action |
|-----|--------|
| `←`/`→` | frame or event (context-dependent) |
| `A` | add bud event at current frame (Step 1) |
| `M` | arm mother draw (Step 2) |
| `X` | mark ROI absent / delete current frame ROI (Step 3) |
| `C` | copy ROI from previous in-window frame |
| `S` | toggle suspicious (Step 4) |
| `1`–`4` | jump stage |

---

## 5. Autosave / resume

- Every create/edit/delete/flag writes `events.csv` + `rois.csv` + `project.json` immediately.
- Soft-deleted events remain in `events.csv` with `deleted=true` and are hidden in the UI.
- On open: load tables → reconstruct napari shapes from `present=true` ROIs for the active stage/event.
- Partially completed events (no mother yet, no propagation yet) are valid resume states.

---

## 6. ROI propagation algorithm

On entering Step 3 for an event (or on “Initialize windows”):

1. Require Step 2 complete (`mother_status` present|absent, `confidence` set).
2. Read birth bud ROI (`bud`, `frame=t_birth`, `present=true`).
3. For each `f` in `clip([t,t+1,t+2,t+3], 1..T)`: if no ROI row exists yet, insert **copy** of birth bud geometry with `present=true`. **Never** insert over an existing row (preserves user deletions).
4. If `mother_status=present`: same for mother window `clip([t−3…t+3])` from birth mother ROI.
5. If `mother_status=absent`: insert mother rows with `present=false` for the mother window (or skip mother rows entirely — prefer explicit `present=false` for all clipped mother frames so the UI can show “absent”).
6. User edits update geometry; “not present” sets `present=false` and clears geometry; does not auto-restore.

If `t_birth` changes later: wipe auto-generated window rows that were never user-edited is hard — v2 policy: **re-init windows only on explicit user action**, warning that non-birth ROI rows will be regenerated for missing slots only (existing rows kept).

---

## 7. Compatibility with ImageJ

| Fiji artefact | v2 relation |
|---------------|-------------|
| `early_manual_buds.csv` | Export from events + birth bud centroids |
| `mother_centroid_annotations.csv` | Export present mothers at birth |
| `bud_mother_rois_propagated_long.csv` | Optional exporter; **window lengths differ** (`+3` vs Fiji `+5`) — document clearly |
| Ranker `annotation_status` | Out of scope for v2 (pipeline eval concern) |

No automatic/model inputs required for v2 operation.

---

## 8. Package layout

```text
manual_annotation_v2/
  __init__.py
  __main__.py
  app.py
  frames.py          # 1-based ↔ 0-based
  schemas.py
  geometry.py
  store.py           # events/rois/project IO + autosave
  workflow.py        # stage logic, propagation, IDs
  viewer.py          # napari UI stages
  mock.py
  README.md
  DATA_FORMAT.md
tests/test_manual_annotation_v2_*.py
```

---

## 9. Test plan (mock)

Cover the 13 required checks: stable IDs, mother present/absent, confidence values, bud ≤4 / mother ≤7 frames, boundary clip, edit, remove persists after reload, suspicious, resume, no model deps.

---

## 10. Implementation order

1. Core: schemas, frames, store, workflow (+ tests, no GUI)
2. Mock project + CLI `demo` / `launch`
3. Napari staged UI
4. Docs + Fiji export helpers
5. PR (stacked / separate from v1 prototype)
