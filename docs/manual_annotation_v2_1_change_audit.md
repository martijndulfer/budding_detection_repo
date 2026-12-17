# Manual annotation v2.1 — change audit

Branch: `cursor/manual-annotation-v2-1-stabilization-3abe`  
Schema: `manual_annotation_v2.1.0` · App: `0.2.1`

## Summary table

| Component | Original behaviour | New behaviour | Scientific impact | Test result |
|-----------|-------------------|---------------|-------------------|-------------|
| Mother PRESENT | Invented ellipse near bud if missing | Refuse; require captured ROI for current event | Prevents fabricated mothers | PASS `test_2_1_*`, controller |
| Frame for ROI edit | `prop_frame_index` could diverge from Napari slider | Displayed `dims.current_step` authoritative | Edits hit the frame you see | PASS `test_2_2_*`, controller |
| Birth centroid | Dual write; ROI edit could leave stale events.csv | Birth-frame ROI authoritative; sync on upsert | Exports match corrected location | PASS `test_2_3_*` |
| Add event | Last shapes-layer ellipse could be a saved event | Temp layer + consume pending after add | No accidental duplicates | PASS controller + 2.4 |
| Mother ABSENT | Cleared birth only; window ROIs stayed present | Confirm + invalidate all mother ROIs | No contradictory mother state | PASS `test_2_5_*` |
| Change birth frame | Windows not rebuilt | Recalc windows; keep overlapping frames; seed missing | Consistent ROI windows | PASS `test_2_6_*` |
| refresh() | Cleared shapes without committing edits | Persist active edits before rebuild | Fewer lost corrections | Covered by controller persist path |
| Demo create | Could overwrite | Reopen unless `--reset` | No silent data loss | PASS `test_6_3_*` |
| ROI provenance | No review state | `roi_source` + `review_status` | Copied ≠ verified | PASS review tests |
| Frame review | None | Explicit `frame_review.csv` | Inspected ≠ empty | PASS persist |
| Movie load | Shape heuristics / `QYX` crash | Metadata + override; persist config | Correct brightfield channel | PASS movie tests |
| Save | Independent file writes | Atomic tmp/bak swap + recovery | Crash-safe projects | PASS persistence |
| Exports | Limited | Validation + full tables; skip stale birth | Reliable GT tables | PASS exports / e2e |

## Confirmed bugs and fixes

### 2.1 Invented mother ROIs
- **Original:** `set_mother_present` fell back to `EllipseRoi.from_center(bud_x-12, …)`.
- **Fix:** Require `_pending_mother_roi` bound to current `event_id`; `assign_mother(PRESENT)` raises `MotherAssignmentError` without ROI.
- **Tests:** `test_2_1_no_invented_mother_roi`, `test_set_mother_present_does_not_invent`.

### 2.2 Frame sync
- **Original:** Absent/edit used internal prop index.
- **Fix:** `displayed_frame_1based()` from Napari dims; refuse edits outside window with message.
- **Tests:** `test_mark_absent_uses_displayed_frame`, `test_2_2_*`.

### 2.3 Centroid sync
- **Original:** Editing birth ROI updated `rois.csv` only.
- **Fix:** `upsert_roi` syncs event centroids; absent birth clears centroids; exporters read birth ROI.
- **Tests:** `test_2_3_*`.

### 2.4 Duplicate add
- **Original:** Add used last shape on saved layer.
- **Fix:** `temp_new_bud` + pending consume.
- **Tests:** controller `test_add_pending_bud_consumes_temp`.

### 2.5 Mother absence
- **Original:** ABSENT left propagated present mothers.
- **Fix:** `confirm_invalidate` + `invalidate_mother_rois`; ABSENT→PRESENT requires new ROI.
- **Tests:** `test_2_5_*`.

### 2.6 Birth-frame change
- **Original:** Incomplete window rebuild.
- **Fix:** `change_birth_frame` drops obsolete frames, preserves overlapping absolute frames, seeds missing.
- **Documented:** overlapping corrections kept by absolute frame number (not shifted).
- **Tests:** `test_2_6_*`.

### 2.7 Edit persistence
- **Fix:** `_persist_active_edits` before stage/event refresh; `_refreshing` guard against recursive dim callbacks.

### 6.3 Demo safety
- **Fix:** `create_demo_store` reopens existing project; `--reset` required to wipe.

## Datatype / storage changes

- New columns: `roi_source`, `review_status`, `created_at`
- New file: `frame_review.csv`
- `project.json`: `movie_config`, `ui_state`, `annotator_id`, `app_version`
- Schema version string: `manual_annotation_v2.1.0`

## Input / output

- Movie: TYX/TCYX/CTYX/TYXC/TZYX/TCZYX + interleaved helper; axes override CLI.
- Exports: Fiji-like early/mother tables + `manual_events.csv`, `manual_rois.csv`, `frame_review.csv`, `annotation_summary.json`.
- Validation warns on unreviewed copied ROIs; errors on contradictory mother state.

## Remaining differences vs ImageJ workflow

| Topic | Fiji | v2.1 |
|-------|------|------|
| Mother window | `[t−3, t+5]` | `[t−3, t+3]` |
| Bud window | typically early buds + propagation script | `[t..t+3]` |
| UI | ImageJ ROI Manager / macros | Napari + dock |
| Storage | ROI zip / tables via macros | CSV/JSON project |

## Backward compatibility

- Existing v2 projects open with column defaults + centroid resync.
- Soft-deleted events remain excluded from active exports.
- ImageJ scripts and `manual_annotation/` untouched.
