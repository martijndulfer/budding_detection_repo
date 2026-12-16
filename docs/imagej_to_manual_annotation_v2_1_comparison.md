# ImageJ macros → manual_annotation_v2.1 comparison

Reference scripts (unchanged):

1. `scripts/imagej/bud_annotation.ijm`
2. `scripts/imagej/annotate_mother_centroids_from_bud_csv.ijm`
3. `scripts/imagej/propagate_existing_bud_mother_rois.ijm`
4. `scripts/imagej/mark_mother_ranker_scope_from_propagated_long.ijm`
5. `scripts/imagej/bud_like_exclusion_annotation.ijm`

Classification key: **PRESERVED** · **IMPROVED** · **INTENTIONALLY_CHANGED** · **NOT_IMPLEMENTED** · **DEPRECATED**

## Identifier semantics

| Historical field | Meaning in ImageJ | v2.1 mapping | Class |
|------------------|-------------------|--------------|-------|
| `Cell` | Manually controlled counter (`[n]`/`[p]`/`[s]`) | `legacy_cell` (optional); export uses legacy if set, else does **not** invent Cell=event_id for imports | PRESERVED + IMPROVED |
| `anchor_index` | 1-based source row in buds CSV | `legacy_source_row_index` / export `anchor_index` | PRESERVED |
| `source_row_index` | Same idea in long CSV | `legacy_source_row_index` or `event_id` for new work | PRESERVED |
| `event_id` | (none) | Stable auto-increment primary key | IMPROVED |

**Lossy:** ImageJ Results table order / blank id column quirks are not bit-identical; coordinates and 1-based frames round-trip.

## Stage 1 — Bud annotation (`bud_annotation.ijm`)

| Behaviour | Class | Notes |
|-----------|-------|-------|
| Click / `[a]` adds bud at cursor | PRESERVED | `A` key + `add_event_at_click`; default radius 8 px |
| Default ellipse (not freehand required) | PRESERVED | Configurable `--bud-radius` / `default_bud_radius` |
| Manual ellipse drawing | IMPROVED | Still available via `temp_new_bud` |
| Immediate save | PRESERVED | Atomic project autosave |
| Undo last | PRESERVED | Store undo / Ctrl+Z |
| Manual `Cell` increment `[n]`/`[p]` | NOT_IMPLEMENTED | Cell is optional import field; event_id is separate |
| Cytokinesis / Death / Washed events | DEPRECATED | Out of budding-GT scope; import skips non-`Bud` rows |
| Channel-divided `t` for non-bud events | DEPRECATED | Brightfield TYX/TCYX handled at load time |

## Stage 2 — Mother anchors (`annotate_mother_centroids_from_bud_csv.ijm`)

| Behaviour | Class | Notes |
|-----------|-------|-------|
| Navigate away from birth before mother ROI | PRESERVED | `mother_anchor_frame` stored separately from `t_birth` |
| Store mother_frame ≠ t | PRESERVED | ROI stored on anchor frame only |
| Never remap mother ROI to birth silently | PRESERVED | Explicit |
| Skip without ROI | PRESERVED | ABSENT / skipped mapping |
| `mother_status=mother_anchored` | PRESERVED | Export mapping via `mother_evaluation_scope` |
| Default mother radius 10 | PRESERVED | Geometry from drawn ROI preferred |

## Stage 3 — Propagation (`propagate_existing_bud_mother_rois.ijm`)

| Behaviour | Class | Notes |
|-----------|-------|-------|
| Sequential `lastBud*` / `lastMother*` | PRESERVED | Confirm updates subsequent pending frames |
| Independent w/h ellipse geometry | PRESERVED | Full `x,y,w,h` |
| Do not overwrite confirmed/corrected | PRESERVED | |
| Do not recreate absents | PRESERVED | |
| Explicit per-frame confirm | PRESERVED | |
| Mother window `[t−3, t+5]` | INTENTIONALLY_CHANGED | v2 uses `[t−3, t+3]`; **does not fabricate** t+4/t+5 |
| Bud window birth→+after | INTENTIONALLY_CHANGED | v2 uses `[t, t+3]` (ImageJ used through `t+frameAfter` with frameAfter=5 for mother loop; bud only from birth) |
| Anchor outside window | IMPROVED | Keep anchor ROI; seed nearest in-window edge; flag in init result |

## Scope review (`mark_mother_ranker_scope_from_propagated_long.ijm`)

| Behaviour | Class | Notes |
|-----------|-------|-------|
| Independent scope mark | PRESERVED | `mother_evaluation_scope` |
| Values ↔ `mother_anchored` / `out_of_scope_mother_ranker` | PRESERVED | Bidirectional map |
| Independent of confidence / presence / suspicious | PRESERVED | |
| Optional reason | IMPROVED | `mother_evaluation_reason` |
| Auto-infer from model scores | NOT_IMPLEMENTED (forbidden) | Manual only |

## Bud-like exclusions (`bud_like_exclusion_annotation.ijm`)

| Behaviour | Class | Notes |
|-----------|-------|-------|
| `[n]` not-a-bud at cursor | PRESERVED | Stage 1 `N` |
| Separate CSV | PRESERVED | `exclusions.csv` + export `manual_bud_like_exclusions.csv` |
| Categories beyond `not_a_bud` | IMPROVED | `ambiguous_bud`, `unobservable`, `true_bud` |
| Not entering mother workflow | PRESERVED | |
| Auto-exclude from evaluation algorithm | NOT_IMPLEMENTED | Historical Step 8 FP forgiveness documented; **eval code unchanged** |

### Historical evaluation implications

- ImageJ `not_a_bud` rows were used to forgive matching pipeline detections in Step 8 **precision** (reduce false positives).
- They do **not** create budding events and do not affect mother ranker inputs.
- Leaving evaluation code unchanged means specificity/recall bookkeeping remains the responsibility of the existing Step 8 scripts when they consume `manual_bud_like_exclusions.csv`.
- Ambiguous / unobservable categories are stored for human review; they are **not** automatically treated as precision exclusions unless a future eval update opts in (out of scope here).

## Project modes

| Mode | Completion | Class |
|------|------------|-------|
| `bud_only` | Birth bud present (+ frame review optional for movie-level) | IMPROVED |
| `bud_mother` | Bud + mother assignment | IMPROVED |
| `complete` | + propagation reviewed | PRESERVED intent of full ImageJ chain |

## Exports

| File | Class | Notes |
|------|-------|-------|
| `early_manual_buds.csv` | PRESERVED | |
| `mother_centroid_annotations.csv` | PRESERVED | `mother_frame` = anchor |
| `bud_mother_rois_propagated_long.csv` | PRESERVED columns / INTENTIONALLY_CHANGED windows | |
| `manual_bud_like_exclusions.csv` | PRESERVED | Leading id column named ` ` as in ImageJ |
| `manual_events.csv` / `manual_rois.csv` | IMPROVED | Richer provenance |

## Reliability improvements (beyond ImageJ)

| Topic | Class |
|-------|-------|
| No invented mother ROIs | IMPROVED |
| Atomic multi-file save | IMPROVED |
| Displayed-frame sync | IMPROVED |
| ROI review provenance | IMPROVED |
| Explicit movie axis/channel persistence | IMPROVED |
