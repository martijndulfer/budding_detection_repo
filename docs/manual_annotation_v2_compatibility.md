# Compatibility: ImageJ macros vs manual_annotation_v2

ImageJ scripts remain the reference path and are **not** modified.

## Shared conventions

| Topic | Shared? |
|-------|---------|
| Frame labels 1-based | Yes |
| Brightfield / channel 0 stack | Yes |
| Ellipse/oval ROI bounds → centroid | Yes |
| Human-authored buds (no auto proposals in Fiji GT path) | Yes (v2 enforces this) |

## Differences (unresolved / intentional)

| Topic | ImageJ | v2 |
|-------|--------|-----|
| Primary interaction | Multi-macro sequence + Results export | Single Napari app, 4 stages |
| Bud discovery | Click point (`bud_annotation.ijm`) | Draw ellipse ROI |
| Mother assignment | Draw oval; skip = empty | Explicit `present` \| `absent` + **confidence** |
| Propagation window | `[t−3, t+5]` | Bud `[t..t+3]`, mother `[t−3..t+3]` |
| Pre-birth bud rows | `bud_status=not_saved_pre_birth` | Bud window starts at `t` only |
| Absence encoding | Skip frame / empty fields / `missing` | Explicit `present=false` row |
| Suspicious flag | Not in core macros (exclusions are separate) | `suspicious` boolean + notes |
| Ranker `annotation_status` | `mark_mother_ranker_scope_*.ijm` | Out of scope for v2 |
| Long CSV schema | `bud_mother_rois_propagated_long.csv` wide row | Normalized `events.csv` + `rois.csv` |
| `early_manual_buds` event id | Ambiguous (categorical `Event` + export) | Stable numeric `event_id` from creation |

## Export bridge

`python -m manual_annotation_v2 export` writes:

- `early_manual_buds.csv` (with numeric `event_id`)
- `mother_centroid_annotations.csv` (`mother_status=mother_anchored` for present)

These can feed the existing Fiji propagate macro **or** the Python pipeline’s centroid path, but long-format Fiji windows will still differ unless an exporter is extended later.

## Previous Napari prototype (`manual_annotation/`)

v1 loaded **candidate event lists** and asked YES/NO/UNCERTAIN — that review UX is **not** the v2 manual-discovery workflow. v1 is preserved unchanged; use v2 for the manual-only GT process described here.
