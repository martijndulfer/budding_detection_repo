# Manual annotation v2 (manual-only Napari workflow)

Creates high-quality **manual ground truth** for budding events and mother/bud ROIs.

**Does not** load or use TAP, automatic budding detections, mother ranking, lineage
models, or predicted cell IDs.

Preserves:

- `scripts/imagej/` (unchanged reference Fiji workflow)
- `manual_annotation/` (previous Napari prototype)

## Workflow

```text
STEP 1  Annotate unique budding events (frame scrub + draw bud ROI)
STEP 2  Assign mother (present ROI | ABSENT) + confidence (confident|ambiguous)
STEP 3  Propagate/edit bud ROIs [t..t+3] and mother ROIs [t-3..t+3]
STEP 4  Optionally flag suspicious + notes
```

## Install

```bash
pip install -r requirements-manual-annotation.txt
```

## Demo

```bash
PYTHONPATH=. python -m manual_annotation_v2 demo --out /tmp/manual_annotation_v2_demo
```

Headless smoke:

```bash
QT_QPA_PLATFORM=offscreen PYTHONPATH=. python -m manual_annotation_v2 demo --out /tmp/mav2 --no-show
```

## Real movie

```bash
PYTHONPATH=. python -m manual_annotation_v2 launch \
  --movie /path/to/mov1.tif \
  --project /path/to/mov1_manual_project
```

Resume by pointing `--project` at the same directory (reads `project.json` + CSVs).

## Export Fiji-like tables

```bash
PYTHONPATH=. python -m manual_annotation_v2 export --project /path/to/mov1_manual_project
```

**Window difference:** v2 uses bud `[t..t+3]` and mother `[t-3..t+3]`; Fiji
`propagate_existing_bud_mother_rois.ijm` uses `[t−3,t+5]`.

## Shortcuts

| Key | Action |
|-----|--------|
| `1`–`4` | Stages |
| `←` / `→` | Frame (or in-window frame in Step 3) |
| `[` / `]` | Previous / next event |
| `X` | Mark ROI absent on current frame |
| `C` | Copy ROI from previous present frame |
| `S` | Toggle suspicious |

## Docs

- Data format: `DATA_FORMAT.md`
- Plan: `docs/manual_annotation_v2_plan.md`
- Fiji compatibility notes: `docs/manual_annotation_v2_compatibility.md`
