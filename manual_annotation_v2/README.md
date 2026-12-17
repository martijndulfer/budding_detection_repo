# Manual annotation v2.1 (manual-only Napari workflow)

Creates high-quality **manual ground truth** for budding events and mother/bud ROIs.

**Does not** load or use TAP, automatic budding detections, mother ranking, lineage
models, or predicted cell IDs.

Preserves:

- `scripts/imagej/` (unchanged reference Fiji workflow)
- `manual_annotation/` (previous Napari prototype)
- automatic budding-detection pipeline elsewhere in the repo

## Workflow

```text
STAGE 1  Annotate unique budding events (frame scrub + draw bud ROI)
STAGE 2  Assign mother (present ROI | ABSENT) + confidence (confident|ambiguous)
STAGE 3  Propagate/edit bud ROIs [t..t+3] and mother ROIs [t-3..t+3]
STAGE 4  QC: suspicious flags, notes, export + validation
```

## Install (local Ubuntu)

```bash
cd ~/PycharmProjects/bud_detection   # your clone path
git fetch origin
git checkout cursor/manual-annotation-v2-1-stabilization-3abe
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-manual-annotation.txt
```

## Launch

```bash
bash launch_manual_annotation.sh
# or
PYTHONPATH=. python -m manual_annotation_v2 demo --out ./manual_annotation_v2_demo
```

Headless smoke:

```bash
QT_QPA_PLATFORM=offscreen PYTHONPATH=. python -m manual_annotation_v2 demo --out /tmp/mav2 --no-show
```

Real movie (persist channel/axes):

```bash
PYTHONPATH=. python -m manual_annotation_v2 launch \
  --movie /path/to/mov1.tif \
  --project /path/to/mov1_manual_project \
  --channel 0 \
  --axes TCYX
```

## Export

```bash
PYTHONPATH=. python -m manual_annotation_v2 export --project /path/to/mov1_manual_project
```

Writes under `<project>/exports/` by default:

- `early_manual_buds.csv`
- `mother_centroid_annotations.csv`
- `manual_events.csv`
- `manual_rois.csv`
- `frame_review.csv`
- `annotation_summary.json`

**Window difference vs Fiji:** v2 uses bud `[t..t+3]` and mother `[t-3..t+3]`;
Fiji `propagate_existing_bud_mother_rois.ijm` uses `[t−3,t+5]`.

## v2.1 correctness highlights

- Never invents mother ROIs
- Displayed Napari frame is authoritative for ROI edits
- Birth-frame ROI is the centroid source of truth
- Temp drawing layers separate from saved annotations
- Event-level mother ABSENT invalidates mother ROI windows
- Atomic multi-file project saves + crash recovery
- Demo reopen does not wipe existing annotations
- ROI `roi_source` / `review_status` provenance

## Tests

```bash
PYTHONPATH=. python -m pytest tests/manual_annotation_v2/ tests/test_manual_annotation_v2_workflow.py -v
```

## Docs

- User guide: `USER_GUIDE.md`
- Data format: `DATA_FORMAT.md`
- Change audit: `docs/manual_annotation_v2_1_change_audit.md`
- Validation report: `docs/manual_annotation_v2_1_validation_report.md`
- Fiji compatibility: `docs/manual_annotation_v2_compatibility.md`
