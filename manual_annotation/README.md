# Manual annotation (Napari prototype)

Alternative frontend for the Fiji/ImageJ manual budding-annotation workflow
documented in `docs/manual_annotation_current_workflow.md`.

**The macros in `scripts/imagej/` are unchanged and remain the reference path.**

## What this prototype does

```text
load movie TIFF
→ load candidate events (early_manual_buds.csv or mock)
→ jump to birth frame, show bud marker
→ mark is_budding: YES / NO / UNCERTAIN   (question 1)
→ optionally click mother location          (question 2)
→ autosave session CSV; resume later
→ export Fiji-compatible early buds / mother centroid tables
```

Out of scope for v0: ROI propagation editor, mother-ranker scope review,
bud-like exclusion tool, TAP residual overlays.

## Install

```bash
pip install -r requirements-manual-annotation.txt
```

## Demo (mock data)

```bash
python -m manual_annotation demo --out /tmp/manual_annotation_demo
```

Headless smoke (no window loop):

```bash
QT_QPA_PLATFORM=offscreen python -m manual_annotation demo --out /tmp/ma_demo --no-show
```

## Annotate a real movie

```bash
python -m manual_annotation launch \
  --movie /path/to/mov1.tif \
  --events /path/to/mov_1/early_manual_buds.csv \
  --session /path/to/mov_1/mov1_manual_annotation_session.csv
```

## Keyboard shortcuts

| Key | Action |
|-----|--------|
| `Y` | Real budding event |
| `N` | Not a budding event |
| `U` | Uncertain |
| `M` | Arm mother pick (then click) |
| `←` / `→` | Previous / next event |
| `Enter` | Save and advance |

## Outputs

| File | Role |
|------|------|
| `*_manual_annotation_session.csv` | Autosave / resume (keeps `is_budding` and mother fields **separate**) |
| `early_manual_buds.csv` (via `export`) | Fiji/pipeline-compatible bud points with numeric `event_id` |
| `mother_centroid_annotations.csv` (via `export`) | Compatible with propagate macro input |

```bash
python -m manual_annotation export --session /path/to/session.csv
```

Frame indices in all CSVs are **1-based**.

## Layout

```text
manual_annotation/
  app.py           CLI
  io.py            TIFF + CSV IO / exporters
  project.py       project loading
  viewer.py        Napari UI
  annotation.py    session state
  schemas.py       column contracts
  geometry.py      ROI helpers
  mock_data.py     synthetic demo movie
```
