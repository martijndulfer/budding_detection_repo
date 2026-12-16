# Manual annotation v2.1 — user guide

Local Napari desktop app for **independent manual ground truth** of yeast budding.
No TAP, detections, Cellpose, or lineage models are loaded.

## Launch (Ubuntu)

From your local clone (example path `~/PycharmProjects/bud_detection`):

```bash
cd ~/PycharmProjects/bud_detection
git fetch origin
git checkout cursor/manual-annotation-v2-1-stabilization-3abe
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-manual-annotation.txt
bash launch_manual_annotation.sh
# or:
PYTHONPATH=. python -m manual_annotation_v2 demo --out ./manual_annotation_v2_demo
```

Create / open a real movie:

```bash
PYTHONPATH=. python -m manual_annotation_v2 launch \
  --movie /path/to/movie.tif \
  --project /path/to/movie_manual_project \
  --channel 0 \
  --axes TCYX
```

Resume by repeating `launch --project ...` (movie interpretation is stored in `project.json`).

## Four stages

### Stage 1 — Budding events

1. Scrub frames (←/→ or Napari slider).
2. Draw a new ellipse on layer **`temp_new_bud`**.
3. **Capture temp bud** → **Add event from temp bud**.
4. Optionally **Mark frame reviewed → next**.
5. Use **Delete event** for mistakes.

Do not assign mothers here.

### Stage 2 — Mother assignment

1. Navigate events with `[` / `]`.
2. Draw mother on **`temp_new_mother`**, then **Capture mother**.
3. Choose PRESENT+confidence or ABSENT+confidence.
4. The app **never invents** a mother ROI. Without a captured ROI, PRESENT is refused.

### Stage 3 — Propagation / verification

1. **Init ROI windows** (bud `[t..t+3]`, mother `[t-3..t+3]`, clipped).
2. Use the **displayed** Napari frame for edits (slider is authoritative).
3. Confirm, correct, mark absent, copy previous, or restore from birth.
4. Copied ROIs start as `review_status=pending` until you confirm/correct them.

### Stage 4 — Review / export

1. Toggle suspicious + edit notes in the project CSVs / UI.
2. Export:

```bash
PYTHONPATH=. python -m manual_annotation_v2 export --project /path/to/project
```

## Shortcuts

| Key | Action | Stage |
|-----|--------|-------|
| `1`–`4` | Switch stage | all |
| `←` / `→` | Frame | all |
| `[` / `]` | Event | all |
| `Enter` | Confirm ROI / mark frame reviewed | 3 / 1 |
| `B` / `M` | Edit bud / mother | 3 |
| `X` | Mark absent | 3 |
| `R` | Restore from birth | 3 |
| `C` | Copy previous ROI | 3 |
| `S` | Toggle suspicious | 2–4 |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / redo | all |

## Demo safety

```bash
python -m manual_annotation_v2 demo --out /tmp/manual_annotation_v2_demo
```

Re-running **reopens** the existing project. Use `--reset` only when you intend to wipe it.

## Scientific rules (short)

- Mothers are only PRESENT when you drew/captured them.
- Birth-frame bud ROI geometry is authoritative for centroids/exports.
- Absent birth bud → early export skips that event (no stale centroid).
- Event-level mother ABSENT invalidates all mother ROI instances (after confirm).
- Frame review is explicit — browsing does not auto-mark reviewed.
