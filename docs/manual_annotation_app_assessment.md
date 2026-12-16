# Manual annotation app assessment

**Code findings** are marked as such. **Design recommendations** are marked separately.

Companion workflow map: [`manual_annotation_current_workflow.md`](./manual_annotation_current_workflow.md).

**Constraint honored:** no ImageJ scripts were modified, disabled, or replaced in this assessment.

---

## 1. Current ImageJ workflow

**From code (`scripts/imagej/README.md` + macros):** annotators create spatial ground truth in Fiji, then the Python pipeline consumes the CSVs.

```text
open brightfield TIFF stack
→ click buds (Results → early_manual_buds.csv)
→ draw mother oval per bud (mother_centroid_annotations.csv)
→ propagate/adjust bud+mother ROIs on [t−3, t+5]
   (bud_mother_rois_propagated_long.csv)
→ mark mother-ranker scope (annotation_status)
→ optional bud-like FP exclusions
→ [Python] map mother ROIs → manual_mother_cell_id via cell tracks
```

This is **ground-truth authoring**, not review of automatic budding candidates. ImageJ never loads `budding_annotations.csv`, cell masks, or TAP residuals.

---

## 2. Script inventory

| Script | Role in chain |
|--------|----------------|
| `bud_annotation.ijm` | Click buds → Results / `early_manual_buds.csv` |
| `annotate_mother_centroids_from_bud_csv.ijm` | Mother ROI at birth → `mother_centroid_annotations.csv` |
| `annotate_mother_centroids_multiframe_from_bud_csv.ijm` | Alt. multi-frame mother points |
| `propagate_existing_bud_mother_rois.ijm` | Long ROI table (pipeline input) |
| `mark_mother_ranker_scope_from_propagated_long.ijm` | Ranker in/out scope |
| `bud_like_exclusion_annotation.ijm` | Precision exclusions |

Full I/O detail: workflow map §A.

---

## 3. Current inputs and outputs

### Required validation-store outputs (pipeline)

From `docs/DATA_LAYOUT.md` / `pipeline/validation_paths.py`:

| File | Produced by | Consumed for |
|------|-------------|--------------|
| `early_manual_buds.csv` | Step 1 (+ manual export) | Bud detection recall/precision vs pipeline events |
| `bud_mother_rois_propagated_long.csv` | Steps 2–5 | Mother training (Step 6) and mother validation (Step 8) |
| `manual_bud_like_exclusions.csv` (optional) | Exclusion macro | Forgive bud-like FPs in Step 8 precision |

### Intermediate (not required by `validate_user_inputs.py`)

| File | Role |
|------|------|
| `mother_centroid_annotations.csv` | Input to propagate |
| `mother_centroid_points_long.csv` | Alt path; not preferred schema |

### Movie input

- **Code/docs:** `$BUDDING_DATA_ROOT/movN.tif`; macros open whatever TIFF the user picks.
- **Assumption:** annotator works on a **single-channel (or already-split) stack** where slice index = time.
- **Pipeline:** often `(T,Y,X)` or `(T,C,Y,X)` with `channel_index=0` (`load_bf_stack`).

---

## 4. Current manual steps

| Stage | Annotator actions |
|-------|-------------------|
| Buds | Navigate frames; click bud; manage optional cell counter; **manually export** Results CSV |
| Mother | Draw oval on mother; OK / skip per event |
| Propagate | Adjust preloaded ROIs; OK **per frame** in window |
| Scope | Choose in-scope / out-of-scope / skip per anchor |
| Exclusions | Click non-buds; write CSV |

---

## 5. Format / indexing assumptions

| Convention | Current behaviour |
|------------|-------------------|
| Frames | **1-based** in all current macros (`zeroBasedFrames=false`) |
| Legacy | Some old CSVs: `annotated_slice = annotated_frame + 1` |
| Bud click `t` | `getCursorLoc` (0-based) **+ 1** |
| Coordinates | ImageJ pixel coords; ROI centroid = bounds center |
| Mother identity in CSV | Spatial ROI / centroid — **not** `cell_id` |
| `annotation_status` (Fiji) | `mother_anchored` \| `out_of_scope_mother_ranker` |
| Propagation window | `[t−3, t+5]` |

See workflow map §E for ambiguities (especially early-buds event-id column vs categorical `Event`).

---

## 6. Problems / limitations of the existing workflow

**From code / UX implied by macros:**

1. Five (+1 alt) entry points; repeated file dialogs.
2. Bud macro does not write `early_manual_buds.csv` (export gap).
3. Propagate is OK-bound per frame → slow and fatiguing.
4. No live cell IDs / masks → mother errors deferred to Python matching.
5. No project-level resume UI for bud clicking.
6. Scientific questions split awkwardly: bud truth vs mother space vs ranker scope vs FP exclusions.
7. Not suitable as-is for “review automatic detections” without new logic.

---

## 7. Option A — unified ImageJ/Fiji macro/plugin

| Criterion | Assessment |
|-----------|------------|
| Effort | **Low–medium** to wrap existing macros in one menu with shared dialogs; **medium–high** for polished UI (ImageJ dialogs are limited). |
| Reuse | **Excellent** — can call/port existing `.ijm` logic almost verbatim. |
| Image / ROI | **Excellent** — native TIFF stacks, ROI Manager, overlays. |
| Shortcuts | Good enough via macro bindings. |
| Maintenance | Still ImageJ-macro language; harder testing/CI than Python. |
| Portability | Requires Fiji install; fine for bioimage labs. |
| Polished annotation UI | Weak (modal `waitForUser` loops). |
| Pipeline integration | Write same CSVs → **best short-term compatibility**. |

**Feasible:** yes, as a single “Budding annotation toolkit” macro that runs stages 1→5 with shared movie handle and autosave paths.

**Limitation:** does not by itself fix cell-ID feedback unless the plugin also loads `regions.csv` / masks (non-trivial in pure `.ijm`).

---

## 8. Option B — standalone Python application

| Criterion | Assessment |
|-----------|------------|
| Effort | **Medium** for a minimal event navigator; **higher** for full ROI-propagate parity. |
| Reuse | Can reuse existing Python: `propagated_roi_anchors`, `derive_cell_id_at_birth_frame`, validation path resolvers. ImageJ geometry logic reimplemented once in a neutral module. |
| TIFF | `tifffile` + lazy/memmap; proven in this repo. |
| GUI quality | Depends on toolkit (below). |
| Integration | Native with pipeline; easiest to unit-test schemas. |
| Maintenance | Aligns with repo language; CI-friendly. |

### Framework comparison (this task)

| Framework | Fit for this annotation task |
|-----------|------------------------------|
| **Napari** | Strong for T,Y,X movies, labels, overlays, points, dock widgets, key bindings. Good default for scientific image annotation. Plugin or `napari.Viewer` app both viable. |
| **PyQt / PySide** | Maximum control (tables, wizards, autosave UX); more code for image+overlay interaction unless paired with napari or pyqtgraph. |
| **Tkinter** | Too weak for large TIFF + mask overlays as primary tool. |
| **Streamlit / Gradio** | Poor for dense keyboard/mouse ROI work and large stack scrubbing; better for demos/reports. |
| **matplotlib GUI** | Prototype-only; not ideal for sustained annotation. |

**Design recommendation:** Python is the strongest **long-term** home because mother `cell_id` derivation and CSV schemas already live in Python.

---

## 9. Option C — standalone C++ application

| Criterion | Assessment |
|-----------|------------|
| Performance | Unneeded: bottleneck is human decisions, not TIFF decode for typical yeast movies. |
| TIFF / GUI | Possible (Qt + libtiff/OpenCV) but large engineering cost. |
| Pipeline integration | Extra bridge to Python CSVs; duplicates schema logic. |
| Maintenance / portability | Highest burden for this lab’s stack. |

**Recommendation:** **Do not** choose C++ for this problem unless a hard deployment constraint appears. Speed alone is not a reason.

---

## 10. Napari feasibility

| Capability | Napari support | Notes for this workflow |
|------------|----------------|-------------------------|
| Time slider | Yes | Native dims |
| Large TIFFs | Partial–good | Use multiscale / memmap; may need custom loader for huge stacks |
| Mask labels | Yes | `Labels` layer for cells/buds |
| Multiple image layers | Yes | BF + optional TAP residual later |
| Candidate overlays | Yes | Shapes / labels / points |
| Point annotations | Yes | Bud clicks |
| Click-to-select labelled cells | Yes | Labels pick + mouse callbacks |
| Dock widgets | Yes | Event queue, YES/NO/UNCERTAIN, notes |
| Keyboard shortcuts | Yes | Viewer bindables |
| Custom event navigation | Yes | App-controlled `dims.current_step` + widget “next event” |

**What a Napari-based app would look like (design):**

- Layers: `brightfield`, optional `tap_residual`, `cell_labels`, `bud_mask`, `bud_points`, `mother_shapes`.
- Dock: event list from early buds **or** pipeline candidates; status fields for the two scientific questions; save path.
- Modes: **GT authoring** (compatible with current CSVs) vs **detection review** (new, optional).

Napari fits; pair with a thin non-GUI `manual_annotation/` package for IO/schemas so CLI conversion stays possible.

---

## 11. Comparison table

| Option | Development effort | Reuse current logic | GUI quality | TIFF support | Integration with pipeline | Maintenance | Recommendation |
|--------|--------------------|---------------------|-------------|--------------|---------------------------|-------------|----------------|
| A. Unified Fiji macro/plugin | Low–medium | Highest (macros) | Adequate, modal | Excellent in Fiji | Excellent (same CSVs) | Medium (macro language) | Best **lowest-risk / fastest** compatibility patch |
| B. Python app (Napari±PySide) | Medium | High (Python pipeline + reimplemented geometry) | High for image+labels | Excellent with care | Excellent | Best long-term | Best **long-term** |
| C. C++ app | High | Low | High if invested | High | Weak | Worst | **Not recommended** |
| D. Hybrid Python backend + Napari/PyQt UI | Medium | Highest overall | High | Excellent | Excellent | Best | **Preferred architecture** |

### Explicit tradeoffs

| Goal | Choice |
|------|--------|
| Fastest short-term | **Option A** — one Fiji entry point calling existing stages |
| Best long-term | **Option D / B** — Python IO + Napari (or Napari+PySide) UI |
| Lowest risk | Keep ImageJ scripts untouched; add **alternative** frontend that writes the same CSVs |
| Easiest for other researchers | Depends on audience: Fiji-familiar labs → A; Python/pipeline users → Napari app shipped with the repo |

---

## 12. Recommended architecture

**Design recommendation (after inspecting the workflow):**

1. **Preserve** all current `.ijm` scripts as the reference implementation.
2. **Prefer** a hybrid Python package as the new alternative frontend:

```text
manual_annotation/
    app.py           # entry: launch napari (or Qt shell)
    io.py            # read/write early buds, mother, propagated, exclusions
    project.py       # movie + CSV paths, resume state
    viewer.py        # napari layers / keybindings
    annotation.py    # session state: bud truth + mother + scope
    schemas.py       # column contracts, 1-based frame helpers
    geometry.py      # ROI bounds ↔ centroid/radius (parity with .ijm)
    cell_lookup.py   # thin wrapper around derive_cell_id_at_birth_frame (optional live)
```

Suggested stack: **napari**, **tifffile**, **numpy**, **pandas**, optional **PySide6** for richer forms.

3. **Two annotation questions must remain separate** in any new UI/schema:

| Question | Suggested field | Must not collapse into |
|----------|-----------------|------------------------|
| Is this a budding event? | `is_budding` ∈ {yes, no, uncertain} **or** keep current “presence in early_manual_buds” + exclusions | Mother id |
| Which cell is the mother? | spatial ROI **and/or** `manual_mother_cell_id` | Bud yes/no |

Plus existing orthogonal field: `annotation_status` for ranker scope.

4. **Compatibility-first outputs:** write `early_manual_buds.csv` and `bud_mother_rois_propagated_long.csv` in the schemas the pipeline already reads; keep ImageJ usable in parallel.

---

## 13. Migration strategy

1. **Phase 0 (this doc):** map workflow; no behaviour change. ✅
2. **Phase 1:** implement `manual_annotation/io.py` + `schemas.py` that round-trip existing CSVs (unit tests against fixtures + golden headers). ✅ (`manual_annotation/`)
3. **Phase 2:** minimal Napari prototype (below) for bud click + mother select + autosave; still write Fiji-compatible tables. ✅ (`python -m manual_annotation demo`)
4. **Phase 3:** optional live cell-label picking (`manual_mother_cell_id`) **in addition to** spatial ROI columns so Step 8 can skip or cross-check derivation.
5. **Phase 4:** optional “detection review” mode reading `annotations/budding_annotations.csv` — **new product surface**, not a silent change to GT authoring.
6. Never delete ImageJ macros; document both frontends in `scripts/imagej/README.md` when the app lands.

---

## 14. Minimal prototype specification

**Goal:** prove the interaction loop, not full Fiji parity.

### In scope

```text
load movie (TIFF, channel 0 if TCYX)
load candidate list:
  - either early_manual_buds.csv
  - or a small mock CSV (x,y,t,event_id)
navigate to event birth frame
show temporal context (slider ± few frames)
show bud marker
mark is_budding: YES / NO / UNCERTAIN
if YES: select mother (click point or draw ellipse; optional labels pick)
autosave annotation table
resume from saved file
```

### Out of scope for v0

- Full `[t−3,t+5]` ROI propagation editor
- Ranker-scope review
- Bud-like exclusion tool
- TAP residual layer
- Perfect ImageJ ROI Manager parity

### Mock data

If real movies/CSVs are unavailable, use synthetic `(T,Y,X)` arrays + a 5-row event table. Repo `fixtures/smoke/` TIFFs are empty placeholders and are **not** suitable without replacement.

### Success criteria

- Round-trip CSV readable by `pipeline.validation_paths` / loaders without renaming columns by hand.
- Frame indices remain 1-based in files.
- Bud decision and mother identity stored as distinct columns.

---

## 15. Backward-compatibility considerations

| Topic | Guidance |
|-------|----------|
| ImageJ scripts | Leave intact; app is an **alternative frontend**. |
| `bud_mother_rois_propagated_long.csv` | Prefer writing the same column set as `propagate_existing_bud_mother_rois.ijm`. |
| `early_manual_buds.csv` | Prefer columns consumable by `_load_manual_bud_points` (**numeric event id**, `x`, `y`, `t`). If writing ImageJ-like `Event,Cell,x,y,t`, also include a numeric id column (e.g. leading index or `event_id`) — **code finding:** categorical `Event` alone is insufficient for the Python loader. |
| Mother cell id | Spatial ROI remains source of truth for training path; optional `manual_mother_cell_id` is additive. |
| `annotation_status` | Keep Fiji values for ranker scope; do not overload with yes/no bud labels. |
| Frame convention | Do not reintroduce 0-based `annotated_frame` without `annotated_slice`. |
| Conversion | If a richer app schema is needed, provide `manual_annotation/io.py` converters ↔ Fiji CSVs rather than changing consumers first. |

---

## 16. Unresolved questions / ambiguous behaviour

**Flagged from existing scripts (code findings):**

1. **`bud_annotation.ijm` never writes `early_manual_buds.csv`.** Export is a manual ImageJ Results save; shortcut `[e]` only prints the log.
2. **Channel math inconsistency:** Bud uses `t+1`; Cytokinesis/Death/Washed use `t/channels+1` with default `channels=3`.
3. **Event id for bud GT:** mother macros use CSV **line index** as `anchor_index`; bud validation loader wants a **numeric** event column. Exact on-disk format of production `early_manual_buds.csv` (leading ImageJ index vs `Cell` vs other) is not fully determined from macros alone; smoke fixtures use a third schema (`movie,frame,event_id` without coordinates).
4. **`annotation_status` vocabulary clash:** Fiji scope review writes `mother_anchored` / `out_of_scope_mother_ranker`, while some mother-assignment feature configs mention `accepted_prediction` / `candidate_override` — different labeling paths; a unified app must not mix them silently.
5. **Scope macro draws rectangles; others use ovals** — geometry differs slightly for display/placement.
6. **Multiframe mother points CSV** is not wired as the preferred pipeline input; relationship to propagate output is documentation-only.
7. **Resume behaviour** after crash mid-propagate relies on incremental `File.saveString` of a growing CSV; partial last event may be incomplete depending on when the process died.
8. **No explicit brightfield-split step in macros** — assumes user already opened the correct stack/channel.

---

## Verdict

**Yes** — the multi-script ImageJ workflow can be turned into one coherent standalone annotation application, best as a **Python + Napari (hybrid) alternative frontend** that:

- reproduces the current GT-authoring data flow and CSV contracts;
- optionally improves UX with live cell labels and autosave;
- keeps ImageJ macros available unchanged;
- treats “is budding?” and “which mother?” as separate stored decisions.

**Short-term lowest risk:** unified Fiji launcher (Option A) without removing scripts.  
**Long-term best balance:** Option D (Python backend + Napari/PyQt UI) with compatibility writers for existing pipeline inputs.
