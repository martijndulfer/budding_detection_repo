# Manual annotation v2.1 — validation report

Date: 2026-12-16 (Europe/Amsterdam)

## Environment

- Cloud agent Ubuntu Linux, Python 3.12
- Packages: napari, tifffile, pandas, numpy, pytest
- Branch: `cursor/manual-annotation-v2-1-stabilization-3abe`

## Automated tests executed

```bash
PYTHONPATH=. python3 -m pytest \
  tests/manual_annotation_v2/ \
  tests/test_manual_annotation_v2_workflow.py -v
```

**Result: all collected backend/controller tests PASSED** (44+ after suite expansion).

### Coverage vs mandatory regressions (Part 9.1)

| # | Requirement | Status |
|---|-------------|--------|
| 1 | No invented mother ROI | PASS |
| 2 | Pending mother cannot leak between events | PASS |
| 3 | Add twice cannot duplicate via temp consume | PASS (controller) |
| 4 | Corrected birth coords in exports | PASS |
| 5 | Native slider frame sync | PASS (controller dims) |
| 6 | ROI removal only displayed frame/object | PASS |
| 7 | Mother ABSENT invalidates mother ROIs | PASS |
| 8 | Birth frame updates windows | PASS |
| 9 | Removed ROI absent after reopen | PASS |
| 10 | Propagation does not recreate removed | PASS |
| 11 | Navigating away persists edits | PARTIAL (persist hook unit-covered; full GUI drag NOT TESTED) |
| 12 | Reopen restores workflow position | PASS |
| 13 | Reopen restores brightfield channel | PASS |
| 14 | Demo twice does not destroy | PASS |
| 15 | Deleted events excluded from exports | PASS |
| 16 | Propagated ROIs start unreviewed | PASS |
| 17 | Confirmed/corrected retain status | PASS |
| 18 | Frame review survives reopen | PASS |
| 19 | Suspicious/notes persist | PASS (workflow + e2e) |
| 20 | Keyboard cannot modify unrelated stages | PASS (gated handlers) |
| 21 | Interrupted save does not corrupt | PASS |
| 22 | Empty exports have headers | PASS |
| 23 | No automatic prediction files required | PASS |

### Movie-format tests

TYX, TCYX, CTYX, TYXC, TZYX, TCZYX, QYX/CYX rejection, interleaved incomplete pages, persisted channel — **PASS**.

ImageJ hyperstack fixture with full IJ metadata tags: **NOT TESTED** as a dedicated fixture (plain ImageJ write of TYX is treated as mislabeled CYX and resolved to TYX).

### End-to-end

Five-event scenario (confident / ambiguous / absent / frame-absent mother / suspicious), birth-frame correction, delete accidental event, mid-session reopen, export validation — **PASS**.

## NOT TESTED (explicit)

| Item | Reason |
|------|--------|
| Interactive Napari GUI (draw/move/resize with mouse) | Headless cloud VM: Qt/EGL/xcb limitations; offscreen viewer often SIGSEGV |
| Temporal thumbnail strip UI | Deferred (P2 optional) |
| Full stage-filtered dock rebuild (hide unused buttons) | Controls remain listed; actions/keys are stage-gated |
| PyInstaller packaging | Assessed only; local venv + launcher prioritized |
| Real Hábrók / production TIFF files | Synthetic fixtures + encoded pixels used instead |
| Screenshots of each stage | GUI display unavailable in this environment |

Headless smoke that **was** exercised:

```bash
QT_QPA_PLATFORM=offscreen PYTHONPATH=. python -m manual_annotation_v2 demo --out /tmp/mav2_val --no-show
```

## Remaining known limitations

1. Mother temporal window still differs from Fiji (`[t−3,t+3]` vs `[t−3,t+5]`).
2. Dock still shows many buttons; stage gating is behavioural, not a minimal visible set.
3. No import dialog GUI yet — axes/channel via CLI `--axes` / `--channel`.
4. Undo stack is in-memory for the session (persisted state is disk snapshot, not undo history).
5. Interactive GUI regression suite remains to be run on a local Ubuntu desktop with display.

## Acceptance stance

Backend scientific-correctness P0 items are fixed and regression-tested. A researcher can create/resume projects and export validated tables from the CLI/demo path. Interactive drawing should be verified once on a laptop with a working Napari display using `USER_GUIDE.md`.
