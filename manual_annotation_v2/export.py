"""Exports and validation for manual annotation projects."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .frames import bud_window, mother_window
from .historical import source_row_for_event
from .schemas import (
    PROPAGATED_LONG_EXTRA_COLUMNS,
    SCOPE_TO_ANNOTATION_STATUS,
    MotherStatus,
    ObjectType,
    ReviewStatus,
)
from .store import AnnotationStore, _as_bool
from .workflow import event_completion
import math


def _legacy_cell(ev) -> object:
    cell = ev.get("legacy_cell")
    if cell is None or (isinstance(cell, float) and math.isnan(cell)):
        return ""
    try:
        if pd.isna(cell):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(cell).strip()
    if text == "" or text.lower() == "nan" or text == "<NA>":
        return ""
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return text


def export_early_manual_buds(
    store: AnnotationStore,
    path: str | Path,
    *,
    require_complete: bool = False,
) -> Path:
    """Write Fiji-like early buds using **birth-frame ROI** as coordinate source."""
    path = Path(path)
    rows = []
    for _, ev in store.active_events().iterrows():
        eid = int(ev["event_id"])
        if require_complete and not event_completion(store, eid)["complete"]:
            continue
        t = int(ev["t_birth"])
        birth = store.get_roi(eid, ObjectType.BUD, t)
        roi = store.roi_from_row(birth) if birth is not None else None
        if roi is None:
            # Do not export stale event centroids when birth ROI is absent.
            continue
        cell = _legacy_cell(ev)
        rows.append(
            {
                "event_id": eid,
                "Event": "Bud",
                "Cell": eid if cell == "" else cell,
                "x": float(roi.cx),
                "y": float(roi.cy),
                "t": t,
            }
        )
    pd.DataFrame(
        rows, columns=["event_id", "Event", "Cell", "x", "y", "t"]
    ).to_csv(path, index=False)
    return path


def export_mother_centroid_annotations(
    store: AnnotationStore,
    path: str | Path,
    *,
    require_complete: bool = False,
) -> Path:
    path = Path(path)
    rows = []
    for _, ev in store.active_events().iterrows():
        if str(ev["mother_status"]) != MotherStatus.PRESENT.value:
            continue
        eid = int(ev["event_id"])
        if require_complete and not event_completion(store, eid)["complete"]:
            continue
        t = int(ev["t_birth"])
        bud = store.get_roi(eid, ObjectType.BUD, t)
        bud_roi = store.roi_from_row(bud) if bud is not None else None
        anchor_raw = ev.get("mother_anchor_frame")
        if anchor_raw is None or (isinstance(anchor_raw, float) and math.isnan(anchor_raw)):
            anchor = t
        else:
            try:
                anchor = int(anchor_raw)
            except (TypeError, ValueError):
                anchor = t
        mother = store.get_roi(eid, ObjectType.MOTHER, anchor)
        mother_roi = store.roi_from_row(mother) if mother is not None else None
        if bud_roi is None or mother_roi is None:
            continue
        scope = str(ev.get("mother_evaluation_scope", "unreviewed"))
        hist_status = SCOPE_TO_ANNOTATION_STATUS.get(scope, "")
        if not hist_status:
            hist_status = "mother_anchored"
        cell = _legacy_cell(ev)
        rows.append(
            {
                "event_id": eid,
                "Event": "Bud",
                "Cell": eid if cell == "" else cell,
                "x": float(bud_roi.cx),
                "y": float(bud_roi.cy),
                "t": t,
                "anchor_index": source_row_for_event(store, eid),
                "mother_x": float(mother_roi.cx),
                "mother_y": float(mother_roi.cy),
                "mother_frame": anchor,
                "mother_roi_x": float(mother_roi.x),
                "mother_roi_y": float(mother_roi.y),
                "mother_roi_w": float(mother_roi.w),
                "mother_roi_h": float(mother_roi.h),
                "mother_radius_px": 0.5 * max(float(mother_roi.w), float(mother_roi.h)),
                "mother_status": hist_status,
                "confidence": ev["confidence"],
                "suspicious": bool(ev["suspicious"]),
                "mother_evaluation_scope": scope,
            }
        )
    cols = [
        "event_id", "Event", "Cell", "x", "y", "t", "anchor_index",
        "mother_x", "mother_y", "mother_frame",
        "mother_roi_x", "mother_roi_y", "mother_roi_w", "mother_roi_h",
        "mother_radius_px", "mother_status", "confidence", "suspicious",
        "mother_evaluation_scope",
    ]
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
    return path


def export_manual_events(store: AnnotationStore, path: str | Path) -> Path:
    path = Path(path)
    rows = []
    for _, ev in store.active_events().iterrows():
        eid = int(ev["event_id"])
        comp = event_completion(store, eid)
        t = int(ev["t_birth"])
        birth = store.get_roi(eid, ObjectType.BUD, t)
        roi = store.roi_from_row(birth) if birth is not None else None
        rows.append(
            {
                "movie": store.movie_name,
                "event_id": eid,
                "t_birth": t,
                "bud_centroid_x": float(roi.cx) if roi else pd.NA,
                "bud_centroid_y": float(roi.cy) if roi else pd.NA,
                "mother_status": ev["mother_status"],
                "confidence": ev["confidence"],
                "suspicious": bool(ev["suspicious"]),
                "notes": ev.get("notes", ""),
                "annotation_complete": comp["complete"],
            }
        )
    cols = [
        "movie", "event_id", "t_birth", "bud_centroid_x", "bud_centroid_y",
        "mother_status", "confidence", "suspicious", "notes", "annotation_complete",
    ]
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
    return path


def export_manual_rois(store: AnnotationStore, path: str | Path) -> Path:
    path = Path(path)
    rows = []
    for _, ev in store.active_events().iterrows():
        eid = int(ev["event_id"])
        t = int(ev["t_birth"])
        for _, row in store.rois_for_event(eid).iterrows():
            fr = int(row["frame"])
            rows.append(
                {
                    "movie": store.movie_name,
                    "event_id": eid,
                    "object_type": row["object_type"],
                    "frame": fr,
                    "relative_frame": fr - t,
                    "present": bool(row["present"]),
                    "roi_type": row.get("roi_type", "ellipse"),
                    "x": row.get("x"),
                    "y": row.get("y"),
                    "w": row.get("w"),
                    "h": row.get("h"),
                    "cx": row.get("cx"),
                    "cy": row.get("cy"),
                    "roi_source": row.get("roi_source", ""),
                    "review_status": row.get("review_status", ""),
                }
            )
    cols = [
        "movie", "event_id", "object_type", "frame", "relative_frame", "present",
        "roi_type", "x", "y", "w", "h", "cx", "cy", "roi_source", "review_status",
    ]
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
    return path


def export_frame_review(store: AnnotationStore, path: str | Path) -> Path:
    path = Path(path)
    rows = []
    for f in range(1, store.n_frames + 1):
        rows.append(
            {
                "movie": store.movie_name,
                "frame": f,
                "reviewed": store.is_frame_reviewed(f),
                "reviewed_at": (
                    store.frame_review.loc[
                        pd.to_numeric(store.frame_review["frame"], errors="coerce") == f,
                        "reviewed_at",
                    ].iloc[-1]
                    if not store.frame_review.empty
                    and (
                        pd.to_numeric(store.frame_review["frame"], errors="coerce") == f
                    ).any()
                    else ""
                ),
            }
        )
    pd.DataFrame(rows, columns=["movie", "frame", "reviewed", "reviewed_at"]).to_csv(
        path, index=False
    )
    return path


def export_bud_like_exclusions(store: AnnotationStore, path: str | Path) -> Path:
    """Write ImageJ-compatible manual_bud_like_exclusions.csv."""
    path = Path(path)
    rows = []
    for _, row in store.exclusions.iterrows():
        rows.append(
            {
                " ": int(row["exclusion_id"]),
                "Event": row.get("event", "NotABud"),
                "Category": row.get("category", "not_a_bud"),
                "x": float(row["x"]),
                "y": float(row["y"]),
                "t": int(row["t"]),
            }
        )
    pd.DataFrame(
        rows, columns=[" ", "Event", "Category", "x", "y", "t"]
    ).to_csv(path, index=False)
    return path


def export_propagated_long(store: AnnotationStore, path: str | Path) -> Path:
    """Write bud_mother_rois_propagated_long.csv (v2 windows, historical columns).

    Temporal windows (INTENTIONALLY_CHANGED vs ImageJ):
      bud:    t .. t+3
      mother: t-3 .. t+3
    ImageJ used mother t-3 .. t+5. Extra historical frames are not fabricated.
    """
    path = Path(path)
    rows = []
    for _, ev in store.active_events().iterrows():
        eid = int(ev["event_id"])
        t = int(ev["t_birth"])
        bud_birth = store.get_roi(eid, ObjectType.BUD, t)
        bud_roi = store.roi_from_row(bud_birth) if bud_birth is not None else None
        if bud_roi is None:
            continue
        cell = _legacy_cell(ev)
        src = source_row_for_event(store, eid)
        scope = str(ev.get("mother_evaluation_scope", "unreviewed"))
        ann_status = SCOPE_TO_ANNOTATION_STATUS.get(scope, "")
        mother_status_ev = str(ev["mother_status"])

        # Union of frames in either window for long format
        frames = sorted(
            set(bud_window(t, n_frames=store.n_frames))
            | set(mother_window(t, n_frames=store.n_frames))
        )
        for f in frames:
            bud_row = store.get_roi(eid, ObjectType.BUD, f)
            mother_row = store.get_roi(eid, ObjectType.MOTHER, f)

            if f < t:
                bud_status = "not_saved_pre_birth"
                bx = by = brx = bry = brw = brh = br = ""
            elif bud_row is not None and _as_bool(bud_row.get("present")):
                broi = store.roi_from_row(bud_row)
                if broi is None:
                    bud_status = "missing"
                    bx = by = brx = bry = brw = brh = br = ""
                else:
                    bud_status = "bud_roi"
                    bx, by = broi.cx, broi.cy
                    brx, bry, brw, brh = broi.x, broi.y, broi.w, broi.h
                    br = 0.5 * max(broi.w, broi.h)
            elif bud_row is not None and not _as_bool(bud_row.get("present")):
                bud_status = "absent"
                bx = by = brx = bry = brw = brh = br = ""
            else:
                bud_status = "missing"
                bx = by = brx = bry = brw = brh = br = ""

            if mother_status_ev == MotherStatus.ABSENT.value:
                m_status = "not_applicable"
                mx = my = mrx = mry = mrw = mrh = mr = ""
            elif mother_row is not None and _as_bool(mother_row.get("present")):
                mroi = store.roi_from_row(mother_row)
                if mroi is None:
                    m_status = "missing"
                    mx = my = mrx = mry = mrw = mrh = mr = ""
                else:
                    m_status = "mother_roi"
                    mx, my = mroi.cx, mroi.cy
                    mrx, mry, mrw, mrh = mroi.x, mroi.y, mroi.w, mroi.h
                    mr = 0.5 * max(mroi.w, mroi.h)
            elif mother_row is not None and not _as_bool(mother_row.get("present")):
                m_status = "absent"
                mx = my = mrx = mry = mrw = mrh = mr = ""
            else:
                m_status = "missing"
                mx = my = mrx = mry = mrw = mrh = mr = ""

            rows.append(
                {
                    "Event": "Bud",
                    "Cell": eid if cell == "" else cell,
                    "x": float(bud_roi.cx),
                    "y": float(bud_roi.cy),
                    "t": t,
                    "event_id": eid,
                    "source_row_index": src,
                    "anchor_t": t,
                    "annotated_frame": f,
                    "annotated_slice": f,
                    "bud_x_frame": bx,
                    "bud_y_frame": by,
                    "bud_roi_x": brx,
                    "bud_roi_y": bry,
                    "bud_roi_w": brw,
                    "bud_roi_h": brh,
                    "bud_radius_px": br,
                    "bud_status": bud_status,
                    "mother_x_frame": mx,
                    "mother_y_frame": my,
                    "mother_roi_x_frame": mrx,
                    "mother_roi_y_frame": mry,
                    "mother_roi_w_frame": mrw,
                    "mother_roi_h_frame": mrh,
                    "mother_radius_px_frame": mr,
                    "mother_status_frame": m_status,
                    "annotation_status": ann_status,
                }
            )
    base = ["Event", "Cell", "x", "y", "t", "event_id"]
    cols = base + list(PROPAGATED_LONG_EXTRA_COLUMNS)
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
    return path


def validate_project(store: AnnotationStore) -> dict[str, Any]:
    """Return a validation report (errors / warnings)."""
    errors: list[str] = []
    warnings: list[str] = []
    events = store.active_events()
    if not events.empty and events["event_id"].duplicated().any():
        errors.append("Duplicate event_id values in active events")

    for _, ev in events.iterrows():
        eid = int(ev["event_id"])
        t = int(ev["t_birth"])
        if t < 1 or t > store.n_frames:
            errors.append(f"event {eid}: t_birth {t} out of range")
        birth = store.get_roi(eid, ObjectType.BUD, t)
        if birth is None or not _as_bool(birth.get("present")):
            warnings.append(f"event {eid}: missing present birth-frame bud ROI")
        status = str(ev["mother_status"])
        if status == MotherStatus.PRESENT.value:
            anchor_raw = ev.get("mother_anchor_frame")
            try:
                anchor = int(anchor_raw) if anchor_raw is not None and str(anchor_raw) != "" and not (
                    isinstance(anchor_raw, float) and math.isnan(anchor_raw)
                ) else t
            except (TypeError, ValueError):
                anchor = t
            m = store.get_roi(eid, ObjectType.MOTHER, anchor)
            if m is None or not _as_bool(m.get("present")):
                errors.append(
                    f"event {eid}: mother_status=present but mother ROI absent at "
                    f"mother_anchor_frame={anchor}"
                )
        if status == MotherStatus.ABSENT.value:
            mothers = store.rois_for_event(eid, ObjectType.MOTHER)
            if not mothers.empty and mothers["present"].map(_as_bool).any():
                errors.append(
                    f"event {eid}: mother_status=absent but present mother ROI rows remain"
                )
        if status != MotherStatus.UNASSIGNED.value and str(ev["confidence"]) == "unassigned":
            errors.append(f"event {eid}: mother assigned without confidence")

        # Window checks
        for obj, frames in (
            (ObjectType.BUD, bud_window(t, n_frames=store.n_frames)),
            (ObjectType.MOTHER, mother_window(t, n_frames=store.n_frames)),
        ):
            if status == MotherStatus.ABSENT.value and obj is ObjectType.MOTHER:
                continue
            for f in frames:
                row = store.get_roi(eid, obj, f)
                if row is None:
                    warnings.append(f"event {eid}: missing {obj.value} ROI row at frame {f}")
                elif _as_bool(row.get("present")) and str(row.get("review_status")) == ReviewStatus.PENDING.value:
                    warnings.append(
                        f"event {eid}: unreviewed copied {obj.value} ROI at frame {f}"
                    )

    # Duplicate event/object/frame
    if not store.rois.empty:
        key = store.rois.assign(
            event_id=pd.to_numeric(store.rois["event_id"], errors="coerce"),
            frame=pd.to_numeric(store.rois["frame"], errors="coerce"),
        )
        dups = key.duplicated(subset=["event_id", "object_type", "frame"], keep=False)
        if dups.any():
            errors.append("Duplicate event/object/frame ROI rows")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "n_events": int(len(events)),
        "n_frames_reviewed": store.reviewed_frame_count(),
        "n_frames": store.n_frames,
    }


def export_summary(store: AnnotationStore, path: str | Path) -> Path:
    path = Path(path)
    report = validate_project(store)
    payload = {
        "movie": store.movie_name,
        "schema_version": store.schema_version,
        "app_version": store.app_version,
        "validation": report,
        "movie_config": store.movie_config.to_dict(),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path
