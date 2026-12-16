"""Exports and validation for manual annotation projects."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .frames import bud_window, mother_window
from .schemas import MotherStatus, ObjectType, ReviewStatus
from .store import AnnotationStore, _as_bool
from .workflow import event_completion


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
        rows.append(
            {
                "event_id": eid,
                "Event": "Bud",
                "Cell": eid,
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
        mother = store.get_roi(eid, ObjectType.MOTHER, t)
        mother_roi = store.roi_from_row(mother) if mother is not None else None
        if bud_roi is None or mother_roi is None:
            continue
        rows.append(
            {
                "event_id": eid,
                "Event": "Bud",
                "Cell": eid,
                "x": float(bud_roi.cx),
                "y": float(bud_roi.cy),
                "t": t,
                "anchor_index": eid,
                "mother_x": float(mother_roi.cx),
                "mother_y": float(mother_roi.cy),
                "mother_frame": t,
                "mother_roi_x": float(mother_roi.x),
                "mother_roi_y": float(mother_roi.y),
                "mother_roi_w": float(mother_roi.w),
                "mother_roi_h": float(mother_roi.h),
                "mother_radius_px": 0.5 * max(float(mother_roi.w), float(mother_roi.h)),
                "mother_status": "mother_anchored",
                "confidence": ev["confidence"],
                "suspicious": bool(ev["suspicious"]),
            }
        )
    cols = [
        "event_id", "Event", "Cell", "x", "y", "t", "anchor_index",
        "mother_x", "mother_y", "mother_frame",
        "mother_roi_x", "mother_roi_y", "mother_roi_w", "mother_roi_h",
        "mother_radius_px", "mother_status", "confidence", "suspicious",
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
            m = store.get_roi(eid, ObjectType.MOTHER, t)
            if m is None or not _as_bool(m.get("present")):
                errors.append(f"event {eid}: mother_status=present but birth mother ROI absent")
            # Contradictory: present status but all mother rois absent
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
