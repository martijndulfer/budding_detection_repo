"""Stage logic: mothers, propagation, birth-frame changes (v2.1)."""

from __future__ import annotations

import pandas as pd

from .frames import bud_window, mother_window
from .geometry import EllipseRoi
from .schemas import (
    Confidence,
    MotherEvaluationScope,
    MotherStatus,
    ObjectType,
    ProjectMode,
    ReviewStatus,
    RoiSource,
)
from .store import AnnotationStore, _as_bool


class MotherAssignmentError(ValueError):
    """Raised when a mother cannot be assigned without inventing an ROI."""


def assign_mother(
    store: AnnotationStore,
    event_id: int,
    *,
    status: MotherStatus | str,
    confidence: Confidence | str,
    mother_roi: EllipseRoi | None = None,
    mother_anchor_frame: int | None = None,
    notes: str | None = None,
    confirm_invalidate: bool = False,
    autosave: bool = True,
) -> dict:
    """Set mother present/absent + human confidence. Never invents an ROI.

    ``mother_anchor_frame`` may differ from ``t_birth`` (ImageJ behaviour).
    The mother ROI is stored on the anchor frame, never silently remapped to
    the birth frame.
    """
    status = MotherStatus(status)
    confidence = Confidence(confidence)
    if status is MotherStatus.UNASSIGNED:
        raise ValueError("mother_status must be present or absent after assignment")
    if confidence is Confidence.UNASSIGNED:
        raise ValueError("confidence must be confident or ambiguous")
    if status is MotherStatus.PRESENT and mother_roi is None:
        raise MotherAssignmentError(
            "No mother ROI provided. Draw/capture a mother ROI before marking PRESENT."
        )

    event = store.get_event(event_id)
    t_birth = int(event["t_birth"])
    prev_status = MotherStatus(str(event["mother_status"]))
    info: dict = {
        "invalidated_mother_rois": 0,
        "warned": False,
        "mother_anchor_frame": None,
        "anchor_outside_window": False,
    }

    # Switching to ABSENT after prior present/propagation.
    if status is MotherStatus.ABSENT and prev_status is MotherStatus.PRESENT:
        present_mothers = store.rois_for_event(event_id, ObjectType.MOTHER)
        n_present = (
            int(present_mothers["present"].map(_as_bool).sum())
            if not present_mothers.empty
            else 0
        )
        if n_present > 0 and not confirm_invalidate:
            raise MotherAssignmentError(
                f"Event {event_id} has {n_present} present mother ROI(s). "
                "Pass confirm_invalidate=True to clear them when setting ABSENT."
            )
        info["warned"] = n_present > 0
        info["invalidated_mother_rois"] = store.invalidate_mother_rois(
            event_id, autosave=False
        )

    fields: dict = {
        "mother_status": status.value,
        "confidence": confidence.value,
    }
    if notes is not None:
        fields["notes"] = notes

    if status is MotherStatus.PRESENT and mother_roi is not None:
        anchor = int(mother_anchor_frame) if mother_anchor_frame is not None else t_birth
        if anchor < 1 or anchor > store.n_frames:
            raise ValueError(f"mother_anchor_frame {anchor} outside 1..{store.n_frames}")
        window = set(mother_window(t_birth, n_frames=store.n_frames))
        info["mother_anchor_frame"] = anchor
        info["anchor_outside_window"] = anchor not in window
        fields.update(
            {
                "mother_anchor_frame": anchor,
                "mother_anchor_x": mother_roi.cx,
                "mother_anchor_y": mother_roi.cy,
                "mother_evaluation_scope": MotherEvaluationScope.UNREVIEWED.value,
            }
        )
        if prev_status is MotherStatus.ABSENT:
            store.invalidate_mother_rois(event_id, autosave=False)
        store.update_event_fields(event_id, autosave=False, **fields)
        store.upsert_roi(
            event_id=event_id,
            object_type=ObjectType.MOTHER,
            frame=anchor,
            present=True,
            roi=mother_roi,
            roi_source=RoiSource.MANUAL,
            review_status=ReviewStatus.CORRECTED,
            autosave=False,
        )
    elif status is MotherStatus.ABSENT:
        fields.update(
            {
                "mother_anchor_frame": pd.NA,
                "mother_anchor_x": pd.NA,
                "mother_anchor_y": pd.NA,
                "mother_evaluation_scope": MotherEvaluationScope.NOT_APPLICABLE.value,
            }
        )
        store.update_event_fields(event_id, autosave=False, **fields)
        store.upsert_roi(
            event_id=event_id,
            object_type=ObjectType.MOTHER,
            frame=t_birth,
            present=False,
            roi=None,
            roi_source=RoiSource.MANUAL,
            review_status=ReviewStatus.NOT_APPLICABLE,
            autosave=False,
        )
    else:
        store.update_event_fields(event_id, autosave=False, **fields)

    if autosave:
        store.save()
    return info


def set_mother_evaluation_scope(
    store: AnnotationStore,
    event_id: int,
    scope: MotherEvaluationScope | str,
    *,
    reason: str = "",
    autosave: bool = True,
) -> None:
    """Independent of confidence / presence / suspicious."""
    scope = MotherEvaluationScope(scope)
    store.update_event_fields(
        event_id,
        mother_evaluation_scope=scope.value,
        mother_evaluation_reason=reason or "",
        autosave=autosave,
    )


def set_suspicious(
    store: AnnotationStore,
    event_id: int,
    suspicious: bool,
    *,
    notes: str | None = None,
    autosave: bool = True,
) -> None:
    fields: dict = {"suspicious": bool(suspicious)}
    if notes is not None:
        fields["notes"] = notes
    store.update_event_fields(event_id, autosave=autosave, **fields)


def change_birth_frame(
    store: AnnotationStore,
    event_id: int,
    new_t_birth: int,
    *,
    bud_roi: EllipseRoi | None = None,
    reinitialize_propagation: bool = True,
    confirm: bool = True,
    autosave: bool = True,
) -> dict:
    """Change birth frame, preserve event_id, rebuild ROI windows carefully."""
    new_t_birth = int(new_t_birth)
    if new_t_birth < 1 or new_t_birth > store.n_frames:
        raise ValueError(f"t_birth {new_t_birth} outside 1..{store.n_frames}")
    event = store.get_event(event_id)
    old_t = int(event["t_birth"])
    if old_t == new_t_birth and bud_roi is None:
        return {"changed": False}

    if bud_roi is None:
        existing = store.get_roi(event_id, ObjectType.BUD, old_t)
        bud_roi = store.roi_from_row(existing) if existing is not None else None
    if bud_roi is None:
        raise ValueError("bud_roi required to set a new birth frame")

    old_bud_frames = set(bud_window(old_t, n_frames=store.n_frames))
    old_mother_frames = set(mother_window(old_t, n_frames=store.n_frames))
    new_bud_frames = bud_window(new_t_birth, n_frames=store.n_frames)
    new_mother_frames = mother_window(new_t_birth, n_frames=store.n_frames)

    # Preserve overlapping frame rows (same absolute frame numbers).
    store.update_event_fields(
        event_id,
        t_birth=new_t_birth,
        bud_centroid_x=bud_roi.cx,
        bud_centroid_y=bud_roi.cy,
        autosave=False,
    )
    store.upsert_roi(
        event_id=event_id,
        object_type=ObjectType.BUD,
        frame=new_t_birth,
        present=True,
        roi=bud_roi,
        roi_source=RoiSource.MANUAL,
        review_status=ReviewStatus.CORRECTED,
        autosave=False,
    )

    # Invalidate obsolete frames (not in new windows).
    store.drop_rois_outside_windows(
        event_id,
        bud_frames=new_bud_frames,
        mother_frames=new_mother_frames,
        autosave=False,
    )

    result = {
        "changed": True,
        "old_t_birth": old_t,
        "new_t_birth": new_t_birth,
        "old_bud_frames": sorted(old_bud_frames),
        "new_bud_frames": new_bud_frames,
        "old_mother_frames": sorted(old_mother_frames),
        "new_mother_frames": new_mother_frames,
        "confirm": confirm,
    }

    if reinitialize_propagation and str(event["mother_status"]) != MotherStatus.UNASSIGNED.value:
        # Seed only missing slots; never overwrite existing present/absent decisions.
        initialize_propagation(store, event_id, force_missing_only=True, autosave=False)
        # Mark newly introduced frames as pending review.
        for f in new_bud_frames:
            if f not in old_bud_frames:
                row = store.get_roi(event_id, ObjectType.BUD, f)
                if row is not None and str(row.get("review_status")) == ReviewStatus.PENDING.value:
                    pass
                elif row is None:
                    continue
                else:
                    # ensure pending if just created as copy
                    if _as_bool(row.get("present")) and str(row.get("roi_source")) == "copied":
                        store.upsert_roi(
                            event_id=event_id,
                            object_type=ObjectType.BUD,
                            frame=f,
                            present=True,
                            roi=store.roi_from_row(row),
                            roi_source=RoiSource.COPIED,
                            review_status=ReviewStatus.PENDING,
                            autosave=False,
                            record_history=False,
                        )

    if autosave:
        store.save()
    return result


def _is_reviewed_present(row) -> bool:
    if row is None or not _as_bool(row.get("present")):
        return False
    return str(row.get("review_status")) in {
        ReviewStatus.CONFIRMED.value,
        ReviewStatus.CORRECTED.value,
    }


def _is_explicit_absent(row) -> bool:
    return row is not None and not _as_bool(row.get("present"))


def _seed_sequential(
    store: AnnotationStore,
    event_id: int,
    object_type: ObjectType,
    frames_ordered: list[int],
    seed_roi: EllipseRoi,
    seed_frame: int,
    *,
    force_missing_only: bool,
) -> int:
    """Walk frames in order; each pending slot copies the last present geometry."""
    created = 0
    last = seed_roi.copy()
    for frame in frames_ordered:
        existing = store.get_roi(event_id, object_type, frame)
        if _is_explicit_absent(existing):
            # Do not recreate absents; keep last for further frames.
            continue
        if _is_reviewed_present(existing):
            roi = store.roi_from_row(existing)
            if roi is not None:
                last = roi.copy()
            continue
        if existing is not None and force_missing_only:
            # Keep existing pending geometry but advance last from it if present.
            roi = store.roi_from_row(existing)
            if roi is not None:
                last = roi.copy()
            continue
        is_seed = frame == seed_frame
        store.upsert_roi(
            event_id=event_id,
            object_type=object_type,
            frame=frame,
            present=True,
            roi=last.copy(),
            roi_source=RoiSource.MANUAL if is_seed else RoiSource.COPIED,
            review_status=(
                ReviewStatus.CORRECTED if is_seed else ReviewStatus.PENDING
            ),
            autosave=False,
            record_history=False,
        )
        created += 1
    return created


def initialize_propagation(
    store: AnnotationStore,
    event_id: int,
    *,
    force_missing_only: bool = True,
    autosave: bool = True,
) -> dict[str, int]:
    """Seed ROI windows with ImageJ-like sequential copy from the last ROI.

    Buds: forward from ``t_birth`` through ``t+3``.
    Mothers: both directions from ``mother_anchor_frame`` within the
    ``[t-3, t+3]`` birth-relative window. If the anchor lies outside that
    window, the anchor ROI is retained and the nearest in-window edge is
    seeded from it (documented INTENTIONALLY_CHANGED vs Fiji window size).
    """
    event = store.get_event(event_id)
    if _as_bool(event.get("deleted")):
        raise ValueError("Cannot propagate a deleted event")
    t_birth = int(event["t_birth"])
    mother_status = MotherStatus(str(event["mother_status"]))
    if mother_status is MotherStatus.UNASSIGNED:
        raise ValueError("Complete Step 2 before propagation")
    confidence = Confidence(str(event["confidence"]))
    if confidence is Confidence.UNASSIGNED:
        raise ValueError("Confidence must be set before propagation")

    bud_birth = store.get_roi(event_id, ObjectType.BUD, t_birth)
    bud_roi = store.roi_from_row(bud_birth) if bud_birth is not None else None
    if bud_roi is None:
        raise ValueError(f"Missing present bud ROI at t_birth={t_birth}")

    created = {"bud": 0, "mother": 0, "anchor_outside_window": 0}

    bud_frames = bud_window(t_birth, n_frames=store.n_frames)
    created["bud"] = _seed_sequential(
        store,
        event_id,
        ObjectType.BUD,
        bud_frames,
        bud_roi,
        t_birth,
        force_missing_only=force_missing_only,
    )

    mother_frames = mother_window(t_birth, n_frames=store.n_frames)
    if mother_status is MotherStatus.PRESENT:
        anchor_raw = event.get("mother_anchor_frame")
        if pd.isna(anchor_raw) or anchor_raw is None or str(anchor_raw) == "":
            anchor = t_birth
        else:
            anchor = int(anchor_raw)
        mother_row = store.get_roi(event_id, ObjectType.MOTHER, anchor)
        mother_roi = store.roi_from_row(mother_row) if mother_row is not None else None
        if mother_roi is None:
            # Legacy projects may have mother only at t_birth.
            mother_row = store.get_roi(event_id, ObjectType.MOTHER, t_birth)
            mother_roi = store.roi_from_row(mother_row) if mother_row is not None else None
            if mother_roi is not None:
                anchor = t_birth
        if mother_roi is None:
            raise ValueError(
                f"Missing present mother ROI at mother_anchor_frame={anchor}"
            )

        window_set = set(mother_frames)
        if anchor not in window_set:
            created["anchor_outside_window"] = 1
            # Keep anchor ROI; seed nearest edge from anchor geometry.
            nearest = min(mother_frames, key=lambda f: abs(f - anchor))
            edge_existing = store.get_roi(event_id, ObjectType.MOTHER, nearest)
            if edge_existing is None or not force_missing_only:
                store.upsert_roi(
                    event_id=event_id,
                    object_type=ObjectType.MOTHER,
                    frame=nearest,
                    present=True,
                    roi=mother_roi.copy(),
                    roi_source=RoiSource.COPIED,
                    review_status=ReviewStatus.PENDING,
                    autosave=False,
                    record_history=False,
                )
                created["mother"] += 1
            seed_frame = nearest
            seed_roi = mother_roi
        else:
            seed_frame = anchor
            seed_roi = mother_roi

        forward = [f for f in mother_frames if f >= seed_frame]
        backward = [f for f in reversed(mother_frames) if f <= seed_frame]
        created["mother"] += _seed_sequential(
            store,
            event_id,
            ObjectType.MOTHER,
            forward,
            seed_roi,
            seed_frame,
            force_missing_only=force_missing_only,
        )
        created["mother"] += _seed_sequential(
            store,
            event_id,
            ObjectType.MOTHER,
            backward,
            seed_roi,
            seed_frame,
            force_missing_only=force_missing_only,
        )
    else:
        for frame in mother_frames:
            existing = store.get_roi(event_id, ObjectType.MOTHER, frame)
            if existing is not None and force_missing_only:
                continue
            store.upsert_roi(
                event_id=event_id,
                object_type=ObjectType.MOTHER,
                frame=frame,
                present=False,
                roi=None,
                roi_source=RoiSource.MANUAL,
                review_status=ReviewStatus.NOT_APPLICABLE,
                autosave=False,
                record_history=False,
            )
            created["mother"] += 1

    if autosave:
        store.save()
    return created


def propagate_after_confirm(
    store: AnnotationStore,
    event_id: int,
    object_type: ObjectType | str,
    frame: int,
    roi: EllipseRoi,
    *,
    autosave: bool = True,
) -> int:
    """Push confirmed geometry into later/earlier pending copied frames.

    Buds: only frames ``> frame`` (forward, matching ImageJ lastBud*).
    Mothers: both directions from the confirmed frame within the window.
    Never overwrites confirmed/corrected/absent rows.
    """
    object_type = ObjectType(object_type)
    event = store.get_event(event_id)
    t_birth = int(event["t_birth"])
    if object_type is ObjectType.BUD:
        targets = [f for f in bud_window(t_birth, n_frames=store.n_frames) if f > frame]
    else:
        win = mother_window(t_birth, n_frames=store.n_frames)
        targets = [f for f in win if f != frame]
    updated = 0
    for f in targets:
        row = store.get_roi(event_id, object_type, f)
        if row is None:
            continue
        if _is_explicit_absent(row) or _is_reviewed_present(row):
            continue
        if str(row.get("review_status")) != ReviewStatus.PENDING.value:
            continue
        store.upsert_roi(
            event_id=event_id,
            object_type=object_type,
            frame=f,
            present=True,
            roi=roi.copy(),
            roi_source=RoiSource.COPIED,
            review_status=ReviewStatus.PENDING,
            autosave=False,
            record_history=False,
        )
        updated += 1
    if autosave:
        store.save()
    return updated


def mark_roi_absent(
    store: AnnotationStore,
    event_id: int,
    object_type: ObjectType | str,
    frame: int,
    *,
    autosave: bool = True,
) -> None:
    store.upsert_roi(
        event_id=event_id,
        object_type=object_type,
        frame=frame,
        present=False,
        roi=None,
        roi_source=RoiSource.MANUAL,
        review_status=ReviewStatus.ABSENT,
        autosave=autosave,
    )


def confirm_roi(
    store: AnnotationStore,
    event_id: int,
    object_type: ObjectType | str,
    frame: int,
    *,
    roi: EllipseRoi | None = None,
    corrected: bool = False,
    autosave: bool = True,
) -> None:
    """Mark a present ROI as confirmed or corrected after human review."""
    row = store.get_roi(event_id, object_type, frame)
    if roi is None and row is not None:
        roi = store.roi_from_row(row)
    if roi is None:
        raise ValueError("Cannot confirm an absent/missing ROI")
    store.upsert_roi(
        event_id=event_id,
        object_type=object_type,
        frame=frame,
        present=True,
        roi=roi,
        roi_source=RoiSource.MANUAL if corrected else (
            RoiSource(str(row["roi_source"])) if row is not None else RoiSource.MANUAL
        ),
        review_status=ReviewStatus.CORRECTED if corrected else ReviewStatus.CONFIRMED,
        autosave=False,
    )
    propagate_after_confirm(
        store, event_id, object_type, frame, roi, autosave=False
    )
    if autosave:
        store.save()


def copy_roi_from_previous(
    store: AnnotationStore,
    event_id: int,
    object_type: ObjectType | str,
    frame: int,
    *,
    autosave: bool = True,
) -> bool:
    object_type = ObjectType(object_type)
    frame = int(frame)
    candidates = store.rois_for_event(event_id, object_type)
    if candidates.empty:
        return False
    earlier = candidates.loc[
        (pd_to_int(candidates["frame"]) < frame) & candidates["present"].map(_as_bool)
    ]
    if earlier.empty:
        return False
    src = earlier.sort_values("frame").iloc[-1]
    roi = store.roi_from_row(src)
    if roi is None:
        return False
    store.upsert_roi(
        event_id=event_id,
        object_type=object_type,
        frame=frame,
        present=True,
        roi=roi,
        roi_source=RoiSource.COPIED,
        review_status=ReviewStatus.PENDING,
        autosave=autosave,
    )
    return True


def restore_roi_from_birth(
    store: AnnotationStore,
    event_id: int,
    object_type: ObjectType | str,
    frame: int,
    *,
    autosave: bool = True,
) -> bool:
    event = store.get_event(event_id)
    t_birth = int(event["t_birth"])
    birth = store.get_roi(event_id, object_type, t_birth)
    roi = store.roi_from_row(birth) if birth is not None else None
    if roi is None:
        return False
    store.upsert_roi(
        event_id=event_id,
        object_type=object_type,
        frame=frame,
        present=True,
        roi=roi.copy(),
        roi_source=RoiSource.COPIED,
        review_status=ReviewStatus.PENDING,
        autosave=autosave,
    )
    return True


def pd_to_int(series):
    import pandas as pd

    return pd.to_numeric(series, errors="coerce")


def propagation_summary(store: AnnotationStore, event_id: int) -> dict:
    event = store.get_event(event_id)
    t = int(event["t_birth"])
    bud_frames = bud_window(t, n_frames=store.n_frames)
    moth_frames = mother_window(t, n_frames=store.n_frames)

    def _count(object_type: ObjectType, frames: list[int]) -> dict[str, int]:
        present = absent = missing = pending = 0
        for f in frames:
            row = store.get_roi(event_id, object_type, f)
            if row is None:
                missing += 1
            elif _as_bool(row["present"]):
                present += 1
                if str(row.get("review_status")) == ReviewStatus.PENDING.value:
                    pending += 1
            else:
                absent += 1
        return {
            "window_len": len(frames),
            "present": present,
            "absent": absent,
            "missing_rows": missing,
            "pending_review": pending,
        }

    return {
        "event_id": event_id,
        "t_birth": t,
        "bud": _count(ObjectType.BUD, bud_frames),
        "mother": _count(ObjectType.MOTHER, moth_frames),
        "bud_frames": bud_frames,
        "mother_frames": moth_frames,
    }


def event_completion(store: AnnotationStore, event_id: int) -> dict[str, bool]:
    """Derive completion flags from annotation state and project mode."""
    event = store.get_event(event_id)
    t = int(event["t_birth"])
    birth_bud = store.get_roi(event_id, ObjectType.BUD, t)
    bud_ok = birth_bud is not None and _as_bool(birth_bud.get("present"))
    mother_assigned = str(event["mother_status"]) != MotherStatus.UNASSIGNED.value
    confidence_ok = str(event["confidence"]) != Confidence.UNASSIGNED.value
    mode = store.project_mode

    summary = propagation_summary(store, event_id)
    prop_init = summary["bud"]["missing_rows"] == 0 and (
        summary["mother"]["missing_rows"] == 0 or not mother_assigned
    )
    bud_reviewed = summary["bud"]["pending_review"] == 0 and summary["bud"]["missing_rows"] == 0
    mother_status = MotherStatus(str(event["mother_status"]))
    if mother_status is MotherStatus.ABSENT:
        mother_reviewed = True
    elif mother_status is MotherStatus.PRESENT:
        mother_reviewed = (
            summary["mother"]["pending_review"] == 0 and summary["mother"]["missing_rows"] == 0
        )
    else:
        mother_reviewed = False

    mother_ok = mother_assigned and confidence_ok
    if mode is ProjectMode.BUD_ONLY:
        complete = bud_ok
    elif mode is ProjectMode.BUD_MOTHER:
        complete = bud_ok and mother_ok
    else:
        complete = bud_ok and mother_ok and prop_init and bud_reviewed and mother_reviewed

    return {
        "bud_annotated": bud_ok,
        "mother_assigned": mother_ok,
        "propagation_initialized": prop_init,
        "propagation_reviewed": bud_reviewed and mother_reviewed,
        "complete": complete,
        "project_mode": mode.value,
    }
