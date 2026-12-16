"""Stage logic: mother assignment, ROI window seeding, birth-frame edits."""

from __future__ import annotations

from .frames import bud_window, mother_window
from .geometry import EllipseRoi
from .schemas import Confidence, MotherStatus, ObjectType
from .store import AnnotationStore, _as_bool


def assign_mother(
    store: AnnotationStore,
    event_id: int,
    *,
    status: MotherStatus | str,
    confidence: Confidence | str,
    mother_roi: EllipseRoi | None = None,
    notes: str | None = None,
    autosave: bool = True,
) -> None:
    """Step 2: set mother present/absent + human confidence (no auto inference)."""
    status = MotherStatus(status)
    confidence = Confidence(confidence)
    if status is MotherStatus.UNASSIGNED:
        raise ValueError("mother_status must be present or absent after assignment")
    if confidence is Confidence.UNASSIGNED:
        raise ValueError("confidence must be confident or ambiguous")
    if status is MotherStatus.PRESENT and mother_roi is None:
        raise ValueError("mother_roi required when mother_status=present")
    if status is MotherStatus.ABSENT:
        mother_roi = None

    event = store.get_event(event_id)
    t_birth = int(event["t_birth"])
    fields = {
        "mother_status": status.value,
        "confidence": confidence.value,
    }
    if notes is not None:
        fields["notes"] = notes
    store.update_event_fields(event_id, autosave=False, **fields)

    if status is MotherStatus.PRESENT and mother_roi is not None:
        store.upsert_roi(
            event_id=event_id,
            object_type=ObjectType.MOTHER,
            frame=t_birth,
            present=True,
            roi=mother_roi,
            autosave=False,
        )
    else:
        # Explicit absent at birth (and clear any prior present geometry).
        store.upsert_roi(
            event_id=event_id,
            object_type=ObjectType.MOTHER,
            frame=t_birth,
            present=False,
            roi=None,
            autosave=False,
        )
    if autosave:
        store.save()


def set_suspicious(
    store: AnnotationStore,
    event_id: int,
    suspicious: bool,
    *,
    notes: str | None = None,
    autosave: bool = True,
) -> None:
    """Step 4: independent suspicious flag (not the same as confidence)."""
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
    autosave: bool = True,
) -> None:
    """Update t_birth; keep stable event_id. Does not auto-wipe other ROI rows."""
    new_t_birth = int(new_t_birth)
    if new_t_birth < 1 or new_t_birth > store.n_frames:
        raise ValueError(f"t_birth {new_t_birth} outside 1..{store.n_frames}")
    event = store.get_event(event_id)
    old_t = int(event["t_birth"])
    if bud_roi is None:
        existing = store.get_roi(event_id, ObjectType.BUD, old_t)
        bud_roi = store.roi_from_row(existing) if existing is not None else None
        if bud_roi is None:
            # fall back to any present bud ROI
            for _, row in store.rois_for_event(event_id, ObjectType.BUD).iterrows():
                if _as_bool(row["present"]):
                    bud_roi = store.roi_from_row(row)
                    break
    if bud_roi is None:
        raise ValueError("bud_roi required to set a new birth frame")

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
        autosave=False,
    )
    if autosave:
        store.save()


def initialize_propagation(
    store: AnnotationStore,
    event_id: int,
    *,
    force_missing_only: bool = True,
    autosave: bool = True,
) -> dict[str, int]:
    """Seed bud/mother ROI windows by copying birth ROIs (no tracking).

    Existing ROI rows are never overwritten when ``force_missing_only`` is True,
    so user deletions (``present=false``) persist across save/reload and re-init.
    """
    event = store.get_event(event_id)
    if _as_bool(event.get("deleted")):
        raise ValueError("Cannot propagate a deleted event")
    t_birth = int(event["t_birth"])
    mother_status = MotherStatus(str(event["mother_status"]))
    if mother_status is MotherStatus.UNASSIGNED:
        raise ValueError("Complete Step 2 (mother + confidence) before propagation")
    confidence = Confidence(str(event["confidence"]))
    if confidence is Confidence.UNASSIGNED:
        raise ValueError("Confidence must be set before propagation")

    bud_birth = store.get_roi(event_id, ObjectType.BUD, t_birth)
    bud_roi = store.roi_from_row(bud_birth) if bud_birth is not None else None
    if bud_roi is None:
        raise ValueError(f"Missing present bud ROI at t_birth={t_birth}")

    created = {"bud": 0, "mother": 0}

    for frame in bud_window(t_birth, n_frames=store.n_frames):
        existing = store.get_roi(event_id, ObjectType.BUD, frame)
        if existing is not None and force_missing_only:
            continue
        store.upsert_roi(
            event_id=event_id,
            object_type=ObjectType.BUD,
            frame=frame,
            present=True,
            roi=bud_roi.copy(),
            autosave=False,
        )
        created["bud"] += 1

    mother_frames = mother_window(t_birth, n_frames=store.n_frames)
    if mother_status is MotherStatus.PRESENT:
        mother_birth = store.get_roi(event_id, ObjectType.MOTHER, t_birth)
        mother_roi = store.roi_from_row(mother_birth) if mother_birth is not None else None
        if mother_roi is None:
            raise ValueError(f"Missing present mother ROI at t_birth={t_birth}")
        for frame in mother_frames:
            existing = store.get_roi(event_id, ObjectType.MOTHER, frame)
            if existing is not None and force_missing_only:
                continue
            store.upsert_roi(
                event_id=event_id,
                object_type=ObjectType.MOTHER,
                frame=frame,
                present=True,
                roi=mother_roi.copy(),
                autosave=False,
            )
            created["mother"] += 1
    else:
        # Explicit absence for every clipped mother-window frame.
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
                autosave=False,
            )
            created["mother"] += 1

    if autosave:
        store.save()
    return created


def mark_roi_absent(
    store: AnnotationStore,
    event_id: int,
    object_type: ObjectType | str,
    frame: int,
    *,
    autosave: bool = True,
) -> None:
    """User declares object not present in this frame (keeps a present=false row)."""
    store.upsert_roi(
        event_id=event_id,
        object_type=object_type,
        frame=frame,
        present=False,
        roi=None,
        autosave=autosave,
    )


def copy_roi_from_previous(
    store: AnnotationStore,
    event_id: int,
    object_type: ObjectType | str,
    frame: int,
    *,
    autosave: bool = True,
) -> bool:
    """Copy geometry from the nearest earlier present ROI in the same event/object."""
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
        autosave=autosave,
    )
    return True


def pd_to_int(series):
    import pandas as pd

    return pd.to_numeric(series, errors="coerce")


def propagation_summary(store: AnnotationStore, event_id: int) -> dict:
    """Return counts of present/absent ROIs in the expected windows."""
    event = store.get_event(event_id)
    t = int(event["t_birth"])
    bud_frames = bud_window(t, n_frames=store.n_frames)
    moth_frames = mother_window(t, n_frames=store.n_frames)

    def _count(object_type: ObjectType, frames: list[int]) -> dict[str, int]:
        present = absent = missing = 0
        for f in frames:
            row = store.get_roi(event_id, object_type, f)
            if row is None:
                missing += 1
            elif _as_bool(row["present"]):
                present += 1
            else:
                absent += 1
        return {
            "window_len": len(frames),
            "present": present,
            "absent": absent,
            "missing_rows": missing,
        }

    return {
        "event_id": event_id,
        "t_birth": t,
        "bud": _count(ObjectType.BUD, bud_frames),
        "mother": _count(ObjectType.MOTHER, moth_frames),
        "bud_frames": bud_frames,
        "mother_frames": moth_frames,
    }
