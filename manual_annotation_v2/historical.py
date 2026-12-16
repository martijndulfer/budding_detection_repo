"""Import / export compatibility with ImageJ macro CSV schemas."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .geometry import EllipseRoi
from .schemas import (
    ANNOTATION_STATUS_TO_SCOPE,
    DEFAULT_BUD_RADIUS_PX,
    SCOPE_TO_ANNOTATION_STATUS,
    BudLikeCategory,
    Confidence,
    MotherEvaluationScope,
    MotherStatus,
    ObjectType,
    ReviewStatus,
    RoiSource,
)
from .store import AnnotationStore, _as_bool
from .workflow import assign_mother, initialize_propagation


# Identifier mapping (documented; not auto-equated):
#   event_id              — stable v2 primary key (auto-increment)
#   legacy_cell           — ImageJ Results "Cell" (manually controlled)
#   legacy_source_row_index — 1-based CSV row index from early buds / mother CSV
#   source_row_index      — long-format export field (= legacy_source_row_index
#                           when imported, else event_id for new annotations)
#   anchor_index          — mother CSV column (= source bud CSV row historically)


def import_early_manual_buds(
    store: AnnotationStore,
    path: str | Path,
    *,
    default_radius: float = DEFAULT_BUD_RADIUS_PX,
    autosave: bool = True,
) -> list[int]:
    """Import Event,Cell,x,y,t (and optional event_id) bud table."""
    path = Path(path)
    df = pd.read_csv(path)
    created: list[int] = []
    for i, row in df.iterrows():
        if "Event" in df.columns:
            event_name = str(row.get("Event", "Bud"))
            if event_name != "Bud":
                continue
        x = float(row["x"])
        y = float(row["y"])
        t = int(row["t"])
        cell = row["Cell"] if "Cell" in df.columns and not pd.isna(row.get("Cell")) else pd.NA
        # Historical source_row_index is 1-based data row (= CSV line i+1 with header)
        src = int(i) + 1
        if "source_row_index" in df.columns and not pd.isna(row.get("source_row_index")):
            src = int(row["source_row_index"])
        eid = store.add_event(
            t_birth=t,
            bud_roi=EllipseRoi.from_center(x, y, radius_x=default_radius),
            legacy_cell=cell,
            legacy_source_row_index=src,
            autosave=False,
        )
        created.append(eid)
    if autosave:
        store.save()
    return created


def import_mother_centroid_annotations(
    store: AnnotationStore,
    path: str | Path,
    *,
    confidence: Confidence | str = Confidence.CONFIDENT,
    autosave: bool = True,
) -> int:
    """Import mother_centroid_annotations.csv into existing or new events."""
    path = Path(path)
    df = pd.read_csv(path)
    n = 0
    for i, row in df.iterrows():
        if str(row.get("Event", "Bud")) not in {"Bud", "nan"} and str(row.get("Event")) != "Bud":
            if "Event" in df.columns and str(row["Event"]) != "Bud":
                continue
        t = int(row["t"])
        bx, by = float(row["x"]), float(row["y"])
        src = int(row["anchor_index"]) if "anchor_index" in df.columns and not pd.isna(
            row.get("anchor_index")
        ) else int(i) + 1
        eid = _find_or_create_event(store, t, bx, by, src, row.get("Cell"))
        status = str(row.get("mother_status", "mother_anchored"))
        if status in {"skipped", ""} or (
            pd.isna(row.get("mother_x")) and pd.isna(row.get("mother_roi_x"))
        ):
            assign_mother(
                store,
                eid,
                status=MotherStatus.ABSENT,
                confidence=confidence,
                confirm_invalidate=True,
                autosave=False,
            )
            n += 1
            continue
        mother_frame = int(row["mother_frame"]) if not pd.isna(row.get("mother_frame")) else t
        if not pd.isna(row.get("mother_roi_x")):
            roi = EllipseRoi(
                float(row["mother_roi_x"]),
                float(row["mother_roi_y"]),
                float(row["mother_roi_w"]),
                float(row["mother_roi_h"]),
            )
        else:
            r = float(row.get("mother_radius_px") or 10.0)
            roi = EllipseRoi.from_center(float(row["mother_x"]), float(row["mother_y"]), radius_x=r)
        assign_mother(
            store,
            eid,
            status=MotherStatus.PRESENT,
            confidence=confidence,
            mother_roi=roi,
            mother_anchor_frame=mother_frame,
            autosave=False,
        )
        # Map historical mother_status → evaluation scope when present
        if status in ANNOTATION_STATUS_TO_SCOPE:
            store.update_event_fields(
                eid,
                mother_evaluation_scope=ANNOTATION_STATUS_TO_SCOPE[status],
                autosave=False,
                record_history=False,
            )
        n += 1
    if autosave:
        store.save()
    return n


def import_propagated_long(
    store: AnnotationStore,
    path: str | Path,
    *,
    autosave: bool = True,
) -> int:
    """Import bud_mother_rois_propagated_long.csv frame rows."""
    path = Path(path)
    df = pd.read_csv(path)
    n = 0
    for _, row in df.iterrows():
        t_birth = int(row["anchor_t"]) if not pd.isna(row.get("anchor_t")) else int(row["t"])
        bx, by = float(row["x"]), float(row["y"])
        src = (
            int(row["source_row_index"])
            if not pd.isna(row.get("source_row_index"))
            else None
        )
        eid = _find_or_create_event(store, t_birth, bx, by, src, row.get("Cell"))
        frame = int(row["annotated_frame"])
        # Bud
        bud_status = str(row.get("bud_status", ""))
        if bud_status == "bud_roi" and not pd.isna(row.get("bud_roi_w")):
            broi = EllipseRoi(
                float(row["bud_roi_x"]),
                float(row["bud_roi_y"]),
                float(row["bud_roi_w"]),
                float(row["bud_roi_h"]),
            )
            store.upsert_roi(
                event_id=eid,
                object_type=ObjectType.BUD,
                frame=frame,
                present=True,
                roi=broi,
                roi_source=RoiSource.MANUAL,
                review_status=ReviewStatus.CORRECTED,
                autosave=False,
                record_history=False,
            )
        # Mother
        m_status = str(row.get("mother_status_frame", ""))
        if m_status == "mother_roi" and not pd.isna(row.get("mother_roi_w_frame")):
            mroi = EllipseRoi(
                float(row["mother_roi_x_frame"]),
                float(row["mother_roi_y_frame"]),
                float(row["mother_roi_w_frame"]),
                float(row["mother_roi_h_frame"]),
            )
            store.upsert_roi(
                event_id=eid,
                object_type=ObjectType.MOTHER,
                frame=frame,
                present=True,
                roi=mroi,
                roi_source=RoiSource.MANUAL,
                review_status=ReviewStatus.CORRECTED,
                autosave=False,
                record_history=False,
            )
            if str(store.get_event(eid)["mother_status"]) == MotherStatus.UNASSIGNED.value:
                store.update_event_fields(
                    eid,
                    mother_status=MotherStatus.PRESENT.value,
                    confidence=Confidence.CONFIDENT.value,
                    mother_anchor_frame=frame,
                    mother_anchor_x=mroi.cx,
                    mother_anchor_y=mroi.cy,
                    autosave=False,
                    record_history=False,
                )
        ann = str(row.get("annotation_status", ""))
        if ann in ANNOTATION_STATUS_TO_SCOPE:
            store.update_event_fields(
                eid,
                mother_evaluation_scope=ANNOTATION_STATUS_TO_SCOPE[ann],
                autosave=False,
                record_history=False,
            )
        n += 1
    if autosave:
        store.save()
    return n


def import_bud_like_exclusions(
    store: AnnotationStore,
    path: str | Path,
    *,
    autosave: bool = True,
) -> int:
    """Import manual_bud_like_exclusions.csv (space/id,Event,Category,x,y,t)."""
    path = Path(path)
    df = pd.read_csv(path)
    # ImageJ writes a leading space column name for id
    id_col = "exclusion_id"
    if " " in df.columns:
        id_col = " "
    elif df.columns[0] in {" ", "Unnamed: 0"}:
        id_col = df.columns[0]
    n = 0
    for _, row in df.iterrows():
        cat = str(row.get("Category", row.get("category", BudLikeCategory.NOT_A_BUD.value)))
        store.add_exclusion(
            frame=int(row["t"]),
            x=float(row["x"]),
            y=float(row["y"]),
            category=cat,
            event_label=str(row.get("Event", "NotABud")),
            autosave=False,
        )
        n += 1
    if autosave:
        store.save()
    return n


def _find_or_create_event(
    store: AnnotationStore,
    t_birth: int,
    x: float,
    y: float,
    source_row: int | None,
    cell,
) -> int:
    if source_row is not None and not store.events.empty:
        hit = store.events.loc[
            pd.to_numeric(store.events["legacy_source_row_index"], errors="coerce")
            == int(source_row)
        ]
        if not hit.empty:
            return int(hit.iloc[-1]["event_id"])
    # Match by birth + centroid proximity
    for _, ev in store.active_events().iterrows():
        if int(ev["t_birth"]) != int(t_birth):
            continue
        if abs(float(ev["bud_centroid_x"]) - x) < 0.5 and abs(
            float(ev["bud_centroid_y"]) - y
        ) < 0.5:
            return int(ev["event_id"])
    return store.add_event(
        t_birth=t_birth,
        bud_roi=EllipseRoi.from_center(x, y, radius_x=DEFAULT_BUD_RADIUS_PX),
        legacy_cell=cell if cell is not None and not (isinstance(cell, float) and pd.isna(cell)) else pd.NA,
        legacy_source_row_index=source_row if source_row is not None else pd.NA,
        autosave=False,
    )


def source_row_for_event(store: AnnotationStore, event_id: int) -> int:
    ev = store.get_event(event_id)
    legacy = ev.get("legacy_source_row_index")
    if legacy is not None and not pd.isna(legacy) and str(legacy) != "":
        return int(legacy)
    return int(event_id)
