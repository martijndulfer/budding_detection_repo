"""Complete five-event manual annotation scenario (backend, no GUI)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from manual_annotation_v2.export import (
    export_early_manual_buds,
    export_manual_events,
    export_manual_rois,
    export_mother_centroid_annotations,
    validate_project,
)
from manual_annotation_v2.geometry import EllipseRoi
from manual_annotation_v2.mock import create_demo_store
from manual_annotation_v2.schemas import Confidence, MotherStatus, ObjectType, Stage
from manual_annotation_v2.store import AnnotationStore, _as_bool
from manual_annotation_v2.workflow import (
    assign_mother,
    change_birth_frame,
    confirm_roi,
    initialize_propagation,
    mark_roi_absent,
    set_suspicious,
)


def test_five_event_full_workflow(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "e2e")

    # Event 1: confident mother
    e1 = store.add_event(t_birth=10, bud_roi=EllipseRoi.from_center(30, 30))
    assign_mother(
        store,
        e1,
        status=MotherStatus.PRESENT,
        confidence=Confidence.CONFIDENT,
        mother_roi=EllipseRoi.from_center(18, 20),
    )

    # Event 2: ambiguous mother
    e2 = store.add_event(t_birth=14, bud_roi=EllipseRoi.from_center(50, 40))
    assign_mother(
        store,
        e2,
        status=MotherStatus.PRESENT,
        confidence=Confidence.AMBIGUOUS,
        mother_roi=EllipseRoi.from_center(40, 38),
    )

    # Event 3: mother absent
    e3 = store.add_event(t_birth=18, bud_roi=EllipseRoi.from_center(70, 60))
    assign_mother(
        store, e3, status=MotherStatus.ABSENT, confidence=Confidence.CONFIDENT
    )

    # Accidental duplicate then delete
    e_bad = store.add_event(t_birth=18, bud_roi=EllipseRoi.from_center(70, 60))
    store.soft_delete_event(e_bad)

    # Event 4: mother present, later one frame absent
    e4 = store.add_event(t_birth=22, bud_roi=EllipseRoi.from_center(90, 80))
    assign_mother(
        store,
        e4,
        status=MotherStatus.PRESENT,
        confidence=Confidence.CONFIDENT,
        mother_roi=EllipseRoi.from_center(80, 78),
    )

    # Event 5: suspicious + notes
    e5 = store.add_event(t_birth=26, bud_roi=EllipseRoi.from_center(100, 20))
    assign_mother(
        store,
        e5,
        status=MotherStatus.PRESENT,
        confidence=Confidence.AMBIGUOUS,
        mother_roi=EllipseRoi.from_center(92, 22),
    )
    set_suspicious(store, e5, True, notes="Unclear budding event")

    # Mid-session: change birth frame for e1 and correct ROI
    initialize_propagation(store, e1)
    change_birth_frame(store, e1, 12, reinitialize_propagation=True)
    store.upsert_roi(
        event_id=e1,
        object_type=ObjectType.BUD,
        frame=12,
        present=True,
        roi=EllipseRoi.from_center(35, 32),
    )

    # Close / reopen halfway
    store.set_stage(Stage.PROPAGATE)
    store.set_ui_state(frame=12, event_id=e1, prop_object="bud")
    store = AnnotationStore.open(store.root)
    assert store.stage is Stage.PROPAGATE
    assert store.current_frame == 12

    for eid in (e1, e2, e3, e4, e5):
        initialize_propagation(store, eid, force_missing_only=True)

    # Event 4: mother temporarily absent in one frame
    mark_roi_absent(store, e4, ObjectType.MOTHER, 23)

    # Review all required ROIs to completion where present
    for eid in (e1, e2, e3, e4, e5):
        for _, row in store.rois_for_event(eid).iterrows():
            if not _as_bool(row["present"]):
                continue
            if str(row["review_status"]) == "pending":
                confirm_roi(
                    store,
                    eid,
                    row["object_type"],
                    int(row["frame"]),
                    corrected=False,
                )

    store.mark_frame_reviewed(10)
    store.mark_frame_reviewed(12)

    out = tmp_path / "exports"
    out.mkdir()
    export_early_manual_buds(store, out / "early_manual_buds.csv")
    export_mother_centroid_annotations(store, out / "mother_centroid_annotations.csv")
    export_manual_events(store, out / "manual_events.csv")
    export_manual_rois(store, out / "manual_rois.csv")

    events = pd.read_csv(out / "manual_events.csv")
    assert set(events["event_id"]) == {e1, e2, e3, e4, e5}
    assert e_bad not in set(events["event_id"])

    row1 = events.loc[events["event_id"] == e1].iloc[0]
    assert int(row1["t_birth"]) == 12
    assert float(row1["bud_centroid_x"]) == 35
    assert float(row1["bud_centroid_y"]) == 32
    assert row1["confidence"] == "confident"

    row2 = events.loc[events["event_id"] == e2].iloc[0]
    assert row2["confidence"] == "ambiguous"

    row3 = events.loc[events["event_id"] == e3].iloc[0]
    assert row3["mother_status"] == "absent"

    row5 = events.loc[events["event_id"] == e5].iloc[0]
    assert bool(row5["suspicious"]) is True
    assert "Unclear" in str(row5["notes"])

    rois = pd.read_csv(out / "manual_rois.csv")
    m23 = rois[
        (rois["event_id"] == e4)
        & (rois["object_type"] == "mother")
        & (rois["frame"] == 23)
    ].iloc[0]
    assert bool(m23["present"]) is False

    early = pd.read_csv(out / "early_manual_buds.csv")
    assert e_bad not in set(early["event_id"])
    e1_early = early.loc[early["event_id"] == e1].iloc[0]
    assert float(e1_early["x"]) == 35 and float(e1_early["y"]) == 32

    report = validate_project(store)
    assert report["ok"]
    assert report["n_events"] == 5
