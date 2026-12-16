"""Export headers, validation, and draft vs scientific labels."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from manual_annotation_v2.export import (
    export_early_manual_buds,
    export_frame_review,
    export_manual_events,
    export_manual_rois,
    export_mother_centroid_annotations,
    validate_project,
)
from manual_annotation_v2.geometry import EllipseRoi
from manual_annotation_v2.mock import create_demo_store
from manual_annotation_v2.schemas import Confidence, MotherStatus, ObjectType
from manual_annotation_v2.workflow import assign_mother, confirm_roi, initialize_propagation


def test_empty_exports_have_headers(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "empty")
    early = export_early_manual_buds(store, tmp_path / "early.csv")
    mother = export_mother_centroid_annotations(store, tmp_path / "mother.csv")
    events = export_manual_events(store, tmp_path / "events.csv")
    rois = export_manual_rois(store, tmp_path / "rois.csv")
    frames = export_frame_review(store, tmp_path / "frames.csv")
    assert list(pd.read_csv(early).columns) == ["event_id", "Event", "Cell", "x", "y", "t"]
    assert "mother_x" in list(pd.read_csv(mother).columns)
    assert "annotation_complete" in list(pd.read_csv(events).columns)
    assert "review_status" in list(pd.read_csv(rois).columns)
    assert list(pd.read_csv(frames).columns) == ["movie", "frame", "reviewed", "reviewed_at"]
    assert len(pd.read_csv(early)) == 0
    assert len(pd.read_csv(rois)) == 0


def test_unreviewed_copied_rois_warned(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "warn")
    eid = store.add_event(t_birth=10, bud_roi=EllipseRoi.from_center(30, 30))
    assign_mother(
        store,
        eid,
        status=MotherStatus.PRESENT,
        confidence=Confidence.CONFIDENT,
        mother_roi=EllipseRoi.from_center(20, 20),
    )
    initialize_propagation(store, eid)
    report = validate_project(store)
    assert report["ok"]
    assert any("unreviewed" in w for w in report["warnings"])


def test_confirmed_rois_not_flagged_unreviewed(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "ok")
    eid = store.add_event(t_birth=10, bud_roi=EllipseRoi.from_center(30, 30))
    assign_mother(
        store,
        eid,
        status=MotherStatus.PRESENT,
        confidence=Confidence.CONFIDENT,
        mother_roi=EllipseRoi.from_center(20, 20),
    )
    initialize_propagation(store, eid)
    for f in (10, 11, 12, 13):
        confirm_roi(store, eid, ObjectType.BUD, f, corrected=False)
    for f in range(7, 14):
        row = store.get_roi(eid, ObjectType.MOTHER, f)
        if row is not None and bool(row["present"]):
            confirm_roi(store, eid, ObjectType.MOTHER, f, corrected=False)
    report = validate_project(store)
    assert not any("unreviewed" in w for w in report["warnings"])


def test_no_model_prediction_files_required(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "nomodel")
    meta = (store.root / "project.json").read_text()
    assert "no_model_inputs" in meta
    for name in (
        "budding_annotations.csv",
        "tap.npz",
        "cellpose_masks.tif",
        "mother_ranking.csv",
    ):
        assert not (store.root / name).exists()
