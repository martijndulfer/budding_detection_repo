"""Historical ImageJ CSV compatibility fixtures and round-trips."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from manual_annotation_v2.export import (
    export_bud_like_exclusions,
    export_early_manual_buds,
    export_mother_centroid_annotations,
    export_propagated_long,
)
from manual_annotation_v2.geometry import EllipseRoi
from manual_annotation_v2.historical import (
    import_bud_like_exclusions,
    import_early_manual_buds,
    import_mother_centroid_annotations,
    import_propagated_long,
)
from manual_annotation_v2.mock import create_demo_store
from manual_annotation_v2.schemas import (
    Confidence,
    MotherEvaluationScope,
    MotherStatus,
    ObjectType,
    ProjectMode,
)
from manual_annotation_v2.store import AnnotationStore, _as_bool
from manual_annotation_v2.workflow import (
    assign_mother,
    confirm_roi,
    event_completion,
    initialize_propagation,
    set_mother_evaluation_scope,
)


def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_click_add_event_default_radius(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "demo")
    eid = store.add_event_at_click(frame=10, x=30.0, y=40.0)
    row = store.get_roi(eid, ObjectType.BUD, 10)
    assert _as_bool(row["present"])
    assert float(row["w"]) == pytest.approx(16.0)
    assert float(row["h"]) == pytest.approx(16.0)
    assert float(row["cx"]) == pytest.approx(30.0)
    store.undo()
    assert len(store.active_events()) == 0


def test_mother_anchor_frame_independent_of_birth(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "demo")
    eid = store.add_event(t_birth=10, bud_roi=EllipseRoi.from_center(30, 30))
    assign_mother(
        store,
        eid,
        status=MotherStatus.PRESENT,
        confidence=Confidence.CONFIDENT,
        mother_roi=EllipseRoi.from_center(20, 22, radius_x=9, radius_y=11),
        mother_anchor_frame=12,
    )
    ev = store.get_event(eid)
    assert int(ev["t_birth"]) == 10
    assert int(ev["mother_anchor_frame"]) == 12
    assert store.get_roi(eid, ObjectType.MOTHER, 12) is not None
    assert _as_bool(store.get_roi(eid, ObjectType.MOTHER, 12)["present"])
    # Birth frame must not silently receive the mother ROI
    birth_m = store.get_roi(eid, ObjectType.MOTHER, 10)
    assert birth_m is None or not _as_bool(birth_m.get("present", False))


def test_sequential_propagation_preserves_geometry(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "demo")
    eid = store.add_event(t_birth=10, bud_roi=EllipseRoi.from_center(30, 30, radius_x=8))
    assign_mother(
        store,
        eid,
        status=MotherStatus.PRESENT,
        confidence=Confidence.CONFIDENT,
        mother_roi=EllipseRoi.from_center(18, 20, radius_x=10, radius_y=12),
        mother_anchor_frame=10,
    )
    initialize_propagation(store, eid)
    # Correct frame 10 then confirm — should push to pending later frames
    store.upsert_roi(
        event_id=eid,
        object_type=ObjectType.BUD,
        frame=10,
        present=True,
        roi=EllipseRoi.from_center(35, 32, radius_x=7, radius_y=9),
    )
    confirm_roi(
        store,
        eid,
        ObjectType.BUD,
        10,
        roi=EllipseRoi.from_center(35, 32, radius_x=7, radius_y=9),
        corrected=True,
    )
    row11 = store.get_roi(eid, ObjectType.BUD, 11)
    assert str(row11["review_status"]) == "pending"
    assert float(row11["w"]) == pytest.approx(14.0)
    assert float(row11["h"]) == pytest.approx(18.0)


def test_import_export_early_buds_preserves_cell(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "demo")
    csv = _write(
        tmp_path / "early.csv",
        "Event,Cell,x,y,t\nBud,7,30.5,40.25,10\nBud,7,50,60,14\n",
    )
    ids = import_early_manual_buds(store, csv)
    assert len(ids) == 2
    assert int(store.get_event(ids[0])["legacy_cell"]) == 7
    out = export_early_manual_buds(store, tmp_path / "out_early.csv")
    edf = pd.read_csv(out)
    assert list(edf["Cell"]) == [7, 7]
    assert float(edf.loc[0, "x"]) == pytest.approx(30.5)
    assert int(edf.loc[0, "t"]) == 10


def test_import_mother_with_different_anchor_frame(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "demo")
    import_early_manual_buds(
        store,
        _write(
            tmp_path / "early.csv",
            "Event,Cell,x,y,t\nBud,1,30,30,10\n",
        ),
    )
    mother_csv = _write(
        tmp_path / "mother.csv",
        "Event,Cell,x,y,t,anchor_index,mother_x,mother_y,mother_frame,"
        "mother_roi_x,mother_roi_y,mother_roi_w,mother_roi_h,mother_radius_px,mother_status\n"
        "Bud,1,30,30,10,1,20,22,12,11,13,18,18,9,mother_anchored\n",
    )
    import_mother_centroid_annotations(store, mother_csv)
    ev = store.active_events().iloc[0]
    assert int(ev["mother_anchor_frame"]) == 12
    assert str(ev["mother_evaluation_scope"]) == MotherEvaluationScope.IN_SCOPE.value


def test_exclusions_export_roundtrip(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "demo")
    store.add_exclusion(frame=5, x=10, y=11, category="not_a_bud")
    store.add_exclusion(frame=6, x=12, y=13, category="ambiguous_bud")
    out = export_bud_like_exclusions(store, tmp_path / "excl.csv")
    again = create_demo_store(tmp_path / "demo2")
    import_bud_like_exclusions(again, out)
    assert len(again.exclusions) == 2
    assert again.exclusions.iloc[0]["category"] == "not_a_bud"
    # Negatives never become events
    assert len(again.active_events()) == 0


def test_propagated_long_export_and_scope(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "demo")
    eid = store.add_event(t_birth=10, bud_roi=EllipseRoi.from_center(30, 30))
    assign_mother(
        store,
        eid,
        status=MotherStatus.PRESENT,
        confidence=Confidence.CONFIDENT,
        mother_roi=EllipseRoi.from_center(20, 20),
        mother_anchor_frame=10,
    )
    initialize_propagation(store, eid)
    set_mother_evaluation_scope(
        store, eid, MotherEvaluationScope.OUT_OF_SCOPE, reason="unclear"
    )
    out = export_propagated_long(store, tmp_path / "long.csv")
    df = pd.read_csv(out)
    assert "source_row_index" in df.columns
    assert "annotation_status" in df.columns
    assert set(df["annotation_status"]) == {"out_of_scope_mother_ranker"}
    # Bud window length ≤ 4; mother ≤ 7 under v2 windows
    assert df["annotated_frame"].min() >= 7
    assert df["annotated_frame"].max() <= 13
    assert (df.loc[df["annotated_frame"] < 10, "bud_status"] == "not_saved_pre_birth").all()


def test_import_propagated_long_roundtrip(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "demo")
    eid = store.add_event(
        t_birth=10,
        bud_roi=EllipseRoi.from_center(30, 30),
        legacy_source_row_index=3,
    )
    assign_mother(
        store,
        eid,
        status=MotherStatus.PRESENT,
        confidence=Confidence.CONFIDENT,
        mother_roi=EllipseRoi.from_center(20, 20),
    )
    initialize_propagation(store, eid)
    long_path = export_propagated_long(store, tmp_path / "long.csv")
    store2 = create_demo_store(tmp_path / "demo2")
    import_propagated_long(store2, long_path)
    assert len(store2.active_events()) == 1
    e = store2.active_events().iloc[0]
    assert int(e["legacy_source_row_index"]) == 3
    assert int(e["t_birth"]) == 10


def test_bud_only_mode_completion(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "demo")
    store.project_mode = ProjectMode.BUD_ONLY
    eid = store.add_event(t_birth=10, bud_roi=EllipseRoi.from_center(30, 30))
    comp = event_completion(store, eid)
    assert comp["complete"] is True
    assert comp["mother_assigned"] is False


def test_mother_export_uses_anchor_frame(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "demo")
    eid = store.add_event(t_birth=10, bud_roi=EllipseRoi.from_center(30, 30))
    assign_mother(
        store,
        eid,
        status=MotherStatus.PRESENT,
        confidence=Confidence.AMBIGUOUS,
        mother_roi=EllipseRoi.from_center(15, 16),
        mother_anchor_frame=11,
    )
    out = export_mother_centroid_annotations(store, tmp_path / "m.csv")
    df = pd.read_csv(out)
    assert int(df.loc[0, "mother_frame"]) == 11
    assert int(df.loc[0, "t"]) == 10
