"""Validation of the manual-only v2 workflow (no GUI / no model deps)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from manual_annotation_v2.export import (
    export_early_manual_buds,
    export_mother_centroid_annotations,
)
from manual_annotation_v2.frames import bud_window, mother_window
from manual_annotation_v2.geometry import EllipseRoi
from manual_annotation_v2.mock import create_demo_store
from manual_annotation_v2.schemas import Confidence, MotherStatus, ObjectType
from manual_annotation_v2.store import AnnotationStore, _as_bool
from manual_annotation_v2.workflow import (
    assign_mother,
    initialize_propagation,
    mark_roi_absent,
    propagation_summary,
    set_suspicious,
)


@pytest.fixture()
def store(tmp_path: Path) -> AnnotationStore:
    return create_demo_store(tmp_path / "demo")


def test_stable_event_id_and_no_model_files(store: AnnotationStore) -> None:
    eid = store.add_event(t_birth=16, bud_roi=EllipseRoi.from_center(52, 41, radius_x=8))
    assert eid == 1
    eid2 = store.add_event(t_birth=20, bud_roi=EllipseRoi.from_center(88, 78, radius_x=8))
    assert eid2 == 2
    meta = (store.root / "project.json").read_text()
    assert "manual_only" in meta
    assert "no_model_inputs" in meta
    # No automatic detection artefacts required/created.
    assert not (store.root / "budding_annotations.csv").exists()


def test_mother_present_and_absent(store: AnnotationStore) -> None:
    e1 = store.add_event(t_birth=16, bud_roi=EllipseRoi.from_center(52, 41))
    e2 = store.add_event(t_birth=10, bud_roi=EllipseRoi.from_center(20, 20))
    assign_mother(
        store,
        e1,
        status=MotherStatus.PRESENT,
        confidence=Confidence.CONFIDENT,
        mother_roi=EllipseRoi.from_center(40, 45, radius_x=10),
    )
    assign_mother(
        store,
        e2,
        status=MotherStatus.ABSENT,
        confidence=Confidence.AMBIGUOUS,
    )
    assert store.get_event(e1)["mother_status"] == "present"
    assert store.get_event(e1)["confidence"] == "confident"
    assert store.get_event(e2)["mother_status"] == "absent"
    assert store.get_event(e2)["confidence"] == "ambiguous"
    mother = store.get_roi(e2, ObjectType.MOTHER, 10)
    assert mother is not None
    assert _as_bool(mother["present"]) is False


def test_bud_and_mother_window_lengths_and_clipping(store: AnnotationStore) -> None:
    # t_birth=1 → mother window clipped; bud still ≤4
    e = store.add_event(t_birth=1, bud_roi=EllipseRoi.from_center(30, 30))
    assign_mother(
        store,
        e,
        status=MotherStatus.PRESENT,
        confidence=Confidence.CONFIDENT,
        mother_roi=EllipseRoi.from_center(25, 25, radius_x=9),
    )
    initialize_propagation(store, e)
    summary = propagation_summary(store, e)
    assert summary["bud"]["window_len"] <= 4
    assert summary["mother"]["window_len"] <= 7
    assert summary["bud_frames"] == [1, 2, 3, 4]
    assert summary["mother_frames"] == [1, 2, 3, 4]  # clipped; no ≤0
    assert min(summary["mother_frames"]) >= 1

    # late birth near end
    t_late = store.n_frames - 1
    e2 = store.add_event(t_birth=t_late, bud_roi=EllipseRoi.from_center(60, 60))
    assign_mother(
        store,
        e2,
        status=MotherStatus.ABSENT,
        confidence=Confidence.CONFIDENT,
    )
    initialize_propagation(store, e2)
    s2 = propagation_summary(store, e2)
    assert max(s2["bud_frames"]) <= store.n_frames
    assert max(s2["mother_frames"]) <= store.n_frames
    assert s2["bud"]["window_len"] <= 4
    assert s2["mother"]["window_len"] <= 7


def test_roi_removal_persists_after_reload(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "demo")
    e = store.add_event(t_birth=16, bud_roi=EllipseRoi.from_center(52, 41))
    assign_mother(
        store,
        e,
        status=MotherStatus.PRESENT,
        confidence=Confidence.CONFIDENT,
        mother_roi=EllipseRoi.from_center(40, 45, radius_x=10),
    )
    initialize_propagation(store, e)
    mark_roi_absent(store, e, ObjectType.BUD, 18)
    mark_roi_absent(store, e, ObjectType.MOTHER, 14)

    reopened = AnnotationStore.open(store.root)
    # Re-init must NOT resurrect deleted frame ROIs.
    initialize_propagation(reopened, e, force_missing_only=True)
    bud = reopened.get_roi(e, ObjectType.BUD, 18)
    mother = reopened.get_roi(e, ObjectType.MOTHER, 14)
    assert bud is not None and _as_bool(bud["present"]) is False
    assert mother is not None and _as_bool(mother["present"]) is False


def test_suspicious_and_resume(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "demo")
    e = store.add_event(t_birth=16, bud_roi=EllipseRoi.from_center(52, 41))
    set_suspicious(store, e, True, notes="possible duplicate")
    root = store.root
    again = AnnotationStore.open(root)
    ev = again.get_event(e)
    assert _as_bool(ev["suspicious"]) is True
    assert "duplicate" in str(ev["notes"])


def test_soft_delete_keeps_id_stable(store: AnnotationStore) -> None:
    e1 = store.add_event(t_birth=5, bud_roi=EllipseRoi.from_center(10, 10))
    e2 = store.add_event(t_birth=6, bud_roi=EllipseRoi.from_center(11, 11))
    store.soft_delete_event(e1)
    e3 = store.add_event(t_birth=7, bud_roi=EllipseRoi.from_center(12, 12))
    assert e3 == 3
    assert e1 not in [int(x) for x in store.active_events()["event_id"]]
    assert e2 in [int(x) for x in store.active_events()["event_id"]]


def test_export_helpers(store: AnnotationStore, tmp_path: Path) -> None:
    e = store.add_event(t_birth=16, bud_roi=EllipseRoi.from_center(52, 41))
    assign_mother(
        store,
        e,
        status=MotherStatus.PRESENT,
        confidence=Confidence.CONFIDENT,
        mother_roi=EllipseRoi.from_center(40, 45),
    )
    early = export_early_manual_buds(store, tmp_path / "early.csv")
    mother = export_mother_centroid_annotations(store, tmp_path / "mother.csv")
    edf = pd.read_csv(early)
    mdf = pd.read_csv(mother)
    assert list(edf["t"]) == [16]
    assert list(mdf["mother_status"]) == ["mother_anchored"]


def test_window_helpers_unit() -> None:
    assert bud_window(10, n_frames=100) == [10, 11, 12, 13]
    assert mother_window(10, n_frames=100) == list(range(7, 14))
    assert len(bud_window(10, n_frames=100)) <= 4
    assert len(mother_window(10, n_frames=100)) <= 7
