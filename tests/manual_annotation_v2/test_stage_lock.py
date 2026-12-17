"""Locked stage progression: buds → mothers → propagate → QC."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from manual_annotation_v2.geometry import EllipseRoi
from manual_annotation_v2.mock import create_demo_store
from manual_annotation_v2.schemas import Confidence, MotherStatus, Stage
from manual_annotation_v2.viewer import ManualAnnotationController
from manual_annotation_v2.workflow import assign_mother, initialize_propagation


class _FakeDims:
    def __init__(self) -> None:
        self.current_step = (0, 0, 0)
        self.events = SimpleNamespace(current_step=SimpleNamespace(connect=lambda *_a, **_k: None))


class _FakeShapes:
    def __init__(self) -> None:
        self.data = []


class _FakeViewer:
    def __init__(self) -> None:
        self.dims = _FakeDims()

    def add_image(self, *a, **k):
        return SimpleNamespace(name="image")

    def add_shapes(self, *a, **k):
        return _FakeShapes()


@pytest.fixture()
def ctrl(tmp_path: Path):
    store = create_demo_store(tmp_path / "demo")
    return ManualAnnotationController(store, _FakeViewer()), store


def test_cannot_open_mothers_without_buds(ctrl) -> None:
    controller, store = ctrl
    controller.goto_stage(Stage.MOTHERS)
    assert store.stage is Stage.EVENTS


def test_cannot_skip_to_propagate(ctrl) -> None:
    controller, store = ctrl
    store.add_event(t_birth=10, bud_roi=EllipseRoi.from_center(30, 30))
    controller.goto_stage(Stage.PROPAGATE)
    assert store.stage is Stage.EVENTS


def test_advance_buds_to_mothers(ctrl) -> None:
    controller, store = ctrl
    store.add_event(t_birth=10, bud_roi=EllipseRoi.from_center(30, 30))
    controller.advance_stage()
    assert store.stage is Stage.MOTHERS


def test_propagate_requires_all_mothers(ctrl) -> None:
    controller, store = ctrl
    e1 = store.add_event(t_birth=10, bud_roi=EllipseRoi.from_center(30, 30))
    store.add_event(t_birth=12, bud_roi=EllipseRoi.from_center(40, 40))
    assign_mother(
        store,
        e1,
        status=MotherStatus.PRESENT,
        confidence=Confidence.CONFIDENT,
        mother_roi=EllipseRoi.from_center(20, 20),
    )
    controller.goto_stage(Stage.MOTHERS)
    controller.advance_stage()
    assert store.stage is Stage.MOTHERS  # second event still unassigned


def test_full_lock_chain(ctrl) -> None:
    controller, store = ctrl
    eid = store.add_event(t_birth=10, bud_roi=EllipseRoi.from_center(30, 30))
    controller.advance_stage()
    assert store.stage is Stage.MOTHERS
    assign_mother(
        store,
        eid,
        status=MotherStatus.ABSENT,
        confidence=Confidence.CONFIDENT,
    )
    controller.advance_stage()
    assert store.stage is Stage.PROPAGATE
    initialize_propagation(store, eid)
    controller.advance_stage()
    assert store.stage is Stage.REVIEW
