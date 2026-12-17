"""Controller-level P0 contracts (no invented mothers; temp bud consumption)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from manual_annotation_v2.geometry import EllipseRoi
from manual_annotation_v2.mock import create_demo_store
from manual_annotation_v2.schemas import Confidence, MotherStatus, ObjectType, Stage
from manual_annotation_v2.store import _as_bool
from manual_annotation_v2.viewer import ManualAnnotationController


class _FakeDims:
    def __init__(self, t: int = 0):
        self.current_step = (t, 0, 0)
        self.events = SimpleNamespace(current_step=SimpleNamespace(connect=lambda *_a, **_k: None))


class _FakeShapes:
    def __init__(self):
        self.data = []


class _FakeViewer:
    def __init__(self, n_frames: int):
        self.dims = _FakeDims(0)
        self._layers = {}

    def add_image(self, *a, **k):
        return SimpleNamespace(name=k.get("name", "image"))

    def add_shapes(self, *a, **k):
        layer = _FakeShapes()
        self._layers[k.get("name")] = layer
        return layer


@pytest.fixture()
def ctrl(tmp_path: Path):
    store = create_demo_store(tmp_path / "demo")
    viewer = _FakeViewer(store.n_frames)
    return ManualAnnotationController(store, viewer), store


def test_set_mother_present_does_not_invent(ctrl) -> None:
    controller, store = ctrl
    controller.goto_stage(Stage.EVENTS)
    eid = store.add_event(t_birth=10, bud_roi=EllipseRoi.from_center(30, 30))
    controller.event_index = 0
    controller.goto_stage(Stage.MOTHERS)
    controller._pending_mother_roi = None
    controller.set_mother_present(Confidence.CONFIDENT.value)
    assert store.get_event(eid)["mother_status"] == "unassigned"


def test_pending_mother_bound_to_event(ctrl) -> None:
    controller, store = ctrl
    a = store.add_event(t_birth=10, bud_roi=EllipseRoi.from_center(30, 30))
    b = store.add_event(t_birth=12, bud_roi=EllipseRoi.from_center(50, 50))
    controller.goto_stage(Stage.MOTHERS)
    ids = controller.active_event_ids()
    controller.event_index = ids.index(b)
    controller._pending_mother_roi = EllipseRoi.from_center(1, 1)
    controller._pending_mother_event_id = a  # mismatch
    controller.set_mother_present(Confidence.CONFIDENT.value)
    assert store.get_event(b)["mother_status"] == "unassigned"


def test_add_pending_bud_consumes_temp(ctrl) -> None:
    controller, store = ctrl
    controller.goto_stage(Stage.EVENTS)
    controller._pending_bud_roi = EllipseRoi.from_center(30, 30)
    controller._pending_bud_frame = 10
    eid = controller.add_pending_bud_event()
    assert eid == 1
    assert controller._pending_bud_roi is None
    # Second add without new temp does nothing
    assert controller.add_pending_bud_event() is None
    assert len(store.active_events()) == 1


def test_mark_absent_uses_displayed_frame(ctrl) -> None:
    controller, store = ctrl
    eid = store.add_event(t_birth=10, bud_roi=EllipseRoi.from_center(30, 30))
    from manual_annotation_v2.workflow import assign_mother, initialize_propagation

    assign_mother(
        store,
        eid,
        status=MotherStatus.PRESENT,
        confidence=Confidence.CONFIDENT,
        mother_roi=EllipseRoi.from_center(20, 20),
    )
    initialize_propagation(store, eid)
    # Locked stages: advance one step at a time.
    controller.goto_stage(Stage.MOTHERS)
    controller.goto_stage(Stage.PROPAGATE)
    controller.prop_object = ObjectType.BUD
    # Simulate Napari slider at frame 12 (0-based index 11)
    controller.viewer.dims.current_step = (11, 0, 0)
    controller.mark_current_absent()
    assert _as_bool(store.get_roi(eid, ObjectType.BUD, 12)["present"]) is False
    assert _as_bool(store.get_roi(eid, ObjectType.BUD, 10)["present"]) is True
