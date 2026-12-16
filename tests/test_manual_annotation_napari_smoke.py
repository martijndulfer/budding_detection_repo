"""Optional Napari smoke test (skipped if napari/Qt/EGL unavailable)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

napari = pytest.importorskip("napari")

from manual_annotation.project import create_demo_project
from manual_annotation.schemas import BuddingDecision
from manual_annotation.viewer import AnnotationController


@pytest.fixture(scope="module", autouse=True)
def _offscreen_qt() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _qt_available() -> bool:
    try:
        from qtpy.QtWidgets import QApplication

        _ = QApplication.instance() or QApplication([])
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _qt_available(), reason="Qt/EGL backend unavailable")
def test_napari_viewer_controller_smoke(tmp_path: Path) -> None:
    project = create_demo_project(tmp_path / "demo")
    viewer = napari.Viewer(show=False)
    try:
        controller = AnnotationController(project, viewer)
        controller.mark_budding(BuddingDecision.YES)
        controller.session.set_mother_from_point(1, 55.0, 42.0)
        controller.refresh_current_event()
        controller.next_event()
        assert controller.current_index == 1
        assert project.session_path.exists()
        assert "bud" in viewer.layers
        assert "mother" in viewer.layers
        assert "brightfield" in viewer.layers
        ann = controller.session.get_annotation(1)
        assert ann is not None
        assert float(ann["mother_x"]) == pytest.approx(55.0)
    finally:
        viewer.close()
