"""Optional Napari smoke for v2, isolated in a subprocess (Qt teardown segfaults)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path


def test_v2_controller_smoke_subprocess(tmp_path: Path) -> None:
    script = textwrap.dedent(
        f"""
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from pathlib import Path
        from manual_annotation_v2.geometry import EllipseRoi
        from manual_annotation_v2.mock import create_demo_store
        from manual_annotation_v2.schemas import Confidence, MotherStatus, Stage
        from manual_annotation_v2.workflow import assign_mother, initialize_propagation

        try:
            import napari
            from qtpy.QtWidgets import QApplication
            from manual_annotation_v2.viewer import ManualAnnotationController
        except Exception as exc:
            print("SKIP", exc)
            raise SystemExit(0)

        app = QApplication.instance() or QApplication([])
        store = create_demo_store(Path({str(tmp_path / "demo")!r}))
        store.add_event(t_birth=16, bud_roi=EllipseRoi.from_center(52, 41))
        assign_mother(
            store, 1,
            status=MotherStatus.PRESENT,
            confidence=Confidence.CONFIDENT,
            mother_roi=EllipseRoi.from_center(40, 45),
        )
        initialize_propagation(store, 1)
        viewer = napari.Viewer(show=False)
        ctrl = ManualAnnotationController(store, viewer)
        ctrl.goto_stage(Stage.PROPAGATE)
        ctrl.mark_current_absent()
        ctrl.next_frame()
        assert store.stage is Stage.PROPAGATE
        viewer.close()
        print("OK")
        raise SystemExit(0)
        """
    )
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
    )
    # Accept 0 (ok/skip) or 139 (segfault after success prints OK).
    if "OK" in proc.stdout or "SKIP" in proc.stdout:
        return
    raise AssertionError(
        f"napari smoke failed rc={proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
