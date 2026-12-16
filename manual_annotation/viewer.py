"""Napari viewer wiring for the manual annotation prototype."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from .annotation import AnnotationSession
from .project import AnnotationProject
from .schemas import (
    DEFAULT_BUD_RADIUS_PX,
    BuddingDecision,
    coerce_budding_decision,
    pipeline_frame_to_index,
)

try:
    import napari
    from magicgui import magicgui
    from napari.utils.notifications import show_info
except ImportError as exc:  # pragma: no cover - exercised only without napari
    napari = None  # type: ignore[assignment]
    magicgui = None  # type: ignore[assignment]
    show_info = None  # type: ignore[assignment]
    _NAPARI_IMPORT_ERROR = exc
else:
    _NAPARI_IMPORT_ERROR = None


def _require_napari() -> None:
    if napari is None:
        raise ImportError(
            "napari is required for the annotation UI. "
            "Install with: pip install -r requirements-manual-annotation.txt"
        ) from _NAPARI_IMPORT_ERROR


class AnnotationController:
    """Controller that keeps Napari layers in sync with :class:`AnnotationSession`."""

    def __init__(self, project: AnnotationProject, viewer: Any) -> None:
        self.project = project
        self.session: AnnotationSession = project.session
        self.viewer = viewer
        self._mother_pick_armed = False
        self._status_callback: Callable[[str], None] | None = None

        self.image_layer = viewer.add_image(
            project.stack,
            name="brightfield",
            colormap="gray",
            blending="translucent",
        )
        self.bud_layer = viewer.add_points(
            np.zeros((0, 3)),
            name="bud",
            size=2 * DEFAULT_BUD_RADIUS_PX,
            face_color="#ff5555",
            border_color="white",
            opacity=0.85,
            ndim=3,
        )
        self.mother_layer = viewer.add_points(
            np.zeros((0, 3)),
            name="mother",
            size=16,
            face_color="#55aaff",
            border_color="white",
            opacity=0.9,
            ndim=3,
        )
        self.mother_layer.mouse_drag_callbacks.append(self._on_mother_click)

        self.refresh_current_event()

    def set_status_callback(self, callback: Callable[[str], None]) -> None:
        self._status_callback = callback

    def status(self, message: str) -> None:
        if self._status_callback is not None:
            self._status_callback(message)
        elif show_info is not None:
            show_info(message)

    @property
    def current_index(self) -> int:
        return int(self.session.current_index)

    @property
    def current_event(self) -> pd.Series:
        return self.session.event_at(self.current_index)

    def refresh_current_event(self) -> None:
        ev = self.current_event
        event_id = int(ev["event_id"])
        t0 = pipeline_frame_to_index(int(ev["t_birth"]))
        t0 = int(np.clip(t0, 0, self.project.n_frames - 1))

        # Napari image dims are (T, Y, X); points use (t, y, x).
        step = list(self.viewer.dims.current_step)
        if step:
            step[0] = t0
            self.viewer.dims.current_step = tuple(step)
        self.bud_layer.data = np.array([[t0, float(ev["y"]), float(ev["x"])]], dtype=float)

        ann = self.session.get_annotation(event_id)
        if (
            ann is not None
            and pd.notna(ann.get("mother_x"))
            and pd.notna(ann.get("mother_y"))
        ):
            self.mother_layer.data = np.array(
                [[t0, float(ann["mother_y"]), float(ann["mother_x"])]],
                dtype=float,
            )
        else:
            self.mother_layer.data = np.zeros((0, 3))

        decision = (
            coerce_budding_decision(ann.get("is_budding"))
            if ann is not None
            else BuddingDecision.UNREVIEWED
        )
        self.status(self._format_status(event_id, decision))

    def _format_status(self, event_id: int, decision: BuddingDecision) -> str:
        counts = self.session.summary()
        return (
            f"Event {event_id} ({self.current_index + 1}/{self.session.n_events})  "
            f"is_budding={decision.value}  "
            f"[yes={counts['yes']} no={counts['no']} "
            f"uncertain={counts['uncertain']} unreviewed={counts['unreviewed']}]"
        )

    def go_to(self, index: int) -> None:
        self.session.current_index = int(np.clip(index, 0, self.session.n_events - 1))
        self._mother_pick_armed = False
        self.refresh_current_event()

    def next_event(self) -> None:
        self.go_to(self.current_index + 1)

    def prev_event(self) -> None:
        self.go_to(self.current_index - 1)

    def mark_budding(self, decision: BuddingDecision) -> None:
        ev = self.current_event
        self.session.set_budding_decision(int(ev["event_id"]), decision)
        self.refresh_current_event()
        self.status(
            f"Saved is_budding={decision.value} for event {int(ev['event_id'])}"
        )

    def arm_mother_pick(self) -> None:
        self._mother_pick_armed = True
        self.viewer.layers.selection = [self.mother_layer]
        self.status("Click the mother cell on the image (mother layer armed).")

    def _on_mother_click(self, layer: Any, event: Any) -> None:
        if not self._mother_pick_armed:
            return
        if event.type != "mouse_press":
            return
        coords = layer.world_to_data(event.position)
        # coords: (t, y, x)
        y, x = float(coords[1]), float(coords[2])
        ev = self.current_event
        self.session.set_mother_from_point(int(ev["event_id"]), x=x, y=y)
        self._mother_pick_armed = False
        self.refresh_current_event()
        self.status(
            f"Mother set at ({x:.1f}, {y:.1f}) for event {int(ev['event_id'])} "
            f"(is_budding unchanged)"
        )

    def clear_mother(self) -> None:
        ev = self.current_event
        self.session.clear_mother(int(ev["event_id"]))
        self.refresh_current_event()

    def save(self) -> None:
        path = self.session.save()
        self.status(f"Saved session to {path}")


def build_controls(controller: AnnotationController) -> Any:
    """Create a magicgui dock widget bound to ``controller``."""
    _require_napari()

    @magicgui(call_button="YES — real bud (Y)")
    def mark_yes() -> None:
        controller.mark_budding(BuddingDecision.YES)

    @magicgui(call_button="NO — not a bud (N)")
    def mark_no() -> None:
        controller.mark_budding(BuddingDecision.NO)

    @magicgui(call_button="UNCERTAIN (U)")
    def mark_uncertain() -> None:
        controller.mark_budding(BuddingDecision.UNCERTAIN)

    @magicgui(call_button="Pick mother click (M)")
    def pick_mother() -> None:
        controller.arm_mother_pick()

    @magicgui(call_button="Clear mother")
    def clear_mother() -> None:
        controller.clear_mother()

    @magicgui(call_button="Previous event")
    def prev_event() -> None:
        controller.prev_event()

    @magicgui(call_button="Next event")
    def next_event() -> None:
        controller.next_event()

    @magicgui(call_button="Save now")
    def save_now() -> None:
        controller.save()

    from magicgui.widgets import Container, Label

    help_label = Label(
        value=(
            "Questions are separate:\n"
            "1) Is this a budding event? (Y/N/U)\n"
            "2) If yes, which cell is the mother? (M then click)\n"
            "←/→ events · Enter = save + next"
        )
    )

    panel = Container(
        widgets=[
            help_label,
            mark_yes,
            mark_no,
            mark_uncertain,
            pick_mother,
            clear_mother,
            prev_event,
            next_event,
            save_now,
        ],
        labels=False,
    )
    panel.native.setWindowTitle("Manual budding annotation")
    return panel


def bind_keybindings(viewer: Any, controller: AnnotationController) -> None:
    """Register keyboard shortcuts on the napari viewer."""

    @viewer.bind_key("Y")
    def _yes(_viewer: Any) -> None:
        controller.mark_budding(BuddingDecision.YES)

    @viewer.bind_key("N")
    def _no(_viewer: Any) -> None:
        controller.mark_budding(BuddingDecision.NO)

    @viewer.bind_key("U")
    def _uncertain(_viewer: Any) -> None:
        controller.mark_budding(BuddingDecision.UNCERTAIN)

    @viewer.bind_key("M")
    def _mother(_viewer: Any) -> None:
        controller.arm_mother_pick()

    @viewer.bind_key("Left")
    def _prev(_viewer: Any) -> None:
        controller.prev_event()

    @viewer.bind_key("Right")
    def _next(_viewer: Any) -> None:
        controller.next_event()

    @viewer.bind_key("Enter")
    def _save_next(_viewer: Any) -> None:
        controller.save()
        controller.next_event()


def create_viewer(project: AnnotationProject, *, show: bool = True) -> Any:
    """Create a napari Viewer configured for ``project``."""
    _require_napari()
    viewer = napari.Viewer(title=f"Manual annotation — {project.movie_name}", show=show)
    controller = AnnotationController(project, viewer)
    panel = build_controls(controller)
    viewer.window.add_dock_widget(panel, name="Annotation", area="right")
    bind_keybindings(viewer, controller)
    viewer._manual_annotation_controller = controller  # type: ignore[attr-defined]
    return viewer
