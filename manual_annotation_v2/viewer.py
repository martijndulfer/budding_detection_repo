"""Napari UI for the four-stage manual annotation workflow."""

from __future__ import annotations

from typing import Any

import numpy as np

from .frames import bud_window, index_to_pipeline_frame, mother_window, pipeline_frame_to_index
from .geometry import EllipseRoi
from .schemas import Confidence, MotherStatus, ObjectType, Stage
from .store import AnnotationStore, _as_bool
from .workflow import (
    assign_mother,
    copy_roi_from_previous,
    initialize_propagation,
    mark_roi_absent,
    set_suspicious,
)

try:
    import napari
    from magicgui import magicgui
    from magicgui.widgets import Container, Label
    from napari.utils.notifications import show_info
except ImportError as exc:  # pragma: no cover
    napari = None
    magicgui = None
    Container = Label = None
    show_info = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def _require_napari() -> None:
    if napari is None:
        raise ImportError(
            "napari is required. pip install -r requirements-manual-annotation.txt"
        ) from _IMPORT_ERROR


class ManualAnnotationController:
    """Stage-aware controller; never loads model/detection outputs."""

    def __init__(self, store: AnnotationStore, viewer: Any) -> None:
        self.store = store
        self.viewer = viewer
        self.event_index = 0
        self.prop_object = ObjectType.BUD
        self.prop_frame_index = 0  # index into current window list
        self._pending_mother_roi: EllipseRoi | None = None

        self.image_layer = viewer.add_image(
            store.stack, name="brightfield", colormap="gray"
        )
        self.bud_shapes = viewer.add_shapes(
            name="bud_rois",
            shape_type="ellipse",
            edge_color="#ff5555",
            face_color="#ff555544",
            ndim=3,
        )
        self.mother_shapes = viewer.add_shapes(
            name="mother_rois",
            shape_type="ellipse",
            edge_color="#55aaff",
            face_color="#55aaff44",
            ndim=3,
        )
        self.refresh()

    # ---------------------------------------------------------------- helpers
    def info(self, msg: str) -> None:
        if show_info is not None:
            show_info(msg)
        print(msg)

    def active_event_ids(self) -> list[int]:
        df = self.store.active_events()
        if df.empty:
            return []
        return [int(x) for x in df["event_id"].tolist()]

    def current_event_id(self) -> int | None:
        ids = self.active_event_ids()
        if not ids:
            return None
        self.event_index = int(np.clip(self.event_index, 0, len(ids) - 1))
        return ids[self.event_index]

    def set_frame_1based(self, frame: int) -> None:
        idx = int(np.clip(pipeline_frame_to_index(frame), 0, self.store.n_frames - 1))
        step = list(self.viewer.dims.current_step)
        if step:
            step[0] = idx
            self.viewer.dims.current_step = tuple(step)

    def current_frame_1based(self) -> int:
        return index_to_pipeline_frame(int(self.viewer.dims.current_step[0]))

    def status_text(self) -> str:
        eid = self.current_event_id()
        n = len(self.active_event_ids())
        return (
            f"stage={self.store.stage.value}  frame={self.current_frame_1based()}  "
            f"event={eid} ({self.event_index + 1}/{max(n, 1)})  "
            f"events={n}"
        )

    # ---------------------------------------------------------------- refresh
    def refresh(self) -> None:
        stage = self.store.stage
        self.bud_shapes.data = []
        self.mother_shapes.data = []
        if stage is Stage.EVENTS:
            self._refresh_all_birth_buds()
        elif stage is Stage.MOTHERS:
            self._refresh_current_mother_stage()
        elif stage is Stage.PROPAGATE:
            self._refresh_propagate()
        else:
            self._refresh_current_mother_stage()
            self._refresh_propagate()
        self.info(self.status_text())

    def _ellipse_3d(self, frame_1based: int, roi: EllipseRoi) -> np.ndarray:
        t = pipeline_frame_to_index(frame_1based)
        xy = roi.to_napari_ellipse()  # (4, 2) yx
        return np.column_stack([np.full(len(xy), t), xy[:, 0], xy[:, 1]])

    def _refresh_all_birth_buds(self) -> None:
        data = []
        for _, ev in self.store.active_events().iterrows():
            eid = int(ev["event_id"])
            t = int(ev["t_birth"])
            row = self.store.get_roi(eid, ObjectType.BUD, t)
            roi = self.store.roi_from_row(row) if row is not None else None
            if roi is not None:
                data.append(self._ellipse_3d(t, roi))
        self.bud_shapes.data = data

    def _refresh_current_mother_stage(self) -> None:
        eid = self.current_event_id()
        if eid is None:
            return
        ev = self.store.get_event(eid)
        t = int(ev["t_birth"])
        self.set_frame_1based(t)
        bud = self.store.get_roi(eid, ObjectType.BUD, t)
        bud_roi = self.store.roi_from_row(bud) if bud is not None else None
        if bud_roi is not None:
            self.bud_shapes.data = [self._ellipse_3d(t, bud_roi)]
        mother = self.store.get_roi(eid, ObjectType.MOTHER, t)
        mother_roi = self.store.roi_from_row(mother) if mother is not None else None
        if mother_roi is not None:
            self.mother_shapes.data = [self._ellipse_3d(t, mother_roi)]

    def _current_window(self) -> list[int]:
        eid = self.current_event_id()
        if eid is None:
            return []
        t = int(self.store.get_event(eid)["t_birth"])
        if self.prop_object is ObjectType.BUD:
            return bud_window(t, n_frames=self.store.n_frames)
        return mother_window(t, n_frames=self.store.n_frames)

    def _refresh_propagate(self) -> None:
        eid = self.current_event_id()
        if eid is None:
            return
        window = self._current_window()
        if not window:
            return
        self.prop_frame_index = int(np.clip(self.prop_frame_index, 0, len(window) - 1))
        frame = window[self.prop_frame_index]
        self.set_frame_1based(frame)
        data_bud, data_mother = [], []
        for f in window:
            for obj, bucket in (
                (ObjectType.BUD, data_bud),
                (ObjectType.MOTHER, data_mother),
            ):
                row = self.store.get_roi(eid, obj, f)
                roi = self.store.roi_from_row(row) if row is not None else None
                if roi is not None:
                    bucket.append(self._ellipse_3d(f, roi))
        self.bud_shapes.data = data_bud
        self.mother_shapes.data = data_mother

    # ---------------------------------------------------------------- stages
    def goto_stage(self, stage: Stage) -> None:
        self.store.set_stage(stage)
        self.refresh()

    def next_event(self) -> None:
        ids = self.active_event_ids()
        if not ids:
            return
        self.event_index = min(self.event_index + 1, len(ids) - 1)
        self.prop_frame_index = 0
        self.refresh()

    def prev_event(self) -> None:
        self.event_index = max(self.event_index - 1, 0)
        self.prop_frame_index = 0
        self.refresh()

    def next_frame(self) -> None:
        if self.store.stage is Stage.PROPAGATE:
            window = self._current_window()
            if window:
                self.prop_frame_index = min(self.prop_frame_index + 1, len(window) - 1)
                self.refresh()
                return
        f = min(self.current_frame_1based() + 1, self.store.n_frames)
        self.set_frame_1based(f)
        self.info(self.status_text())

    def prev_frame(self) -> None:
        if self.store.stage is Stage.PROPAGATE:
            window = self._current_window()
            if window:
                self.prop_frame_index = max(self.prop_frame_index - 1, 0)
                self.refresh()
                return
        f = max(self.current_frame_1based() - 1, 1)
        self.set_frame_1based(f)
        self.info(self.status_text())

    # ---------------------------------------------------------------- step 1
    def add_bud_at_current_frame(self, cx: float, cy: float, *, radius: float = 8.0) -> int:
        frame = self.current_frame_1based()
        eid = self.store.add_event(
            t_birth=frame, bud_roi=EllipseRoi.from_center(cx, cy, radius_x=radius)
        )
        ids = self.active_event_ids()
        self.event_index = ids.index(eid)
        self.refresh()
        self.info(f"Created event {eid} at t_birth={frame}")
        return eid

    def delete_current_event(self) -> None:
        eid = self.current_event_id()
        if eid is None:
            return
        self.store.soft_delete_event(eid)
        self.event_index = max(0, self.event_index - 1)
        self.refresh()

    # ---------------------------------------------------------------- step 2
    def set_mother_present(self, confidence: str, roi: EllipseRoi | None = None) -> None:
        eid = self.current_event_id()
        if eid is None:
            return
        roi = roi or self._pending_mother_roi
        if roi is None:
            # default near bud
            ev = self.store.get_event(eid)
            roi = EllipseRoi.from_center(
                float(ev["bud_centroid_x"]) - 12.0,
                float(ev["bud_centroid_y"]),
                radius_x=10.0,
            )
        assign_mother(
            self.store,
            eid,
            status=MotherStatus.PRESENT,
            confidence=confidence,
            mother_roi=roi,
        )
        self._pending_mother_roi = None
        self.refresh()

    def set_mother_absent(self, confidence: str) -> None:
        eid = self.current_event_id()
        if eid is None:
            return
        assign_mother(
            self.store,
            eid,
            status=MotherStatus.ABSENT,
            confidence=confidence,
            mother_roi=None,
        )
        self.refresh()

    def capture_mother_from_layer(self) -> None:
        """Read the first mother ellipse drawn in the mother_rois layer."""
        if len(self.mother_shapes.data) == 0:
            self.info("Draw an ellipse on mother_rois first.")
            return
        # Use last shape; strip time coordinate if present.
        coords = np.asarray(self.mother_shapes.data[-1], dtype=float)
        if coords.shape[1] == 3:
            yx = coords[:, 1:]
        else:
            yx = coords
        self._pending_mother_roi = EllipseRoi.from_napari_ellipse(yx)
        self.info(
            f"Captured mother ROI centroid="
            f"({self._pending_mother_roi.cx:.1f},{self._pending_mother_roi.cy:.1f})"
        )

    def capture_bud_from_layer_and_add(self) -> None:
        if len(self.bud_shapes.data) == 0:
            # click-less fallback: use image center-ish cursor alternative — require draw
            self.info("Draw an ellipse on bud_rois at the new bud, then press Add.")
            return
        coords = np.asarray(self.bud_shapes.data[-1], dtype=float)
        if coords.shape[1] == 3:
            t = int(coords[0, 0])
            yx = coords[:, 1:]
            self.set_frame_1based(index_to_pipeline_frame(t))
        else:
            yx = coords
        roi = EllipseRoi.from_napari_ellipse(yx)
        eid = self.store.add_event(t_birth=self.current_frame_1based(), bud_roi=roi)
        ids = self.active_event_ids()
        self.event_index = ids.index(eid)
        self.refresh()
        self.info(f"Created event {eid}")

    # ---------------------------------------------------------------- step 3
    def init_propagation(self) -> None:
        eid = self.current_event_id()
        if eid is None:
            return
        created = initialize_propagation(self.store, eid)
        self.info(f"Seeded ROIs for event {eid}: {created}")
        self.refresh()

    def mark_current_absent(self) -> None:
        eid = self.current_event_id()
        if eid is None:
            return
        window = self._current_window()
        if not window:
            return
        frame = window[self.prop_frame_index]
        mark_roi_absent(self.store, eid, self.prop_object, frame)
        self.refresh()

    def copy_from_prev(self) -> None:
        eid = self.current_event_id()
        if eid is None:
            return
        window = self._current_window()
        if not window:
            return
        frame = window[self.prop_frame_index]
        ok = copy_roi_from_previous(self.store, eid, self.prop_object, frame)
        self.info("Copied ROI" if ok else "No earlier present ROI to copy")
        self.refresh()

    def toggle_prop_object(self) -> None:
        self.prop_object = (
            ObjectType.MOTHER if self.prop_object is ObjectType.BUD else ObjectType.BUD
        )
        self.prop_frame_index = 0
        self.refresh()
        self.info(f"Editing object={self.prop_object.value}")

    def persist_edited_shapes(self) -> None:
        """Write current visible shape geometries back for the active prop frame."""
        eid = self.current_event_id()
        if eid is None or self.store.stage is not Stage.PROPAGATE:
            return
        window = self._current_window()
        if not window:
            return
        frame = window[self.prop_frame_index]
        # Prefer shapes whose time index matches the active frame.
        for layer, obj in (
            (self.bud_shapes, ObjectType.BUD),
            (self.mother_shapes, ObjectType.MOTHER),
        ):
            for shape in layer.data:
                arr = np.asarray(shape, dtype=float)
                if arr.size == 0:
                    continue
                if arr.shape[1] == 3:
                    t = int(round(float(arr[:, 0].mean())))
                    if index_to_pipeline_frame(t) != frame:
                        continue
                    yx = arr[:, 1:]
                else:
                    yx = arr
                roi = EllipseRoi.from_napari_ellipse(yx)
                self.store.upsert_roi(
                    event_id=eid, object_type=obj, frame=frame, present=True, roi=roi
                )
        self.refresh()

    # ---------------------------------------------------------------- step 4
    def toggle_suspicious(self) -> None:
        eid = self.current_event_id()
        if eid is None:
            return
        ev = self.store.get_event(eid)
        set_suspicious(self.store, eid, not _as_bool(ev["suspicious"]))
        self.refresh()


def build_controls(controller: ManualAnnotationController) -> Any:
    _require_napari()

    @magicgui(call_button="Stage 1 — Events")
    def stage1() -> None:
        controller.goto_stage(Stage.EVENTS)

    @magicgui(call_button="Stage 2 — Mothers")
    def stage2() -> None:
        controller.goto_stage(Stage.MOTHERS)

    @magicgui(call_button="Stage 3 — Propagate")
    def stage3() -> None:
        controller.goto_stage(Stage.PROPAGATE)

    @magicgui(call_button="Stage 4 — Review")
    def stage4() -> None:
        controller.goto_stage(Stage.REVIEW)

    @magicgui(call_button="Add bud ellipse as event")
    def add_event() -> None:
        controller.capture_bud_from_layer_and_add()

    @magicgui(call_button="Delete current event")
    def del_event() -> None:
        controller.delete_current_event()

    @magicgui(call_button="Capture mother ellipse")
    def capture_mother() -> None:
        controller.capture_mother_from_layer()

    @magicgui(call_button="Mother PRESENT + CONFIDENT")
    def mother_present_conf() -> None:
        controller.set_mother_present(Confidence.CONFIDENT.value)

    @magicgui(call_button="Mother PRESENT + AMBIGUOUS")
    def mother_present_amb() -> None:
        controller.set_mother_present(Confidence.AMBIGUOUS.value)

    @magicgui(call_button="Mother ABSENT + CONFIDENT")
    def mother_absent_conf() -> None:
        controller.set_mother_absent(Confidence.CONFIDENT.value)

    @magicgui(call_button="Mother ABSENT + AMBIGUOUS")
    def mother_absent_amb() -> None:
        controller.set_mother_absent(Confidence.AMBIGUOUS.value)

    @magicgui(call_button="Init ROI windows (copy)")
    def init_prop() -> None:
        controller.init_propagation()

    @magicgui(call_button="Toggle bud/mother edit target")
    def toggle_obj() -> None:
        controller.toggle_prop_object()

    @magicgui(call_button="Mark ROI absent (this frame)")
    def mark_absent() -> None:
        controller.mark_current_absent()

    @magicgui(call_button="Copy ROI from previous frame")
    def copy_prev() -> None:
        controller.copy_from_prev()

    @magicgui(call_button="Save edited shapes")
    def save_shapes() -> None:
        controller.persist_edited_shapes()

    @magicgui(call_button="Toggle suspicious")
    def tog_sus() -> None:
        controller.toggle_suspicious()

    @magicgui(call_button="Previous event")
    def prev_ev() -> None:
        controller.prev_event()

    @magicgui(call_button="Next event")
    def next_ev() -> None:
        controller.next_event()

    @magicgui(call_button="Previous frame")
    def prev_fr() -> None:
        controller.prev_frame()

    @magicgui(call_button="Next frame")
    def next_fr() -> None:
        controller.next_frame()

    help_label = Label(
        value=(
            "MANUAL ONLY — no TAP/detections/ranking.\n"
            "1) Draw bud ellipse → Add event\n"
            "2) Capture mother or mark ABSENT + confidence\n"
            "3) Init windows; edit/move; Absent removes frame ROI\n"
            "4) Toggle suspicious\n"
            "Keys: 1-4 stages, ←/→ frame, [/] event, X absent, C copy, S suspicious"
        )
    )

    panel = Container(
        widgets=[
            help_label,
            stage1,
            stage2,
            stage3,
            stage4,
            add_event,
            del_event,
            capture_mother,
            mother_present_conf,
            mother_present_amb,
            mother_absent_conf,
            mother_absent_amb,
            init_prop,
            toggle_obj,
            mark_absent,
            copy_prev,
            save_shapes,
            tog_sus,
            prev_ev,
            next_ev,
            prev_fr,
            next_fr,
        ],
        labels=False,
    )
    return panel


def bind_keys(viewer: Any, controller: ManualAnnotationController) -> None:
    @viewer.bind_key("1")
    def _s1(_v: Any) -> None:
        controller.goto_stage(Stage.EVENTS)

    @viewer.bind_key("2")
    def _s2(_v: Any) -> None:
        controller.goto_stage(Stage.MOTHERS)

    @viewer.bind_key("3")
    def _s3(_v: Any) -> None:
        controller.goto_stage(Stage.PROPAGATE)

    @viewer.bind_key("4")
    def _s4(_v: Any) -> None:
        controller.goto_stage(Stage.REVIEW)

    @viewer.bind_key("Left")
    def _pf(_v: Any) -> None:
        controller.prev_frame()

    @viewer.bind_key("Right")
    def _nf(_v: Any) -> None:
        controller.next_frame()

    @viewer.bind_key("[")
    def _pe(_v: Any) -> None:
        controller.prev_event()

    @viewer.bind_key("]")
    def _ne(_v: Any) -> None:
        controller.next_event()

    @viewer.bind_key("X")
    def _abs(_v: Any) -> None:
        controller.mark_current_absent()

    @viewer.bind_key("C")
    def _copy(_v: Any) -> None:
        controller.copy_from_prev()

    @viewer.bind_key("S")
    def _sus(_v: Any) -> None:
        controller.toggle_suspicious()


def create_viewer(store: AnnotationStore, *, show: bool = True) -> Any:
    _require_napari()
    viewer = napari.Viewer(
        title=f"Manual annotation v2 — {store.movie_name}", show=show
    )
    controller = ManualAnnotationController(store, viewer)
    viewer.window.add_dock_widget(build_controls(controller), name="Manual GT", area="right")
    bind_keys(viewer, controller)
    viewer._manual_v2_controller = controller  # type: ignore[attr-defined]
    return viewer
