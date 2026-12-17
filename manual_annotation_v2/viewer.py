"""Napari UI for manual annotation v2.1 (scientific-correctness fixes)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .frames import bud_window, index_to_pipeline_frame, mother_window, pipeline_frame_to_index
from .geometry import EllipseRoi
from .schemas import (
    BudLikeCategory,
    Confidence,
    MotherEvaluationScope,
    MotherStatus,
    ObjectType,
    ProjectMode,
    Stage,
)
from .store import AnnotationStore
from .workflow import (
    MotherAssignmentError,
    assign_mother,
    confirm_roi,
    copy_roi_from_previous,
    initialize_propagation,
    mark_roi_absent,
    restore_roi_from_birth,
    set_mother_evaluation_scope,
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
    """Stage-aware controller. Never invents biological annotations."""

    def __init__(self, store: AnnotationStore, viewer: Any) -> None:
        self.store = store
        self.viewer = viewer
        self.event_index = 0
        self.prop_object = ObjectType(store.prop_object)
        self._pending_mother_roi: EllipseRoi | None = None
        self._pending_mother_event_id: int | None = None
        self._pending_bud_roi: EllipseRoi | None = None
        self._pending_bud_frame: int | None = None
        self._refreshing = False
        self._status = "Ready"

        self.image_layer = viewer.add_image(
            store.stack, name="brightfield", colormap="gray"
        )
        # Saved annotations (read/display; not used as new-draw source)
        self.bud_shapes = viewer.add_shapes(
            name="saved_buds",
            shape_type="ellipse",
            edge_color="#ff5555",
            face_color="#ff555533",
            ndim=3,
        )
        self.mother_shapes = viewer.add_shapes(
            name="saved_mothers",
            shape_type="ellipse",
            edge_color="#55aaff",
            face_color="#55aaff33",
            ndim=3,
        )
        # Temporary drawing layers for NEW annotations only
        self.temp_bud = viewer.add_shapes(
            name="temp_new_bud",
            shape_type="ellipse",
            edge_color="#ffff00",
            face_color="#ffff0055",
            ndim=3,
        )
        self.temp_mother = viewer.add_shapes(
            name="temp_new_mother",
            shape_type="ellipse",
            edge_color="#00ff88",
            face_color="#00ff8855",
            ndim=3,
        )

        # Sync from Napari dims → store + UI
        self.viewer.dims.events.current_step.connect(self._on_dims_changed)
        if store.current_frame:
            self.set_frame_1based(store.current_frame)
        if store.current_event_id is not None:
            ids = self.active_event_ids()
            if store.current_event_id in ids:
                self.event_index = ids.index(store.current_event_id)
        self.refresh()

    # ---------------------------------------------------------------- helpers
    def info(self, msg: str) -> None:
        self._status = msg
        if show_info is not None:
            show_info(msg)
        print(msg)

    def status_text(self) -> str:
        eid = self.current_event_id()
        n = len(self.active_event_ids())
        reviewed = self.store.reviewed_frame_count()
        return (
            f"[{self.store.stage.value}] frame {self.displayed_frame_1based()}/"
            f"{self.store.n_frames}  event={eid} ({self.event_index + 1}/{max(n, 1)})  "
            f"reviewed {reviewed}/{self.store.n_frames}  | {self._status}"
        )

    def active_event_ids(self) -> list[int]:
        df = self.store.active_events()
        if df.empty:
            return []
        return [int(x) for x in df.sort_values("t_birth")["event_id"].tolist()]

    def current_event_id(self) -> int | None:
        ids = self.active_event_ids()
        if not ids:
            return None
        self.event_index = int(np.clip(self.event_index, 0, len(ids) - 1))
        return ids[self.event_index]

    def displayed_frame_1based(self) -> int:
        """Authoritative frame = what Napari currently shows."""
        return index_to_pipeline_frame(int(self.viewer.dims.current_step[0]))

    def set_frame_1based(self, frame: int) -> None:
        idx = int(np.clip(pipeline_frame_to_index(frame), 0, self.store.n_frames - 1))
        step = list(self.viewer.dims.current_step)
        if step:
            step[0] = idx
            self._refreshing = True
            try:
                self.viewer.dims.current_step = tuple(step)
            finally:
                self._refreshing = False
        self.store.set_ui_state(frame=index_to_pipeline_frame(idx), autosave=True)

    def _on_dims_changed(self, event: Any = None) -> None:
        if self._refreshing:
            return
        frame = self.displayed_frame_1based()
        self.store.set_ui_state(frame=frame, autosave=True)

    def _ellipse_3d(self, frame_1based: int, roi: EllipseRoi) -> np.ndarray:
        t = pipeline_frame_to_index(frame_1based)
        xy = roi.to_napari_ellipse()
        return np.column_stack([np.full(len(xy), t), xy[:, 0], xy[:, 1]])

    def _persist_active_edits(self) -> None:
        """Commit completed geometry from saved layers before rebuilding."""
        if self.store.stage is not Stage.PROPAGATE:
            return
        eid = self.current_event_id()
        if eid is None:
            return
        frame = self.displayed_frame_1based()
        window = self._window_for(self.prop_object, eid)
        if frame not in window:
            return
        layer = self.bud_shapes if self.prop_object is ObjectType.BUD else self.mother_shapes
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
            confirm_roi(
                self.store,
                eid,
                self.prop_object,
                frame,
                roi=roi,
                corrected=True,
                autosave=True,
            )
            break

    def refresh(self) -> None:
        self._refreshing = True
        try:
            self.bud_shapes.data = []
            self.mother_shapes.data = []
            stage = self.store.stage
            if stage is Stage.EVENTS:
                self._refresh_all_birth_buds()
            elif stage is Stage.MOTHERS:
                self._refresh_mother_stage()
            else:
                self._refresh_propagate_or_review()
            self.info(self.status_text())
        finally:
            self._refreshing = False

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

    def _refresh_mother_stage(self) -> None:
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

    def _window_for(self, obj: ObjectType, eid: int) -> list[int]:
        t = int(self.store.get_event(eid)["t_birth"])
        if obj is ObjectType.BUD:
            return bud_window(t, n_frames=self.store.n_frames)
        return mother_window(t, n_frames=self.store.n_frames)

    def _refresh_propagate_or_review(self) -> None:
        eid = self.current_event_id()
        if eid is None:
            return
        # Show all window ROIs for current event
        data_bud, data_mother = [], []
        for obj, bucket in ((ObjectType.BUD, data_bud), (ObjectType.MOTHER, data_mother)):
            for f in self._window_for(obj, eid):
                row = self.store.get_roi(eid, obj, f)
                roi = self.store.roi_from_row(row) if row is not None else None
                if roi is not None:
                    bucket.append(self._ellipse_3d(f, roi))
        self.bud_shapes.data = data_bud
        self.mother_shapes.data = data_mother

    # ---------------------------------------------------------------- stages
    def _stage_order(self) -> list[Stage]:
        return [Stage.EVENTS, Stage.MOTHERS, Stage.PROPAGATE, Stage.REVIEW]

    def _can_enter_stage(self, stage: Stage) -> tuple[bool, str]:
        """Locked progression: buds → mothers → propagate → QC."""
        mode = self.store.project_mode
        events = self.store.active_events()
        n = len(events)
        if stage is Stage.EVENTS:
            return True, ""
        if stage is Stage.MOTHERS:
            if mode is ProjectMode.BUD_ONLY:
                return False, "Project mode bud_only — mother stage disabled"
            if n < 1:
                return False, "Annotate at least one budding event before mothers"
            return True, ""
        if stage is Stage.PROPAGATE:
            if mode is ProjectMode.BUD_ONLY:
                return False, "Project mode bud_only — propagation disabled"
            if n < 1:
                return False, "No budding events to propagate"
            for _, ev in events.iterrows():
                if str(ev["mother_status"]) == MotherStatus.UNASSIGNED.value:
                    return (
                        False,
                        f"Assign mother for all events first (event {int(ev['event_id'])} unassigned)",
                    )
                if str(ev["confidence"]) == Confidence.UNASSIGNED.value:
                    return (
                        False,
                        f"Set confidence for all events first (event {int(ev['event_id'])})",
                    )
            return True, ""
        if stage is Stage.REVIEW:
            if mode is ProjectMode.BUD_ONLY:
                return n >= 1, "Annotate buds first" if n < 1 else ""
            if mode is ProjectMode.BUD_MOTHER:
                ok, msg = self._can_enter_stage(Stage.PROPAGATE)
                return ok, msg if not ok else ""
            # complete mode: require propagation seeded for every event
            ok, msg = self._can_enter_stage(Stage.PROPAGATE)
            if not ok:
                return ok, msg
            from .workflow import propagation_summary

            for _, ev in events.iterrows():
                eid = int(ev["event_id"])
                summary = propagation_summary(self.store, eid)
                if summary["bud"]["missing_rows"] > 0:
                    return False, f"Initialize/review propagation for event {eid} first"
            return True, ""
        return False, f"Unknown stage {stage}"

    def goto_stage(self, stage: Stage) -> None:
        ok, msg = self._can_enter_stage(stage)
        if not ok:
            self.info(f"Stage locked: {msg}")
            return
        # Disallow skipping more than one step ahead from current.
        order = self._stage_order()
        cur = self.store.stage
        if stage in order and cur in order:
            if order.index(stage) > order.index(cur) + 1:
                self.info(
                    "Stages are locked in order: buds → mothers → propagate → QC. "
                    "Finish the current stage first."
                )
                return
        self._persist_active_edits()
        self._clear_pending_on_stage_change(stage)
        self.store.set_stage(stage)
        self.refresh()

    def advance_stage(self) -> None:
        """Finish-current / continue to the next locked stage."""
        order = self._stage_order()
        cur = self.store.stage
        if cur not in order:
            return
        idx = order.index(cur)
        if idx >= len(order) - 1:
            self.info("Already at final QC stage")
            return
        nxt = order[idx + 1]
        ok, msg = self._can_enter_stage(nxt)
        if not ok:
            self.info(f"Cannot advance: {msg}")
            return
        self.goto_stage(nxt)
        self.info(f"Advanced to stage {nxt.value}")

    def _clear_pending_on_stage_change(self, stage: Stage) -> None:
        if stage is not Stage.MOTHERS:
            self._pending_mother_roi = None
            self._pending_mother_event_id = None
            self.temp_mother.data = []
        if stage is not Stage.EVENTS:
            self._pending_bud_roi = None
            self._pending_bud_frame = None
            self.temp_bud.data = []

    def next_event(self) -> None:
        self._persist_active_edits()
        self._pending_mother_roi = None
        self._pending_mother_event_id = None
        self.temp_mother.data = []
        ids = self.active_event_ids()
        if not ids:
            return
        self.event_index = min(self.event_index + 1, len(ids) - 1)
        self.store.set_ui_state(event_id=ids[self.event_index], autosave=True)
        self.refresh()

    def prev_event(self) -> None:
        self._persist_active_edits()
        self._pending_mother_roi = None
        self._pending_mother_event_id = None
        self.temp_mother.data = []
        self.event_index = max(self.event_index - 1, 0)
        ids = self.active_event_ids()
        if ids:
            self.store.set_ui_state(event_id=ids[self.event_index], autosave=True)
        self.refresh()

    def next_frame(self) -> None:
        self._persist_active_edits()
        f = min(self.displayed_frame_1based() + 1, self.store.n_frames)
        self.set_frame_1based(f)
        self.info(self.status_text())

    def prev_frame(self) -> None:
        self._persist_active_edits()
        f = max(self.displayed_frame_1based() - 1, 1)
        self.set_frame_1based(f)
        self.info(self.status_text())

    # ---------------------------------------------------------------- step 1
    def capture_temp_bud(self) -> None:
        if self.store.stage is not Stage.EVENTS:
            self.info("Bud capture only in Stage 1")
            return
        if len(self.temp_bud.data) == 0:
            self.info("Draw an ellipse on temp_new_bud, then Capture temp bud")
            return
        coords = np.asarray(self.temp_bud.data[-1], dtype=float)
        if coords.shape[1] == 3:
            t = int(round(float(coords[:, 0].mean())))
            self.set_frame_1based(index_to_pipeline_frame(t))
            yx = coords[:, 1:]
        else:
            yx = coords
        self._pending_bud_roi = EllipseRoi.from_napari_ellipse(yx)
        self._pending_bud_frame = self.displayed_frame_1based()
        self.info(
            f"Temp bud ready at frame {self._pending_bud_frame} "
            f"({self._pending_bud_roi.cx:.1f},{self._pending_bud_roi.cy:.1f})"
        )

    def add_bud_at_click(self, x: float, y: float, *, frame: int | None = None) -> int:
        """ImageJ-style rapid bud annotation at image coordinates."""
        if self.store.stage is not Stage.EVENTS:
            self.info("Click/A bud annotation only in Stage 1")
            return -1
        fr = int(frame if frame is not None else self.displayed_frame_1based())
        eid = self.store.add_event_at_click(frame=fr, x=float(x), y=float(y))
        ids = self.active_event_ids()
        if eid in ids:
            self.event_index = ids.index(eid)
        self.refresh()
        self.info(
            f"Added event {eid} at ({x:.1f},{y:.1f}) frame {fr} "
            f"r={self.store.default_bud_radius}"
        )
        return eid

    def add_exclusion_at_click(
        self,
        x: float,
        y: float,
        *,
        category: str = BudLikeCategory.NOT_A_BUD.value,
        frame: int | None = None,
    ) -> int:
        if self.store.stage is not Stage.EVENTS:
            self.info("Bud-like exclusions only in Stage 1")
            return -1
        fr = int(frame if frame is not None else self.displayed_frame_1based())
        eid = self.store.add_exclusion(
            frame=fr, x=float(x), y=float(y), category=category
        )
        self.refresh()
        self.info(f"Exclusion {category} id={eid} @({x:.1f},{y:.1f}) t={fr}")
        return eid

    def add_pending_bud_event(self) -> int | None:
        if self.store.stage is not Stage.EVENTS:
            self.info("Add event only in Stage 1")
            return None
        if self._pending_bud_roi is None or self._pending_bud_frame is None:
            self.info("Capture a temp bud drawing first (temp_new_bud layer)")
            return None
        eid = self.store.add_event(
            t_birth=self._pending_bud_frame, bud_roi=self._pending_bud_roi
        )
        # Consume temporary drawing so Add twice cannot duplicate.
        self._pending_bud_roi = None
        self._pending_bud_frame = None
        self.temp_bud.data = []
        ids = self.active_event_ids()
        self.event_index = ids.index(eid)
        self.refresh()
        self.info(f"Created event {eid}")
        return eid

    def delete_current_event(self) -> None:
        if self.store.stage is not Stage.EVENTS:
            self.info("Delete event only in Stage 1")
            return
        eid = self.current_event_id()
        if eid is None:
            return
        self.store.soft_delete_event(eid)
        self.event_index = max(0, self.event_index - 1)
        self.refresh()

    def mark_current_frame_reviewed(self) -> None:
        if self.store.stage is not Stage.EVENTS:
            self.info("Frame review only in Stage 1")
            return
        f = self.displayed_frame_1based()
        self.store.mark_frame_reviewed(f, reviewed=True)
        nxt = self.store.next_unreviewed_frame(after=f)
        if nxt is not None:
            self.set_frame_1based(nxt)
        self.info(self.status_text())

    # ---------------------------------------------------------------- step 2
    def capture_temp_mother(self) -> None:
        if self.store.stage is not Stage.MOTHERS:
            self.info("Mother capture only in Stage 2")
            return
        eid = self.current_event_id()
        if eid is None:
            self.info("No event selected")
            return
        if len(self.temp_mother.data) == 0:
            self.info("Draw an ellipse on temp_new_mother first")
            return
        coords = np.asarray(self.temp_mother.data[-1], dtype=float)
        yx = coords[:, 1:] if coords.shape[1] == 3 else coords
        self._pending_mother_roi = EllipseRoi.from_napari_ellipse(yx)
        self._pending_mother_event_id = eid
        self.info(
            f"Mother ROI captured for event {eid} "
            f"({self._pending_mother_roi.cx:.1f},{self._pending_mother_roi.cy:.1f})"
        )

    def set_mother_present(self, confidence: str) -> None:
        if self.store.stage is not Stage.MOTHERS:
            self.info("Mother assignment only in Stage 2")
            return
        if self.store.project_mode is ProjectMode.BUD_ONLY:
            self.info("Project mode is bud_only — mother assignment disabled")
            return
        eid = self.current_event_id()
        if eid is None:
            return
        # Require pending ROI captured for THIS event — never invent.
        if (
            self._pending_mother_roi is None
            or self._pending_mother_event_id != eid
        ):
            self.info(
                "No mother ROI for the current event. "
                "Draw on temp_new_mother and Capture mother first."
            )
            return
        # Anchor at the displayed frame (may differ from t_birth).
        anchor = self.displayed_frame_1based()
        try:
            info = assign_mother(
                self.store,
                eid,
                status=MotherStatus.PRESENT,
                confidence=confidence,
                mother_roi=self._pending_mother_roi,
                mother_anchor_frame=anchor,
            )
        except MotherAssignmentError as exc:
            self.info(str(exc))
            return
        self._pending_mother_roi = None
        self._pending_mother_event_id = None
        self.temp_mother.data = []
        self.refresh()
        extra = (
            " [anchor outside mother window — see docs]"
            if info.get("anchor_outside_window")
            else ""
        )
        self.info(
            f"Mother PRESENT ({confidence}) event {eid} "
            f"anchor_frame={anchor}{extra}"
        )

    def set_mother_absent(self, confidence: str, *, confirm_invalidate: bool = True) -> None:
        if self.store.stage is not Stage.MOTHERS:
            self.info("Mother assignment only in Stage 2")
            return
        eid = self.current_event_id()
        if eid is None:
            return
        try:
            assign_mother(
                self.store,
                eid,
                status=MotherStatus.ABSENT,
                confidence=confidence,
                mother_roi=None,
                confirm_invalidate=confirm_invalidate,
            )
        except MotherAssignmentError as exc:
            self.info(str(exc))
            return
        self._pending_mother_roi = None
        self._pending_mother_event_id = None
        self.temp_mother.data = []
        self.refresh()

    # ---------------------------------------------------------------- step 3
    def init_propagation(self) -> None:
        if self.store.stage is not Stage.PROPAGATE:
            self.info("Propagation only in Stage 3")
            return
        eid = self.current_event_id()
        if eid is None:
            return
        created = initialize_propagation(self.store, eid)
        self.info(f"Seeded ROIs for event {eid}: {created}")
        self.refresh()

    def mark_current_absent(self) -> None:
        if self.store.stage is not Stage.PROPAGATE:
            self.info("ROI absent only in Stage 3")
            return
        eid = self.current_event_id()
        if eid is None:
            return
        frame = self.displayed_frame_1based()
        window = self._window_for(self.prop_object, eid)
        if frame not in window:
            self.info(
                f"Displayed frame {frame} is outside the {self.prop_object.value} "
                f"window {window}; refusing edit."
            )
            return
        mark_roi_absent(self.store, eid, self.prop_object, frame)
        self.refresh()
        self.info(f"Marked {self.prop_object.value} absent at frame {frame}")

    def confirm_current_roi(self) -> None:
        if self.store.stage is not Stage.PROPAGATE:
            return
        self._persist_active_edits()
        eid = self.current_event_id()
        if eid is None:
            return
        frame = self.displayed_frame_1based()
        window = self._window_for(self.prop_object, eid)
        if frame not in window:
            self.info(f"Frame {frame} outside window {window}")
            return
        try:
            confirm_roi(self.store, eid, self.prop_object, frame, corrected=False)
        except ValueError as exc:
            self.info(str(exc))
            return
        self.refresh()

    def copy_from_prev(self) -> None:
        if self.store.stage is not Stage.PROPAGATE:
            return
        eid = self.current_event_id()
        if eid is None:
            return
        frame = self.displayed_frame_1based()
        ok = copy_roi_from_previous(self.store, eid, self.prop_object, frame)
        self.info("Copied ROI" if ok else "No earlier present ROI")
        self.refresh()

    def restore_from_birth(self) -> None:
        if self.store.stage is not Stage.PROPAGATE:
            return
        eid = self.current_event_id()
        if eid is None:
            return
        frame = self.displayed_frame_1based()
        ok = restore_roi_from_birth(self.store, eid, self.prop_object, frame)
        self.info("Restored from birth" if ok else "No birth ROI")
        self.refresh()

    def toggle_prop_object(self) -> None:
        self._persist_active_edits()
        self.prop_object = (
            ObjectType.MOTHER if self.prop_object is ObjectType.BUD else ObjectType.BUD
        )
        self.store.set_ui_state(prop_object=self.prop_object.value, autosave=True)
        self.info(f"Editing object={self.prop_object.value}")

    # ---------------------------------------------------------------- step 4
    def toggle_suspicious(self) -> None:
        if self.store.stage not in (Stage.REVIEW, Stage.PROPAGATE, Stage.MOTHERS):
            # Allow in review primarily; also propagate for speed
            if self.store.stage is Stage.EVENTS:
                self.info("Suspicious flag in Stage 4 (Review)")
                return
        eid = self.current_event_id()
        if eid is None:
            return
        from .store import _as_bool

        ev = self.store.get_event(eid)
        set_suspicious(self.store, eid, not _as_bool(ev["suspicious"]))
        self.refresh()

    def undo(self) -> None:
        if self.store.undo():
            self.refresh()
            self.info("Undo")
        else:
            self.info("Nothing to undo")

    def redo(self) -> None:
        if self.store.redo():
            self.refresh()
            self.info("Redo")


def build_controls(controller: ManualAnnotationController) -> Any:
    _require_napari()
    stage = lambda: controller.store.stage

    @magicgui(call_button="1 Events")
    def stage1() -> None:
        controller.goto_stage(Stage.EVENTS)

    @magicgui(call_button="2 Mothers")
    def stage2() -> None:
        controller.goto_stage(Stage.MOTHERS)

    @magicgui(call_button="3 Propagate")
    def stage3() -> None:
        controller.goto_stage(Stage.PROPAGATE)

    @magicgui(call_button="4 Review")
    def stage4() -> None:
        controller.goto_stage(Stage.REVIEW)

    @magicgui(call_button="Finish stage → next")
    def adv() -> None:
        controller.advance_stage()

    @magicgui(call_button="Capture temp bud")
    def cap_bud() -> None:
        controller.capture_temp_bud()

    @magicgui(call_button="Add event from temp bud")
    def add_ev() -> None:
        controller.add_pending_bud_event()

    @magicgui(call_button="Delete event")
    def del_ev() -> None:
        controller.delete_current_event()

    @magicgui(call_button="Mark frame reviewed → next")
    def rev_fr() -> None:
        controller.mark_current_frame_reviewed()

    @magicgui(call_button="Capture mother (temp)")
    def cap_mo() -> None:
        controller.capture_temp_mother()

    @magicgui(call_button="Mother PRESENT + CONFIDENT")
    def mo_pc() -> None:
        controller.set_mother_present(Confidence.CONFIDENT.value)

    @magicgui(call_button="Mother PRESENT + AMBIGUOUS")
    def mo_pa() -> None:
        controller.set_mother_present(Confidence.AMBIGUOUS.value)

    @magicgui(call_button="Mother ABSENT + CONFIDENT")
    def mo_ac() -> None:
        controller.set_mother_absent(Confidence.CONFIDENT.value)

    @magicgui(call_button="Mother ABSENT + AMBIGUOUS")
    def mo_aa() -> None:
        controller.set_mother_absent(Confidence.AMBIGUOUS.value)

    @magicgui(call_button="Init ROI windows")
    def init_p() -> None:
        controller.init_propagation()

    @magicgui(call_button="Toggle bud/mother")
    def tog() -> None:
        controller.toggle_prop_object()

    @magicgui(call_button="Confirm ROI")
    def conf() -> None:
        controller.confirm_current_roi()

    @magicgui(call_button="Mark ROI absent (displayed frame)")
    def abs_() -> None:
        controller.mark_current_absent()

    @magicgui(call_button="Copy from previous")
    def cpy() -> None:
        controller.copy_from_prev()

    @magicgui(call_button="Restore from birth")
    def rst() -> None:
        controller.restore_from_birth()

    @magicgui(call_button="Toggle suspicious")
    def sus() -> None:
        controller.toggle_suspicious()

    @magicgui(call_button="Prev event")
    def pe() -> None:
        controller.prev_event()

    @magicgui(call_button="Next event")
    def ne() -> None:
        controller.next_event()

    @magicgui(call_button="Prev frame")
    def pf() -> None:
        controller.prev_frame()

    @magicgui(call_button="Next frame")
    def nf() -> None:
        controller.next_frame()

    @magicgui(call_button="Undo")
    def undo() -> None:
        controller.undo()

    help_label = Label(
        value=(
            "MANUAL ONLY (ImageJ-compatible)\n"
            "Stage1: A=click bud (r=8), N=not-a-bud, or draw temp_new_bud\n"
            "Stage2: mother may be anchored on a different frame than t_birth\n"
            "Stage3: sequential last-ROI propagation; confirm each frame\n"
            "Keys: 1-4 · ←/→ · [/] · A/N · B/M · X/R/C · Enter · S · Ctrl+Z"
        )
    )

    panel = Container(
        widgets=[
            help_label,
            stage1, stage2, stage3, stage4, adv,
            cap_bud, add_ev, del_ev, rev_fr,
            cap_mo, mo_pc, mo_pa, mo_ac, mo_aa,
            init_p, tog, conf, abs_, cpy, rst,
            sus, pe, ne, pf, nf, undo,
        ],
        labels=False,
    )
    return panel


def bind_keys(viewer: Any, controller: ManualAnnotationController) -> None:
    @viewer.bind_key("1")
    def _1(_v: Any) -> None:
        controller.goto_stage(Stage.EVENTS)

    @viewer.bind_key("2")
    def _2(_v: Any) -> None:
        controller.goto_stage(Stage.MOTHERS)

    @viewer.bind_key("3")
    def _3(_v: Any) -> None:
        controller.goto_stage(Stage.PROPAGATE)

    @viewer.bind_key("4")
    def _4(_v: Any) -> None:
        controller.goto_stage(Stage.REVIEW)

    @viewer.bind_key("Left")
    def _l(_v: Any) -> None:
        controller.prev_frame()

    @viewer.bind_key("Right")
    def _r(_v: Any) -> None:
        controller.next_frame()

    @viewer.bind_key("[")
    def _pe(_v: Any) -> None:
        controller.prev_event()

    @viewer.bind_key("]")
    def _ne(_v: Any) -> None:
        controller.next_event()

    @viewer.bind_key("X")
    def _x(_v: Any) -> None:
        if controller.store.stage is Stage.PROPAGATE:
            controller.mark_current_absent()
        else:
            controller.info("Mark absent only in Stage 3")

    @viewer.bind_key("A")
    def _a(_v: Any) -> None:
        """ImageJ Macro [a]: annotate bud at cursor (uses viewer cursor if available)."""
        if controller.store.stage is not Stage.EVENTS:
            controller.info("A = add bud only in Stage 1")
            return
        # Prefer last mouse position on image layer; fall back to pending temp.
        pos = getattr(controller.viewer, "cursor", None)
        coords = getattr(pos, "position", None) if pos is not None else None
        if coords is not None and len(coords) >= 2:
            # napari cursor position is (t, y, x) or (y, x)
            y = float(coords[-2])
            x = float(coords[-1])
            controller.add_bud_at_click(x, y)
        elif controller._pending_bud_roi is not None:
            controller.add_pending_bud_event()
        else:
            controller.info(
                "Move cursor over bud and press A, or draw on temp_new_bud then Capture/Add"
            )

    @viewer.bind_key("N")
    def _n(_v: Any) -> None:
        if controller.store.stage is not Stage.EVENTS:
            controller.info("N = not-a-bud exclusion only in Stage 1")
            return
        pos = getattr(controller.viewer, "cursor", None)
        coords = getattr(pos, "position", None) if pos is not None else None
        if coords is None or len(coords) < 2:
            controller.info("Move cursor over object and press N")
            return
        y = float(coords[-2])
        x = float(coords[-1])
        controller.add_exclusion_at_click(
            x, y, category=BudLikeCategory.NOT_A_BUD.value
        )

    @viewer.bind_key("B")
    def _b(_v: Any) -> None:
        if controller.store.stage is Stage.PROPAGATE:
            controller.prop_object = ObjectType.BUD
            controller.store.set_ui_state(prop_object="bud", autosave=True)
            controller.info("Editing object=bud")
        else:
            controller.info("Bud/mother object select only in Stage 3")

    @viewer.bind_key("M")
    def _m(_v: Any) -> None:
        if controller.store.stage is Stage.PROPAGATE:
            controller.prop_object = ObjectType.MOTHER
            controller.store.set_ui_state(prop_object="mother", autosave=True)
            controller.info("Editing object=mother")
        else:
            controller.info("Bud/mother object select only in Stage 3")

    @viewer.bind_key("R")
    def _restore(_v: Any) -> None:
        if controller.store.stage is Stage.PROPAGATE:
            controller.restore_from_birth()
        else:
            controller.info("Restore ROI only in Stage 3")

    @viewer.bind_key("C")
    def _c(_v: Any) -> None:
        if controller.store.stage is Stage.PROPAGATE:
            controller.copy_from_prev()
        else:
            controller.info("Copy previous ROI only in Stage 3")

    @viewer.bind_key("Enter")
    def _enter(_v: Any) -> None:
        if controller.store.stage is Stage.PROPAGATE:
            controller.confirm_current_roi()
        elif controller.store.stage is Stage.EVENTS:
            controller.mark_current_frame_reviewed()
        elif controller.store.stage is Stage.MOTHERS:
            controller.info("Use mother PRESENT/ABSENT controls to confirm")

    @viewer.bind_key("S")
    def _s(_v: Any) -> None:
        controller.toggle_suspicious()

    @viewer.bind_key("Control-Z")
    def _u(_v: Any) -> None:
        controller.undo()

    @viewer.bind_key("Control-Shift-Z")
    def _redo(_v: Any) -> None:
        controller.redo()


def create_viewer(store: AnnotationStore, *, show: bool = True) -> Any:
    _require_napari()
    viewer = napari.Viewer(
        title=f"Manual annotation v2.1 — {store.movie_name}", show=show
    )
    controller = ManualAnnotationController(store, viewer)
    viewer.window.add_dock_widget(build_controls(controller), name="Manual GT", area="right")
    bind_keys(viewer, controller)
    viewer._manual_v2_controller = controller  # type: ignore[attr-defined]
    return viewer
