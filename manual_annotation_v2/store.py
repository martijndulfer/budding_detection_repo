"""Annotation project store with atomic multi-file saves (v2.1)."""

from __future__ import annotations

import json
import shutil
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .geometry import EllipseRoi
from .movie_io import MovieLoadConfig, load_movie_with_config
from .schemas import (
    APP_VERSION,
    DEFAULT_BUD_RADIUS_PX,
    EVENT_COLUMNS,
    EXCLUSION_COLUMNS,
    FRAME_REVIEW_COLUMNS,
    ROI_COLUMNS,
    SCHEMA_VERSION,
    MotherEvaluationScope,
    ObjectType,
    ProjectMode,
    ReviewStatus,
    RoiSource,
    RoiType,
    Stage,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def empty_events() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in EVENT_COLUMNS})


def empty_rois() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in ROI_COLUMNS})


def empty_frame_review() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in FRAME_REVIEW_COLUMNS})


def empty_exclusions() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in EXCLUSION_COLUMNS})


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


@dataclass
class AnnotationStore:
    """Mutable annotation project with mandatory atomic autosave."""

    root: Path
    movie_path: Path
    movie_name: str
    stack: np.ndarray
    movie_config: MovieLoadConfig
    events: pd.DataFrame = field(default_factory=empty_events)
    rois: pd.DataFrame = field(default_factory=empty_rois)
    frame_review: pd.DataFrame = field(default_factory=empty_frame_review)
    exclusions: pd.DataFrame = field(default_factory=empty_exclusions)
    stage: Stage = Stage.EVENTS
    project_mode: ProjectMode = ProjectMode.COMPLETE
    default_bud_radius: float = DEFAULT_BUD_RADIUS_PX
    schema_version: str = SCHEMA_VERSION
    app_version: str = APP_VERSION
    annotator_id: str = ""
    # UI resume state
    current_frame: int = 1
    current_event_id: int | None = None
    prop_object: str = ObjectType.BUD.value
    # undo stack of dict snapshots (shallow project state)
    _undo: list[dict[str, Any]] = field(default_factory=list, repr=False)
    _redo: list[dict[str, Any]] = field(default_factory=list, repr=False)
    _suppress_history: bool = field(default=False, repr=False)

    # ------------------------------------------------------------------ IO
    @classmethod
    def create(
        cls,
        root: str | Path,
        movie_path: str | Path,
        *,
        channel_index: int = 0,
        z_index: int | None = 0,
        axes_override: str | None = None,
        movie_name: str | None = None,
        overwrite: bool = False,
        project_mode: ProjectMode | str = ProjectMode.COMPLETE,
        default_bud_radius: float = DEFAULT_BUD_RADIUS_PX,
    ) -> AnnotationStore:
        root = Path(root)
        if root.exists() and (root / "project.json").exists() and not overwrite:
            raise FileExistsError(
                f"Annotation project already exists at {root}. "
                "Open it with AnnotationStore.open(), or pass overwrite=True."
            )
        root.mkdir(parents=True, exist_ok=True)
        movie_path = Path(movie_path).resolve()
        stack, cfg = load_movie_with_config(
            movie_path,
            channel_index=channel_index,
            z_index=z_index,
            axes_override=axes_override,
        )
        store = cls(
            root=root,
            movie_path=movie_path,
            movie_name=movie_name or movie_path.stem,
            stack=stack,
            movie_config=cfg,
            project_mode=ProjectMode(project_mode),
            default_bud_radius=float(default_bud_radius),
        )
        store.save()
        return store

    @classmethod
    def open(cls, root: str | Path) -> AnnotationStore:
        root = Path(root)
        cls._recover_interrupted_save(root)
        meta_path = root / "project.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing {meta_path}")
        meta = json.loads(meta_path.read_text())
        movie_path = Path(meta["movie_path"])
        if not movie_path.is_absolute():
            movie_path = (root / movie_path).resolve()
        cfg_data = meta.get("movie_config") or {}
        channel = int(cfg_data.get("selected_channel", meta.get("selected_channel", 0)))
        z_index = cfg_data.get("selected_z", 0)
        axes_override = cfg_data.get("resolved_axes") or None
        stack, cfg = load_movie_with_config(
            movie_path,
            channel_index=channel,
            z_index=z_index,
            axes_override=axes_override,
        )
        # Fingerprint check
        if cfg_data.get("fingerprint") and cfg.fingerprint != cfg_data.get("fingerprint"):
            raise ValueError(
                "Movie fingerprint mismatch — the TIFF may have been replaced. "
                f"expected {cfg_data.get('fingerprint')}, got {cfg.fingerprint}"
            )
        events = _normalize_events(_read_csv(root / "events.csv", empty_events))
        rois = _normalize_rois(_read_csv(root / "rois.csv", empty_rois))
        frame_review = _normalize_frame_review(
            _read_csv(root / "frame_review.csv", empty_frame_review)
        )
        exclusions = _normalize_exclusions(
            _read_csv(root / "exclusions.csv", empty_exclusions)
        )
        ui = meta.get("ui_state") or {}
        store = cls(
            root=root,
            movie_path=movie_path,
            movie_name=str(meta.get("movie_name", movie_path.stem)),
            stack=stack,
            movie_config=cfg,
            events=events,
            rois=rois,
            frame_review=frame_review,
            exclusions=exclusions,
            stage=Stage(meta.get("stage", Stage.EVENTS.value)),
            project_mode=ProjectMode(meta.get("project_mode", ProjectMode.COMPLETE.value)),
            default_bud_radius=float(
                meta.get("default_bud_radius", DEFAULT_BUD_RADIUS_PX)
            ),
            schema_version=str(meta.get("schema_version", SCHEMA_VERSION)),
            app_version=str(meta.get("app_version", APP_VERSION)),
            annotator_id=str(meta.get("annotator_id", "")),
            current_frame=int(ui.get("current_frame", 1)),
            current_event_id=(
                int(ui["current_event_id"])
                if ui.get("current_event_id") is not None
                else None
            ),
            prop_object=str(ui.get("prop_object", ObjectType.BUD.value)),
        )
        # Migrate centroids from birth ROI if needed.
        store.sync_all_event_centroids(autosave=False)
        return store

    @staticmethod
    def _recover_interrupted_save(root: Path) -> None:
        """Restore a consistent snapshot if an atomic save was interrupted.

        Save writes into ``.save_tmp``, moves live files into ``.save_bak``,
        then promotes ``.save_tmp``. Recovery prefers a complete ``.save_tmp``
        (new state), else a complete ``.save_bak`` (previous state).
        """
        tracked = (
            "project.json",
            "events.csv",
            "rois.csv",
            "frame_review.csv",
            "exclusions.csv",
        )
        tmp = root / ".save_tmp"
        bak = root / ".save_bak"

        def _complete(folder: Path) -> bool:
            return folder.is_dir() and (folder / "project.json").exists()

        if _complete(tmp):
            for name in tracked:
                src = tmp / name
                if src.exists():
                    shutil.move(str(src), str(root / name))
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.rmtree(bak, ignore_errors=True)
            return
        if not (root / "project.json").exists() and _complete(bak):
            for name in tracked:
                src = bak / name
                if src.exists():
                    shutil.move(str(src), str(root / name))
            shutil.rmtree(bak, ignore_errors=True)
            shutil.rmtree(tmp, ignore_errors=True)
            return
        # Leftover incomplete dirs after a successful promote.
        if (root / "project.json").exists():
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.rmtree(bak, ignore_errors=True)

    @property
    def n_frames(self) -> int:
        return int(self.stack.shape[0])

    def save(self) -> None:
        """Atomically write project.json + CSVs via a temp directory swap."""
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / ".save_tmp"
        bak = self.root / ".save_bak"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True, exist_ok=True)

        meta = {
            "schema_version": SCHEMA_VERSION,
            "app_version": APP_VERSION,
            "movie_path": str(self.movie_path),
            "movie_name": self.movie_name,
            "stage": self.stage.value,
            "project_mode": self.project_mode.value,
            "default_bud_radius": float(self.default_bud_radius),
            "n_frames": self.n_frames,
            "updated_at": _utc_now(),
            "manual_only": True,
            "no_model_inputs": True,
            "annotator_id": self.annotator_id,
            "movie_config": self.movie_config.to_dict(),
            "ui_state": {
                "current_frame": int(self.current_frame),
                "current_event_id": self.current_event_id,
                "prop_object": self.prop_object,
            },
        }
        (tmp / "project.json").write_text(json.dumps(meta, indent=2) + "\n")
        self.events.reindex(columns=list(EVENT_COLUMNS)).to_csv(
            tmp / "events.csv", index=False
        )
        self.rois.reindex(columns=list(ROI_COLUMNS)).to_csv(tmp / "rois.csv", index=False)
        self.frame_review.reindex(columns=list(FRAME_REVIEW_COLUMNS)).to_csv(
            tmp / "frame_review.csv", index=False
        )
        self.exclusions.reindex(columns=list(EXCLUSION_COLUMNS)).to_csv(
            tmp / "exclusions.csv", index=False
        )

        # Swap: move current tracked files aside, then move tmp into place.
        tracked = (
            "project.json",
            "events.csv",
            "rois.csv",
            "frame_review.csv",
            "exclusions.csv",
        )
        if bak.exists():
            shutil.rmtree(bak)
        bak.mkdir(parents=True, exist_ok=True)
        for name in tracked:
            src = self.root / name
            if src.exists():
                shutil.move(str(src), str(bak / name))
        for name in tracked:
            shutil.move(str(tmp / name), str(self.root / name))
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(bak, ignore_errors=True)

    def set_stage(self, stage: Stage, *, autosave: bool = True) -> None:
        self.stage = stage
        if autosave:
            self.save()

    def set_ui_state(
        self,
        *,
        frame: int | None = None,
        event_id: int | None = None,
        prop_object: str | None = None,
        autosave: bool = True,
    ) -> None:
        if frame is not None:
            self.current_frame = int(frame)
        if event_id is not None:
            self.current_event_id = int(event_id)
        if prop_object is not None:
            self.prop_object = str(prop_object)
        if autosave:
            self.save()

    # --------------------------------------------------------------- history
    def _snapshot(self) -> dict[str, Any]:
        return {
            "events": self.events.copy(deep=True),
            "rois": self.rois.copy(deep=True),
            "frame_review": self.frame_review.copy(deep=True),
            "exclusions": self.exclusions.copy(deep=True),
            "stage": self.stage,
            "current_frame": self.current_frame,
            "current_event_id": self.current_event_id,
            "prop_object": self.prop_object,
        }

    def _restore(self, snap: dict[str, Any]) -> None:
        self.events = snap["events"]
        self.rois = snap["rois"]
        self.frame_review = snap["frame_review"]
        self.exclusions = snap.get("exclusions", empty_exclusions())
        self.stage = snap["stage"]
        self.current_frame = snap["current_frame"]
        self.current_event_id = snap["current_event_id"]
        self.prop_object = snap["prop_object"]

    def begin_mutation(self) -> None:
        if self._suppress_history:
            return
        self._undo.append(self._snapshot())
        self._redo.clear()
        if len(self._undo) > 100:
            self._undo.pop(0)

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self._snapshot())
        self._restore(self._undo.pop())
        self.save()
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self._snapshot())
        self._restore(self._redo.pop())
        self.save()
        return True

    # --------------------------------------------------------------- events
    def active_events(self) -> pd.DataFrame:
        if self.events.empty:
            return self.events.copy()
        deleted = self.events["deleted"].map(_as_bool)
        return self.events.loc[~deleted].copy().reset_index(drop=True)

    def next_event_id(self) -> int:
        if self.events.empty:
            return 1
        ids = pd.to_numeric(self.events["event_id"], errors="coerce").dropna()
        return int(ids.max()) + 1 if len(ids) else 1

    def add_event(
        self,
        *,
        t_birth: int,
        bud_roi: EllipseRoi,
        legacy_cell: object = pd.NA,
        legacy_source_row_index: object = pd.NA,
        autosave: bool = True,
    ) -> int:
        self.begin_mutation()
        event_id = self.next_event_id()
        now = _utc_now()
        row = {
            "movie": self.movie_name,
            "event_id": event_id,
            "t_birth": int(t_birth),
            "bud_centroid_x": bud_roi.cx,
            "bud_centroid_y": bud_roi.cy,
            "mother_status": "unassigned",
            "confidence": "unassigned",
            "suspicious": False,
            "notes": "",
            "deleted": False,
            "created_at": now,
            "updated_at": now,
            "mother_anchor_frame": pd.NA,
            "mother_anchor_x": pd.NA,
            "mother_anchor_y": pd.NA,
            "mother_evaluation_scope": MotherEvaluationScope.UNREVIEWED.value,
            "mother_evaluation_reason": "",
            "legacy_cell": legacy_cell,
            "legacy_source_row_index": legacy_source_row_index,
        }
        self.events = pd.concat([self.events, pd.DataFrame([row])], ignore_index=True)
        self.upsert_roi(
            event_id=event_id,
            object_type=ObjectType.BUD,
            frame=int(t_birth),
            present=True,
            roi=bud_roi,
            roi_source=RoiSource.MANUAL,
            review_status=ReviewStatus.CORRECTED,
            autosave=False,
            record_history=False,
        )
        self.current_event_id = event_id
        self.current_frame = int(t_birth)
        if autosave:
            self.save()
        return event_id

    def add_event_at_click(
        self,
        *,
        frame: int,
        x: float,
        y: float,
        radius: float | None = None,
        autosave: bool = True,
    ) -> int:
        """Rapid ImageJ-style click annotation (default radius ellipse)."""
        r = float(self.default_bud_radius if radius is None else radius)
        roi = EllipseRoi.from_center(float(x), float(y), radius_x=r)
        return self.add_event(t_birth=int(frame), bud_roi=roi, autosave=autosave)

    def next_exclusion_id(self) -> int:
        if self.exclusions.empty:
            return 1
        ids = pd.to_numeric(self.exclusions["exclusion_id"], errors="coerce").dropna()
        return int(ids.max()) + 1 if len(ids) else 1

    def add_exclusion(
        self,
        *,
        frame: int,
        x: float,
        y: float,
        category: str,
        event_label: str | None = None,
        autosave: bool = True,
    ) -> int:
        """Add a bud-like exclusion (never enters mother workflow)."""
        self.begin_mutation()
        eid = self.next_exclusion_id()
        label = event_label or {
            "not_a_bud": "NotABud",
            "ambiguous_bud": "AmbiguousBud",
            "unobservable": "Unobservable",
            "true_bud": "TrueBud",
        }.get(str(category), str(category))
        row = {
            "movie": self.movie_name,
            "exclusion_id": eid,
            "event": label,
            "category": str(category),
            "x": float(x),
            "y": float(y),
            "t": int(frame),
            "created_at": _utc_now(),
        }
        self.exclusions = pd.concat(
            [self.exclusions, pd.DataFrame([row])], ignore_index=True
        )
        if autosave:
            self.save()
        return eid

    def undo_last_exclusion(self, *, autosave: bool = True) -> bool:
        if self.exclusions.empty:
            return False
        self.begin_mutation()
        self.exclusions = self.exclusions.iloc[:-1].reset_index(drop=True)
        if autosave:
            self.save()
        return True

    def soft_delete_event(self, event_id: int, *, autosave: bool = True) -> None:
        self.begin_mutation()
        loc = self._event_loc(event_id)
        self.events.at[loc, "deleted"] = True
        self.events.at[loc, "updated_at"] = _utc_now()
        if autosave:
            self.save()

    def update_event_fields(
        self,
        event_id: int,
        *,
        autosave: bool = True,
        record_history: bool = True,
        **fields: Any,
    ) -> None:
        if record_history:
            self.begin_mutation()
        loc = self._event_loc(event_id)
        for key, value in fields.items():
            if key not in EVENT_COLUMNS:
                raise KeyError(key)
            self.events.at[loc, key] = value
        self.events.at[loc, "updated_at"] = _utc_now()
        if autosave:
            self.save()

    def get_event(self, event_id: int) -> pd.Series:
        return self.events.loc[self._event_loc(event_id)]

    def _event_loc(self, event_id: int) -> int:
        hits = self.events.index[
            pd.to_numeric(self.events["event_id"], errors="coerce") == int(event_id)
        ]
        if len(hits) == 0:
            raise KeyError(f"Unknown event_id {event_id}")
        return int(hits[-1])

    def sync_event_centroid_from_birth_roi(
        self, event_id: int, *, autosave: bool = True
    ) -> None:
        """Authoritative geometry is the birth-frame bud ROI row."""
        t_birth = int(self.get_event(event_id)["t_birth"])
        row = self.get_roi(event_id, ObjectType.BUD, t_birth)
        roi = self.roi_from_row(row) if row is not None else None
        if roi is None:
            # Do not keep stale coordinates when birth ROI is absent.
            self.update_event_fields(
                event_id,
                bud_centroid_x=pd.NA,
                bud_centroid_y=pd.NA,
                autosave=autosave,
                record_history=False,
            )
            return
        self.update_event_fields(
            event_id,
            bud_centroid_x=roi.cx,
            bud_centroid_y=roi.cy,
            autosave=autosave,
            record_history=False,
        )

    def sync_all_event_centroids(self, *, autosave: bool = True) -> None:
        for eid in self.active_events()["event_id"].tolist() if not self.active_events().empty else []:
            self.sync_event_centroid_from_birth_roi(int(eid), autosave=False)
        if autosave:
            self.save()

    # ----------------------------------------------------------------- rois
    def upsert_roi(
        self,
        *,
        event_id: int,
        object_type: ObjectType | str,
        frame: int,
        present: bool,
        roi: EllipseRoi | None = None,
        roi_source: RoiSource | str = RoiSource.MANUAL,
        review_status: ReviewStatus | str | None = None,
        autosave: bool = True,
        record_history: bool = True,
    ) -> None:
        if record_history:
            self.begin_mutation()
        object_type = ObjectType(object_type)
        frame = int(frame)
        roi_source = RoiSource(roi_source)
        if review_status is None:
            if not present:
                review_status = ReviewStatus.ABSENT
            elif roi_source is RoiSource.COPIED:
                review_status = ReviewStatus.PENDING
            else:
                review_status = ReviewStatus.CORRECTED
        else:
            review_status = ReviewStatus(review_status)

        mask = self._roi_mask(event_id, object_type, frame)
        now = _utc_now()
        payload: dict[str, Any] = {
            "movie": self.movie_name,
            "event_id": int(event_id),
            "object_type": object_type.value,
            "frame": frame,
            "present": bool(present),
            "roi_type": RoiType.ELLIPSE.value,
            "roi_source": roi_source.value,
            "review_status": review_status.value,
            "updated_at": now,
        }
        if present and roi is not None:
            payload.update(roi.as_dict())
        else:
            payload.update({k: pd.NA for k in ("x", "y", "w", "h", "cx", "cy")})

        if mask.any():
            idx = self.rois.index[mask][-1]
            for k, v in payload.items():
                self.rois.at[idx, k] = v
        else:
            self.rois = pd.concat([self.rois, pd.DataFrame([payload])], ignore_index=True)

        # Keep event centroid in sync when birth bud changes.
        try:
            t_birth = int(self.get_event(event_id)["t_birth"])
        except KeyError:
            t_birth = None
        if (
            object_type is ObjectType.BUD
            and t_birth is not None
            and frame == t_birth
        ):
            self.sync_event_centroid_from_birth_roi(event_id, autosave=False)

        if autosave:
            self.save()

    def invalidate_mother_rois(self, event_id: int, *, autosave: bool = True) -> int:
        """Mark all mother ROI rows for an event as absent / not applicable."""
        self.begin_mutation()
        n = 0
        if self.rois.empty:
            return 0
        mask = (
            (pd.to_numeric(self.rois["event_id"], errors="coerce") == int(event_id))
            & (self.rois["object_type"].astype(str) == ObjectType.MOTHER.value)
        )
        for idx in self.rois.index[mask]:
            self.rois.at[idx, "present"] = False
            for k in ("x", "y", "w", "h", "cx", "cy"):
                self.rois.at[idx, k] = pd.NA
            self.rois.at[idx, "review_status"] = ReviewStatus.NOT_APPLICABLE.value
            self.rois.at[idx, "updated_at"] = _utc_now()
            n += 1
        if autosave:
            self.save()
        return n

    def get_roi(
        self,
        event_id: int,
        object_type: ObjectType | str,
        frame: int,
    ) -> pd.Series | None:
        mask = self._roi_mask(event_id, ObjectType(object_type), int(frame))
        if not mask.any():
            return None
        return self.rois.loc[mask].iloc[-1]

    def rois_for_event(
        self,
        event_id: int,
        object_type: ObjectType | str | None = None,
    ) -> pd.DataFrame:
        if self.rois.empty:
            return empty_rois()
        mask = pd.to_numeric(self.rois["event_id"], errors="coerce") == int(event_id)
        if object_type is not None:
            mask &= self.rois["object_type"].astype(str) == ObjectType(object_type).value
        return self.rois.loc[mask].copy()

    def drop_rois_outside_windows(
        self,
        event_id: int,
        *,
        bud_frames: list[int],
        mother_frames: list[int],
        autosave: bool = True,
    ) -> None:
        """Invalidate ROI rows whose frames are no longer in expected windows."""
        self.begin_mutation()
        if self.rois.empty:
            return
        keep_bud = set(bud_frames)
        keep_mother = set(mother_frames)
        mask = pd.to_numeric(self.rois["event_id"], errors="coerce") == int(event_id)
        for idx in list(self.rois.index[mask]):
            obj = str(self.rois.at[idx, "object_type"])
            fr = int(self.rois.at[idx, "frame"])
            obsolete = (obj == "bud" and fr not in keep_bud) or (
                obj == "mother" and fr not in keep_mother
            )
            if obsolete:
                self.rois.at[idx, "present"] = False
                for k in ("x", "y", "w", "h", "cx", "cy"):
                    self.rois.at[idx, k] = pd.NA
                self.rois.at[idx, "review_status"] = ReviewStatus.ABSENT.value
                self.rois.at[idx, "updated_at"] = _utc_now()
        if autosave:
            self.save()

    def _roi_mask(self, event_id: int, object_type: ObjectType, frame: int) -> pd.Series:
        if self.rois.empty:
            return pd.Series([], dtype=bool)
        return (
            (pd.to_numeric(self.rois["event_id"], errors="coerce") == int(event_id))
            & (self.rois["object_type"].astype(str) == object_type.value)
            & (pd.to_numeric(self.rois["frame"], errors="coerce") == int(frame))
        )

    def roi_from_row(self, row: pd.Series) -> EllipseRoi | None:
        if not _as_bool(row.get("present", False)):
            return None
        if any(pd.isna(row.get(k)) for k in ("x", "y", "w", "h")):
            return None
        return EllipseRoi(float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"]))

    # ---------------------------------------------------------- frame review
    def mark_frame_reviewed(self, frame: int, *, reviewed: bool = True, autosave: bool = True) -> None:
        self.begin_mutation()
        frame = int(frame)
        if self.frame_review.empty:
            mask = pd.Series([], dtype=bool)
        else:
            mask = pd.to_numeric(self.frame_review["frame"], errors="coerce") == frame
        now = _utc_now() if reviewed else pd.NA
        payload = {
            "movie": self.movie_name,
            "frame": frame,
            "reviewed": bool(reviewed),
            "reviewed_at": now,
        }
        if mask.any():
            idx = self.frame_review.index[mask][-1]
            for k, v in payload.items():
                self.frame_review.at[idx, k] = v
        else:
            self.frame_review = pd.concat(
                [self.frame_review, pd.DataFrame([payload])], ignore_index=True
            )
        if autosave:
            self.save()

    def is_frame_reviewed(self, frame: int) -> bool:
        if self.frame_review.empty:
            return False
        hit = self.frame_review.loc[
            pd.to_numeric(self.frame_review["frame"], errors="coerce") == int(frame)
        ]
        if hit.empty:
            return False
        return _as_bool(hit.iloc[-1]["reviewed"])

    def reviewed_frame_count(self) -> int:
        if self.frame_review.empty:
            return 0
        return int(self.frame_review["reviewed"].map(_as_bool).sum())

    def next_unreviewed_frame(self, after: int | None = None) -> int | None:
        start = 1 if after is None else int(after) + 1
        for f in range(start, self.n_frames + 1):
            if not self.is_frame_reviewed(f):
                return f
        for f in range(1, start):
            if not self.is_frame_reviewed(f):
                return f
        return None


def _read_csv(path: Path, empty_factory) -> pd.DataFrame:
    if not path.exists():
        return empty_factory()
    return pd.read_csv(path)


def _normalize_events(df: pd.DataFrame) -> pd.DataFrame:
    out = empty_events() if df.empty else df.copy()
    defaults = {
        "notes": "",
        "created_at": "",
        "updated_at": "",
        "mother_evaluation_scope": MotherEvaluationScope.UNREVIEWED.value,
        "mother_evaluation_reason": "",
    }
    for col in EVENT_COLUMNS:
        if col not in out.columns:
            out[col] = defaults.get(col, pd.NA)
    if not out.empty:
        out["event_id"] = pd.to_numeric(out["event_id"], errors="coerce")
        out["t_birth"] = pd.to_numeric(out["t_birth"], errors="coerce")
        out["mother_anchor_frame"] = pd.to_numeric(
            out["mother_anchor_frame"], errors="coerce"
        )
        out["suspicious"] = out["suspicious"].map(_as_bool)
        out["deleted"] = out["deleted"].map(_as_bool)
        out["mother_evaluation_scope"] = out["mother_evaluation_scope"].fillna(
            MotherEvaluationScope.UNREVIEWED.value
        )
    return out.reindex(columns=list(EVENT_COLUMNS))


def _normalize_rois(df: pd.DataFrame) -> pd.DataFrame:
    out = empty_rois() if df.empty else df.copy()
    for col in ROI_COLUMNS:
        if col not in out.columns:
            if col == "roi_source":
                out[col] = RoiSource.MANUAL.value
            elif col == "review_status":
                out[col] = ReviewStatus.PENDING.value
            else:
                out[col] = pd.NA
    if not out.empty:
        out["event_id"] = pd.to_numeric(out["event_id"], errors="coerce")
        out["frame"] = pd.to_numeric(out["frame"], errors="coerce")
        out["present"] = out["present"].map(_as_bool)
    return out.reindex(columns=list(ROI_COLUMNS))


def _normalize_frame_review(df: pd.DataFrame) -> pd.DataFrame:
    out = empty_frame_review() if df.empty else df.copy()
    for col in FRAME_REVIEW_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    if not out.empty:
        out["frame"] = pd.to_numeric(out["frame"], errors="coerce")
        out["reviewed"] = out["reviewed"].map(_as_bool)
    return out.reindex(columns=list(FRAME_REVIEW_COLUMNS))


def _normalize_exclusions(df: pd.DataFrame) -> pd.DataFrame:
    out = empty_exclusions() if df.empty else df.copy()
    for col in EXCLUSION_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    if not out.empty:
        out["exclusion_id"] = pd.to_numeric(out["exclusion_id"], errors="coerce")
        out["t"] = pd.to_numeric(out["t"], errors="coerce")
        out["x"] = pd.to_numeric(out["x"], errors="coerce")
        out["y"] = pd.to_numeric(out["y"], errors="coerce")
    return out.reindex(columns=list(EXCLUSION_COLUMNS))


# Back-compat alias used by older imports
load_movie_stack = lambda path, channel_index=0: load_movie_with_config(  # noqa: E731
    path, channel_index=channel_index
)[0]
