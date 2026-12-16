"""On-disk project store: project.json + events.csv + rois.csv."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile

from .geometry import EllipseRoi
from .schemas import (
    EVENT_COLUMNS,
    ROI_COLUMNS,
    SCHEMA_VERSION,
    Confidence,
    MotherStatus,
    ObjectType,
    RoiType,
    Stage,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def empty_events() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in EVENT_COLUMNS})


def empty_rois() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in ROI_COLUMNS})


def load_movie_stack(path: str | Path, *, channel_index: int = 0) -> np.ndarray:
    """Load TIFF as ``(T, Y, X)`` float32. Channel 0 = brightfield default."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    arr = np.asarray(tifffile.imread(str(path)))
    if arr.ndim == 2:
        stack = arr[np.newaxis, ...]
    elif arr.ndim == 3:
        stack = arr
    elif arr.ndim == 4:
        if arr.shape[1] <= 8 and arr.shape[0] > arr.shape[1]:
            stack = arr[:, int(channel_index)]
        elif arr.shape[0] <= 8:
            stack = arr[int(channel_index)]
        else:
            stack = arr[:, int(channel_index)]
    else:
        raise ValueError(f"Unsupported TIFF shape {arr.shape}")
    if stack.ndim != 3:
        raise ValueError(f"Expected (T,Y,X), got {stack.shape}")
    return np.asarray(stack, dtype=np.float32)


@dataclass
class AnnotationStore:
    """Mutable annotation project with mandatory autosave."""

    root: Path
    movie_path: Path
    movie_name: str
    stack: np.ndarray
    events: pd.DataFrame = field(default_factory=empty_events)
    rois: pd.DataFrame = field(default_factory=empty_rois)
    stage: Stage = Stage.EVENTS
    schema_version: str = SCHEMA_VERSION

    # ------------------------------------------------------------------ IO
    @classmethod
    def create(
        cls,
        root: str | Path,
        movie_path: str | Path,
        *,
        channel_index: int = 0,
        movie_name: str | None = None,
    ) -> AnnotationStore:
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        movie_path = Path(movie_path).resolve()
        stack = load_movie_stack(movie_path, channel_index=channel_index)
        store = cls(
            root=root,
            movie_path=movie_path,
            movie_name=movie_name or movie_path.stem,
            stack=stack,
        )
        store.save()
        return store

    @classmethod
    def open(cls, root: str | Path, *, channel_index: int = 0) -> AnnotationStore:
        root = Path(root)
        meta_path = root / "project.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing {meta_path}")
        meta = json.loads(meta_path.read_text())
        movie_path = Path(meta["movie_path"])
        if not movie_path.is_absolute():
            movie_path = (root / movie_path).resolve()
        stack = load_movie_stack(movie_path, channel_index=channel_index)
        events = (
            pd.read_csv(root / "events.csv")
            if (root / "events.csv").exists()
            else empty_events()
        )
        rois = (
            pd.read_csv(root / "rois.csv") if (root / "rois.csv").exists() else empty_rois()
        )
        events = _normalize_events(events)
        rois = _normalize_rois(rois)
        stage = Stage(meta.get("stage", Stage.EVENTS.value))
        return cls(
            root=root,
            movie_path=movie_path,
            movie_name=str(meta.get("movie_name", movie_path.stem)),
            stack=stack,
            events=events,
            rois=rois,
            stage=stage,
            schema_version=str(meta.get("schema_version", SCHEMA_VERSION)),
        )

    @property
    def n_frames(self) -> int:
        return int(self.stack.shape[0])

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        meta = {
            "schema_version": self.schema_version,
            "movie_path": str(self.movie_path),
            "movie_name": self.movie_name,
            "stage": self.stage.value,
            "n_frames": self.n_frames,
            "updated_at": _utc_now(),
            "manual_only": True,
            "no_model_inputs": True,
        }
        (self.root / "project.json").write_text(json.dumps(meta, indent=2) + "\n")
        self.events.reindex(columns=list(EVENT_COLUMNS)).to_csv(
            self.root / "events.csv", index=False
        )
        self.rois.reindex(columns=list(ROI_COLUMNS)).to_csv(
            self.root / "rois.csv", index=False
        )

    def set_stage(self, stage: Stage, *, autosave: bool = True) -> None:
        self.stage = stage
        if autosave:
            self.save()

    # --------------------------------------------------------------- events
    def active_events(self) -> pd.DataFrame:
        if self.events.empty:
            return self.events.copy()
        deleted = self.events["deleted"].astype(str).str.lower().isin({"1", "true", "yes"})
        # also accept boolean
        if self.events["deleted"].dtype == bool:
            deleted = self.events["deleted"]
        else:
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
        autosave: bool = True,
    ) -> int:
        event_id = self.next_event_id()
        now = _utc_now()
        row = {
            "movie": self.movie_name,
            "event_id": event_id,
            "t_birth": int(t_birth),
            "bud_centroid_x": bud_roi.cx,
            "bud_centroid_y": bud_roi.cy,
            "mother_status": MotherStatus.UNASSIGNED.value,
            "confidence": Confidence.UNASSIGNED.value,
            "suspicious": False,
            "notes": "",
            "deleted": False,
            "updated_at": now,
        }
        self.events = pd.concat([self.events, pd.DataFrame([row])], ignore_index=True)
        self.upsert_roi(
            event_id=event_id,
            object_type=ObjectType.BUD,
            frame=int(t_birth),
            present=True,
            roi=bud_roi,
            autosave=False,
        )
        if autosave:
            self.save()
        return event_id

    def soft_delete_event(self, event_id: int, *, autosave: bool = True) -> None:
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
        **fields: Any,
    ) -> None:
        loc = self._event_loc(event_id)
        for key, value in fields.items():
            if key not in EVENT_COLUMNS:
                raise KeyError(key)
            self.events.at[loc, key] = value
        self.events.at[loc, "updated_at"] = _utc_now()
        if autosave:
            self.save()

    def get_event(self, event_id: int) -> pd.Series:
        loc = self._event_loc(event_id)
        return self.events.loc[loc]

    def _event_loc(self, event_id: int) -> int:
        hits = self.events.index[
            pd.to_numeric(self.events["event_id"], errors="coerce") == int(event_id)
        ]
        if len(hits) == 0:
            raise KeyError(f"Unknown event_id {event_id}")
        return int(hits[-1])

    # ----------------------------------------------------------------- rois
    def upsert_roi(
        self,
        *,
        event_id: int,
        object_type: ObjectType | str,
        frame: int,
        present: bool,
        roi: EllipseRoi | None = None,
        autosave: bool = True,
    ) -> None:
        object_type = ObjectType(object_type)
        frame = int(frame)
        mask = self._roi_mask(event_id, object_type, frame)
        now = _utc_now()
        payload: dict[str, Any] = {
            "movie": self.movie_name,
            "event_id": int(event_id),
            "object_type": object_type.value,
            "frame": frame,
            "present": bool(present),
            "roi_type": RoiType.ELLIPSE.value,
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
        if autosave:
            self.save()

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
        return EllipseRoi(
            float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"])
        )


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _normalize_events(df: pd.DataFrame) -> pd.DataFrame:
    out = empty_events() if df.empty else df.copy()
    for col in EVENT_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    if not out.empty:
        out["event_id"] = pd.to_numeric(out["event_id"], errors="coerce")
        out["t_birth"] = pd.to_numeric(out["t_birth"], errors="coerce")
        out["suspicious"] = out["suspicious"].map(_as_bool)
        out["deleted"] = out["deleted"].map(_as_bool)
    return out.reindex(columns=list(EVENT_COLUMNS))


def _normalize_rois(df: pd.DataFrame) -> pd.DataFrame:
    out = empty_rois() if df.empty else df.copy()
    for col in ROI_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    if not out.empty:
        out["event_id"] = pd.to_numeric(out["event_id"], errors="coerce")
        out["frame"] = pd.to_numeric(out["frame"], errors="coerce")
        out["present"] = out["present"].map(_as_bool)
    return out.reindex(columns=list(ROI_COLUMNS))
