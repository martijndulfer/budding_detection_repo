"""In-memory annotation session state (GUI-independent)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from .geometry import MotherRoi, mother_roi_from_point
from .io import load_session_annotations, save_session_annotations
from .schemas import (
    BuddingDecision,
    MotherStatus,
    coerce_budding_decision,
    empty_session_frame,
    ensure_session_columns,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class AnnotationSession:
    """Mutable annotation state for one movie / event list."""

    movie: str
    events: pd.DataFrame  # event_id, x, y, t_birth[, movie]
    annotations: pd.DataFrame = field(default_factory=empty_session_frame)
    save_path: str | None = None
    current_index: int = 0

    def __post_init__(self) -> None:
        self.events = self.events.reset_index(drop=True)
        self.annotations = ensure_session_columns(self.annotations)
        self._seed_missing_rows()

    @classmethod
    def from_events(
        cls,
        events: pd.DataFrame,
        *,
        movie: str,
        resume_path: str | None = None,
        save_path: str | None = None,
    ) -> AnnotationSession:
        """Build a session, optionally merging an existing autosave CSV."""
        annotations = (
            load_session_annotations(resume_path)
            if resume_path
            else empty_session_frame()
        )
        path = save_path or resume_path
        session = cls(
            movie=movie,
            events=events,
            annotations=annotations,
            save_path=str(path) if path else None,
        )
        session.current_index = session.first_unreviewed_index()
        return session

    def _seed_missing_rows(self) -> None:
        """Ensure every candidate event has an annotation row."""
        existing = set()
        if not self.annotations.empty and "event_id" in self.annotations.columns:
            ids = pd.to_numeric(self.annotations["event_id"], errors="coerce").dropna()
            existing = set(ids.astype(int).tolist())

        new_rows: list[dict[str, Any]] = []
        for _, ev in self.events.iterrows():
            eid = int(ev["event_id"])
            if eid in existing:
                continue
            new_rows.append(
                {
                    "movie": self.movie,
                    "event_id": eid,
                    "t_birth": int(ev["t_birth"]),
                    "x": float(ev["x"]),
                    "y": float(ev["y"]),
                    "is_budding": BuddingDecision.UNREVIEWED.value,
                    "manual_mother_cell_id": pd.NA,
                    "mother_x": pd.NA,
                    "mother_y": pd.NA,
                    "mother_roi_x": pd.NA,
                    "mother_roi_y": pd.NA,
                    "mother_roi_w": pd.NA,
                    "mother_roi_h": pd.NA,
                    "mother_radius_px": pd.NA,
                    "mother_status": MotherStatus.MISSING.value,
                    "confidence": pd.NA,
                    "notes": "",
                    "annotation_timestamp": pd.NA,
                }
            )
        if new_rows:
            self.annotations = ensure_session_columns(
                pd.concat([self.annotations, pd.DataFrame(new_rows)], ignore_index=True)
            )

    @property
    def n_events(self) -> int:
        return int(len(self.events))

    def first_unreviewed_index(self) -> int:
        """Index of the first event still marked unreviewed (or 0)."""
        for i, ev in self.events.iterrows():
            row = self.get_annotation(int(ev["event_id"]))
            if row is None:
                return int(i)
            if coerce_budding_decision(row.get("is_budding")) == BuddingDecision.UNREVIEWED:
                return int(i)
        return 0

    def event_at(self, index: int) -> pd.Series:
        if index < 0 or index >= self.n_events:
            raise IndexError(f"event index {index} out of range 0..{self.n_events - 1}")
        return self.events.iloc[index]

    def get_annotation(self, event_id: int) -> pd.Series | None:
        if self.annotations.empty:
            return None
        hit = self.annotations.loc[
            pd.to_numeric(self.annotations["event_id"], errors="coerce") == int(event_id)
        ]
        if hit.empty:
            return None
        return hit.iloc[-1]

    def _row_locator(self, event_id: int) -> int:
        hits = self.annotations.index[
            pd.to_numeric(self.annotations["event_id"], errors="coerce") == int(event_id)
        ]
        if len(hits) == 0:
            raise KeyError(f"event_id {event_id} not in annotations")
        return int(hits[-1])

    def set_budding_decision(
        self,
        event_id: int,
        decision: BuddingDecision | str,
        *,
        notes: str | None = None,
        confidence: str | float | None = None,
        autosave: bool = True,
    ) -> None:
        """Record YES/NO/UNCERTAIN without changing mother fields."""
        decision = coerce_budding_decision(decision)
        loc = self._row_locator(event_id)
        self.annotations.at[loc, "is_budding"] = decision.value
        self.annotations.at[loc, "annotation_timestamp"] = _utc_now_iso()
        if notes is not None:
            self.annotations.at[loc, "notes"] = notes
        if confidence is not None:
            self.annotations.at[loc, "confidence"] = confidence
        # Clearing a YES should not invent a mother; leaving mother fields intact
        # allows reversing an accidental NO without redrawing.
        if autosave:
            self.save()

    def set_mother_from_point(
        self,
        event_id: int,
        x: float,
        y: float,
        *,
        radius_px: float | None = None,
        cell_id: int | None = None,
        autosave: bool = True,
    ) -> MotherRoi:
        """Set mother identity via a click / point (builds a square ROI)."""
        roi = mother_roi_from_point(x, y, radius_px=radius_px or 10.0)
        return self.set_mother_roi(
            event_id,
            roi,
            cell_id=cell_id,
            autosave=autosave,
        )

    def set_mother_roi(
        self,
        event_id: int,
        roi: MotherRoi,
        *,
        cell_id: int | None = None,
        autosave: bool = True,
    ) -> MotherRoi:
        """Persist mother ROI fields; does not alter ``is_budding``."""
        loc = self._row_locator(event_id)
        self.annotations.at[loc, "mother_x"] = roi.centroid_x
        self.annotations.at[loc, "mother_y"] = roi.centroid_y
        self.annotations.at[loc, "mother_roi_x"] = roi.x
        self.annotations.at[loc, "mother_roi_y"] = roi.y
        self.annotations.at[loc, "mother_roi_w"] = roi.w
        self.annotations.at[loc, "mother_roi_h"] = roi.h
        self.annotations.at[loc, "mother_radius_px"] = roi.radius_px
        self.annotations.at[loc, "mother_status"] = MotherStatus.MOTHER_ANCHORED.value
        self.annotations.at[loc, "annotation_timestamp"] = _utc_now_iso()
        if cell_id is not None:
            self.annotations.at[loc, "manual_mother_cell_id"] = int(cell_id)
        if autosave:
            self.save()
        return roi

    def clear_mother(self, event_id: int, *, autosave: bool = True) -> None:
        loc = self._row_locator(event_id)
        for col in (
            "mother_x",
            "mother_y",
            "mother_roi_x",
            "mother_roi_y",
            "mother_roi_w",
            "mother_roi_h",
            "mother_radius_px",
            "manual_mother_cell_id",
        ):
            self.annotations.at[loc, col] = pd.NA
        self.annotations.at[loc, "mother_status"] = MotherStatus.SKIPPED.value
        self.annotations.at[loc, "annotation_timestamp"] = _utc_now_iso()
        if autosave:
            self.save()

    def save(self) -> str | None:
        if not self.save_path:
            return None
        save_session_annotations(self.annotations, self.save_path)
        return self.save_path

    def summary(self) -> dict[str, int]:
        counts = {d.value: 0 for d in BuddingDecision}
        for _, row in self.annotations.iterrows():
            d = coerce_budding_decision(row.get("is_budding"))
            counts[d.value] += 1
        return counts
