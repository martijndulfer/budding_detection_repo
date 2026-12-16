"""Project loading: movie + candidate events + optional resume file."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .annotation import AnnotationSession
from .io import load_candidate_events, load_movie_stack
from .mock_data import write_mock_project


@dataclass
class AnnotationProject:
    """Resolved paths and loaded arrays for one annotation session."""

    movie_path: Path
    events_path: Path
    session_path: Path
    movie_name: str
    stack: np.ndarray  # (T, Y, X)
    events: pd.DataFrame
    session: AnnotationSession

    @property
    def n_frames(self) -> int:
        return int(self.stack.shape[0])

    @property
    def shape_yx(self) -> tuple[int, int]:
        return int(self.stack.shape[1]), int(self.stack.shape[2])


def load_project(
    *,
    movie: str | Path,
    events: str | Path,
    session: str | Path | None = None,
    channel_index: int = 0,
) -> AnnotationProject:
    """Load movie + candidates and open/resume a session annotation CSV."""
    movie_path = Path(movie)
    events_path = Path(events)
    movie_name = movie_path.stem

    if session is None:
        session_path = events_path.with_name(f"{movie_name}_manual_annotation_session.csv")
    else:
        session_path = Path(session)

    stack = load_movie_stack(movie_path, channel_index=channel_index)
    event_table = load_candidate_events(events_path, movie=movie_name)
    if event_table.empty:
        raise ValueError(f"No candidate events loaded from {events_path}")

    # Drop events whose birth frame is outside the stack (1-based).
    max_frame = int(stack.shape[0])
    in_range = (event_table["t_birth"] >= 1) & (event_table["t_birth"] <= max_frame)
    if not bool(in_range.all()):
        dropped = int((~in_range).sum())
        event_table = event_table.loc[in_range].reset_index(drop=True)
        if event_table.empty:
            raise ValueError(
                f"All {dropped} candidate events fall outside frames 1..{max_frame}"
            )

    annot = AnnotationSession.from_events(
        event_table,
        movie=movie_name,
        resume_path=str(session_path) if session_path.exists() else None,
        save_path=str(session_path),
    )
    # Persist seeded rows immediately so resume works after a crash mid-session.
    annot.save()

    return AnnotationProject(
        movie_path=movie_path,
        events_path=events_path,
        session_path=session_path,
        movie_name=movie_name,
        stack=stack,
        events=event_table,
        session=annot,
    )


def create_demo_project(output_dir: str | Path) -> AnnotationProject:
    """Materialise mock movie + events under ``output_dir`` and load them."""
    paths = write_mock_project(output_dir)
    return load_project(
        movie=paths["movie"],
        events=paths["events"],
        session=paths["session"],
    )
