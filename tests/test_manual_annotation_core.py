"""Unit tests for manual_annotation IO / session logic (no GUI required)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from manual_annotation.annotation import AnnotationSession
from manual_annotation.geometry import mother_roi_from_point
from manual_annotation.io import (
    export_early_manual_buds,
    export_mother_centroid_annotations,
    load_candidate_events,
    load_movie_stack,
    load_session_annotations,
    save_session_annotations,
)
from manual_annotation.mock_data import make_mock_events, make_mock_stack, write_mock_project
from manual_annotation.project import create_demo_project, load_project
from manual_annotation.schemas import (
    BuddingDecision,
    index_to_pipeline_frame,
    pipeline_frame_to_index,
)


def test_frame_index_roundtrip() -> None:
    assert pipeline_frame_to_index(1) == 0
    assert index_to_pipeline_frame(0) == 1
    assert index_to_pipeline_frame(pipeline_frame_to_index(17)) == 17


def test_load_movie_stack_shapes(tmp_path: Path) -> None:
    tyx = make_mock_stack(n_frames=5, height=16, width=16)
    path = tmp_path / "tyx.tif"
    tifffile.imwrite(str(path), tyx)
    loaded = load_movie_stack(path)
    assert loaded.shape == (5, 16, 16)

    tcyx = np.stack([tyx, tyx + 1], axis=1)  # (T, C, Y, X)
    path2 = tmp_path / "tcyx.tif"
    tifffile.imwrite(str(path2), tcyx)
    loaded2 = load_movie_stack(path2, channel_index=1)
    assert loaded2.shape == (5, 16, 16)
    np.testing.assert_array_equal(loaded2, tyx + 1)


def test_load_candidate_events_filters_bud_and_numeric_id(tmp_path: Path) -> None:
    csv = tmp_path / "early_manual_buds.csv"
    pd.DataFrame(
        [
            {"event_id": 1, "Event": "Bud", "Cell": 1, "x": 10, "y": 20, "t": 3},
            {"event_id": 2, "Event": "Death", "Cell": 2, "x": 11, "y": 21, "t": 4},
            {"event_id": 3, "Event": "Bud", "Cell": 3, "x": 12, "y": 22, "t": 5},
        ]
    ).to_csv(csv, index=False)
    events = load_candidate_events(csv, movie="mov1")
    assert list(events["event_id"]) == [1, 3]
    assert list(events["t_birth"]) == [3, 5]
    assert (events["movie"] == "mov1").all()


def test_load_candidate_events_row_index_fallback(tmp_path: Path) -> None:
    csv = tmp_path / "buds.csv"
    # ImageJ-like table without numeric event_id.
    pd.DataFrame(
        [
            {"Event": "Bud", "Cell": 0, "x": 1.0, "y": 2.0, "t": 7},
            {"Event": "Bud", "Cell": 0, "x": 3.0, "y": 4.0, "t": 8},
        ]
    ).to_csv(csv, index=False)
    events = load_candidate_events(csv)
    assert list(events["event_id"]) == [1, 2]


def test_session_keeps_budding_and_mother_separate(tmp_path: Path) -> None:
    events = make_mock_events()[["event_id", "x", "y", "t"]].rename(columns={"t": "t_birth"})
    session_path = tmp_path / "session.csv"
    session = AnnotationSession.from_events(
        events, movie="mock", save_path=str(session_path)
    )
    session.set_budding_decision(1, BuddingDecision.YES)
    session.set_mother_from_point(1, x=40.0, y=41.0)
    session.set_budding_decision(2, BuddingDecision.NO)
    # Mother must not be implied by YES alone for event 2.
    assert session.get_annotation(2)["mother_status"] in {"missing", "skipped"} or pd.isna(
        session.get_annotation(2)["mother_x"]
    )
    # Changing budding decision must not wipe mother for event 1.
    session.set_budding_decision(1, BuddingDecision.UNCERTAIN)
    ann = session.get_annotation(1)
    assert float(ann["mother_x"]) == pytest.approx(40.0)
    assert coerce_is(ann["is_budding"]) == BuddingDecision.UNCERTAIN

    # Resume
    resumed = AnnotationSession.from_events(
        events, movie="mock", resume_path=str(session_path), save_path=str(session_path)
    )
    assert coerce_is(resumed.get_annotation(1)["is_budding"]) == BuddingDecision.UNCERTAIN
    assert float(resumed.get_annotation(1)["mother_y"]) == pytest.approx(41.0)


def coerce_is(value: object) -> BuddingDecision:
    from manual_annotation.schemas import coerce_budding_decision

    return coerce_budding_decision(value)


def test_export_compat_tables(tmp_path: Path) -> None:
    events = make_mock_events()[["event_id", "x", "y", "t"]].rename(columns={"t": "t_birth"})
    session = AnnotationSession.from_events(events, movie="mock")
    session.set_budding_decision(1, "yes")
    session.set_mother_from_point(1, 50.0, 40.0, radius_px=10.0)
    session.set_budding_decision(2, "no")

    early = tmp_path / "early_manual_buds.csv"
    mother = tmp_path / "mother_centroid_annotations.csv"
    export_early_manual_buds(session.annotations, early)
    export_mother_centroid_annotations(session.annotations, mother)

    early_df = pd.read_csv(early)
    assert list(early_df["event_id"]) == [1]
    assert list(early_df["Event"]) == ["Bud"]
    assert list(early_df["t"]) == [16]

    mother_df = pd.read_csv(mother)
    assert list(mother_df["event_id"]) == [1]
    assert mother_df.loc[0, "mother_status"] == "mother_anchored"
    assert "is_budding" in mother_df.columns


def test_mother_roi_geometry() -> None:
    roi = mother_roi_from_point(10.0, 20.0, radius_px=5.0)
    assert roi.centroid_x == pytest.approx(10.0)
    assert roi.centroid_y == pytest.approx(20.0)
    assert roi.w == pytest.approx(10.0)
    assert roi.h == pytest.approx(10.0)


def test_demo_project_roundtrip(tmp_path: Path) -> None:
    project = create_demo_project(tmp_path / "demo")
    assert project.stack.ndim == 3
    assert project.session.n_events == 5
    assert project.session_path.exists()
    # Autosave seed rows present.
    saved = load_session_annotations(project.session_path)
    assert len(saved) == 5
    assert set(saved["is_budding"]) == {"unreviewed"}


def test_write_mock_project_files(tmp_path: Path) -> None:
    paths = write_mock_project(tmp_path)
    assert paths["movie"].exists()
    assert paths["movie"].stat().st_size > 0
    events = load_candidate_events(paths["events"])
    assert len(events) == 5
