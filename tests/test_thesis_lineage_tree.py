"""Tests for thesis-results lineage tree figures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pipeline.lineages.mother_assignment.thesis_results.lineage_tree import (
    LineageContext,
    _inference_mother_lookup,
    build_lineage_assignments,
    layout_lineage_tree,
    model_lineage_figure_paths,
    plot_lineage_tree,
    write_model_lineage_tree_figures,
)


def _sample_event_meta() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"movie": "mov1", "event_id": 1, "t_birth": 10},
            {"movie": "mov1", "event_id": 2, "t_birth": 20},
            {"movie": "mov1", "event_id": 3, "t_birth": 30},
        ]
    )


def test_inference_mother_lookup_ignores_non_top1() -> None:
    pred = pd.DataFrame(
        [
            {"movie": "mov1", "event_id": 1, "candidate_cell_id": 1, "pred_rank": 1},
            {"movie": "mov1", "event_id": 1, "candidate_cell_id": 2, "pred_rank": 2},
            {"movie": "mov1", "event_id": 2, "candidate_cell_id": 99, "pred_rank": 1},
        ]
    )
    lookup = _inference_mother_lookup(pred)
    assert lookup[("mov1", 1)] == 1
    assert lookup[("mov1", 2)] == 99
    assert ("mov1", 3) not in lookup


def test_build_lineage_assignments_skips_uninferred_events() -> None:
    meta = _sample_event_meta()
    mothers = {("mov1", 1): 1, ("mov1", 3): 1}
    daughters = {("mov1", 1): 2, ("mov1", 3): 4}
    assign = build_lineage_assignments(
        movie="mov1",
        event_meta=meta,
        mother_by_event=mothers,
        daughter_lookup=daughters,
    )
    assert len(assign) == 2
    assert set(assign["event_id"].astype(int).tolist()) == {1, 3}


def test_layout_lineage_tree_assigns_daughter_below_mother() -> None:
    assignments = pd.DataFrame(
        [
            {
                "movie": "mov1",
                "event_id": 1,
                "t_birth": 10,
                "mother_cell_id": 1,
                "daughter_cell_id": 2,
            },
            {
                "movie": "mov1",
                "event_id": 2,
                "t_birth": 25,
                "mother_cell_id": 2,
                "daughter_cell_id": 3,
            },
        ]
    )
    layout = layout_lineage_tree(assignments, t_end=40)
    assert layout.cell_y[2] > layout.cell_y[1]
    assert layout.cell_y[3] > layout.cell_y[2]
    assert layout.cell_roles[2] == "daughter→mother"
    assert len(layout.branches) == 2


def test_plot_lineage_tree_writes_png(tmp_path: Path) -> None:
    assignments = pd.DataFrame(
        [
            {
                "movie": "mov1",
                "event_id": 1,
                "t_birth": 10,
                "mother_cell_id": 1,
                "daughter_cell_id": 2,
            }
        ]
    )
    out = tmp_path / "lineage_tree_mov1.png"
    plot_lineage_tree(
        assignments,
        out,
        movie="mov1",
        crop_detail="crop_otsu",
        track_version="unmerged",
        model_label="pairwise_logreg",
        tree_kind="inference",
        dpi=80,
        t_end=20,
        n_events_drawn=1,
        n_events_reference=2,
    )
    assert out.is_file()
    assert out.with_suffix(".pdf").is_file()


def test_write_model_lineage_tree_figures_with_mock_geometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidates = tmp_path / "candidates.csv"
    candidates_df = pd.DataFrame(
        [
            {"movie": "mov1", "event_id": 1, "t_birth": 10},
            {"movie": "mov1", "event_id": 2, "t_birth": 20},
        ]
    )
    candidates_df.to_csv(candidates, index=False)

    class _FakeCtx:
        daughter_by_event = pd.DataFrame(
            [{"movie": "mov1", "event_id": 1, "daughter_cell_id": 2}]
        )

    monkeypatch.setattr(
        "pipeline.lineages.mother_assignment.thesis_results.lineage_tree.build_geometry_context_for_inputs",
        lambda *args, **kwargs: _FakeCtx(),
    )

    pred = pd.DataFrame(
        [{"movie": "mov1", "event_id": 1, "candidate_cell_id": 1, "pred_rank": 1}]
    )
    figures_dir = tmp_path / "models" / "pairwise_logreg" / "figures"
    lineage_context = LineageContext(
        daughter_lookup={("mov1", 1): 2},
        event_meta=pd.DataFrame(
            [
                {
                    "movie": "mov1",
                    "event_id": 1,
                    "t_birth": 10,
                    "manual_mother_cell_id": 1,
                    "event_has_manual": 1,
                },
                {"movie": "mov1", "event_id": 2, "t_birth": 20, "event_has_manual": 0},
            ]
        ),
        movie_t_end={"mov1": 20},
        manual_mother_lookup={("mov1", 1): 1},
    )
    written = write_model_lineage_tree_figures(
        figures_dir=figures_dir,
        candidate_pred=pred,
        lineage_context=lineage_context,
        crop_detail="crop_otsu",
        track_version="unmerged",
        model_family="pairwise_logreg",
        model_label="Supervised pairwise logistic",
        movies=["mov1"],
        frame_interval_min=5.0,
        dpi=80,
    )
    assert written
    assert (figures_dir / "lineage_tree_mov1.png").is_file()
    assert (figures_dir / "lineage_tree_mov1_manual.png").is_file()
    summary = pd.read_csv(figures_dir / "lineage_tree_mov1_summary.csv").iloc[0]
    assert summary.tree_kind == "inference"
    manual_summary = pd.read_csv(figures_dir / "lineage_tree_mov1_manual_summary.csv").iloc[0]
    assert manual_summary.tree_kind == "manual"
    assert int(manual_summary.n_events_drawn) == 1
    assert model_lineage_figure_paths(tmp_path / "models" / "pairwise_logreg", ["mov1"])
