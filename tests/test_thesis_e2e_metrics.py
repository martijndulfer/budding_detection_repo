"""Tests for thesis-suite e2e metric input resolution."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd

from pipeline.lineages.mother_assignment.thesis_results.candidate_loading import (
    condition_candidate_recall_stats,
    load_anchor_counts_for_candidates_csv,
    resolve_centroid_anchor_batch_summary,
)
from pipeline.lineages.mother_assignment.thesis_results.discovery import ConditionInputs
from pipeline.lineages.mother_assignment.thesis_results.bud_recall import per_movie_candidates_csv
from pipeline.lineages.mother_assignment.thesis_results.merged_candidates import (
    resolve_cell_regions_csv,
)


def test_per_movie_candidates_prefers_built_features(tmp_path: Path) -> None:
    crop_root = tmp_path / "lomo"
    built = tmp_path / "built" / "crop_otsu" / "unmerged" / "features"
    built.mkdir(parents=True)
    candidates = built / "candidates_labelled.csv"
    candidates.write_text("movie,event_id\n", encoding="utf-8")
    beside = built / "centroid_anchor_labelling"
    beside.mkdir()
    per_movie = beside / "mov4_candidates_unlabelled.csv"
    per_movie.write_text("movie,event_id\nmov4,0\n", encoding="utf-8")

    legacy = crop_root / "features" / "centroid_anchor_labelling"
    legacy.mkdir(parents=True)
  # stale lomo copy should not win
    (legacy / "mov4_candidates_unlabelled.csv").write_text(
        "movie,event_id\nmov4,99\n", encoding="utf-8"
    )

    inputs = ConditionInputs(
        crop_detail="crop_otsu",
        track_version="unmerged",
        candidates_csv=candidates,
        bud_regions_csv=None,
        cell_regions_csv=None,
        crop_root=crop_root,
    )
    assert per_movie_candidates_csv(inputs, "mov4") == per_movie


def test_per_movie_candidates_follows_staged_symlink(tmp_path: Path) -> None:
    built = tmp_path / "built" / "features"
    built.mkdir(parents=True)
    candidates = built / "candidates_labelled.csv"
    candidates.write_text("movie,event_id\n", encoding="utf-8")
    beside = built / "centroid_anchor_labelling"
    beside.mkdir()
    per_movie = beside / "mov4_candidates_unlabelled.csv"
    per_movie.write_text("movie,event_id\nmov4,0\n", encoding="utf-8")

    staged = tmp_path / "staged" / "crop_otsu__unmerged__candidates.csv"
    staged.parent.mkdir(parents=True)
    staged.symlink_to(candidates)

    inputs = ConditionInputs(
        crop_detail="crop_otsu",
        track_version="unmerged",
        candidates_csv=staged,
        bud_regions_csv=None,
        cell_regions_csv=None,
        crop_root=tmp_path / "lomo",
    )
    assert per_movie_candidates_csv(inputs, "mov4") == per_movie


def test_condition_candidate_recall_uses_anchor_batch_summary(tmp_path: Path) -> None:
    features = tmp_path / "features"
    features.mkdir()
    candidates = features / "candidates_labelled.csv"
    candidates.write_text(
        "movie,event_id,candidate_cell_id,candidate_generation_rank,manual_mother_cell_id,is_manual_mother,event_has_manual\n"
        "mov1,1,7,1,7,1,1\n"
        "mov1,1,9,2,7,0,1\n",
        encoding="utf-8",
    )
    diag = features / "centroid_anchor_labelling"
    diag.mkdir()
    batch = {
        "n_mother_labels_accepted": 9,
        "n_mother_missing_from_candidates": 1,
        "n_bud_matches": 10,
        "n_unmatched_anchors": 2,
        "n_anchor_mother_in_shortlist": 9,
    }
    (diag / "batch_summary.json").write_text(
        __import__("json").dumps(batch),
        encoding="utf-8",
    )

    assert resolve_centroid_anchor_batch_summary(candidates) == diag / "batch_summary.json"
    assert load_anchor_counts_for_candidates_csv(candidates)["n_anchor_mother_in_shortlist"] == 9

    stats = condition_candidate_recall_stats(candidates, candidate_filter="none")
    assert stats["candidate_recall"] == 0.9
    assert stats["candidate_recall_anchor_shortlist"] == 0.9


def test_resolve_cell_regions_prefers_crop_run(tmp_path: Path) -> None:
    from types import SimpleNamespace

    crop_root = tmp_path / "lomo" / "baseline"
    crop_root.mkdir(parents=True)
    lomo_regions = crop_root / "features" / "cell_regions_all.csv"
    lomo_regions.parent.mkdir(parents=True)
    lomo_regions.write_text("movie,cell_id\nmov4,1\n", encoding="utf-8")

    crop_run = tmp_path / "run"
    eval_dir = crop_run / "baseline" / "eval_mov4" / "segmentation"
    eval_dir.mkdir(parents=True)
    (eval_dir / "regions.csv").write_text("cell_id,frame\n134,0\n", encoding="utf-8")

    cfg = SimpleNamespace(
        data=SimpleNamespace(
            movies=["mov4"],
            crop_run_root=str(crop_run),
            production_experiment_dir=str(tmp_path / "prod"),
            config_dir="configs",
            delta_pattern="delta_1",
            track_versions={
                "unmerged": SimpleNamespace(
                    cell_regions_glob="{root}/features/cell_regions_all.csv",
                )
            },
        ),
    )

    with patch(
        "pipeline.lineages.mother_assignment.thesis_results.merged_candidates._movie_stem",
        lambda _path: "mov4",
    ), patch(
        "pipeline.lineages.mother_assignment.thesis_results.merged_candidates._movie_config_path",
        lambda _config_dir, _delta, movie: Path(f"pipeline_config_delta_1_{movie}.yaml"),
    ):
        resolved = resolve_cell_regions_csv(
            cfg,
            crop_detail="baseline",
            crop_root=crop_root,
            track_version="unmerged",
            crop_run_root=crop_run,
        )
    assert resolved is not None
    assert resolved.parent == crop_run / "baseline" / "features"
    df = pd.read_csv(resolved)
    assert int(df["cell_id"].max()) == 134


def test_bootstrap_macro_mean_movie_accuracy() -> None:
    from pipeline.lineages.mother_assignment.thesis_results.bootstrap_metrics import (
        bootstrap_macro_mean_movie_accuracy,
        bootstrap_top1_accuracy,
    )

    per_movie = pd.DataFrame(
        {
            "movie": ["mov1", "mov2", "mov3"],
            "top1_accuracy": [1.0, 0.5, 0.5],
        }
    )
    macro = bootstrap_macro_mean_movie_accuracy(per_movie, n_bootstrap=500, seed=1)
    assert macro["n_movies"] == 3
    assert abs(macro["mean_per_movie_top1"] - (2.0 / 3.0)) < 1e-9
    assert macro["mean_per_movie_top1_ci_low"] <= macro["mean_per_movie_top1"]
    assert macro["mean_per_movie_top1_ci_high"] >= macro["mean_per_movie_top1"]

    events = pd.DataFrame(
        {
            "movie": ["mov1", "mov1", "mov2", "mov2"],
            "top1_correct": [1, 1, 0, 1],
            "event_has_manual": [1, 1, 1, 1],
        }
    )
    pooled = bootstrap_top1_accuracy(events, n_bootstrap=200, seed=2)
    assert pooled["n_events"] == 4
    assert pooled["top1_accuracy"] == 0.75
    assert pooled["top1_ci_low"] <= pooled["top1_accuracy"] <= pooled["top1_ci_high"]
