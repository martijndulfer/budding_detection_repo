"""Evaluate nearest budding-site candidate generation across movies."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from pipeline.experiments.cell_segmentation_sweep.frame_coverage import (
    aggregate_cross_movie_metrics,
    initial_candidate_recall,
)
from pipeline.lineages.mother_assignment.features.interpretable_v2 import load_movie_data
from pipeline.lineages.mother_assignment.features.label_candidates_from_centroid_anchors import (
    label_candidates_from_centroid_anchors,
)
from pipeline.validation_paths import resolve_centroid_anchor_training_csv

from .candidates import build_movie_candidate_context, build_nearest_candidate_recall_table

logger = logging.getLogger(__name__)


def build_raw_movies_from_experiment_dir(
    experiment_dir: Path,
    movies: Sequence[str],
    *,
    image_root: Path,
) -> dict[str, dict[str, str]]:
    """Build ``raw_movies`` paths from a delta-style experiment directory."""
    raw: dict[str, dict[str, str]] = {}
    for movie in movies:
        eval_dir = experiment_dir / f"eval_{movie}"
        raw[movie] = {
            "bud_regions_csv": str(eval_dir / "annotations" / "regions.csv"),
            "bud_masks_npz": str(eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"),
            "cell_regions_csv": str(eval_dir / "segmentation" / "regions.csv"),
            "cell_masks_npz": str(eval_dir / "segmentation" / "cell_detection_masks.npz"),
            "image_movie_tif": str(image_root / f"{movie}_edge_2.tif"),
        }
    return raw


def load_sweep_base_config(path: Path) -> dict[str, Any]:
    """Load JSON sweep base config."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _label_candidates_with_anchors(
    candidates: pd.DataFrame,
    *,
    movie: str,
    movie_cfg: Mapping[str, str],
    anchor_csv: Path,
    label_params: Mapping[str, Any],
) -> pd.DataFrame:
    """Apply ROI anchor labels to an unlabelled candidate recall table."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cand_path = Path(tmpdir) / "candidates.csv"
        out_path = Path(tmpdir) / "labelled.csv"
        candidates.to_csv(cand_path, index=False)
        label_candidates_from_centroid_anchors(
            anchors_csv=anchor_csv,
            candidates_csv=cand_path,
            bud_regions_csv=movie_cfg["bud_regions_csv"],
            bud_masks_npz=movie_cfg["bud_masks_npz"],
            cell_regions_csv=movie_cfg["cell_regions_csv"],
            cell_masks_npz=movie_cfg["cell_masks_npz"],
            out_csv=out_path,
            movie=movie,
            bud_match_radius_px=float(label_params.get("bud_match_radius_px", 15.0)),
            mother_match_radius_px=float(label_params.get("mother_match_radius_px", 25.0)),
            temporal_tolerance_frames=int(label_params.get("temporal_tolerance_frames", 3)),
            segmentation_frame_offset=int(label_params.get("segmentation_frame_offset", 0)),
            drop_unmatched_anchors=bool(label_params.get("drop_unmatched_anchors", False)),
            require_mother_within_radius=bool(label_params.get("require_mother_within_radius", True)),
        )
        return pd.read_csv(out_path)


def evaluate_trial(
    *,
    trial_id: int,
    trial_params: Mapping[str, Any],
    raw_movies: Mapping[str, Mapping[str, str]],
    base_cfg: Mapping[str, Any],
    experiment_dir: Path | None = None,
) -> dict[str, Any]:
    """Score one candidate-generation parameter set across all movies."""
    cfg = dict(base_cfg)
    candidate_generation = dict(cfg.get("candidate_generation", {}))
    candidate_generation.update(dict(trial_params))
    cfg["candidate_generation"] = candidate_generation
    cfg["raw_movies"] = dict(raw_movies)

    global_cfg = {
        "image_channel_index": int(cfg.get("image_channel_index", 0)),
        "manual_event_col": cfg.get("manual_event_col", "event_id"),
        "manual_mother_col": cfg.get("manual_mother_col", "manual_mother_cell_id"),
        "annotation_status_col": cfg.get("annotation_status_col", "annotation_status"),
        "annotation_status_include": cfg.get(
            "annotation_status_include",
            ["accepted_prediction", "candidate_override"],
        ),
        "manual_duplicate_keep": cfg.get("manual_duplicate_keep", "last"),
    }
    label_params = dict(cfg.get("centroid_anchor_labelling", {}) or {})

    per_movie: list[dict[str, Any]] = []
    for movie in sorted(raw_movies.keys()):
        movie_cfg = dict(raw_movies[movie])
        logger.info("Trial %d movie=%s params=%s", trial_id, movie, dict(trial_params))
        data = load_movie_data(movie, movie_cfg, global_cfg)
        ctx = build_movie_candidate_context(data)
        candidates = build_nearest_candidate_recall_table(ctx, cfg)

        if experiment_dir is not None:
            eval_dir = experiment_dir / f"eval_{movie}"
            anchor_csv = resolve_centroid_anchor_training_csv(eval_dir)
            if anchor_csv is None:
                raise FileNotFoundError(
                    f"Missing ROI anchor CSV for {movie} under {eval_dir / 'validation'}"
                )
            candidates = _label_candidates_with_anchors(
                candidates,
                movie=movie,
                movie_cfg=movie_cfg,
                anchor_csv=anchor_csv,
                label_params=label_params,
            )

        recall = initial_candidate_recall(candidates)
        per_movie.append(
            {
                "movie": movie,
                **recall,
                "n_candidate_rows": int(len(candidates)),
            }
        )

    aggregate = aggregate_cross_movie_metrics(per_movie)
    row = {
        "trial_id": int(trial_id),
        **{k: v for k, v in trial_params.items()},
        "initial_candidate_recall_macro": aggregate.get("initial_candidate_recall_macro"),
        "n_movies": len(per_movie),
    }
    for entry in per_movie:
        movie = entry["movie"]
        row[f"initial_candidate_recall_{movie}"] = entry.get("initial_candidate_recall")
        row[f"n_labelled_events_{movie}"] = entry.get("n_labelled_events")
        row[f"n_events_with_manual_in_initial_{movie}"] = entry.get("n_events_with_manual_in_initial")
    row["per_movie_json"] = json.dumps(per_movie, default=str)
    return row
