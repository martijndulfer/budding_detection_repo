"""Evaluate one seeded-detail trial across labeled movies."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import yaml

from pipeline.bud_preprocess_optimization import (
    apply_annotation_overrides,
    apply_preprocess_overrides,
    cross_movie_metrics,
    evaluate_movie_preprocess_trial,
    validate_movie_specs,
)
from pipeline.tap_residual_post_track_detail import apply_post_track_detail_to_movie_dir
from pipeline.config import BudExtractionConfig, BudTrackingConfig
from pipeline.experiments.tap_residual_seeded_detail.detail_metrics import (
    aggregate_detail_metrics,
    compute_mask_detail_metrics,
    f1_score,
)
from pipeline.experiments.tap_residual_seeded_detail.overlays import (
    save_bud_annotation_overlays,
    save_overlay_tiff_stack,
)
logger = logging.getLogger(__name__)


def evaluate_seeded_detail_trial(
    *,
    trial_id: int,
    trial_params: Mapping[str, Any],
    movies: Sequence,
    base_bud_extraction: BudExtractionConfig,
    base_bud_tracking: BudTrackingConfig,
    out_dir: str | Path,
    seed: int,
    max_dist: float,
    max_dt: float,
    trackpy_max_area_ratio: float,
    trackpy_max_dist: float,
    parallel_workers: int | None = None,
    movie_parallel_workers: int = 1,
    save_overlays: bool = False,
    overlay_max_tp: int = 50,
    feature_channel: int | None = None,
) -> dict[str, Any]:
    """Run one seeded-detail parameter set and aggregate metrics."""
    validate_movie_specs(movies)
    trial_dir = Path(out_dir) / f"trial_{trial_id:03d}"
    trial_dir.mkdir(parents=True, exist_ok=True)

    bud_extraction = apply_preprocess_overrides(
        base_bud_extraction,
        {"extraction_mode": "tap_residual_mean_dark", "multistage_enabled": False},
    )
    detail_config = apply_preprocess_overrides(base_bud_extraction, dict(trial_params))
    bud_tracking = apply_annotation_overrides(
        base_bud_tracking,
        {"max_area_ratio": float(trackpy_max_area_ratio), "max_dist": float(trackpy_max_dist)},
    )

    resolved = {
        "trial_id": int(trial_id),
        "bud_extraction": asdict(bud_extraction),
        "post_track_detail": asdict(detail_config),
        "bud_tracking": asdict(bud_tracking),
        "seed": int(seed),
        "max_dist": float(max_dist),
        "max_dt": float(max_dt),
    }
    with (trial_dir / "resolved_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved, handle, default_flow_style=False, sort_keys=False)
    (trial_dir / "resolved_config.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")

    per_movie: list[dict[str, Any]] = []
    detail_per_movie: list[dict[str, Any]] = []
    overlay_meta: list[dict[str, Any]] = []

    channel = int(feature_channel or bud_extraction.feature_channel)
    for movie in movies:
        movie_dir = trial_dir / movie.name
        summary = evaluate_movie_preprocess_trial(
            movie=movie,
            feature_preprocess=bud_extraction,
            annotation=bud_tracking,
            output_dir=movie_dir,
            seed=seed,
            max_dist=max_dist,
            max_dt=max_dt,
            save_visualizations=False,
            parallel_workers=parallel_workers,
            save_preprocess_tiff=True,
        )
        per_movie.append(summary)

        apply_post_track_detail_to_movie_dir(
            movie_dir=movie_dir,
            features_npz=movie.features_npz,
            feature_channel=channel,
            config=detail_config,
            input_movie=movie.input_movie,
            regenerate_visualization=True,
        )

        regions_csv = movie_dir / "annotations" / "regions.csv"
        budding_csv = movie_dir / "annotations" / "budding_annotations.csv"
        detail = compute_mask_detail_metrics(
            regions_csv=regions_csv,
            budding_annotations_csv=budding_csv,
        )
        detail["movie"] = movie.name
        detail_per_movie.append(detail)

        if save_overlays:
            production_masks = movie_dir / "budding_regions" / "production_budding_regions.npy"
            overlay_meta.append(
                save_bud_annotation_overlays(
                    movie=movie.name,
                    trial_movie_dir=movie_dir,
                    production_eval_dir=movie.eval_dir,
                    feature_channel=channel,
                    max_dist=max_dist,
                    max_dt=max_dt,
                    overlay_max_tp=overlay_max_tp,
                    seed_masks_npy=production_masks if production_masks.is_file() else None,
                )
            )
            tiff_path = save_overlay_tiff_stack(
                movie=movie.name,
                trial_movie_dir=movie_dir,
                production_eval_dir=movie.eval_dir,
                feature_channel=channel,
            )
            if tiff_path:
                overlay_meta[-1]["overlay_stack_tif"] = tiff_path

    aggregate = cross_movie_metrics(per_movie)
    detail_agg = aggregate_detail_metrics(detail_per_movie)
    row: dict[str, Any] = {
        "trial_id": int(trial_id),
        "phase": "post_track_detail",
        "trial_dir": str(trial_dir),
        "R_macro": float(aggregate["R_macro"]),
        "P_macro": float(aggregate["P_macro"]),
        "R_micro": float(aggregate["R_micro"]),
        "P_micro": float(aggregate["P_micro"]),
        "F1_micro": f1_score(float(aggregate["R_micro"]), float(aggregate["P_micro"])),
        "R_min": float(aggregate["R_min"]),
        "P_min": float(aggregate["P_min"]),
        "true_positives": int(aggregate["true_positives"]),
        "false_negatives": int(aggregate["false_negatives"]),
        "false_positives": int(aggregate["false_positives"]),
        **detail_agg,
        **{k: trial_params[k] for k in trial_params},
        "trackpy_max_area_ratio": float(trackpy_max_area_ratio),
        "trackpy_max_dist": float(trackpy_max_dist),
    }
    for movie_summary in aggregate["per_movie"]:
        movie = str(movie_summary["movie"])
        row[f"{movie}_recall"] = float(movie_summary["recall"])
        row[f"{movie}_precision"] = float(movie_summary["precision"])
        row[f"{movie}_fp"] = int(movie_summary["false_positives"])
        row[f"{movie}_tp"] = int(movie_summary["true_positives"])
        row[f"{movie}_fn"] = int(movie_summary["false_negatives"])

    eval_json = trial_dir / "evaluation_metrics.json"
    eval_csv = trial_dir / "evaluation_metrics.csv"
    eval_json.write_text(json.dumps(row, indent=2), encoding="utf-8")
    pd.DataFrame([row]).to_csv(eval_csv, index=False)

    metadata = {
        "trial_id": int(trial_id),
        "trial_dir": str(trial_dir),
        "per_movie": per_movie,
        "detail_per_movie": detail_per_movie,
        "overlay_metadata": overlay_meta,
    }
    (trial_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    logger.info(
        "Trial %03d post-track detail: R_micro=%.3f P_micro=%.3f F1_micro=%.3f detail_score=%.3f",
        trial_id,
        row["R_micro"],
        row["P_micro"],
        row["F1_micro"],
        row.get("detail_score", float("nan")),
    )
    return row

