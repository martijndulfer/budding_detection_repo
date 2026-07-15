"""Re-threshold cached blurred TAP residual stacks (no Gaussian re-blur)."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from skimage import morphology
from tifffile import imwrite

from pipeline.bud_event_labels import export_labeled_events_for_trial
from pipeline.bud_preprocess_optimization import (
    _compare_or_zero_summary,
    cross_movie_metrics,
)
from pipeline.config import AnnotationConfig, FeaturePreprocessConfig
from pipeline.experiments.tap_residual_sweep.blur_cache import load_blurred_stack
from pipeline.step3_preprocess_features import filter_binary_mask_by_shape
from pipeline.step5_annotate_budding_tracks import annotate_budding_cells
from pipeline.tap_residual_bud_extraction import threshold_blurred_stack

logger = logging.getLogger(__name__)


def _threshold_slug(params: Mapping[str, Any]) -> str:
    mode = str(params["tap_residual_threshold_mode"])
    if "percentile" in mode:
        p = float(params.get("tap_residual_threshold_percentile", 0.07))
        return f"{mode}_top{p:g}pct"
    return mode


def evaluate_threshold_trial(
    *,
    trial_id: int,
    trial_params: Mapping[str, Any],
    movies: Sequence,
    blur_cache_dir: Path,
    feature_preprocess: FeaturePreprocessConfig,
    annotation: AnnotationConfig,
    out_dir: str | Path,
    seed: int,
    max_dist: float,
    max_dt: float,
    export_event_labels: bool = False,
) -> dict[str, Any]:
    """Threshold cached blurred stacks, apply shape gates, annotate, and score."""
    trial_dir = Path(out_dir) / f"threshold_{trial_id:03d}_{_threshold_slug(trial_params)}"
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)

    threshold_mode = str(trial_params["tap_residual_threshold_mode"])
    threshold_percentile = float(
        trial_params.get(
            "tap_residual_threshold_percentile",
            feature_preprocess.tap_residual_threshold_percentile,
        )
    )
    closing_selem = morphology.disk(1) if feature_preprocess.fill_holes else None

    per_movie: list[dict[str, Any]] = []
    for movie in movies:
        blurred = load_blurred_stack(blur_cache_dir, movie.name)
        raw_masks = threshold_blurred_stack(
            blurred,
            threshold_mode=threshold_mode,
            threshold_percentile=threshold_percentile,
        )
        binary_masks: list[np.ndarray] = []
        for t in range(raw_masks.shape[0]):
            filtered_mask, _props = filter_binary_mask_by_shape(
                raw_masks[t],
                feature_preprocess,
                closing_selem=closing_selem,
            )
            binary_masks.append(filtered_mask)
        binary_stack = np.stack(binary_masks, axis=0)

        trial_movie_dir = trial_dir / movie.name
        budding_dir = trial_movie_dir / "budding_regions"
        budding_dir.mkdir(parents=True, exist_ok=True)
        np.save(budding_dir / "budding_regions.npy", binary_stack)
        imwrite(
            budding_dir / "budding_regions.tif",
            (binary_stack * 255).astype(np.uint8),
            imagej=True,
        )

        annotation_dir = trial_movie_dir / "annotations"
        annotation_dir.mkdir(parents=True, exist_ok=True)
        annotate_budding_cells(
            budding_regions=budding_dir / "budding_regions.npy",
            input_movie=movie.input_movie,
            output_path=annotation_dir,
            config=annotation,
            seed=seed,
            save_visualizations=False,
        )
        per_movie.append(
            _compare_or_zero_summary(
                manual_csv=movie.manual_buds_csv,
                pipeline_events_csv=annotation_dir / "budding_annotations.csv",
                max_dist=max_dist,
                max_dt=max_dt,
                movie=movie.name,
                eval_dir=movie.eval_dir,
                trial_movie_dir=trial_movie_dir,
                production_eval_dir=movie.eval_dir,
            )
        )

    aggregate = cross_movie_metrics(per_movie)
    row: dict[str, Any] = {
        "trial_id": int(trial_id),
        "phase": "threshold",
        "blur_cache_dir": str(blur_cache_dir),
        "trial_dir": str(trial_dir),
        "tap_residual_threshold_mode": threshold_mode,
        "tap_residual_threshold_percentile": threshold_percentile,
        "R_macro": float(aggregate["R_macro"]),
        "P_macro": float(aggregate["P_macro"]),
        "R_micro": float(aggregate["R_micro"]),
        "P_micro": float(aggregate["P_micro"]),
        "R_min": float(aggregate["R_min"]),
        "P_min": float(aggregate["P_min"]),
        "true_positives": int(aggregate["true_positives"]),
        "false_negatives": int(aggregate["false_negatives"]),
        "false_positives": int(aggregate["false_positives"]),
    }
    for movie_summary in aggregate["per_movie"]:
        movie_name = str(movie_summary["movie"])
        row[f"{movie_name}_recall"] = float(movie_summary["recall"])
        row[f"{movie_name}_precision"] = float(movie_summary["precision"])
        row[f"{movie_name}_fp"] = int(movie_summary["false_positives"])

    if export_event_labels:
        labels_df = export_labeled_events_for_trial(
            trial_dir=trial_dir,
            movies=[m.name for m in movies],
            max_dist=max_dist,
            max_dt=max_dt,
            manual_buds_by_movie={m.name: m.manual_buds_csv for m in movies},
            production_eval_by_movie={m.name: m.eval_dir for m in movies},
        )
        if not labels_df.empty:
            labels_df.to_csv(trial_dir / "pipeline_event_labels.csv", index=False)

    (trial_dir / "trial_metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    logger.info(
        "Threshold trial %03d %s p=%.0f | R_macro=%.3f P_macro=%.3f FP=%d",
        trial_id,
        threshold_mode,
        threshold_percentile,
        row["R_macro"],
        row["P_macro"],
        row["false_positives"],
    )
    return row
