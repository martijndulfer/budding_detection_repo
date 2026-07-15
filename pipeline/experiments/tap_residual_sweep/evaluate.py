"""Evaluate one TAP residual parameter set across labeled movies."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.bud_event_labels import export_labeled_events_for_trial
from pipeline.bud_preprocess_optimization import (
    build_movie_eval_spec,
    evaluate_cross_movie_preprocess_trial,
    expand_pipeline_config_paths,
)
from pipeline.config import (
    BudExtractionConfig,
    BudTrackingConfig,
    FeaturePreprocessConfig,
    AnnotationConfig,
    load_pipeline_config,
)

logger = logging.getLogger(__name__)


def build_movie_specs(
    *,
    base_config_path: str | Path,
    experiment_dir: str | Path,
    movies: Sequence[str],
) -> list:
    """Resolve cached feature paths and manual labels for sweep movies."""
    specs = []
    for movie in movies:
        config_path = Path(base_config_path).parent / f"pipeline_config_delta_1_{movie}.yaml"
        if not config_path.is_file():
            raise FileNotFoundError(f"Missing movie config: {config_path}")
        specs.append(
            build_movie_eval_spec(
                movie_config_path=config_path,
                experiment_dir=experiment_dir,
                name=movie,
            )
        )
    return specs


def load_base_preprocess_and_annotation(
    base_config_path: str | Path,
) -> tuple[BudExtractionConfig, BudTrackingConfig, int]:
    """Load shared bud extraction / budding TrackPy defaults from the pipeline YAML."""
    config = expand_pipeline_config_paths(load_pipeline_config(base_config_path))
    return config.bud_extraction, config.bud_tracking, int(config.seed)


def evaluate_trial(
    *,
    trial_id: int,
    trial_params: Mapping[str, Any],
    movies: Sequence,
    base_feature_preprocess: FeaturePreprocessConfig,
    annotation: AnnotationConfig,
    out_dir: str | Path,
    seed: int,
    max_dist: float,
    max_dt: float,
    parallel_workers: int | None = None,
    movie_parallel_workers: int = 1,
    save_visualizations: bool = False,
    keep_trial_artifacts: bool = True,
    export_event_labels: bool = False,
) -> dict[str, Any]:
    """Run preprocess -> TrackPy -> bud metrics for one TAP residual grid point."""
    overrides = {
        "feature_preprocess": {
            "extraction_mode": "tap_residual_mean_dark",
            "multistage_enabled": False,
            **dict(trial_params),
        }
    }
    trial_dir = Path(out_dir) / f"trial_{trial_id:03d}"
    payload = evaluate_cross_movie_preprocess_trial(
        movies=movies,
        base_feature_preprocess=base_feature_preprocess,
        annotation=annotation,
        trial_dir=trial_dir,
        param_overrides=overrides,
        seed=seed,
        max_dist=max_dist,
        max_dt=max_dt,
        save_visualizations=save_visualizations,
        parallel_workers=parallel_workers,
        movie_parallel_workers=movie_parallel_workers,
        save_preprocess_tiff=keep_trial_artifacts,
    )
    aggregate = payload["aggregate"]
    row = {
        "trial_id": int(trial_id),
        "phase": "baseline",
        "tap_residual_blur_sigma": float(trial_params["tap_residual_blur_sigma"]),
        "tap_residual_threshold_mode": str(trial_params["tap_residual_threshold_mode"]),
        "tap_residual_threshold_percentile": float(
            trial_params.get("tap_residual_threshold_percentile", 0.07)
        ),
        "trial_dir": str(trial_dir),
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
        movie = str(movie_summary["movie"])
        row[f"{movie}_recall"] = float(movie_summary["recall"])
        row[f"{movie}_precision"] = float(movie_summary["precision"])
        row[f"{movie}_fp"] = int(movie_summary["false_positives"])
        row[f"{movie}_tp"] = int(movie_summary["true_positives"])
        row[f"{movie}_fn"] = int(movie_summary["false_negatives"])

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

    (trial_dir / "trial_metrics.json").write_text(
        json.dumps(row, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Trial %03d complete: sigma=%.2f mode=%s top=%.4f%% | "
        "R_macro=%.3f P_macro=%.3f R_micro=%.3f P_micro=%.3f | "
        "TP=%d FN=%d FP=%d",
        trial_id,
        row["tap_residual_blur_sigma"],
        row["tap_residual_threshold_mode"],
        row["tap_residual_threshold_percentile"],
        row["R_macro"],
        row["P_macro"],
        row["R_micro"],
        row["P_micro"],
        row["true_positives"],
        row["false_negatives"],
        row["false_positives"],
    )
    for movie_summary in aggregate["per_movie"]:
        movie = str(movie_summary["movie"])
        logger.info(
            "  %s: recall=%.3f precision=%.3f TP=%d FN=%d FP=%d",
            movie,
            float(movie_summary["recall"]),
            float(movie_summary["precision"]),
            int(movie_summary["true_positives"]),
            int(movie_summary["false_negatives"]),
            int(movie_summary["false_positives"]),
        )
    return row


def select_best_trial(trials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pick the trial with highest macro recall, then precision, then fewer FP."""
    if not trials:
        raise ValueError("trials must not be empty")
    return max(
        trials,
        key=lambda row: (
            float(row["R_macro"]),
            float(row["P_macro"]),
            -int(row["false_positives"]),
        ),
    )
