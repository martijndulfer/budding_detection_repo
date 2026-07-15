#!/usr/bin/env python3
"""
Run TAP residual bud extraction with top-hat filtering (instead of Gaussian blur).

Isolated comparison to production ``tap_residual_mean_dark``: same mean-subtract,
threshold, shape gates, and TrackPy settings; only the spatial filter differs
(white top-hat ``tophat_size=42`` vs ``tap_residual_blur_sigma=5.53``).

Steps 3 + 5 only; writes the same overlays as the main budding pipeline:
``budding_regions_overlay.tif`` and ``budding_visualization.tif``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from pipeline.bud_preprocess_optimization import _compare_or_zero_summary, cross_movie_metrics
from pipeline.config import load_pipeline_config
from pipeline.paths import expand_path
from pipeline.step3_preprocess_features import preprocess_budding_features
from pipeline.step5_annotate_budding_tracks import annotate_budding_cells
from pipeline.validation_paths import resolve_manual_bud_events_csv

logger = logging.getLogger(__name__)

DEFAULT_TOPHAT_SIZE = 42
DEFAULT_EXTRACTION_MODE = "tap_residual_tophat"
DEFAULT_MAX_DIST = 10.0
DEFAULT_MAX_DT = 10.0


def _f1_micro(recall: float, precision: float) -> float:
    if not (recall == recall and precision == precision):  # NaN check
        return float("nan")
    denom = recall + precision
    if denom <= 0:
        return 0.0
    return 2.0 * recall * precision / denom


def score_bud_metrics_for_movie(
    *,
    movie_name: str,
    output_eval_dir: Path,
    production_eval_dir: Path,
    max_dist: float,
    max_dt: float,
) -> dict[str, Any]:
    """Compare budding annotations to manual labels (same Step 8 matching as sweeps)."""
    pipeline_csv = output_eval_dir / "annotations" / "budding_annotations.csv"
    manual_csv = resolve_manual_bud_events_csv(production_eval_dir)
    return _compare_or_zero_summary(
        manual_csv=manual_csv,
        pipeline_events_csv=pipeline_csv,
        max_dist=float(max_dist),
        max_dt=float(max_dt),
        movie=movie_name,
        eval_dir=production_eval_dir,
        trial_movie_dir=output_eval_dir,
        production_eval_dir=production_eval_dir,
    )


def log_cross_movie_bud_metrics(aggregate: dict[str, Any], *, label: str) -> None:
    """Log aggregate and per-movie bud detection metrics."""
    logger.info(
        "%s aggregate: R_macro=%.3f P_macro=%.3f R_micro=%.3f P_micro=%.3f F1_micro=%.3f | "
        "TP=%d FN=%d FP=%d R_min=%.3f P_min=%.3f",
        label,
        float(aggregate["R_macro"]),
        float(aggregate["P_macro"]),
        float(aggregate["R_micro"]),
        float(aggregate["P_micro"]),
        _f1_micro(float(aggregate["R_micro"]), float(aggregate["P_micro"])),
        int(aggregate["true_positives"]),
        int(aggregate["false_negatives"]),
        int(aggregate["false_positives"]),
        float(aggregate["R_min"]),
        float(aggregate["P_min"]),
    )
    for movie_summary in aggregate["per_movie"]:
        logger.info(
            "  %s: recall=%.3f precision=%.3f TP=%d FN=%d FP=%d "
            "(pipeline_events=%d manual_events=%d)",
            str(movie_summary["movie"]),
            float(movie_summary["recall"]),
            float(movie_summary["precision"]),
            int(movie_summary["true_positives"]),
            int(movie_summary["false_negatives"]),
            int(movie_summary["false_positives"]),
            int(movie_summary.get("n_pipeline_events", 0)),
            int(movie_summary.get("n_manual_events", 0)),
        )


def _input_stem(config_path: Path, config) -> str:
    if not config.input_data:
        raise ValueError(f"input_data missing in {config_path}")
    return Path(expand_path(config.input_data)).stem.replace(".", "_")


def _movie_config_path(config_dir: Path, delta_pattern: str, movie: str, mov_suffix: str) -> Path:
    path = config_dir / f"pipeline_config_{delta_pattern}_{movie}{mov_suffix}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Missing movie config: {path}")
    return path


def _tophat_bud_extraction_config(config) -> Any:
    """Production TAP settings with only the spatial filter swapped to top-hat."""
    return replace(
        config.bud_extraction,
        extraction_mode=DEFAULT_EXTRACTION_MODE,
        tophat_size=DEFAULT_TOPHAT_SIZE,
    )


def run_tap_residual_tophat_overlay_for_movie(
    *,
    movie_config_path: str | Path,
    movie_name: str,
    features_root: str | Path,
    output_eval_dir: str | Path,
    tophat_size: int = DEFAULT_TOPHAT_SIZE,
    max_dist: float = DEFAULT_MAX_DIST,
    max_dt: float = DEFAULT_MAX_DT,
    seed: int | None = None,
) -> dict[str, Any]:
    """
    Run step 3 + step 5 for one movie using TAP residual + top-hat filtering.

    Reads cached features from ``features_root``; writes under ``output_eval_dir``.
    """
    movie_config_path = Path(movie_config_path)
    features_root = Path(features_root)
    output_eval_dir = Path(output_eval_dir)
    output_eval_dir.mkdir(parents=True, exist_ok=True)

    config = load_pipeline_config(movie_config_path)
    if seed is not None:
        config.seed = int(seed)

    input_data = expand_path(config.input_data)
    if input_data is None or not input_data.is_file():
        raise FileNotFoundError(f"input_data not found for {movie_config_path}: {config.input_data}")

    features_npz = features_root / "features" / "extracted_features.npz"
    if not features_npz.is_file():
        raise FileNotFoundError(
            f"Missing cached features for {movie_config_path.name}: {features_npz}"
        )

    budding_dir = output_eval_dir / "budding_regions"
    annotation_dir = output_eval_dir / "annotations"
    budding_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)

    bud_extraction = replace(
        _tophat_bud_extraction_config(config),
        tophat_size=int(tophat_size),
    )

    logger.info(
        "[%s] Step 3 TAP residual + top-hat (size=%d) → %s",
        movie_config_path.stem,
        tophat_size,
        budding_dir,
    )
    preprocess_budding_features(
        input_features=features_npz,
        feature_channel=bud_extraction.feature_channel,
        output_path=budding_dir,
        config=bud_extraction,
        save_visualizations=True,
        save_preprocess_tiff=True,
        seed=config.seed,
    )

    budding_npy = budding_dir / "budding_regions.npy"
    logger.info("[%s] Step 5 budding tracks + visualization → %s", movie_config_path.stem, annotation_dir)
    budding_df, _visualization = annotate_budding_cells(
        budding_regions=budding_npy,
        input_movie=input_data,
        output_path=annotation_dir,
        config=config.bud_tracking,
        seed=config.seed,
        save_visualizations=True,
    )

    bud_metrics = score_bud_metrics_for_movie(
        movie_name=movie_name,
        output_eval_dir=output_eval_dir,
        production_eval_dir=features_root,
        max_dist=max_dist,
        max_dt=max_dt,
    )
    logger.info(
        "[%s] Bud metrics: recall=%.3f precision=%.3f TP=%d FN=%d FP=%d",
        movie_name,
        float(bud_metrics["recall"]),
        float(bud_metrics["precision"]),
        int(bud_metrics["true_positives"]),
        int(bud_metrics["false_negatives"]),
        int(bud_metrics["false_positives"]),
    )

    summary = {
        "movie": movie_name,
        "movie_config": str(movie_config_path.resolve()),
        "features_root": str(features_root.resolve()),
        "output_eval_dir": str(output_eval_dir.resolve()),
        "input_data": str(input_data),
        "features_npz": str(features_npz),
        "filter_comparison": {
            "baseline": "tap_residual_mean_dark (Gaussian blur)",
            "this_run": "tap_residual_tophat (white top-hat)",
            "tophat_size": int(tophat_size),
            "production_blur_sigma": float(config.bud_extraction.tap_residual_blur_sigma),
        },
        "budding_regions_npy": str(budding_npy),
        "budding_regions_overlay_tif": str(budding_dir / "budding_regions_overlay.tif"),
        "budding_visualization_tif": str(annotation_dir / "budding_visualization.tif"),
        "regions_csv": str(annotation_dir / "regions.csv"),
        "budding_annotations_csv": str(annotation_dir / "budding_annotations.csv"),
        "detection_masks_npz": str(budding_dir / "budding_regions_detection_masks.npz"),
        "n_budding_events": int(len(budding_df)),
        "bud_metrics": bud_metrics,
        "bud_extraction": asdict(bud_extraction),
        "bud_tracking": asdict(config.bud_tracking),
        "max_dist": float(max_dist),
        "max_dt": float(max_dt),
    }
    summary_path = output_eval_dir / "tap_residual_tophat_overlay_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "[%s] Done: %d events | overlays: %s, %s",
        movie_config_path.stem,
        summary["n_budding_events"],
        budding_dir / "budding_regions_overlay.tif",
        annotation_dir / "budding_visualization.tif",
    )
    return summary


def _run_movie_task(task: dict[str, Any]) -> dict[str, Any]:
    return run_tap_residual_tophat_overlay_for_movie(**task)


def run_all_movies(
    *,
    config_dir: str | Path,
    delta_pattern: str,
    movies: list[str],
    experiment_dir: str | Path,
    out_dir: str | Path,
    mov_suffix: str = "",
    movie_parallel_workers: int = 1,
    tophat_size: int = DEFAULT_TOPHAT_SIZE,
    max_dist: float = DEFAULT_MAX_DIST,
    max_dt: float = DEFAULT_MAX_DT,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Run TAP residual + top-hat extraction and overlays for multiple movies."""
    config_dir = Path(config_dir)
    experiment_dir = Path(expand_path(experiment_dir))
    out_root = Path(expand_path(out_dir))
    out_root.mkdir(parents=True, exist_ok=True)

    tasks: list[dict[str, Any]] = []
    for movie in movies:
        movie_config_path = _movie_config_path(config_dir, delta_pattern, movie, mov_suffix)
        config = load_pipeline_config(movie_config_path)
        stem = _input_stem(movie_config_path, config)
        features_root = experiment_dir / f"eval_{stem}"
        output_eval_dir = out_root / f"eval_{stem}"
        tasks.append(
            {
                "movie_config_path": movie_config_path,
                "movie_name": movie,
                "features_root": features_root,
                "output_eval_dir": output_eval_dir,
                "tophat_size": int(tophat_size),
                "max_dist": float(max_dist),
                "max_dt": float(max_dt),
                "seed": seed,
            }
        )

    summaries: list[dict[str, Any]] = []
    workers = max(1, min(int(movie_parallel_workers), len(tasks)))
    if workers == 1 or len(tasks) == 1:
        for task in tasks:
            summaries.append(_run_movie_task(task))
    else:
        logger.info("Running %d movies with %d parallel workers", len(tasks), workers)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_movie_task, task) for task in tasks]
            for future in as_completed(futures):
                summaries.append(future.result())
        order = {task["movie_config_path"].stem: idx for idx, task in enumerate(tasks)}
        summaries.sort(key=lambda row: order.get(Path(row["movie_config"]).stem, 10_000))

    per_movie_metrics = [row["bud_metrics"] for row in summaries]
    aggregate = cross_movie_metrics(per_movie_metrics)
    log_cross_movie_bud_metrics(aggregate, label="TAP residual + top-hat")

    evaluation_row: dict[str, Any] = {
        "experiment": "tap_residual_tophat_overlay",
        "extraction_mode": DEFAULT_EXTRACTION_MODE,
        "tophat_size": int(tophat_size),
        "max_dist": float(max_dist),
        "max_dt": float(max_dt),
        "R_macro": float(aggregate["R_macro"]),
        "P_macro": float(aggregate["P_macro"]),
        "R_micro": float(aggregate["R_micro"]),
        "P_micro": float(aggregate["P_micro"]),
        "F1_micro": _f1_micro(float(aggregate["R_micro"]), float(aggregate["P_micro"])),
        "R_min": float(aggregate["R_min"]),
        "P_min": float(aggregate["P_min"]),
        "true_positives": int(aggregate["true_positives"]),
        "false_negatives": int(aggregate["false_negatives"]),
        "false_positives": int(aggregate["false_positives"]),
    }
    for movie_summary in aggregate["per_movie"]:
        movie = str(movie_summary["movie"])
        evaluation_row[f"{movie}_recall"] = float(movie_summary["recall"])
        evaluation_row[f"{movie}_precision"] = float(movie_summary["precision"])
        evaluation_row[f"{movie}_tp"] = int(movie_summary["true_positives"])
        evaluation_row[f"{movie}_fn"] = int(movie_summary["false_negatives"])
        evaluation_row[f"{movie}_fp"] = int(movie_summary["false_positives"])

    eval_path = out_root / "evaluation_metrics.json"
    eval_path.write_text(json.dumps(evaluation_row, indent=2), encoding="utf-8")
    logger.info("Wrote evaluation metrics: %s", eval_path)

    manifest = {
        "experiment": "tap_residual_tophat_overlay",
        "experiment_dir": str(experiment_dir.resolve()),
        "out_root": str(out_root.resolve()),
        "delta_pattern": delta_pattern,
        "movies": movies,
        "tophat_size": int(tophat_size),
        "extraction_mode": DEFAULT_EXTRACTION_MODE,
        "max_dist": float(max_dist),
        "max_dt": float(max_dt),
        "cross_movie_metrics": aggregate,
        "evaluation_metrics": evaluation_row,
        "summaries": summaries,
    }
    manifest_path = out_root / "tap_residual_tophat_overlay_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Wrote manifest: %s", manifest_path)
    return summaries


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TAP residual + top-hat bud extraction (step 3) + track overlays (step 5)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--delta-pattern", type=str, default="delta_1")
    parser.add_argument("--mov-suffix", type=str, default="")
    parser.add_argument(
        "--movies",
        nargs="+",
        default=["mov1", "mov2", "mov3", "mov4", "mov5", "mov6"],
    )
    parser.add_argument(
        "--experiment-dir",
        type=str,
        required=True,
        help="Source of cached eval_mov*/features/extracted_features.npz (read-only)",
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Isolated output root (must not overlap production eval dirs)",
    )
    parser.add_argument("--tophat-size", type=int, default=DEFAULT_TOPHAT_SIZE)
    parser.add_argument("--max-dist", type=float, default=DEFAULT_MAX_DIST)
    parser.add_argument("--max-dt", type=float, default=DEFAULT_MAX_DT)
    parser.add_argument("--movie-parallel-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )
    summaries = run_all_movies(
        config_dir=args.config_dir,
        delta_pattern=args.delta_pattern,
        movies=list(args.movies),
        experiment_dir=args.experiment_dir,
        out_dir=args.out,
        mov_suffix=args.mov_suffix,
        movie_parallel_workers=args.movie_parallel_workers,
        tophat_size=args.tophat_size,
        max_dist=args.max_dist,
        max_dt=args.max_dt,
        seed=args.seed,
    )
    for row in summaries:
        metrics = row["bud_metrics"]
        print(
            f"{row['movie']}: "
            f"recall={metrics['recall']:.3f} precision={metrics['precision']:.3f} "
            f"TP={metrics['true_positives']} FN={metrics['false_negatives']} FP={metrics['false_positives']} | "
            f"{row['n_budding_events']} events"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
