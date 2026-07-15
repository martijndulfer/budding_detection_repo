#!/usr/bin/env python3
"""
Compare four local crop thresholding methods for post-track bud mask detail.

Pipeline:
  1. Once per movie: production TAP step 3 + TrackPy step 5 → ``baseline/eval_*``
  2. Per approach: copy baseline, run post-track crop detail only, regenerate viz

Event recall is scored from the shared baseline (pre-detail tracks). Detail metrics
and ``budding_visualization.tif`` use post-detail masks.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from pipeline.bud_preprocess_optimization import _compare_or_zero_summary, cross_movie_metrics
from pipeline.config import load_pipeline_config
from pipeline.experiments.crop_detail_threshold.approaches import APPROACH_PRESETS, list_approaches
from pipeline.experiments.tap_residual_seeded_detail.detail_metrics import (
    aggregate_detail_metrics,
    compute_mask_detail_metrics,
)
from pipeline.paths import expand_path
from pipeline.step3_preprocess_features import preprocess_budding_features
from pipeline.step5_annotate_budding_tracks import annotate_budding_cells
from pipeline.tap_residual_post_track_detail import apply_post_track_detail_to_movie_dir
from pipeline.validation_paths import resolve_manual_bud_events_csv

logger = logging.getLogger(__name__)

DEFAULT_MAX_DIST = 10.0
DEFAULT_MAX_DT = 10.0
DEFAULT_MOVIES = ["mov1", "mov2", "mov3", "mov4", "mov5", "mov6"]
BASELINE_SUBDIR = "baseline"


def _f1_micro(recall: float, precision: float) -> float:
    if recall != recall or precision != precision:
        return float("nan")
    denom = recall + precision
    if denom <= 0:
        return 0.0
    return 2.0 * recall * precision / denom


def _movie_config_path(config_dir: Path, delta_pattern: str, movie: str) -> Path:
    path = config_dir / f"pipeline_config_{delta_pattern}_{movie}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Missing movie config: {path}")
    return path


def _input_stem(config) -> str:
    if not config.input_data:
        raise ValueError("input_data missing in movie config")
    return Path(expand_path(config.input_data)).stem.replace(".", "_")


def _mask_pixel_sum(path: Path) -> int:
    return int(np.load(path).astype(bool).sum())


def _copy_pre_detail_tree(*, src: Path, dst: Path) -> None:
    """Copy step 3+5 outputs so detail can run on a fresh tree per approach."""
    dst.mkdir(parents=True, exist_ok=True)
    for sub in ("budding_regions", "annotations"):
        src_sub = src / sub
        dst_sub = dst / sub
        if not src_sub.is_dir():
            raise FileNotFoundError(f"Missing baseline subdir: {src_sub}")
        if dst_sub.exists():
            shutil.rmtree(dst_sub)
        shutil.copytree(src_sub, dst_sub)


def run_production_baseline_for_movie(
    *,
    movie: str,
    movie_config_path: Path,
    features_root: Path,
    baseline_eval_dir: Path,
) -> dict[str, Any]:
    """Production extract + track once; shared pre-detail baseline for all approaches."""
    baseline_eval_dir = Path(baseline_eval_dir)
    baseline_eval_dir.mkdir(parents=True, exist_ok=True)

    config = load_pipeline_config(movie_config_path)
    input_movie = expand_path(config.input_data)
    if input_movie is None or not Path(input_movie).is_file():
        raise FileNotFoundError(f"input_data not found: {config.input_data}")

    features_npz = features_root / "features" / "extracted_features.npz"
    if not features_npz.is_file():
        raise FileNotFoundError(f"Missing features: {features_npz}")

    budding_dir = baseline_eval_dir / "budding_regions"
    annotation_dir = baseline_eval_dir / "annotations"
    budding_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)

    bud_extraction = replace(
        config.bud_extraction,
        extraction_mode="tap_residual_mean_dark",
        multistage_enabled=False,
    )

    logger.info("[baseline/%s] Step 3 production TAP → %s", movie, budding_dir)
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
    logger.info("[baseline/%s] Step 5 TrackPy → %s", movie, annotation_dir)
    annotate_budding_cells(
        budding_regions=budding_npy,
        input_movie=input_movie,
        output_path=annotation_dir,
        config=config.bud_tracking,
        seed=config.seed,
        save_visualizations=True,
    )

    return {
        "movie": movie,
        "baseline_eval_dir": str(baseline_eval_dir.resolve()),
        "features_npz": str(features_npz.resolve()),
        "input_movie": str(input_movie),
        "feature_channel": int(config.bud_extraction.feature_channel),
        "production_mask_area": int(_mask_pixel_sum(budding_npy)),
    }


def run_approach_for_movie(
    *,
    approach: str,
    movie: str,
    movie_config_path: Path,
    features_root: Path,
    baseline_eval_dir: Path,
    baseline_bud_metrics: dict[str, Any],
    output_eval_dir: Path,
    detail_overrides: dict[str, Any],
    features_npz: Path,
    input_movie: str | Path,
    feature_channel: int,
    max_dist: float,
    max_dt: float,
) -> dict[str, Any]:
    """Copy baseline tracks, apply post-track detail, score mask quality."""
    output_eval_dir = Path(output_eval_dir)
    _copy_pre_detail_tree(src=Path(baseline_eval_dir), dst=output_eval_dir)

    config = load_pipeline_config(movie_config_path)
    detail_config = replace(config.bud_extraction, multistage_enabled=False, **detail_overrides)

    budding_dir = output_eval_dir / "budding_regions"
    annotation_dir = output_eval_dir / "annotations"
    budding_npy = budding_dir / "budding_regions.npy"

    logger.info("[%s/%s] Post-track detail (after TrackPy)", approach, movie)
    apply_post_track_detail_to_movie_dir(
        movie_dir=output_eval_dir,
        features_npz=features_npz,
        feature_channel=feature_channel,
        config=detail_config,
        input_movie=input_movie,
        regenerate_visualization=True,
    )

    production_area = int(_mask_pixel_sum(budding_dir / "production_budding_regions.npy"))
    detailed_area = int(_mask_pixel_sum(budding_npy))

    # Event recall from shared pre-detail baseline (detail must not change tracks).
    bud_metrics = dict(baseline_bud_metrics)
    post_detail_bud_metrics = _compare_or_zero_summary(
        manual_csv=resolve_manual_bud_events_csv(features_root),
        pipeline_events_csv=annotation_dir / "budding_annotations.csv",
        max_dist=max_dist,
        max_dt=max_dt,
        movie=movie,
        eval_dir=features_root,
        trial_movie_dir=output_eval_dir,
        production_eval_dir=features_root,
    )
    detail_metrics = compute_mask_detail_metrics(
        regions_csv=annotation_dir / "regions.csv",
        budding_annotations_csv=annotation_dir / "budding_annotations.csv",
    )

    summary = {
        "approach": approach,
        "movie": movie,
        "movie_config": str(movie_config_path.resolve()),
        "baseline_eval_dir": str(Path(baseline_eval_dir).resolve()),
        "output_eval_dir": str(output_eval_dir.resolve()),
        "budding_visualization_tif": str(annotation_dir / "budding_visualization.tif"),
        "production_mask_area": production_area,
        "detailed_mask_area": detailed_area,
        "mask_area_ratio": (detailed_area / production_area) if production_area else float("nan"),
        "bud_metrics": bud_metrics,
        "post_detail_bud_metrics": post_detail_bud_metrics,
        "detail_metrics": detail_metrics,
        "detail_config": asdict(detail_config),
    }
    (output_eval_dir / "crop_detail_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info(
        "[%s/%s] baseline recall=%.3f post-detail recall=%.3f area %d→%d | %s",
        approach,
        movie,
        float(bud_metrics["recall"]),
        float(post_detail_bud_metrics["recall"]),
        production_area,
        detailed_area,
        annotation_dir / "budding_visualization.tif",
    )
    return summary


def ensure_baselines(
    *,
    config_dir: Path,
    delta_pattern: str,
    movies: list[str],
    experiment_dir: Path,
    out_root: Path,
    max_dist: float,
    max_dt: float,
) -> dict[str, dict[str, Any]]:
    """Run or reuse production step 3+5 baselines and score pre-detail recall."""
    out_root = Path(out_root)
    baseline_root = out_root / BASELINE_SUBDIR
    baseline_root.mkdir(parents=True, exist_ok=True)

    baselines: dict[str, dict[str, Any]] = {}
    for movie in movies:
        movie_config_path = _movie_config_path(config_dir, delta_pattern, movie)
        config = load_pipeline_config(movie_config_path)
        stem = _input_stem(config)
        features_root = experiment_dir / f"eval_{stem}"
        baseline_eval_dir = baseline_root / f"eval_{stem}"

        budding_npy = baseline_eval_dir / "budding_regions" / "budding_regions.npy"
        regions_csv = baseline_eval_dir / "annotations" / "regions.csv"
        if not budding_npy.is_file() or not regions_csv.is_file():
            meta = run_production_baseline_for_movie(
                movie=movie,
                movie_config_path=movie_config_path,
                features_root=features_root,
                baseline_eval_dir=baseline_eval_dir,
            )
        else:
            logger.info("[baseline/%s] Reusing %s", movie, baseline_eval_dir)
            features_npz = features_root / "features" / "extracted_features.npz"
            input_movie = expand_path(config.input_data)
            meta = {
                "movie": movie,
                "baseline_eval_dir": str(baseline_eval_dir.resolve()),
                "features_npz": str(features_npz.resolve()),
                "input_movie": str(input_movie),
                "feature_channel": int(config.bud_extraction.feature_channel),
                "production_mask_area": int(_mask_pixel_sum(budding_npy)),
            }

        bud_metrics = _compare_or_zero_summary(
            manual_csv=resolve_manual_bud_events_csv(features_root),
            pipeline_events_csv=baseline_eval_dir / "annotations" / "budding_annotations.csv",
            max_dist=max_dist,
            max_dt=max_dt,
            movie=movie,
            eval_dir=features_root,
            trial_movie_dir=baseline_eval_dir,
            production_eval_dir=features_root,
        )
        meta["bud_metrics"] = bud_metrics
        baselines[movie] = meta
        logger.info(
            "[baseline/%s] recall=%.3f precision=%.3f",
            movie,
            float(bud_metrics["recall"]),
            float(bud_metrics["precision"]),
        )

    (baseline_root / "baseline_summary.json").write_text(
        json.dumps(baselines, indent=2, default=str), encoding="utf-8"
    )
    return baselines


def run_approach(
    *,
    approach: str,
    config_dir: Path,
    delta_pattern: str,
    movies: list[str],
    experiment_dir: Path,
    out_root: Path,
    baselines: dict[str, dict[str, Any]],
    max_dist: float,
    max_dt: float,
) -> dict[str, Any]:
    """Run one threshold approach across movies."""
    if approach not in APPROACH_PRESETS:
        raise KeyError(f"Unknown approach {approach!r}; choose from {list_approaches()}")

    preset = APPROACH_PRESETS[approach]
    detail_overrides = {k: v for k, v in preset.items() if k != "description"}
    approach_dir = out_root / approach
    approach_dir.mkdir(parents=True, exist_ok=True)

    (approach_dir / "approach_config.yaml").write_text(
        yaml.safe_dump(
            {"approach": approach, **preset},
            default_flow_style=False,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    per_movie: list[dict[str, Any]] = []
    detail_per_movie: list[dict[str, Any]] = []
    for movie in movies:
        movie_config_path = _movie_config_path(config_dir, delta_pattern, movie)
        config = load_pipeline_config(movie_config_path)
        stem = _input_stem(config)
        baseline = baselines[movie]
        per_movie.append(
            run_approach_for_movie(
                approach=approach,
                movie=movie,
                movie_config_path=movie_config_path,
                features_root=experiment_dir / f"eval_{stem}",
                baseline_eval_dir=Path(baseline["baseline_eval_dir"]),
                baseline_bud_metrics=baseline["bud_metrics"],
                output_eval_dir=approach_dir / f"eval_{stem}",
                detail_overrides=detail_overrides,
                features_npz=Path(baseline["features_npz"]),
                input_movie=baseline["input_movie"],
                feature_channel=int(baseline["feature_channel"]),
                max_dist=max_dist,
                max_dt=max_dt,
            )
        )
        detail_row = dict(per_movie[-1]["detail_metrics"])
        detail_row["movie"] = movie
        detail_row["mask_area_ratio"] = per_movie[-1]["mask_area_ratio"]
        detail_per_movie.append(detail_row)

    bud_rows = [m["bud_metrics"] for m in per_movie]
    aggregate = cross_movie_metrics(bud_rows)
    detail_agg = aggregate_detail_metrics(detail_per_movie)

    row: dict[str, Any] = {
        "approach": approach,
        "description": preset.get("description", ""),
        "approach_dir": str(approach_dir),
        "R_macro": float(aggregate["R_macro"]),
        "P_macro": float(aggregate["P_macro"]),
        "R_micro": float(aggregate["R_micro"]),
        "P_micro": float(aggregate["P_micro"]),
        "F1_micro": _f1_micro(float(aggregate["R_micro"]), float(aggregate["P_micro"])),
        "true_positives": int(aggregate["true_positives"]),
        "false_negatives": int(aggregate["false_negatives"]),
        "false_positives": int(aggregate["false_positives"]),
        "mean_mask_area_ratio": float(
            sum(m["mask_area_ratio"] for m in per_movie if m["mask_area_ratio"] == m["mask_area_ratio"])
            / max(1, sum(1 for m in per_movie if m["mask_area_ratio"] == m["mask_area_ratio"]))
        ),
        **detail_agg,
        **detail_overrides,
    }
    for movie_summary in aggregate["per_movie"]:
        movie = str(movie_summary["movie"])
        row[f"{movie}_recall"] = float(movie_summary["recall"])
        row[f"{movie}_precision"] = float(movie_summary["precision"])

    (approach_dir / "evaluation_metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    pd.DataFrame([row]).to_csv(approach_dir / "evaluation_metrics.csv", index=False)
    return row


def run_all_approaches(
    *,
    config_dir: Path,
    delta_pattern: str,
    movies: list[str],
    experiment_dir: Path,
    out_root: Path,
    approaches: list[str] | None = None,
    max_dist: float = DEFAULT_MAX_DIST,
    max_dt: float = DEFAULT_MAX_DT,
) -> list[dict[str, Any]]:
    """Run baselines once, then every approach, and write a comparison table."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    baselines = ensure_baselines(
        config_dir=config_dir,
        delta_pattern=delta_pattern,
        movies=movies,
        experiment_dir=experiment_dir,
        out_root=out_root,
        max_dist=max_dist,
        max_dt=max_dt,
    )

    approach_list = approaches or list_approaches()
    rows: list[dict[str, Any]] = []
    for approach in approach_list:
        logger.info("=== Approach: %s ===", approach)
        rows.append(
            run_approach(
                approach=approach,
                config_dir=config_dir,
                delta_pattern=delta_pattern,
                movies=movies,
                experiment_dir=experiment_dir,
                out_root=out_root,
                baselines=baselines,
                max_dist=max_dist,
                max_dt=max_dt,
            )
        )

    comparison_path = out_root / "comparison_summary.csv"
    pd.DataFrame(rows).to_csv(comparison_path, index=False)
    (out_root / "comparison_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    logger.info("Wrote comparison: %s", comparison_path)
    return rows


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare local crop threshold methods for post-track bud mask detail",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--delta-pattern", type=str, default="delta_1")
    parser.add_argument("--movies", nargs="+", default=DEFAULT_MOVIES)
    parser.add_argument("--experiment-dir", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument(
        "--approaches",
        nargs="+",
        default=None,
        help=f"Subset of approaches (default: all {list_approaches()})",
    )
    parser.add_argument("--max-dist", type=float, default=DEFAULT_MAX_DIST)
    parser.add_argument("--max-dt", type=float, default=DEFAULT_MAX_DT)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )
    rows = run_all_approaches(
        config_dir=Path(args.config_dir),
        delta_pattern=args.delta_pattern,
        movies=list(args.movies),
        experiment_dir=Path(expand_path(args.experiment_dir)),
        out_root=Path(expand_path(args.out)),
        approaches=args.approaches,
        max_dist=args.max_dist,
        max_dt=args.max_dt,
    )
    for row in rows:
        print(
            f"{row['approach']}: R_micro={row['R_micro']:.3f} P_micro={row['P_micro']:.3f} "
            f"area_ratio={row.get('mean_mask_area_ratio', float('nan')):.3f} "
            f"detail_score={row.get('detail_score', float('nan')):.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
