#!/usr/bin/env python3
"""
Compare TAP residual + top-hat (step 3) against crop-detail post-track results.

Runs ``tap_residual_tophat`` extraction + TrackPy for all movies, scores budding
event recall/precision and mask-detail proxies, then joins reference metrics from
a prior ``crop_detail_threshold`` run (default: run_29497240).

Optionally runs Steps 6-8 mother-ranker inference with the production bundle.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from pipeline.bud_preprocess_optimization import _compare_or_zero_summary, cross_movie_metrics
from pipeline.config import load_pipeline_config
from pipeline.experiments.crop_detail_threshold.run_lineage_infer import run_lineage_infer_for_movie
from pipeline.experiments.tap_residual_seeded_detail.detail_metrics import (
    aggregate_detail_metrics,
    compute_mask_detail_metrics,
)
from pipeline.experiments.tap_residual_tophat_overlay.run import (
    DEFAULT_MAX_DIST,
    DEFAULT_MAX_DT,
    _f1_micro,
    _input_stem,
    _movie_config_path,
)
from pipeline.paths import expand_path
from pipeline.step3_preprocess_features import preprocess_budding_features
from pipeline.step5_annotate_budding_tracks import annotate_budding_cells
from pipeline.validation_paths import resolve_manual_bud_events_csv

logger = logging.getLogger(__name__)

DEFAULT_MOVIES = ["mov1", "mov2", "mov3", "mov4", "mov5", "mov6"]
DEFAULT_TOPHAT_SIZE = 42
DEFAULT_EXTRACTION_MODE = "tap_residual_tophat"
RUN_NAME = "tap_residual_tophat"

# Shape / morphology overrides (user-requested; TAP threshold stays production stack_percentile).
DEFAULT_SHAPE_OVERRIDES: dict[str, Any] = {
    "tophat_size": DEFAULT_TOPHAT_SIZE,
    "min_object_size": 10,
    "max_hole_size": 48,
    "fill_holes": True,
    "min_region_area": 50,
    "max_region_area": 500,
    "min_circularity": 0.5,
    "max_eccentricity": 0.8,
    "max_aspect_ratio": 2.0,
}


def _mask_pixel_sum(path: Path) -> int:
    return int(np.load(path).astype(bool).sum())


def _tophat_bud_extraction_config(config, *, overrides: dict[str, Any]) -> Any:
    """Production TAP settings with Gaussian blur replaced by white top-hat."""
    return replace(
        config.bud_extraction,
        extraction_mode=DEFAULT_EXTRACTION_MODE,
        multistage_enabled=False,
        **overrides,
    )


def run_tophat_for_movie(
    *,
    movie: str,
    movie_config_path: Path,
    features_root: Path,
    production_eval_dir: Path,
    output_eval_dir: Path,
    shape_overrides: dict[str, Any],
    max_dist: float,
    max_dt: float,
) -> dict[str, Any]:
    """Step 3 (TAP residual + top-hat) + step 5 for one movie."""
    output_eval_dir = Path(output_eval_dir)
    output_eval_dir.mkdir(parents=True, exist_ok=True)

    config = load_pipeline_config(movie_config_path)
    input_movie = expand_path(config.input_data)
    if input_movie is None or not Path(input_movie).is_file():
        raise FileNotFoundError(f"input_data not found: {config.input_data}")

    features_npz = features_root / "features" / "extracted_features.npz"
    if not features_npz.is_file():
        raise FileNotFoundError(f"Missing features: {features_npz}")

    budding_dir = output_eval_dir / "budding_regions"
    annotation_dir = output_eval_dir / "annotations"
    budding_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)

    bud_extraction = _tophat_bud_extraction_config(config, overrides=shape_overrides)

    logger.info(
        "[%s] Step 3 TAP residual + top-hat (size=%d) → %s",
        movie,
        int(bud_extraction.tophat_size),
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
    logger.info("[%s] Step 5 TrackPy → %s", movie, annotation_dir)
    budding_df, _ = annotate_budding_cells(
        budding_regions=budding_npy,
        input_movie=input_movie,
        output_path=annotation_dir,
        config=config.bud_tracking,
        seed=config.seed,
        save_visualizations=True,
    )

    bud_metrics = _compare_or_zero_summary(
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

    production_npy = production_eval_dir / "budding_regions" / "budding_regions.npy"
    production_area = _mask_pixel_sum(production_npy) if production_npy.is_file() else 0
    tophat_area = _mask_pixel_sum(budding_npy)
    mask_area_ratio = (tophat_area / production_area) if production_area else float("nan")

    summary = {
        "movie": movie,
        "output_eval_dir": str(output_eval_dir.resolve()),
        "production_eval_dir": str(production_eval_dir.resolve()),
        "n_budding_events": int(len(budding_df)),
        "bud_metrics": bud_metrics,
        "detail_metrics": detail_metrics,
        "production_mask_area": production_area,
        "tophat_mask_area": tophat_area,
        "mask_area_ratio": mask_area_ratio,
        "bud_extraction": asdict(bud_extraction),
    }
    (output_eval_dir / "tap_residual_tophat_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info(
        "[%s] recall=%.3f precision=%.3f detail_score=%.3f area_ratio=%.3f",
        movie,
        float(bud_metrics["recall"]),
        float(bud_metrics["precision"]),
        float(detail_metrics["detail_score"]),
        float(mask_area_ratio),
    )
    return summary


def aggregate_tophat_run(
    per_movie: list[dict[str, Any]],
    *,
    approach_dir: Path,
    shape_overrides: dict[str, Any],
) -> dict[str, Any]:
    """Build cross-movie aggregate row matching crop_detail comparison format."""
    bud_rows = [m["bud_metrics"] for m in per_movie]
    aggregate = cross_movie_metrics(bud_rows)
    detail_per_movie = []
    for movie_summary in per_movie:
        detail_row = dict(movie_summary["detail_metrics"])
        detail_row["movie"] = movie_summary["movie"]
        detail_row["mask_area_ratio"] = movie_summary["mask_area_ratio"]
        detail_per_movie.append(detail_row)
    detail_agg = aggregate_detail_metrics(detail_per_movie)

    ratios = [m["mask_area_ratio"] for m in per_movie if m["mask_area_ratio"] == m["mask_area_ratio"]]
    row: dict[str, Any] = {
        "approach": RUN_NAME,
        "description": (
            "TAP residual with white top-hat (replaces Gaussian blur at step 3); "
            "production stack_percentile threshold + TrackPy unchanged."
        ),
        "approach_dir": str(approach_dir.resolve()),
        "R_macro": float(aggregate["R_macro"]),
        "P_macro": float(aggregate["P_macro"]),
        "R_micro": float(aggregate["R_micro"]),
        "P_micro": float(aggregate["P_micro"]),
        "F1_micro": _f1_micro(float(aggregate["R_micro"]), float(aggregate["P_micro"])),
        "true_positives": int(aggregate["true_positives"]),
        "false_negatives": int(aggregate["false_negatives"]),
        "false_positives": int(aggregate["false_positives"]),
        "mean_mask_area_ratio": float(np.mean(ratios)) if ratios else float("nan"),
        **detail_agg,
        **shape_overrides,
        "extraction_mode": DEFAULT_EXTRACTION_MODE,
    }
    for movie_summary in aggregate["per_movie"]:
        movie = str(movie_summary["movie"])
        row[f"{movie}_recall"] = float(movie_summary["recall"])
        row[f"{movie}_precision"] = float(movie_summary["precision"])
    return row


def _baseline_row_from_crop_detail(
    crop_detail_root: Path,
    movies: list[str],
) -> dict[str, Any] | None:
    """Aggregate production Gaussian baseline from crop-detail run tree."""
    baseline_root = crop_detail_root / "baseline"
    if not baseline_root.is_dir():
        return None

    summary_json = baseline_root / "baseline_summary.json"
    if not summary_json.is_file():
        return None

    baselines = json.loads(summary_json.read_text(encoding="utf-8"))
    bud_rows = [v["bud_metrics"] for v in baselines.values()]
    aggregate = cross_movie_metrics(bud_rows)
    detail_per_movie = []
    mask_ratios: list[float] = []
    for movie, meta in baselines.items():
        eval_dir = Path(meta["baseline_eval_dir"])
        detail = compute_mask_detail_metrics(
            regions_csv=eval_dir / "annotations" / "regions.csv",
            budding_annotations_csv=eval_dir / "annotations" / "budding_annotations.csv",
        )
        detail["movie"] = movie
        prod_area = int(meta.get("production_mask_area", 0))
        cur_area = _mask_pixel_sum(eval_dir / "budding_regions" / "budding_regions.npy")
        ratio = (cur_area / prod_area) if prod_area else 1.0
        detail["mask_area_ratio"] = ratio
        detail_per_movie.append(detail)
        mask_ratios.append(ratio)
    detail_agg = aggregate_detail_metrics(detail_per_movie)
    row: dict[str, Any] = {
        "approach": "production_gaussian",
        "description": "Production TAP residual + Gaussian blur (crop-detail baseline)",
        "approach_dir": str(baseline_root.resolve()),
        "R_macro": float(aggregate["R_macro"]),
        "P_macro": float(aggregate["P_macro"]),
        "R_micro": float(aggregate["R_micro"]),
        "P_micro": float(aggregate["P_micro"]),
        "F1_micro": _f1_micro(float(aggregate["R_micro"]), float(aggregate["P_micro"])),
        "true_positives": int(aggregate["true_positives"]),
        "false_negatives": int(aggregate["false_negatives"]),
        "false_positives": int(aggregate["false_positives"]),
        "mean_mask_area_ratio": float(np.mean(mask_ratios)) if mask_ratios else 1.0,
        **detail_agg,
        "extraction_mode": "tap_residual_mean_dark",
    }
    for movie_summary in aggregate["per_movie"]:
        movie = str(movie_summary["movie"])
        row[f"{movie}_recall"] = float(movie_summary["recall"])
        row[f"{movie}_precision"] = float(movie_summary["precision"])
    return row


def load_crop_detail_reference(crop_detail_root: Path, movies: list[str]) -> pd.DataFrame:
    """Load prior crop-detail comparison rows plus production baseline."""
    crop_detail_root = Path(crop_detail_root)
    rows: list[dict[str, Any]] = []

    baseline_row = _baseline_row_from_crop_detail(crop_detail_root, movies)
    if baseline_row is not None:
        rows.append(baseline_row)

    comp_path = crop_detail_root / "comparison_summary.csv"
    if comp_path.is_file():
        rows.extend(pd.read_csv(comp_path).to_dict("records"))

    lineage_path = crop_detail_root / "lineage_infer_summary.csv"
    mother_acc: dict[str, float] = {}
    if lineage_path.is_file():
        lineage = pd.read_csv(lineage_path)
        mother_acc = (
            lineage.groupby("run")["mother_acc_all"].mean().astype(float).to_dict()
        )

    df = pd.DataFrame(rows)
    if not df.empty and mother_acc:
        run_key = df["approach"].map(
            lambda a: "baseline" if a == "production_gaussian" else str(a)
        )
        df["mother_acc_mean"] = run_key.map(mother_acc)
    return df


def build_comparison_table(
    *,
    tophat_row: dict[str, Any],
    crop_detail_ref: pd.DataFrame,
    mother_acc_tophat: float | None = None,
) -> pd.DataFrame:
    """Side-by-side table: crop-detail reference + this top-hat run."""
    tophat = dict(tophat_row)
    tophat["approach"] = RUN_NAME
    if mother_acc_tophat is not None and mother_acc_tophat == mother_acc_tophat:
        tophat["mother_acc_mean"] = float(mother_acc_tophat)

    rows = crop_detail_ref.to_dict("records") if not crop_detail_ref.empty else []
    rows.append(tophat)
    df = pd.DataFrame(rows)

    key_cols = [
        "approach",
        "description",
        "R_micro",
        "P_micro",
        "F1_micro",
        "mean_mask_area",
        "mean_mask_area_ratio",
        "detail_score",
        "mother_acc_mean",
        "tiny_mask_fraction",
        "huge_mask_fraction",
    ]
    present = [c for c in key_cols if c in df.columns]
    return df, df[present].sort_values("R_micro", ascending=False)


def run_experiment(
    *,
    config_dir: Path,
    delta_pattern: str,
    movies: list[str],
    experiment_dir: Path,
    out_root: Path,
    crop_detail_root: Path,
    shape_overrides: dict[str, Any],
    max_dist: float,
    max_dt: float,
    run_lineage_infer: bool,
    production_experiment_dir: Path,
    model_bundle_path: Path,
) -> dict[str, Any]:
    out_root = Path(out_root)
    approach_dir = out_root / RUN_NAME
    approach_dir.mkdir(parents=True, exist_ok=True)

    (approach_dir / "shape_overrides.yaml").write_text(
        yaml.safe_dump(shape_overrides, sort_keys=False), encoding="utf-8"
    )

    per_movie: list[dict[str, Any]] = []
    for movie in movies:
        movie_config_path = _movie_config_path(config_dir, delta_pattern, movie, "")
        config = load_pipeline_config(movie_config_path)
        stem = _input_stem(movie_config_path, config)
        features_root = experiment_dir / f"eval_{stem}"
        production_eval_dir = experiment_dir / f"eval_{stem}"
        per_movie.append(
            run_tophat_for_movie(
                movie=movie,
                movie_config_path=movie_config_path,
                features_root=features_root,
                production_eval_dir=production_eval_dir,
                output_eval_dir=approach_dir / f"eval_{stem}",
                shape_overrides=shape_overrides,
                max_dist=max_dist,
                max_dt=max_dt,
            )
        )

    tophat_row = aggregate_tophat_run(
        per_movie,
        approach_dir=approach_dir,
        shape_overrides=shape_overrides,
    )
    (approach_dir / "evaluation_metrics.json").write_text(
        json.dumps(tophat_row, indent=2), encoding="utf-8"
    )
    pd.DataFrame([tophat_row]).to_csv(approach_dir / "evaluation_metrics.csv", index=False)

    mother_acc_tophat: float | None = None
    lineage_rows: list[dict[str, Any]] = []
    if run_lineage_infer:
        infer_config_dir = out_root / "lineage_infer_configs"
        infer_config_dir.mkdir(parents=True, exist_ok=True)
        for movie in movies:
            movie_config_path = _movie_config_path(config_dir, delta_pattern, movie, "")
            lineage_rows.append(
                run_lineage_infer_for_movie(
                    run_name=RUN_NAME,
                    movie=movie,
                    movie_config_path=movie_config_path,
                    crop_run_root=out_root,
                    production_experiment_dir=production_experiment_dir,
                    model_bundle_path=model_bundle_path,
                    infer_config_dir=infer_config_dir,
                    feature_set="thesis_final_13",
                    refresh_frozen=False,
                    skip_visualization=True,
                )
            )
        lineage_df = pd.DataFrame(lineage_rows)
        lineage_df.to_csv(out_root / "lineage_infer_summary.csv", index=False)
        mother_acc_tophat = float(lineage_df["mother_acc_all"].mean())

    crop_ref = load_crop_detail_reference(crop_detail_root, movies)
    full_comparison, summary_comparison = build_comparison_table(
        tophat_row=tophat_row,
        crop_detail_ref=crop_ref,
        mother_acc_tophat=mother_acc_tophat,
    )
    full_comparison.to_csv(out_root / "comparison_vs_crop_detail.csv", index=False)
    summary_comparison.to_csv(out_root / "comparison_summary.csv", index=False)
    (out_root / "comparison_summary.json").write_text(
        json.dumps(full_comparison.to_dict("records"), indent=2), encoding="utf-8"
    )

    manifest = {
        "experiment": "tap_residual_tophat_vs_crop_detail",
        "out_root": str(out_root.resolve()),
        "crop_detail_reference": str(Path(crop_detail_root).resolve()),
        "tophat_evaluation": tophat_row,
        "mother_acc_tophat": mother_acc_tophat,
        "per_movie": per_movie,
        "lineage_infer": lineage_rows,
    }
    (out_root / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    logger.info("Wrote comparison: %s", out_root / "comparison_summary.csv")
    return manifest


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TAP residual top-hat vs crop-detail comparison experiment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--delta-pattern", type=str, default="delta_1")
    parser.add_argument("--movies", nargs="+", default=DEFAULT_MOVIES)
    parser.add_argument(
        "--experiment-dir",
        type=str,
        default="/scratch/$USER/runtime_data/yeast/experiments/delta_1_27206857",
        help="Source of cached features + production Gaussian masks (read-only)",
    )
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument(
        "--crop-detail-run-root",
        type=str,
        default="/scratch/$USER/runtime_data/yeast/crop_detail_threshold/run_29497240",
    )
    parser.add_argument("--tophat-size", type=int, default=DEFAULT_TOPHAT_SIZE)
    parser.add_argument("--max-dist", type=float, default=DEFAULT_MAX_DIST)
    parser.add_argument("--max-dt", type=float, default=DEFAULT_MAX_DT)
    parser.add_argument(
        "--skip-lineage-infer",
        action="store_true",
        help="Skip Steps 6-8 mother-ranker inference",
    )
    parser.add_argument(
        "--production-experiment-dir",
        type=str,
        default=None,
        help="Production eval_mov* root for lineage symlinks (defaults to --experiment-dir)",
    )
    parser.add_argument(
        "--model-bundle-path",
        type=str,
        default="/scratch/$USER/runtime_data/yeast/experiments/delta_1_27206857/pairwise_logreg/model_bundle.joblib",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )

    shape_overrides = dict(DEFAULT_SHAPE_OVERRIDES)
    shape_overrides["tophat_size"] = int(args.tophat_size)

    experiment_dir = Path(expand_path(args.experiment_dir))
    production_dir = Path(
        expand_path(args.production_experiment_dir or args.experiment_dir)
    )

    manifest = run_experiment(
        config_dir=Path(args.config_dir),
        delta_pattern=args.delta_pattern,
        movies=list(args.movies),
        experiment_dir=experiment_dir,
        out_root=Path(expand_path(args.out)),
        crop_detail_root=Path(expand_path(args.crop_detail_run_root)),
        shape_overrides=shape_overrides,
        max_dist=float(args.max_dist),
        max_dt=float(args.max_dt),
        run_lineage_infer=not args.skip_lineage_infer,
        production_experiment_dir=production_dir,
        model_bundle_path=Path(expand_path(args.model_bundle_path)),
    )

    row = manifest["tophat_evaluation"]
    print(
        f"tap_residual_tophat: R_micro={row['R_micro']:.3f} F1_micro={row['F1_micro']:.3f} "
        f"detail_score={row['detail_score']:.3f} mean_mask_area={row['mean_mask_area']:.1f} "
        f"area_ratio={row['mean_mask_area_ratio']:.3f}"
    )
    if manifest.get("mother_acc_tophat") is not None:
        print(f"mother AccAll (mean) = {manifest['mother_acc_tophat']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
