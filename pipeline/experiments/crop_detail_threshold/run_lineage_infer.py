#!/usr/bin/env python3
"""
Run Steps 6-8 (mother ranker inference) on crop-detail threshold experiment runs.

For each run (baseline + detail approaches) and movie:
  1. Attach frozen production segmentation + validation tracks
  2. Rebuild thesis_final_13 candidate features from trial bud masks/tracks
  3. Score with the pretrained pairwise_logreg bundle (Steps 6-8)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from pipeline.config import load_pipeline_config, load_yaml_config
from pipeline.experiments.crop_detail_threshold.approaches import list_approaches
from pipeline.experiments.crop_detail_threshold.setup_lineage_infer import (
    setup_eval_dir_for_lineage_infer,
)
from pipeline.paths import expand_path
from pipeline.step0_preprocess_segmentation_movie import resolve_segmentation_image_movie

logger = logging.getLogger(__name__)

DEFAULT_MOVIES = ["mov1", "mov2", "mov3", "mov4", "mov5", "mov6"]
DEFAULT_FEATURE_SET = "thesis_final_13"
DEFAULT_MODEL_TYPE = "extra_trees"
BASELINE_RUN = "baseline"


def _exp_candidate_overrides_from_lineage(
    overrides: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Map lineage YAML keys to interpretable_v2 candidate_generation keys."""
    if not overrides:
        return None
    out: dict[str, Any] = {}
    if "candidate_generation_mode" in overrides:
        out["mode"] = overrides["candidate_generation_mode"]
    if "max_final_candidates" in overrides:
        out["max_candidates"] = overrides["max_final_candidates"]
    for key in (
        "mother_candidate_band_scale_from_bud_equivalent_radius",
        "mother_candidate_band_width_radii",
        "mother_candidate_band_dilation_iters",
        "mother_candidate_band_dilation_cap_iters",
        "min_age_frames",
        "mother_birth_frames",
        "candidate_frame_pad",
        "bud_motion_future_frames",
    ):
        if key in overrides:
            out[key] = overrides[key]
    return out or None


def list_inference_runs(*, include_baseline: bool = True) -> list[str]:
    runs = list_approaches()
    if include_baseline:
        return [BASELINE_RUN, *runs]
    return runs


def _movie_config_path(config_dir: Path, delta_pattern: str, movie: str) -> Path:
    path = config_dir / f"pipeline_config_{delta_pattern}_{movie}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Missing movie config: {path}")
    return path


def _input_stem(config) -> str:
    if not config.input_data:
        raise ValueError("input_data missing in movie config")
    return Path(expand_path(config.input_data)).stem.replace(".", "_")


def _write_infer_config(
    *,
    base_config_path: Path,
    experiment_dir: Path,
    model_bundle_path: Path,
    feature_set: str,
    out_path: Path,
    candidate_generation_overrides: dict[str, Any] | None = None,
) -> Path:
    cfg = dict(load_yaml_config(base_config_path))
    cfg["mode"] = "inference"
    lineage = dict(cfg.get("lineage") or {})
    lineage["mother_model_type"] = DEFAULT_MODEL_TYPE
    lineage["feature_set"] = feature_set
    lineage["model_bundle_path"] = str(Path(model_bundle_path).resolve())
    lineage["pretrained_bundles_dir"] = None
    if candidate_generation_overrides:
        for key, value in candidate_generation_overrides.items():
            lineage[key] = value
    cfg["lineage"] = lineage
    tarrow = dict(cfg.get("tarrow") or {})
    tarrow["experiment_dir"] = str(Path(experiment_dir).resolve())
    cfg["tarrow"] = tarrow
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_path


def _preflight_feature_table(
    *,
    infer_config_path: Path,
    eval_dir: Path,
    movie_stem: str,
    candidate_generation_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rebuild interpretable candidate features (thesis_final_13 family) before Step 6."""
    from pipeline.lineages.mother_assignment.features import interpretable_v2 as iv2

    cfg = load_pipeline_config(infer_config_path)
    lineage_dir = eval_dir / "lineages"
    lineage_dir.mkdir(parents=True, exist_ok=True)

    def _expand(p: str | Path) -> str:
        return str(Path(os.path.expandvars(os.path.expanduser(str(p)))))

    image_movie = _expand(
        resolve_segmentation_image_movie(
            cfg,
            experiment_dir=cfg.tarrow.experiment_dir,
        )
    )
    movie_cfg = {
        "bud_regions_csv": _expand(eval_dir / "annotations" / "regions.csv"),
        "bud_masks_npz": _expand(eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"),
        "cell_regions_csv": _expand(eval_dir / "segmentation" / "regions.csv"),
        "cell_masks_npz": _expand(eval_dir / "segmentation" / "cell_detection_masks.npz"),
        "image_movie_tif": image_movie,
    }
    exp_cfg = {
        "seed": cfg.seed,
        "manual_event_col": "event_id",
        "manual_mother_col": "manual_mother_cell_id",
        "manual_duplicate_keep": "last",
        "image_channel_index": int(cfg.lineage.mother_image_channel_index),
        "raw_movies": {movie_stem: movie_cfg},
        "candidate_generation": {
            "mode": str(cfg.lineage.candidate_generation_mode),
            "max_candidates": int(cfg.lineage.max_final_candidates),
            "min_age_frames": int(cfg.lineage.min_mother_cell_age_frames),
            "mother_birth_frames": int(cfg.lineage.mother_birth_frames),
            "candidate_frame_pad": int(cfg.lineage.candidate_frame_pad),
            "mother_candidate_band_dilation_iters": int(cfg.lineage.mother_candidate_band_dilation_iters),
            "mother_candidate_band_scale_from_bud_equivalent_radius": bool(
                cfg.lineage.mother_candidate_band_scale_from_bud_equivalent_radius
            ),
            "mother_candidate_band_width_radii": float(
                getattr(cfg.lineage, "mother_candidate_band_width_radii", 1.0)
            ),
            "mother_candidate_band_dilation_cap_iters": int(
                cfg.lineage.mother_candidate_band_dilation_cap_iters
            ),
            "bud_motion_future_frames": int(cfg.lineage.bud_motion_future_frames),
        },
        "feature_build": {"drop_missing_manual_candidates": False, "verbose_candidate_recall": True},
        "interpretable_features": {"force_include_manual_mother": False},
    }
    if candidate_generation_overrides:
        exp_cfg["candidate_generation"].update(candidate_generation_overrides)
    features_df = iv2.build_feature_tables_from_config(exp_cfg, movies=[movie_stem])
    features_path = lineage_dir / "interpretable_candidates_unlabelled.csv"
    features_df.to_csv(features_path, index=False)
    step6_cache = lineage_dir / "run_config.yaml"
    if step6_cache.exists():
        step6_cache.unlink()
    summary = {
        "movie": movie_stem,
        "n_rows": int(len(features_df)),
        "n_feature_columns": int(len(features_df.columns)),
        "features_csv": str(features_path),
    }
    (lineage_dir / "candidate_generation_preflight_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _read_step8_mother_summary(eval_dir: Path) -> dict[str, Any]:
    for name in ("step8_validation", "step8_mother_ranker_validation"):
        path = eval_dir / name / "step8_mother_ranker_validation_summary.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _read_step8_scored_accuracy(eval_dir: Path) -> float:
    for name in ("step8_validation", "step8_mother_ranker_validation"):
        scored = eval_dir / name / "validation_predictions_scored.csv"
        if not scored.is_file():
            continue
        df = pd.read_csv(scored)
        if "is_correct" not in df.columns:
            continue
        labeled = df[pd.to_numeric(df.get("manual_mother_cell_id"), errors="coerce").notna()]
        if labeled.empty:
            return float("nan")
        return float(labeled["is_correct"].mean())
    return float("nan")


def run_lineage_infer_for_movie(
    *,
    run_name: str,
    movie: str,
    movie_config_path: Path,
    crop_run_root: Path,
    production_experiment_dir: Path,
    model_bundle_path: Path,
    infer_config_dir: Path,
    feature_set: str,
    refresh_frozen: bool,
    skip_visualization: bool = True,
    candidate_generation_overrides: dict[str, Any] | None = None,
    force_rerun: bool = False,
    skip_setup: bool = False,
) -> dict[str, Any]:
    """Setup one eval dir and run Steps 6-8 with the pretrained bundle."""
    config = load_pipeline_config(movie_config_path)
    movie_stem = _input_stem(config)
    experiment_dir = crop_run_root / run_name
    eval_dir = experiment_dir / f"eval_{movie_stem}"
    production_eval_dir = production_experiment_dir / f"eval_{movie_stem}"

    if skip_setup:
        setup_summary = {"eval_dir": str(eval_dir.resolve()), "skipped_setup": True}
    else:
        setup_summary = setup_eval_dir_for_lineage_infer(
            eval_dir=eval_dir,
            production_eval_dir=production_eval_dir,
            refresh_frozen=refresh_frozen,
        )
    infer_config_path = infer_config_dir / f"{run_name}_{movie_stem}.infer.yaml"
    _write_infer_config(
        base_config_path=movie_config_path,
        experiment_dir=experiment_dir,
        model_bundle_path=model_bundle_path,
        feature_set=feature_set,
        out_path=infer_config_path,
        candidate_generation_overrides=candidate_generation_overrides,
    )

    if force_rerun:
        for stale in (
            eval_dir / "lineage_infer_summary.json",
            eval_dir / "lineages" / "run_config.yaml",
        ):
            if stale.is_file():
                stale.unlink()
        step8_dir = eval_dir / "step8_validation"
        if step8_dir.is_symlink():
            step8_dir.unlink()
        elif step8_dir.is_dir():
            shutil.rmtree(step8_dir)

    logger.info("[%s/%s] Preflight thesis_final_13 features", run_name, movie)
    feature_summary = _preflight_feature_table(
        infer_config_path=infer_config_path,
        eval_dir=eval_dir,
        movie_stem=movie_stem,
        candidate_generation_overrides=_exp_candidate_overrides_from_lineage(
            candidate_generation_overrides
        ),
    )

    logger.info("[%s/%s] Steps 6-8 (bundle inference)", run_name, movie)
    cmd = [
        sys.executable,
        "-m",
        "pipeline.main_lineage_assignment",
        "--config",
        str(infer_config_path),
        "--experiment-dir",
        str(experiment_dir),
    ]
    if skip_visualization:
        cmd.append("--skip-visualization")
    subprocess.run(cmd, check=True)

    mother_summary = _read_step8_mother_summary(eval_dir)
    acc_all = _read_step8_scored_accuracy(eval_dir)
    row = {
        "run": run_name,
        "movie": movie,
        "movie_stem": movie_stem,
        "eval_dir": str(eval_dir.resolve()),
        "experiment_dir": str(experiment_dir.resolve()),
        "feature_set": feature_set,
        "model_bundle_path": str(Path(model_bundle_path).resolve()),
        "candidate_generation_overrides": candidate_generation_overrides or {},
        "n_candidate_rows": feature_summary["n_rows"],
        "mother_acc_all": acc_all,
        "mother_validation_accuracy": mother_summary.get("validation_accuracy"),
        "mother_n_labeled": mother_summary.get("n_labeled_events_all"),
        "mother_n_comparable": mother_summary.get("n_comparable_events"),
        "candidate_recall_anchor_shortlist": mother_summary.get("candidate_recall_anchor_shortlist"),
        "candidate_recall_ranker_evaluable": mother_summary.get("candidate_recall_ranker_evaluable"),
        "accuracy_ranker_evaluable_events": mother_summary.get("accuracy_ranker_evaluable_events"),
        "bud_recall": mother_summary.get("bud_recall", mother_summary.get("recall")),
        "bud_precision": mother_summary.get("bud_precision", mother_summary.get("precision")),
        "setup": setup_summary,
    }
    (eval_dir / "lineage_infer_summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    logger.info(
        "[%s/%s] mother AccAll=%.3f bud R=%s",
        run_name,
        movie,
        acc_all if acc_all == acc_all else float("nan"),
        row.get("bud_recall"),
    )
    return row


def _load_existing_summary_row(eval_dir: Path) -> dict[str, Any] | None:
    path = eval_dir / "lineage_infer_summary.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _collect_existing_summaries(crop_run_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for summary_path in sorted(crop_run_root.glob("*/eval_*/lineage_infer_summary.json")):
        rows.append(json.loads(summary_path.read_text(encoding="utf-8")))
    return rows


def run_all_lineage_infer(
    *,
    crop_run_root: Path,
    production_experiment_dir: Path,
    model_bundle_path: Path,
    config_dir: Path,
    delta_pattern: str,
    movies: list[str],
    runs: list[str] | None = None,
    feature_set: str = DEFAULT_FEATURE_SET,
    refresh_frozen: bool = True,
    skip_completed: bool = True,
    skip_visualization: bool = True,
) -> list[dict[str, Any]]:
    """Run lineage inference for every crop-detail run × movie."""
    crop_run_root = Path(crop_run_root)
    infer_config_dir = crop_run_root / "lineage_infer_configs"
    infer_config_dir.mkdir(parents=True, exist_ok=True)

    run_list = runs or list_inference_runs()
    rows: list[dict[str, Any]] = []
    for run_name in run_list:
        run_dir = crop_run_root / run_name
        if not run_dir.is_dir():
            logger.warning("Skipping missing run dir: %s", run_dir)
            continue
        for movie in movies:
            movie_config_path = _movie_config_path(config_dir, delta_pattern, movie)
            config = load_pipeline_config(movie_config_path)
            movie_stem = _input_stem(config)
            eval_dir = run_dir / f"eval_{movie_stem}"
            if skip_completed:
                existing = _load_existing_summary_row(eval_dir)
                if existing is not None:
                    logger.info("[%s/%s] Skipping completed inference", run_name, movie)
                    rows.append(existing)
                    continue
            rows.append(
                run_lineage_infer_for_movie(
                    run_name=run_name,
                    movie=movie,
                    movie_config_path=movie_config_path,
                    crop_run_root=crop_run_root,
                    production_experiment_dir=production_experiment_dir,
                    model_bundle_path=model_bundle_path,
                    infer_config_dir=infer_config_dir,
                    feature_set=feature_set,
                    refresh_frozen=refresh_frozen,
                    skip_visualization=skip_visualization,
                )
            )

    if skip_completed:
        existing_keys = {(r["run"], r["movie"]) for r in rows}
        for prior in _collect_existing_summaries(crop_run_root):
            key = (prior["run"], prior["movie"])
            if key not in existing_keys:
                rows.append(prior)
                existing_keys.add(key)

    summary_path = crop_run_root / "lineage_infer_summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    (crop_run_root / "lineage_infer_summary.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    logger.info("Wrote %s", summary_path)
    return rows


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mother ranker inference on crop-detail threshold experiment runs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--crop-run-root",
        type=str,
        required=True,
        help="Crop detail experiment root (contains baseline/ and approach subdirs)",
    )
    parser.add_argument(
        "--production-experiment-dir",
        type=str,
        default="/scratch/$USER/runtime_data/yeast/experiments/delta_1_27206857",
    )
    parser.add_argument(
        "--model-bundle",
        type=str,
        default=None,
        help="Pretrained model bundle (default: <production>/extra_trees/model_bundle.joblib)",
    )
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--delta-pattern", type=str, default="delta_1")
    parser.add_argument("--movies", nargs="+", default=DEFAULT_MOVIES)
    parser.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help=f"Subset of runs (default: baseline + {list_approaches()})",
    )
    parser.add_argument("--feature-set", type=str, default=DEFAULT_FEATURE_SET)
    parser.add_argument(
        "--refresh-frozen",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Re-link production segmentation/validation before inference",
    )
    parser.add_argument(
        "--skip-completed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip run/movie pairs that already have lineage_infer_summary.json",
    )
    parser.add_argument(
        "--skip-visualization",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip Step 7 lineage overlay TIFFs (saves scratch space)",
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

    production_dir = Path(expand_path(args.production_experiment_dir))
    bundle = (
        Path(expand_path(args.model_bundle))
        if args.model_bundle
        else production_dir / "extra_trees" / "model_bundle.joblib"
    )
    if not bundle.is_file():
        raise FileNotFoundError(f"Model bundle not found: {bundle}")

    rows = run_all_lineage_infer(
        crop_run_root=Path(expand_path(args.crop_run_root)),
        production_experiment_dir=production_dir,
        model_bundle_path=bundle,
        config_dir=Path(args.config_dir),
        delta_pattern=args.delta_pattern,
        movies=list(args.movies),
        runs=args.runs,
        feature_set=args.feature_set,
        refresh_frozen=bool(args.refresh_frozen),
        skip_completed=bool(args.skip_completed),
        skip_visualization=bool(args.skip_visualization),
    )
    for row in rows:
        acc = row.get("mother_acc_all", float("nan"))
        acc_txt = f"{acc:.3f}" if acc == acc else "nan"
        print(f"{row['run']}/{row['movie']}: mother AccAll={acc_txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
