#!/usr/bin/env python3
"""
Leave-one-movie-out (LOMO) train/val for crop-detail mask approaches.

Rebuilds interpretable features per approach, labels with centroid anchors,
then runs inner-tuned LOMO with ``pairwise_logreg`` (default feature set:
``stable_features_v3``).

Includes ``production_reference`` built directly from production ``eval_mov*``
trees (original bud masks) for apples-to-apples comparison.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from pipeline.config import load_pipeline_config
from pipeline.experiments.crop_detail_threshold.build_labelled_candidates import (
    build_labelled_candidates_for_eval_dirs,
    build_labelled_candidates_for_run,
)
from pipeline.experiments.crop_detail_threshold.run_lineage_infer import list_inference_runs
from pipeline.experiments.crop_detail_threshold.setup_lineage_infer import (
    setup_eval_dir_for_lineage_infer,
)
from pipeline.lineages.mother_assignment.models.data import apply_candidate_filter
from pipeline.lineages.mother_assignment.models.evaluate import evaluate_lomo
from pipeline.lineages.mother_assignment.models.feature_policy import (
    NORMALIZED_FEATURE_SET,
    resolve_trained_feature_policy,
    uses_normalized_pairwise_training,
)
from pipeline.lineages.mother_assignment.models.feature_sets import get_feature_set
from mother_assignment.models.feature_normalization import resolve_normalized_allowlist
from pipeline.paths import expand_path

logger = logging.getLogger(__name__)

DEFAULT_MOVIES = ["mov1", "mov2", "mov3", "mov4", "mov5", "mov6"]
DEFAULT_FEATURE_SET = "stable_features_v3"
DEFAULT_NORMALIZED_FEATURE_SET = "thesis_final_13_normalized"
DEFAULT_MODEL = "extra_trees"
PRODUCTION_REFERENCE = "production_reference"


def _movie_config_path(config_dir: Path, delta_pattern: str, movie: str) -> Path:
    path = config_dir / f"pipeline_config_{delta_pattern}_{movie}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Missing movie config: {path}")
    return path


def _movie_stem(config_path: Path) -> str:
    config = load_pipeline_config(config_path)
    return Path(expand_path(config.input_data)).stem.replace(".", "_")


def _production_step8_accuracies(production_experiment_dir: Path, movies: list[str]) -> pd.DataFrame:
    """Load per-movie step8 validation accuracy from production eval trees."""
    rows: list[dict[str, Any]] = []
    for movie in movies:
        stem = movie.replace(".", "_")
        summary_path = (
            production_experiment_dir
            / f"eval_{stem}"
            / "step8_validation"
            / "step8_mother_ranker_validation_summary.json"
        )
        if not summary_path.is_file():
            continue
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "movie": movie,
                "production_step8_top1": float(data.get("validation_accuracy", float("nan"))),
                "n_comparable": int(data.get("mother_n_comparable", 0) or 0),
            }
        )
    return pd.DataFrame(rows)


def _prepare_crop_eval_symlinks(
    *,
    approach: str,
    crop_run_root: Path,
    production_experiment_dir: Path,
    movies: list[str],
    movie_config_paths: dict[str, Path],
) -> None:
    for movie in movies:
        movie_stem = _movie_stem(movie_config_paths[movie])
        eval_dir = crop_run_root / approach / f"eval_{movie_stem}"
        prod_eval = production_experiment_dir / f"eval_{movie_stem}"
        setup_eval_dir_for_lineage_infer(
            eval_dir=eval_dir,
            production_eval_dir=prod_eval,
            refresh_frozen=False,
        )


def _build_labelled_for_approach(
    *,
    approach: str,
    crop_run_root: Path | None,
    production_experiment_dir: Path,
    movies: list[str],
    movie_config_paths: dict[str, Path],
    out_dir: Path,
) -> pd.DataFrame:
    if approach == PRODUCTION_REFERENCE:
        eval_dirs = {
            _movie_stem(movie_config_paths[movie]): production_experiment_dir
            / f"eval_{_movie_stem(movie_config_paths[movie])}"
            for movie in movies
        }
        return build_labelled_candidates_for_eval_dirs(
            eval_dirs_by_stem=eval_dirs,
            movies=movies,
            movie_config_paths=movie_config_paths,
            out_dir=out_dir,
        )

    if crop_run_root is None:
        raise ValueError(f"crop_run_root required for approach {approach}")
    _prepare_crop_eval_symlinks(
        approach=approach,
        crop_run_root=crop_run_root,
        production_experiment_dir=production_experiment_dir,
        movies=movies,
        movie_config_paths=movie_config_paths,
    )
    return build_labelled_candidates_for_run(
        run_name=approach,
        crop_run_root=crop_run_root,
        movies=movies,
        movie_config_paths=movie_config_paths,
        out_dir=out_dir,
    )


def run_lomo_for_approach(
    *,
    approach: str,
    crop_run_root: Path | None,
    production_experiment_dir: Path,
    movies: list[str],
    movie_config_paths: dict[str, Path],
    out_dir: Path,
    feature_set: str,
    normalized_feature_set: str,
    model_name: str,
    seed: int,
    max_iter: int,
    tune_c: bool,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("[%s] Building labelled features", approach)
    labelled = _build_labelled_for_approach(
        approach=approach,
        crop_run_root=crop_run_root,
        production_experiment_dir=production_experiment_dir,
        movies=movies,
        movie_config_paths=movie_config_paths,
        out_dir=out_dir / "features",
    )
    filtered = apply_candidate_filter(labelled, "none")
    _, normalized_policy = resolve_trained_feature_policy(
        feature_set,
        normalized_feature_set=normalized_feature_set,
    )
    use_normalized_pairwise = uses_normalized_pairwise_training(feature_set, model_name)
    stored_feature_set = normalized_policy if use_normalized_pairwise else feature_set

    logger.info("[%s] LOMO %s (%s)", approach, model_name, stored_feature_set)
    if use_normalized_pairwise:
        from pipeline.experiments.crop_detail_threshold.normalized_pairwise_ranker import (
            evaluate_normalized_pairwise_lomo,
        )

        assert normalized_policy is not None
        pred_all, summary, coef_all = evaluate_normalized_pairwise_lomo(
            filtered,
            normalized_feature_set=normalized_policy,
            seed=seed,
            max_iter=max_iter,
            tune_c=tune_c,
        )
        feature_cols = list(
            resolve_normalized_allowlist(normalized_policy, filtered)
            or get_feature_set(feature_set, filtered.columns)
        )
    else:
        feature_cols = get_feature_set(feature_set, filtered.columns)
        pred_all, summary, coef_all = evaluate_lomo(
            filtered,
            feature_cols,
            model_name=model_name,
            feature_set=stored_feature_set,
            candidate_filter="none",
            seed=seed,
            max_iter=max_iter,
            tune_c=tune_c,
        )

    pred_path = out_dir / "lomo_predictions.csv"
    summary_path = out_dir / "lomo_summary.csv"
    coef_path = out_dir / "lomo_coefficients.csv"
    pred_all.to_csv(pred_path, index=False)
    summary.to_csv(summary_path, index=False)
    coef_all.to_csv(coef_path, index=False)

    overall = summary.loc[summary["test_movie"] == "ALL"]
    macro_top1 = float(overall["top1_accuracy"].iloc[0]) if not overall.empty else float("nan")
    fold = summary.loc[summary["test_movie"] != "ALL"].copy()
    fold_top1 = fold.set_index("test_movie")["top1_accuracy"].to_dict() if not fold.empty else {}

    row: dict[str, Any] = {
        "approach": approach,
        "feature_set": stored_feature_set,
        "model_name": model_name,
        "lomo_macro_top1": macro_top1,
        "n_labelled_events": int(
            filtered.loc[filtered["event_has_manual"] == 1]
            .groupby(["movie", "event_id"])
            .ngroups
        ),
        "n_features": len(feature_cols),
        "fold_top1_by_movie": fold_top1,
        "predictions_path": str(pred_path.resolve()),
        "summary_path": str(summary_path.resolve()),
    }
    (out_dir / "lomo_result.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    logger.info("[%s] LOMO macro top-1 = %.3f", approach, macro_top1)
    return row


def run_all(
    *,
    crop_run_root: Path | None,
    production_experiment_dir: Path,
    config_dir: Path,
    delta_pattern: str,
    movies: list[str],
    approaches: list[str] | None,
    include_production_reference: bool,
    out_root: Path,
    feature_set: str,
    normalized_feature_set: str,
    model_name: str,
    seed: int,
    max_iter: int,
    tune_c: bool,
) -> list[dict[str, Any]]:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    movie_config_paths = {
        movie: _movie_config_path(config_dir, delta_pattern, movie) for movie in movies
    }

    approach_list: list[str] = []
    if include_production_reference:
        approach_list.append(PRODUCTION_REFERENCE)
    if crop_run_root is not None:
        crop_approaches = approaches or list_inference_runs(include_baseline=True)
        approach_list.extend(crop_approaches)

    meta = {
        "split_mode": "lomo",
        "feature_set": feature_set,
        "normalized_feature_set": normalized_feature_set,
        "model_name": model_name,
        "seed": seed,
        "tune_c": tune_c,
        "movies": movies,
        "approaches": approach_list,
        "crop_run_root": str(crop_run_root) if crop_run_root else None,
        "production_experiment_dir": str(production_experiment_dir),
    }
    (out_root / "lomo_config.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")

    rows: list[dict[str, Any]] = []
    for approach in approach_list:
        if approach != PRODUCTION_REFERENCE:
            run_dir = Path(crop_run_root) / approach if crop_run_root else None
            if run_dir is None or not run_dir.is_dir():
                logger.warning("Skipping missing approach dir: %s", run_dir)
                continue
        rows.append(
            run_lomo_for_approach(
                approach=approach,
                crop_run_root=crop_run_root,
                production_experiment_dir=production_experiment_dir,
                movies=movies,
                movie_config_paths=movie_config_paths,
                out_dir=out_root / approach,
                feature_set=feature_set,
                normalized_feature_set=normalized_feature_set,
                model_name=model_name,
                seed=seed,
                max_iter=max_iter,
                tune_c=tune_c,
            )
        )

    flat = []
    for r in rows:
        base = {
            "approach": r["approach"],
            "feature_set": r["feature_set"],
            "model_name": r["model_name"],
            "lomo_macro_top1": r["lomo_macro_top1"],
            "n_labelled_events": r["n_labelled_events"],
            "n_features": r["n_features"],
        }
        for movie, acc in r.get("fold_top1_by_movie", {}).items():
            base[f"fold_{movie}"] = acc
        flat.append(base)

    comparison = pd.DataFrame(flat).sort_values("lomo_macro_top1", ascending=False)
    comparison_path = out_root / "lomo_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    (out_root / "lomo_comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    prod_step8 = _production_step8_accuracies(production_experiment_dir, movies)
    if not prod_step8.empty:
        prod_step8.to_csv(out_root / "production_step8_reference.csv", index=False)

    diagnosis = {
        "note": (
            "LOMO macro top-1 retrains pairwise_logreg on stable_features_v3 per held-out movie. "
            "Production step8 uses the frozen production bundle (thesis_final_13) on mother-anchored "
            "events per movie — different feature set, labelling scope, and evaluation protocol."
        ),
        "production_step8_mean": float(prod_step8["production_step8_top1"].mean())
        if not prod_step8.empty
        else None,
        "lomo_results": {r["approach"]: r["lomo_macro_top1"] for r in rows},
    }
    (out_root / "diagnosis.json").write_text(json.dumps(diagnosis, indent=2), encoding="utf-8")
    logger.info("Wrote %s", comparison_path)
    return rows


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LOMO train/val for crop-detail approaches with stable_features_v3",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--crop-run-root", type=str, default=None)
    parser.add_argument(
        "--production-experiment-dir",
        type=str,
        default="/scratch/$USER/runtime_data/yeast/experiments/delta_1_27206857",
    )
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--delta-pattern", type=str, default="delta_1")
    parser.add_argument("--movies", nargs="+", default=DEFAULT_MOVIES)
    parser.add_argument("--approaches", nargs="+", default=None)
    parser.add_argument(
        "--no-production-reference",
        action="store_true",
        help="Skip LOMO on original production eval_mov* trees",
    )
    parser.add_argument("--feature-set", type=str, default=DEFAULT_FEATURE_SET)
    parser.add_argument(
        "--normalized-feature-set",
        type=str,
        default=DEFAULT_NORMALIZED_FEATURE_SET,
        help="Train-fold normalization policy when --feature-set is thesis_final_13",
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-iter", type=int, default=100_000)
    parser.add_argument("--no-tune-c", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )
    crop_root = Path(expand_path(args.crop_run_root)) if args.crop_run_root else None
    if crop_root is None and args.no_production_reference:
        raise SystemExit("Need --crop-run-root and/or production reference")

    rows = run_all(
        crop_run_root=crop_root,
        production_experiment_dir=Path(expand_path(args.production_experiment_dir)),
        config_dir=Path(args.config_dir),
        delta_pattern=args.delta_pattern,
        movies=list(args.movies),
        approaches=args.approaches,
        include_production_reference=not args.no_production_reference,
        out_root=Path(expand_path(args.out)),
        feature_set=args.feature_set,
        normalized_feature_set=args.normalized_feature_set,
        model_name=args.model,
        seed=args.seed,
        max_iter=args.max_iter,
        tune_c=not args.no_tune_c,
    )
    for row in rows:
        print(f"{row['approach']}: LOMO macro top-1 = {row['lomo_macro_top1']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
