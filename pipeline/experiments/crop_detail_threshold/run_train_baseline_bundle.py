#!/usr/bin/env python3
"""
Build labelled thesis_final_13 candidates from crop-detail baseline buds and train
a full-data pairwise_logreg model bundle (all labelled events, mov1-6).

Runs LOMO sanity check + final bundle training via ``mother_assignment.models.train``.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

import yaml

from pipeline.experiments.crop_detail_threshold.run_lomo import (
    DEFAULT_MODEL,
    DEFAULT_MOVIES,
    _build_labelled_for_approach,
    _movie_config_path,
)

DEFAULT_FEATURE_SET = "thesis_final_13"
DEFAULT_NORMALIZED_FEATURE_SET = "thesis_final_13_normalized"
from pipeline.paths import expand_path

logger = logging.getLogger(__name__)

DEFAULT_APPROACH = "baseline"


def run_baseline_bundle(
    *,
    crop_run_root: Path,
    production_experiment_dir: Path,
    out_root: Path,
    config_dir: Path,
    delta_pattern: str,
    movies: list[str],
    approach: str,
    feature_set: str,
    normalized_feature_set: str,
    model_name: str,
    seed: int,
    max_iter: int,
    no_tune_c: bool,
) -> Path:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    movie_config_paths = {
        movie: _movie_config_path(config_dir, delta_pattern, movie) for movie in movies
    }

    meta = {
        "approach": approach,
        "feature_set": feature_set,
        "normalized_feature_set": normalized_feature_set,
        "model_name": model_name,
        "seed": seed,
        "movies": movies,
        "crop_run_root": str(crop_run_root),
        "production_experiment_dir": str(production_experiment_dir),
    }
    (out_root / "bundle_config.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")

    features_dir = out_root / "features"
    logger.info("[%s] Building labelled candidate features", approach)
    labelled = _build_labelled_for_approach(
        approach=approach,
        crop_run_root=crop_run_root,
        production_experiment_dir=production_experiment_dir,
        movies=movies,
        movie_config_paths=movie_config_paths,
        out_dir=features_dir,
    )
    candidates_path = features_dir / "candidates_labelled.csv"
    if not candidates_path.is_file():
        raise FileNotFoundError(f"Expected labelled candidates at {candidates_path}")

    n_events = int(
        labelled.loc[labelled["event_has_manual"] == 1].groupby(["movie", "event_id"]).ngroups
    )
    logger.info(
        "[%s] Labelled table: %d rows, %d events -> training %s bundle",
        approach,
        len(labelled),
        n_events,
        model_name,
    )

    train_out = out_root / "pairwise_logreg"
    train_out.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "mother_assignment.models.train",
        "--candidates",
        str(candidates_path),
        "--model",
        model_name,
        "--feature-set",
        feature_set,
        "--normalized-feature-set",
        normalized_feature_set,
        "--candidate-filter",
        "none",
        "--out",
        str(train_out),
        "--seed",
        str(seed),
        "--max-iter",
        str(max_iter),
    ]
    if no_tune_c:
        cmd.append("--no-tune-c")

    logger.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)

    bundle_path = train_out / "model_bundle.joblib"
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Training did not produce bundle: {bundle_path}")
    logger.info("Wrote bundle: %s", bundle_path)
    return bundle_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train full-data pairwise_logreg bundle from crop-detail baseline buds",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--crop-run-root", type=str, required=True)
    parser.add_argument(
        "--production-experiment-dir",
        type=str,
        default="/scratch/$USER/runtime_data/yeast/experiments/delta_1_27206857",
    )
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--delta-pattern", type=str, default="delta_1")
    parser.add_argument("--movies", nargs="+", default=DEFAULT_MOVIES)
    parser.add_argument("--approach", type=str, default=DEFAULT_APPROACH)
    parser.add_argument("--feature-set", type=str, default=DEFAULT_FEATURE_SET)
    parser.add_argument(
        "--normalized-feature-set",
        type=str,
        default=DEFAULT_NORMALIZED_FEATURE_SET,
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

    if args.feature_set != DEFAULT_FEATURE_SET:
        logger.warning("Expected %s feature set; got %s", DEFAULT_FEATURE_SET, args.feature_set)

    bundle_path = run_baseline_bundle(
        crop_run_root=Path(expand_path(args.crop_run_root)),
        production_experiment_dir=Path(expand_path(args.production_experiment_dir)),
        out_root=Path(expand_path(args.out)),
        config_dir=Path(args.config_dir),
        delta_pattern=args.delta_pattern,
        movies=list(args.movies),
        approach=args.approach,
        feature_set=args.feature_set,
        normalized_feature_set=args.normalized_feature_set,
        model_name=args.model,
        seed=args.seed,
        max_iter=args.max_iter,
        no_tune_c=args.no_tune_c,
    )
    print(f"Model bundle: {bundle_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
