#!/usr/bin/env python3
"""
Train pairwise_logreg (thesis_final_13) on fractional event subsets for all crop-detail approaches.

Uses a fixed stratified test holdout (default 50% of labelled events). For each requested
train fraction (e.g. 25%, 50% of all events), trains on that many events drawn from the
non-test pool and evaluates on the shared held-out test set.

Same (movie, event_id) splits are shared across all approaches (defined from baseline).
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
from sklearn.model_selection import train_test_split

from pipeline.experiments.crop_detail_threshold.build_labelled_candidates import (
    build_labelled_candidates_for_run,
)
from pipeline.experiments.crop_detail_threshold.run_lineage_infer import list_inference_runs
from pipeline.experiments.crop_detail_threshold.run_train_validate import (
    DEFAULT_C,
    DEFAULT_FEATURE_SET,
    DEFAULT_MODEL,
    DEFAULT_MOVIES,
    _movie_config_path,
    labelled_events,
    train_and_evaluate_approach,
)
from pipeline.experiments.crop_detail_threshold.setup_lineage_infer import (
    setup_eval_dir_for_lineage_infer,
)
from pipeline.config import load_pipeline_config
from pipeline.paths import expand_path

logger = logging.getLogger(__name__)

DEFAULT_TEST_FRACTION = 0.50
DEFAULT_TRAIN_FRACTIONS = (0.25, 0.50)


def assign_fixed_test_split(
    events: pd.DataFrame,
    *,
    test_fraction: float,
    seed: int,
) -> pd.DataFrame:
    """Stratified train-pool / test split over labelled events."""
    events = labelled_events(events)
    if events.empty:
        raise ValueError("No labelled events available for splitting")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")

    train_pool, test = train_test_split(
        events,
        test_size=test_fraction,
        random_state=seed,
        stratify=events["movie"],
    )
    parts = [
        train_pool.assign(split="train_pool"),
        test.assign(split="test"),
    ]
    return pd.concat(parts, ignore_index=True).sort_values(["movie", "event_id"]).reset_index(drop=True)


def subset_train_from_pool(
    base_split: pd.DataFrame,
    *,
    train_fraction_of_total: float,
    test_fraction: float,
    seed: int,
) -> pd.DataFrame:
    """Build train/test split with fixed test holdout and fractional train subset."""
    if not 0.0 < train_fraction_of_total <= (1.0 - test_fraction + 1e-9):
        raise ValueError(
            f"train_fraction_of_total={train_fraction_of_total} incompatible with "
            f"test_fraction={test_fraction}"
        )

    train_pool = base_split.loc[base_split["split"] == "train_pool", ["movie", "event_id"]]
    test = base_split.loc[base_split["split"] == "test", ["movie", "event_id"]]
    if train_pool.empty or test.empty:
        raise ValueError("Base split must contain non-empty train_pool and test partitions")

    pool_fraction = 1.0 - test_fraction
    relative_train = train_fraction_of_total / pool_fraction
    if relative_train >= 1.0 - 1e-9:
        train = train_pool.copy()
    else:
        train, _ = train_test_split(
            train_pool,
            train_size=relative_train,
            random_state=seed,
            stratify=train_pool["movie"],
        )

    parts = [
        train.assign(split="train"),
        test.assign(split="test"),
    ]
    return pd.concat(parts, ignore_index=True).sort_values(["movie", "event_id"]).reset_index(drop=True)


def _prepare_reference_labelled(
    *,
    crop_run_root: Path,
    production_experiment_dir: Path,
    movies: list[str],
    movie_config_paths: dict[str, Path],
    split_reference_approach: str,
    out_dir: Path,
) -> pd.DataFrame:
    for movie in movies:
        config = load_pipeline_config(movie_config_paths[movie])
        movie_stem = Path(expand_path(config.input_data)).stem.replace(".", "_")
        eval_dir = crop_run_root / split_reference_approach / f"eval_{movie_stem}"
        prod_eval = production_experiment_dir / f"eval_{movie_stem}"
        setup_eval_dir_for_lineage_infer(
            eval_dir=eval_dir,
            production_eval_dir=prod_eval,
            refresh_frozen=False,
        )
    return build_labelled_candidates_for_run(
        run_name=split_reference_approach,
        crop_run_root=crop_run_root,
        movies=movies,
        movie_config_paths=movie_config_paths,
        out_dir=out_dir,
    )


def run_fraction_sweep(
    *,
    crop_run_root: Path,
    production_experiment_dir: Path,
    config_dir: Path,
    delta_pattern: str,
    movies: list[str],
    train_fractions: list[float],
    test_fraction: float,
    approaches: list[str] | None,
    out_root: Path,
    feature_set: str,
    model_name: str,
    C: float,
    seed: int,
    max_iter: int,
    split_reference_approach: str = "baseline",
) -> list[dict[str, Any]]:
    crop_run_root = Path(crop_run_root)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    movie_config_paths = {
        movie: _movie_config_path(config_dir, delta_pattern, movie) for movie in movies
    }
    approach_list = approaches or list_inference_runs(include_baseline=True)

    meta = {
        "experiment": "train_fraction_sweep",
        "train_fractions": train_fractions,
        "test_fraction": test_fraction,
        "split_reference_approach": split_reference_approach,
        "feature_set": feature_set,
        "model_name": model_name,
        "C": C,
        "seed": seed,
        "approaches": approach_list,
    }
    (out_root / "fraction_config.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")

    base_split_path = out_root / "shared_test_holdout.csv"
    if base_split_path.is_file():
        base_split = pd.read_csv(base_split_path)
    else:
        logger.info("Building shared test holdout from reference approach %s", split_reference_approach)
        ref_labelled = _prepare_reference_labelled(
            crop_run_root=crop_run_root,
            production_experiment_dir=production_experiment_dir,
            movies=movies,
            movie_config_paths=movie_config_paths,
            split_reference_approach=split_reference_approach,
            out_dir=out_root / "_split_reference" / split_reference_approach / "features",
        )
        base_split = assign_fixed_test_split(
            labelled_events(ref_labelled),
            test_fraction=test_fraction,
            seed=seed,
        )
        base_split.to_csv(base_split_path, index=False)

    n_pool = int((base_split["split"] == "train_pool").sum())
    n_test = int((base_split["split"] == "test").sum())
    logger.info(
        "Shared holdout: train_pool=%d test=%d (test_fraction=%.0f%%)",
        n_pool,
        n_test,
        test_fraction * 100,
    )

    all_rows: list[dict[str, Any]] = []
    for train_fraction in train_fractions:
        frac_label = f"train{int(round(train_fraction * 100)):02d}"
        frac_root = out_root / frac_label
        frac_root.mkdir(parents=True, exist_ok=True)

        event_split = subset_train_from_pool(
            base_split,
            train_fraction_of_total=train_fraction,
            test_fraction=test_fraction,
            seed=seed,
        )
        split_path = frac_root / "event_split.csv"
        event_split.to_csv(split_path, index=False)

        n_train = int((event_split["split"] == "train").sum())
        logger.info(
            "[%s] train=%d events (%.0f%% of total), shared test=%d",
            frac_label,
            n_train,
            train_fraction * 100,
            n_test,
        )

        frac_rows: list[dict[str, Any]] = []
        for approach in approach_list:
            run_dir = crop_run_root / approach
            if not run_dir.is_dir():
                logger.warning("Skipping missing approach dir: %s", run_dir)
                continue
            result = train_and_evaluate_approach(
                approach=approach,
                crop_run_root=crop_run_root,
                production_experiment_dir=production_experiment_dir,
                movies=movies,
                movie_config_paths=movie_config_paths,
                event_split=event_split,
                out_dir=frac_root / approach,
                feature_set=feature_set,
                model_name=model_name,
                C=C,
                seed=seed,
                max_iter=max_iter,
            )
            row = {
                "train_fraction": train_fraction,
                "train_fraction_label": frac_label,
                "approach": result["approach"],
                "train_top1_accuracy": result["train_top1_accuracy"],
                "test_top1_accuracy": result["test_top1_accuracy"],
                "n_train_events": result["n_train_events"],
                "n_test_events": result["n_test_events"],
                "feature_set": result["feature_set"],
                "model_name": result["model_name"],
                "C": result["C"],
                "bundle_path": result["bundle_path"],
            }
            frac_rows.append(row)
            all_rows.append(row)

        comparison = pd.DataFrame(frac_rows).sort_values(["approach"])
        comparison_path = frac_root / "train_fraction_comparison.csv"
        comparison.to_csv(comparison_path, index=False)
        (frac_root / "train_fraction_comparison.json").write_text(
            json.dumps(frac_rows, indent=2), encoding="utf-8"
        )
        logger.info("Wrote %s", comparison_path)

    combined = pd.DataFrame(all_rows).sort_values(["train_fraction", "approach"])
    combined_path = out_root / "train_fraction_sweep_comparison.csv"
    combined.to_csv(combined_path, index=False)
    (out_root / "train_fraction_sweep_comparison.json").write_text(
        json.dumps(all_rows, indent=2), encoding="utf-8"
    )
    logger.info("Wrote %s", combined_path)
    return all_rows


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train thesis_final_13 ranker on 25%/50% event subsets (shared test holdout)",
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
    parser.add_argument(
        "--train-fractions",
        nargs="+",
        type=float,
        default=list(DEFAULT_TRAIN_FRACTIONS),
        help="Fractions of all labelled events used for training",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=DEFAULT_TEST_FRACTION,
        help="Fixed held-out test fraction (shared across train fractions)",
    )
    parser.add_argument(
        "--split-reference-approach",
        type=str,
        default="baseline",
        help="Approach used to define the shared labelled-event split",
    )
    parser.add_argument("--approaches", nargs="+", default=None)
    parser.add_argument("--feature-set", type=str, default=DEFAULT_FEATURE_SET)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--C", type=float, default=DEFAULT_C)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=100_000)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )

    for frac in args.train_fractions:
        if not 0.0 < frac <= (1.0 - args.test_fraction + 1e-9):
            raise SystemExit(
                f"Invalid train fraction {frac} with test_fraction={args.test_fraction}"
            )

    rows = run_fraction_sweep(
        crop_run_root=Path(expand_path(args.crop_run_root)),
        production_experiment_dir=Path(expand_path(args.production_experiment_dir)),
        config_dir=Path(args.config_dir),
        delta_pattern=args.delta_pattern,
        movies=list(args.movies),
        train_fractions=list(args.train_fractions),
        test_fraction=args.test_fraction,
        approaches=args.approaches,
        out_root=Path(expand_path(args.out)),
        feature_set=args.feature_set,
        model_name=args.model,
        C=args.C,
        seed=args.seed,
        max_iter=args.max_iter,
        split_reference_approach=args.split_reference_approach,
    )
    for row in rows:
        print(
            f"{row['train_fraction_label']}/{row['approach']}: "
            f"train={row['train_top1_accuracy']:.3f} "
            f"test={row['test_top1_accuracy']:.3f} "
            f"(n_train={row['n_train_events']} n_test={row['n_test_events']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
