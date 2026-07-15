#!/usr/bin/env python3
"""
Train pairwise_logreg (thesis_final_13) per crop-detail approach with an event-level split.

Labelled (movie, event_id) pairs from all six movies are split stratified by movie:
  default 70% train / 15% val / 15% test (same events for every approach).

For each approach (baseline + four threshold modes), rebuild labelled candidate
features from trial masks/tracks, fit on train events, report val/test top-1 accuracy.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from pipeline.experiments.crop_detail_threshold.build_labelled_candidates import (
    build_labelled_candidates_for_run,
)
from pipeline.experiments.crop_detail_threshold.run_lineage_infer import list_inference_runs
from pipeline.experiments.crop_detail_threshold.setup_lineage_infer import (
    setup_eval_dir_for_lineage_infer,
)
from pipeline.lineages.mother_assignment.models.data import apply_candidate_filter
from pipeline.lineages.mother_assignment.models.evaluate import (
    event_top1_accuracy,
    score_and_rank,
    summarize_ranked_predictions,
)
from pipeline.experiments.crop_detail_threshold.train_standard_model_bundles import (
    score_with_ranker,
    train_model,
)
from pipeline.lineages.mother_assignment.models.feature_sets import get_feature_set
from pipeline.paths import expand_path

logger = logging.getLogger(__name__)

DEFAULT_MOVIES = ["mov1", "mov2", "mov3", "mov4", "mov5", "mov6"]
DEFAULT_TRAIN_FRAC = 0.70
DEFAULT_VAL_FRAC = 0.15
DEFAULT_TEST_FRAC = 0.15
DEFAULT_FEATURE_SET = "thesis_final_13"
DEFAULT_MODEL = "pairwise_logreg"
DEFAULT_C = 0.1
SplitName = Literal["train", "val", "test"]


def _movie_config_path(config_dir: Path, delta_pattern: str, movie: str) -> Path:
    path = config_dir / f"pipeline_config_{delta_pattern}_{movie}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Missing movie config: {path}")
    return path


def labelled_events(df: pd.DataFrame) -> pd.DataFrame:
    """Unique labelled (movie, event_id) rows."""
    labelled = df.loc[pd.to_numeric(df["event_has_manual"], errors="coerce").fillna(0) == 1]
    out = labelled[["movie", "event_id"]].copy()
    out["movie"] = out["movie"].astype(str)
    out["event_id"] = out["event_id"].astype(int)
    return out.drop_duplicates()


def assign_event_splits(
    events: pd.DataFrame,
    *,
    train_fraction: float,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> pd.DataFrame:
    """Stratified train/val/test split over labelled events (by movie)."""
    total = float(train_fraction + val_fraction + test_fraction)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split fractions must sum to 1.0, got {total}")

    events = labelled_events(events) if "event_has_manual" in events.columns else events.copy()
    if events.empty:
        raise ValueError("No labelled events available for splitting")

    if events["movie"].value_counts().min() < 2 and test_fraction > 0:
        logger.warning("Some movies have <2 labelled events; stratified split may fail")

    train_val, test = train_test_split(
        events,
        test_size=test_fraction,
        random_state=seed,
        stratify=events["movie"],
    )
    val_relative = val_fraction / max(train_fraction + val_fraction, 1e-9)
    train, val = train_test_split(
        train_val,
        test_size=val_relative,
        random_state=seed,
        stratify=train_val["movie"],
    )

    parts = [
        train.assign(split="train"),
        val.assign(split="val"),
        test.assign(split="test"),
    ]
    split_df = pd.concat(parts, ignore_index=True)
    return split_df.sort_values(["movie", "event_id"]).reset_index(drop=True)


def subset_by_event_split(df: pd.DataFrame, split_df: pd.DataFrame, split: SplitName) -> pd.DataFrame:
    """Keep candidate rows whose (movie, event_id) belong to one split."""
    keys = split_df.loc[split_df["split"] == split, ["movie", "event_id"]]
    work = df.copy()
    work["movie"] = work["movie"].astype(str)
    work["event_id"] = pd.to_numeric(work["event_id"], errors="coerce")
    merged = work.merge(keys, on=["movie", "event_id"], how="inner")
    return merged


def resolve_event_split(
    *,
    labelled: pd.DataFrame,
    split_path: Path,
    train_fraction: float,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> pd.DataFrame:
    """Load or create a shared event split table."""
    if split_path.is_file():
        split_df = pd.read_csv(split_path)
        required = {"movie", "event_id", "split"}
        if not required.issubset(split_df.columns):
            raise ValueError(f"Invalid event split file {split_path}: need {required}")
        return split_df

    split_df = assign_event_splits(
        labelled_events(labelled),
        train_fraction=train_fraction,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(split_path, index=False)
    return split_df


def train_and_evaluate_approach(
    *,
    approach: str,
    crop_run_root: Path,
    production_experiment_dir: Path,
    movies: list[str],
    movie_config_paths: dict[str, Path],
    event_split: pd.DataFrame,
    out_dir: Path,
    feature_set: str,
    model_name: str,
    C: float,
    seed: int,
    max_iter: int,
) -> dict[str, Any]:
    """Build features, train on train events, evaluate val/test accuracy."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for movie in movies:
        config_path = movie_config_paths[movie]
        from pipeline.config import load_pipeline_config

        config = load_pipeline_config(config_path)
        movie_stem = Path(expand_path(config.input_data)).stem.replace(".", "_")
        eval_dir = crop_run_root / approach / f"eval_{movie_stem}"
        prod_eval = production_experiment_dir / f"eval_{movie_stem}"
        setup_eval_dir_for_lineage_infer(
            eval_dir=eval_dir,
            production_eval_dir=prod_eval,
            refresh_frozen=False,
        )

    logger.info("[%s] Building labelled candidate features", approach)
    labelled = build_labelled_candidates_for_run(
        run_name=approach,
        crop_run_root=crop_run_root,
        movies=movies,
        movie_config_paths=movie_config_paths,
        out_dir=out_dir / "features",
    )
    filtered = apply_candidate_filter(labelled, "none")
    raw_cols = list(get_feature_set("thesis_final_13", filtered.columns))
    normalized_policy = "thesis_final_13_normalized"

    train_df = subset_by_event_split(filtered, event_split, "train")
    val_df = subset_by_event_split(filtered, event_split, "val")
    test_df = subset_by_event_split(filtered, event_split, "test")

    if train_df[train_df["event_has_manual"] == 1].empty:
        raise ValueError(f"[{approach}] No labelled training events in train split")

    n_train_events = int(labelled_events(train_df).shape[0])
    n_val_events = int(labelled_events(val_df).shape[0])
    n_test_events = int(labelled_events(test_df).shape[0])
    logger.info(
        "[%s] Training %s on %d events (val=%d test=%d)",
        approach,
        model_name,
        n_train_events,
        n_val_events,
        n_test_events,
    )

    ranker, feature_cols, _ = train_model(
        train_df,
        model_type=model_name,
        feature_set_name=normalized_policy,
        feature_cols=raw_cols,
        seed=int(seed),
    )

    bundle = {
        "ranker": ranker,
        "model_name": model_name,
        "feature_set": normalized_policy,
        "feature_columns": feature_cols,
        "candidate_filter": "none",
        "C": float(C),
        "seed": int(seed),
        "split_mode": "events",
        "approach": approach,
    }
    bundle_path = out_dir / "model_bundle.joblib"
    joblib.dump(bundle, bundle_path)

    train_ranked = score_with_ranker(train_df, ranker, feature_cols, model_type=model_name)
    val_ranked = score_with_ranker(val_df, ranker, feature_cols, model_type=model_name)
    test_ranked = score_with_ranker(test_df, ranker, feature_cols, model_type=model_name)
    train_ranked.to_csv(out_dir / "train_predictions_scored.csv", index=False)
    val_ranked.to_csv(out_dir / "val_predictions_scored.csv", index=False)
    test_ranked.to_csv(out_dir / "test_predictions_scored.csv", index=False)

    train_acc = event_top1_accuracy(train_ranked)
    val_acc = event_top1_accuracy(val_ranked)
    test_acc = event_top1_accuracy(test_ranked)

    val_summary = summarize_ranked_predictions(
        val_ranked,
        model_name=model_name,
        feature_set=normalized_policy,
        candidate_filter="none",
        test_movie="val_events",
    )
    test_summary = summarize_ranked_predictions(
        test_ranked,
        model_name=model_name,
        feature_set=normalized_policy,
        candidate_filter="none",
        test_movie="test_events",
    )

    row: dict[str, Any] = {
        "approach": approach,
        "feature_set": feature_set,
        "model_name": model_name,
        "C": float(C),
        "split_mode": "events",
        "train_top1_accuracy": train_acc,
        "val_top1_accuracy": val_acc,
        "test_top1_accuracy": test_acc,
        "n_train_events": n_train_events,
        "n_val_events": n_val_events,
        "n_test_events": n_test_events,
        "bundle_path": str(bundle_path.resolve()),
        "val_summary": val_summary,
        "test_summary": test_summary,
    }
    (out_dir / "train_validate_summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    logger.info(
        "[%s] train=%.3f val=%.3f test=%.3f",
        approach,
        train_acc,
        val_acc,
        test_acc,
    )
    return row


def run_all(
    *,
    crop_run_root: Path,
    production_experiment_dir: Path,
    config_dir: Path,
    delta_pattern: str,
    movies: list[str],
    train_fraction: float,
    val_fraction: float,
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

    split_meta = {
        "split_mode": "events",
        "train_fraction": train_fraction,
        "val_fraction": val_fraction,
        "test_fraction": test_fraction,
        "split_reference_approach": split_reference_approach,
        "feature_set": feature_set,
        "model_name": model_name,
        "C": C,
        "seed": seed,
    }
    (out_root / "split_config.yaml").write_text(
        yaml.safe_dump(split_meta, sort_keys=False), encoding="utf-8"
    )

    split_path = out_root / "event_split.csv"
    if not split_path.is_file():
        ref_approach = split_reference_approach
        if ref_approach not in approach_list:
            ref_approach = approach_list[0]
        logger.info("Building shared event split from reference approach %s", ref_approach)
        for movie in movies:
            from pipeline.config import load_pipeline_config

            config = load_pipeline_config(movie_config_paths[movie])
            movie_stem = Path(expand_path(config.input_data)).stem.replace(".", "_")
            eval_dir = crop_run_root / ref_approach / f"eval_{movie_stem}"
            prod_eval = production_experiment_dir / f"eval_{movie_stem}"
            setup_eval_dir_for_lineage_infer(
                eval_dir=eval_dir,
                production_eval_dir=prod_eval,
                refresh_frozen=False,
            )
        ref_labelled = build_labelled_candidates_for_run(
            run_name=ref_approach,
            crop_run_root=crop_run_root,
            movies=movies,
            movie_config_paths=movie_config_paths,
            out_dir=out_root / "_split_reference" / ref_approach / "features",
        )
        event_split = resolve_event_split(
            labelled=ref_labelled,
            split_path=split_path,
            train_fraction=train_fraction,
            val_fraction=val_fraction,
            test_fraction=test_fraction,
            seed=seed,
        )
    else:
        event_split = pd.read_csv(split_path)

    logger.info(
        "Event split: train=%d val=%d test=%d (total=%d)",
        int((event_split["split"] == "train").sum()),
        int((event_split["split"] == "val").sum()),
        int((event_split["split"] == "test").sum()),
        len(event_split),
    )

    rows: list[dict[str, Any]] = []
    for approach in approach_list:
        run_dir = crop_run_root / approach
        if not run_dir.is_dir():
            logger.warning("Skipping missing approach dir: %s", run_dir)
            continue
        rows.append(
            train_and_evaluate_approach(
                approach=approach,
                crop_run_root=crop_run_root,
                production_experiment_dir=production_experiment_dir,
                movies=movies,
                movie_config_paths=movie_config_paths,
                event_split=event_split,
                out_dir=out_root / approach,
                feature_set=normalized_policy,
                model_name=model_name,
                C=C,
                seed=seed,
                max_iter=max_iter,
            )
        )

    summary_path = out_root / "train_validate_comparison.csv"
    flat_rows = [
        {
            "approach": r["approach"],
            "split_mode": r["split_mode"],
            "train_top1_accuracy": r["train_top1_accuracy"],
            "val_top1_accuracy": r["val_top1_accuracy"],
            "test_top1_accuracy": r["test_top1_accuracy"],
            "n_train_events": r["n_train_events"],
            "n_val_events": r["n_val_events"],
            "n_test_events": r["n_test_events"],
            "feature_set": r["feature_set"],
            "model_name": r["model_name"],
            "C": r["C"],
        }
        for r in rows
    ]
    pd.DataFrame(flat_rows).to_csv(summary_path, index=False)
    (out_root / "train_validate_comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    logger.info("Wrote %s", summary_path)
    return rows


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train thesis_final_13 ranker per crop-detail approach with event-level split",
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
    parser.add_argument("--train-fraction", type=float, default=DEFAULT_TRAIN_FRAC)
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRAC)
    parser.add_argument("--test-fraction", type=float, default=DEFAULT_TEST_FRAC)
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
    rows = run_all(
        crop_run_root=Path(expand_path(args.crop_run_root)),
        production_experiment_dir=Path(expand_path(args.production_experiment_dir)),
        config_dir=Path(args.config_dir),
        delta_pattern=args.delta_pattern,
        movies=list(args.movies),
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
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
            f"{row['approach']}: train={row['train_top1_accuracy']:.3f} "
            f"val={row['val_top1_accuracy']:.3f} test={row['test_top1_accuracy']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
