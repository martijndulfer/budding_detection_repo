"""LOMO fold execution with optional bundle artifact capture."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.experiments.crop_detail_threshold.model_bundle_io import save_bundle_artifacts
from pipeline.experiments.crop_detail_threshold.model_diagnostics import evaluate_bundle_predictions
from pipeline.experiments.crop_detail_threshold.run_hybrid_pseudo_label_lomo import (
    HybridSpec,
    _run_hybrid_fold,
)
from pipeline.experiments.crop_detail_threshold.run_pseudo_label_lomo import (
    EXTRA_TREES_FEATURE_SET,
    THRESHOLD_QUANTILES,
    ExperimentSpec,
    _run_fold,
)


def _bundle_manifest_base(
    *,
    model_name: str,
    train_movies: list[str],
    validation_movies: list[str],
    labelled_csv: str,
    seed: int,
    approach: str,
    feature_set: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = {
        "model_name": model_name,
        "training_regime": "lomo",
        "approach": approach,
        "feature_set": feature_set,
        "train_movies": train_movies,
        "validation_movies": validation_movies,
        "validation_type": "heldout_movies",
        "event_balanced_weights": True,
        "seed": seed,
        "labelled_csv": labelled_csv,
    }
    if extra:
        manifest.update(extra)
    return manifest


def run_pseudo_fold_with_bundle(
    spec: ExperimentSpec,
    *,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pairwise_feature_cols: list[str],
    seed: int,
    bundles_root: Path,
    labelled_csv: str,
    approach: str,
    extra_trees_feature_set: str = EXTRA_TREES_FEATURE_SET,
    teacher_feature_cols: list[str] | None = None,
    save_bundle: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    test_movie = str(test_df["movie"].iloc[0])
    train_movies = sorted(train_df["movie"].astype(str).unique())
    quantile = THRESHOLD_QUANTILES.get(spec.threshold) if spec.threshold else None

    pred, summary, artifacts = _run_fold(
        spec,
        train_df=train_df,
        test_df=test_df,
        pairwise_feature_cols=pairwise_feature_cols,
        extra_trees_feature_set=extra_trees_feature_set,
        seed=seed,
        quantile=quantile,
        teacher_feature_cols=teacher_feature_cols,
        return_artifacts=True,
    )

    if save_bundle and artifacts is not None:
        fold_name = f"lomo_holdout_{test_movie}"
        bundle_dir = bundles_root / spec.experiment_id / fold_name
        manifest = _bundle_manifest_base(
            model_name=spec.experiment_id,
            train_movies=train_movies,
            validation_movies=[test_movie],
            labelled_csv=labelled_csv,
            seed=seed,
            approach=approach,
            feature_set=artifacts.get("feature_set", extra_trees_feature_set),
            extra={
                "training_signal": spec.training_signal,
                "pseudo_teacher": "equal_energy",
                "pseudo_threshold": spec.threshold,
                "pseudo_mode": spec.mode,
                "pseudo_margin_threshold": summary.get("margin_threshold"),
            },
        )
        diag = evaluate_bundle_predictions(pred)
        save_bundle_artifacts(
            bundle_dir,
            ranker=artifacts["ranker"],
            feature_columns=artifacts["feature_cols"],
            manifest=manifest,
            diagnostics=diag,
            model_type=artifacts["model_type"],
        )
        summary["bundle_dir"] = str(bundle_dir)

    return pred, summary


def run_hybrid_fold_with_bundle(
    spec: HybridSpec,
    *,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pairwise_feature_cols: list[str],
    seed: int,
    bundles_root: Path,
    labelled_csv: str,
    approach: str,
    extra_trees_feature_set: str = EXTRA_TREES_FEATURE_SET,
    save_bundle: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    test_movie = str(test_df["movie"].iloc[0])
    train_movies = sorted(train_df["movie"].astype(str).unique())

    pred, summary, artifacts = _run_hybrid_fold(
        spec,
        train_df=train_df,
        test_df=test_df,
        pairwise_feature_cols=pairwise_feature_cols,
        seed=seed,
        extra_trees_feature_set=extra_trees_feature_set,
        return_artifacts=True,
    )

    if save_bundle and artifacts is not None:
        fold_name = f"lomo_holdout_{test_movie}"
        bundle_dir = bundles_root / spec.experiment_id / fold_name
        manifest = _bundle_manifest_base(
            model_name=spec.experiment_id,
            train_movies=train_movies,
            validation_movies=[test_movie],
            labelled_csv=labelled_csv,
            seed=seed,
            approach=approach,
            feature_set=artifacts.get("feature_set", extra_trees_feature_set),
            extra={
                "training_signal": spec.training_signal,
                "pseudo_teacher": "equal_energy",
                "pseudo_threshold": spec.threshold,
                "pseudo_weight": spec.pseudo_weight,
                "disagreement_filter": spec.disagreement_filter,
                "pseudo_margin_threshold": summary.get("margin_threshold"),
            },
        )
        diag = evaluate_bundle_predictions(pred)
        save_bundle_artifacts(
            bundle_dir,
            ranker=artifacts["ranker"],
            feature_columns=artifacts["feature_cols"],
            manifest=manifest,
            diagnostics=diag,
            model_type=artifacts["model_type"],
        )
        summary["bundle_dir"] = str(bundle_dir)

    return pred, summary
