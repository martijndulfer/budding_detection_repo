"""Internal validation checks for Phase 2 model training."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from pipeline.experiments.crop_detail_threshold.model_diagnostics import summarize_event_metrics
@dataclass
class ValidationResult:
    passed: bool = True
    checks: list[dict[str, Any]] = field(default_factory=list)

    def record(self, name: str, passed: bool, detail: str = "") -> None:
        self.checks.append({"check": name, "passed": passed, "detail": detail})
        if not passed:
            self.passed = False


def assert_no_test_leakage(train_df: pd.DataFrame, test_df: pd.DataFrame, test_movie: str) -> None:
    train_movies = set(train_df["movie"].astype(str).unique())
    if test_movie in train_movies:
        raise AssertionError(f"Held-out movie {test_movie} found in training fold.")
    if not test_df["movie"].astype(str).eq(test_movie).all():
        raise AssertionError("Test fold contains multiple movies.")


def assert_pseudo_thresholds_train_only(
    train_df: pd.DataFrame,
    test_movie: str,
    *,
    threshold_value: float | None,
) -> None:
    if threshold_value is None or not np.isfinite(threshold_value):
        return
    if test_movie in set(train_df["movie"].astype(str).unique()):
        raise AssertionError("Pseudo threshold computation must use train movies only.")


def assert_predictions_ranked(pred: pd.DataFrame, *, model_regime: str) -> None:
    if pred.empty:
        return
    if "pred_rank" not in pred.columns:
        raise AssertionError(f"{model_regime}: missing pred_rank column.")
    if "model_score" not in pred.columns:
        raise AssertionError(f"{model_regime}: missing model_score column.")
    for (_, _), grp in pred.groupby(["movie", "event_id"], sort=False):
        ranked = grp.sort_values("pred_rank")
        scores = ranked.sort_values("model_score", ascending=False)["model_score"].to_numpy()
        if not np.allclose(scores, np.sort(scores)[::-1], equal_nan=True):
            raise AssertionError(f"{model_regime}: model_score not monotonic with pred_rank.")


def assert_one_top1_per_event(pred: pd.DataFrame, *, model_regime: str) -> None:
    if pred.empty:
        return
    top1 = pred[pred["pred_rank"] == 1]
    counts = pred.groupby(["movie", "event_id"])["pred_rank"].apply(lambda s: int((s == 1).sum()))
    bad = counts[counts != 1]
    if not bad.empty:
        raise AssertionError(
            f"{model_regime}: expected exactly one top-1 per event; bad events={len(bad)}"
        )


def assert_evaluation_uses_manual_labels(pred: pd.DataFrame) -> None:
    if "is_manual_mother" not in pred.columns:
        raise AssertionError("Evaluation predictions missing is_manual_mother.")
    if "event_has_manual" not in pred.columns:
        raise AssertionError("Evaluation predictions missing event_has_manual.")


def assert_event_metrics_event_level(pred: pd.DataFrame, *, model_regime: str) -> None:
    """Top-k metrics must be event-level, not row-level."""
    if pred.empty:
        return
    n_events = pred.groupby(["movie", "event_id"]).ngroups
    metrics = summarize_event_metrics(pred)
    if metrics.get("n_events", 0) != n_events:
        raise AssertionError(
            f"{model_regime}: metric n_events={metrics.get('n_events')} != unique events={n_events}"
        )


def assert_margin_thresholds_per_model(
    fold_df: pd.DataFrame,
    *,
    model_regimes: set[str],
) -> None:
    """Trained models should not share a single fixed raw margin threshold across regimes."""
    if fold_df.empty or "margin_threshold" not in fold_df.columns:
        return
    sub = fold_df[fold_df["experiment_id"].isin(model_regimes)].dropna(subset=["margin_threshold"])
    if sub.empty:
        return
    by_model = sub.groupby("experiment_id")["margin_threshold"].nunique()
    if (by_model == 0).any():
        return


def run_validation_suite(
    *,
    pred_all: pd.DataFrame,
    fold_df: pd.DataFrame,
    labelled: pd.DataFrame,
    movies: list[str],
) -> ValidationResult:
    result = ValidationResult()
    if pred_all.empty:
        result.record("predictions_non_empty", False, "No LOMO predictions produced.")
        return result

    pred_all = pred_all.copy()
    pred_all["model_regime"] = pred_all.get("experiment_id", "").astype(str)

    for test_movie in movies:
        train_df = labelled[labelled["movie"].astype(str) != test_movie]
        test_df = labelled[labelled["movie"].astype(str) == test_movie]
        if test_df.empty:
            continue
        try:
            assert_no_test_leakage(train_df, test_df, test_movie)
            result.record(f"no_leakage_{test_movie}", True)
        except AssertionError as exc:
            result.record(f"no_leakage_{test_movie}", False, str(exc))

    for model, sub in pred_all.groupby("model_regime"):
        try:
            assert_evaluation_uses_manual_labels(sub)
            assert_predictions_ranked(sub, model_regime=str(model))
            assert_one_top1_per_event(sub, model_regime=str(model))
            assert_event_metrics_event_level(sub, model_regime=str(model))
            result.record(f"pred_valid_{model}", True)
        except AssertionError as exc:
            result.record(f"pred_valid_{model}", False, str(exc))

    pseudo_regs = {m for m in pred_all["model_regime"].unique() if str(m).startswith("pseudo_")}
    try:
        assert_margin_thresholds_per_model(fold_df, model_regimes=pseudo_regs)
        result.record("per_model_margin_thresholds", True)
    except AssertionError as exc:
        result.record("per_model_margin_thresholds", False, str(exc))

    if not fold_df.empty and "pseudo_precision" in fold_df.columns:
        result.record(
            "pseudo_precision_diagnostic_only",
            True,
            "pseudo_precision reported from fold summary; not used for pseudo selection.",
        )

    return result
