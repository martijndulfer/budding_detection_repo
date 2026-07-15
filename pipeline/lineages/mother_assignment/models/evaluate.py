"""
Event-wise ranking evaluation for mother-candidate models.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from .data import candidate_recall_stats, events_with_manual_present
from .rankers import BaseRanker, build_ranker, model_uses_c_tuning


def score_and_rank(
    df: pd.DataFrame,
    ranker: BaseRanker,
    feature_cols: Sequence[str],
) -> pd.DataFrame:
    """Score candidate rows and rank them within each event."""
    out = df.copy()
    try:
        scores = ranker.score(out, feature_cols)
    except TypeError:
        # StandardExtraTreesRanker and similar bundles score from the frame only.
        scores = ranker.score(out)
    out["model_score"] = scores
    out = out.sort_values(
        ["movie", "event_id", "model_score"],
        ascending=[True, True, False],
    ).copy()
    out["pred_rank"] = out.groupby(["movie", "event_id"]).cumcount() + 1
    return out


def event_topk_accuracy(pred: pd.DataFrame, k: int) -> float:
    """Return labelled-event top-k hit rate from ranked prediction rows."""
    labelled = pred[pred["event_has_manual"] == 1].copy()
    if labelled.empty:
        return float("nan")
    per_event = labelled[labelled["pred_rank"] <= k].groupby(["movie", "event_id"])["is_manual_mother"].max()
    return float(per_event.mean()) if len(per_event) else float("nan")


def event_top1_accuracy(pred: pd.DataFrame) -> float:
    """Return labelled-event top-1 hit rate from ranked prediction rows."""
    labelled = pred[pred["event_has_manual"] == 1].copy()
    top1 = labelled[labelled["pred_rank"] == 1]
    return float(top1["is_manual_mother"].mean()) if len(top1) else float("nan")


def summarize_ranked_predictions(
    pred: pd.DataFrame,
    *,
    model_name: str,
    feature_set: str,
    candidate_filter: str,
    test_movie: str = "ALL",
) -> Dict[str, Any]:
    """Aggregate key ranking metrics and dataset sizes for one prediction table."""
    labelled = pred[pred["event_has_manual"] == 1].copy()
    n_events = int(labelled.groupby(["movie", "event_id"]).ngroups)
    n_candidates = int(len(labelled))
    mean_candidates = (
        float(labelled.groupby(["movie", "event_id"]).size().mean())
        if n_events
        else np.nan
    )
    return {
        "model": model_name,
        "feature_set": feature_set,
        "candidate_filter": candidate_filter,
        "test_movie": test_movie,
        "n_events": n_events,
        "n_candidates": n_candidates,
        "mean_candidates_per_event": mean_candidates,
        "top1_accuracy": event_top1_accuracy(pred),
        "top2_accuracy": event_topk_accuracy(pred, 2),
        "top3_accuracy": event_topk_accuracy(pred, 3),
    }


def choose_c_by_inner_lomo(
    train_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    model_name: str,
    C_values: Sequence[float],
    seed: int,
    max_iter: int,
    class_weight: str | None,
) -> float:
    """Select C by inner leave-one-movie-out top-1 accuracy."""
    movies = sorted(train_df["movie"].unique())
    if len(movies) < 3:
        return float(C_values[len(C_values) // 2])

    scored: List[Tuple[float, float]] = []
    for C in C_values:
        fold_scores: List[float] = []
        for val_movie in movies:
            inner_train = train_df[train_df["movie"] != val_movie]
            inner_val = train_df[train_df["movie"] == val_movie]
            if inner_train["is_manual_mother"].nunique() < 2:
                continue

            ranker = build_ranker(
                model_name,
                C=float(C),
                seed=seed,
                max_iter=max_iter,
                class_weight=class_weight,
            )
            ranker.fit(inner_train, feature_cols)
            pred = score_and_rank(inner_val, ranker, feature_cols)
            fold_scores.append(event_top1_accuracy(pred))

        scored.append((float(np.nanmean(fold_scores)) if fold_scores else -1.0, float(C)))

    scored.sort(key=lambda x: (-x[0], x[1]))
    return scored[0][1]


def evaluate_lomo(
    candidates: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    model_name: str,
    feature_set: str,
    candidate_filter: str = "none",
    C_values: Sequence[float] = (0.001, 0.01, 0.1, 1.0, 10.0),
    seed: int = 7,
    max_iter: int = 100000,
    class_weight: str | None = "balanced",
    tune_c: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Leave-one-movie-out ranking evaluation.

    Returns
    -------
    predictions:
        Candidate rows with model scores and predicted ranks.
    summary:
        Per-fold and ALL summary rows.
    coefficients:
        Coefficients by held-out movie/fold.
    """
    labelled = events_with_manual_present(candidates)
    movies = sorted(labelled["movie"].unique())

    predictions: List[pd.DataFrame] = []
    summaries: List[Dict[str, Any]] = []
    coefficients: List[pd.DataFrame] = []

    for test_movie in movies:
        train_df = labelled[labelled["movie"] != test_movie].copy()
        test_df = labelled[labelled["movie"] == test_movie].copy()
        if train_df["is_manual_mother"].nunique() < 2:
            continue

        best_C = (
            choose_c_by_inner_lomo(
                train_df,
                feature_cols,
                model_name=model_name,
                C_values=C_values,
                seed=seed,
                max_iter=max_iter,
                class_weight=class_weight,
            )
            if tune_c and model_uses_c_tuning(model_name)
            else float(C_values[0])
        )

        ranker = build_ranker(
            model_name,
            C=best_C,
            seed=seed,
            max_iter=max_iter,
            class_weight=class_weight,
        )
        ranker.fit(train_df, feature_cols)
        pred = score_and_rank(test_df, ranker, feature_cols)
        pred["model"] = model_name
        pred["feature_set"] = feature_set
        pred["candidate_filter"] = candidate_filter
        pred["test_movie"] = test_movie
        pred["best_C"] = best_C
        predictions.append(pred)

        s = summarize_ranked_predictions(
            pred,
            model_name=model_name,
            feature_set=feature_set,
            candidate_filter=candidate_filter,
            test_movie=test_movie,
        )
        s["best_C"] = best_C
        summaries.append(s)

        coef = ranker.coefficients(feature_cols)
        coef["model"] = model_name
        coef["feature_set"] = feature_set
        coef["candidate_filter"] = candidate_filter
        coef["test_movie"] = test_movie
        coef["best_C"] = best_C
        coefficients.append(coef)

    pred_all = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
    summary = pd.DataFrame(summaries)
    coef_all = pd.concat(coefficients, ignore_index=True) if coefficients else pd.DataFrame()

    if not pred_all.empty:
        overall = summarize_ranked_predictions(
            pred_all,
            model_name=model_name,
            feature_set=feature_set,
            candidate_filter=candidate_filter,
            test_movie="ALL",
        )
        overall["best_C"] = np.nan
        summary = pd.concat([summary, pd.DataFrame([overall])], ignore_index=True)

    return pred_all, summary, coef_all


def coefficient_summary(coefficients: pd.DataFrame) -> pd.DataFrame:
    """Summarize coefficient stability across LOMO folds."""
    if coefficients.empty:
        return pd.DataFrame()
    g = coefficients.groupby(["model", "feature_set", "candidate_filter", "feature"])
    out = g["coefficient"].agg(["mean", "std", "min", "max"]).reset_index()
    out["sign_consistency"] = g["coefficient"].apply(
        lambda s: max(float((s > 0).mean()), float((s < 0).mean()))
    ).to_numpy()
    out = out.sort_values(["model", "feature_set", "candidate_filter", "mean"], ascending=[True, True, True, False])
    return out


def margin_calibration_table(
    predictions: pd.DataFrame,
    thresholds: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Compute accuracy/coverage as a function of top1-top2 score margin."""
    top = predictions[predictions["event_has_manual"] == 1].copy()
    if top.empty:
        return pd.DataFrame()

    event_rows = []
    for (movie, event_id), g in top.groupby(["movie", "event_id"], sort=False):
        g = g.sort_values("pred_rank")
        if g.empty:
            continue
        top1 = g.iloc[0]
        score1 = float(top1["model_score"])
        score2 = float(g.iloc[1]["model_score"]) if len(g) > 1 else -np.inf
        event_rows.append(
            {
                "movie": movie,
                "event_id": event_id,
                "margin_top1_top2": score1 - score2,
                "top1_correct": int(top1["is_manual_mother"] == 1),
            }
        )
    ev = pd.DataFrame(event_rows)
    n_total = len(ev)
    if thresholds is None:
        if not ev.empty and float(ev["margin_top1_top2"].median()) < 1.0:
            thresholds = np.linspace(0.0, float(ev["margin_top1_top2"].quantile(0.99)), 21)
        else:
            thresholds = np.linspace(0.0, 2.0, 21)

    rows = []
    for thr in thresholds:
        selected = ev[ev["margin_top1_top2"] >= float(thr)]
        rows.append(
            {
                "margin_threshold": float(thr),
                "n_auto_assigned": int(len(selected)),
                "coverage": float(len(selected) / n_total) if n_total else np.nan,
                "manual_review_fraction": float(1.0 - len(selected) / n_total) if n_total else np.nan,
                "top1_accuracy": float(selected["top1_correct"].mean()) if len(selected) else np.nan,
            }
        )

    return pd.DataFrame(rows)
