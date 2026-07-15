"""Evaluation helpers for the label-free ranking experiment suite."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from mother_assignment.models.data import events_with_manual_present
from mother_assignment.models.evaluate import (
    choose_c_by_inner_lomo,
    score_and_rank,
    summarize_ranked_predictions,
)
from mother_assignment.models.rankers import build_ranker

from .rankers import BioEnergyRanker, SelfSupervisedConsistencyRanker, build_label_free_ranker


def resolve_feature_cols(
    df: pd.DataFrame,
    feature_set_name: str,
    feature_sets: Mapping[str, Sequence[str]],
) -> List[str]:
    """Return feature columns present in the candidate table."""
    if feature_set_name not in feature_sets:
        raise KeyError(f"Unknown feature set {feature_set_name!r}")
    cols = [c for c in feature_sets[feature_set_name] if c in df.columns]
    if not cols:
        raise ValueError(f"Feature set {feature_set_name!r} has no available columns.")
    return cols


def evaluate_supervised_lomo(
    candidates: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    experiment_id: str,
    model_name: str,
    feature_set_name: str,
    candidate_filter: str,
    seed: int,
    C_values: Sequence[float],
    max_iter: int,
    class_weight: str | None,
    tune_c: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Leave-one-movie-out evaluation for supervised rankers."""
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
            if tune_c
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
        pred["experiment_id"] = experiment_id
        pred["model"] = model_name
        pred["feature_set"] = feature_set_name
        pred["candidate_filter"] = candidate_filter
        pred["test_movie"] = test_movie
        pred["best_C"] = best_C
        pred["uses_manual_labels"] = True
        predictions.append(pred)

        summary = summarize_ranked_predictions(
            pred,
            model_name=model_name,
            feature_set=feature_set_name,
            candidate_filter=candidate_filter,
            test_movie=test_movie,
        )
        summary["experiment_id"] = experiment_id
        summary["uses_manual_labels"] = True
        summary["best_C"] = best_C
        summaries.append(summary)

        coef = ranker.coefficients(feature_cols)
        coef["experiment_id"] = experiment_id
        coef["model"] = model_name
        coef["feature_set"] = feature_set_name
        coef["candidate_filter"] = candidate_filter
        coef["test_movie"] = test_movie
        coef["best_C"] = best_C
        coefficients.append(coef)

    pred_all = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
    summary_df = pd.DataFrame(summaries)
    coef_all = pd.concat(coefficients, ignore_index=True) if coefficients else pd.DataFrame()

    if not pred_all.empty:
        overall = summarize_ranked_predictions(
            pred_all,
            model_name=model_name,
            feature_set=feature_set_name,
            candidate_filter=candidate_filter,
            test_movie="ALL",
        )
        overall["experiment_id"] = experiment_id
        overall["uses_manual_labels"] = True
        overall["best_C"] = np.nan
        summary_df = pd.concat([summary_df, pd.DataFrame([overall])], ignore_index=True)

    return pred_all, summary_df, coef_all


def evaluate_untrained_lomo(
    candidates: pd.DataFrame,
    feature_cols: Sequence[str],
    ranker: BioEnergyRanker,
    *,
    experiment_id: str,
    model_name: str,
    feature_set_name: str,
    candidate_filter: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate fixed-weight rankers with per-movie reporting (no training)."""
    labelled = events_with_manual_present(candidates)
    movies = sorted(labelled["movie"].unique())

    predictions: List[pd.DataFrame] = []
    summaries: List[Dict[str, Any]] = []
    coefficients: List[pd.DataFrame] = []

    ranker.fit(labelled, feature_cols)
    coef = ranker.coefficients(feature_cols)
    coef["experiment_id"] = experiment_id
    coef["model"] = model_name
    coef["feature_set"] = feature_set_name
    coef["candidate_filter"] = candidate_filter

    for test_movie in movies:
        test_df = labelled[labelled["movie"] == test_movie].copy()
        pred = score_and_rank(test_df, ranker, feature_cols)
        pred["experiment_id"] = experiment_id
        pred["model"] = model_name
        pred["feature_set"] = feature_set_name
        pred["candidate_filter"] = candidate_filter
        pred["test_movie"] = test_movie
        pred["best_C"] = np.nan
        pred["uses_manual_labels"] = False
        predictions.append(pred)

        summary = summarize_ranked_predictions(
            pred,
            model_name=model_name,
            feature_set=feature_set_name,
            candidate_filter=candidate_filter,
            test_movie=test_movie,
        )
        summary["experiment_id"] = experiment_id
        summary["uses_manual_labels"] = False
        summary["best_C"] = np.nan
        summaries.append(summary)

        fold_coef = coef.copy()
        fold_coef["test_movie"] = test_movie
        coefficients.append(fold_coef)

    pred_all = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
    summary_df = pd.DataFrame(summaries)
    coef_all = pd.concat(coefficients, ignore_index=True) if coefficients else pd.DataFrame()

    if not pred_all.empty:
        overall = summarize_ranked_predictions(
            pred_all,
            model_name=model_name,
            feature_set=feature_set_name,
            candidate_filter=candidate_filter,
            test_movie="ALL",
        )
        overall["experiment_id"] = experiment_id
        overall["uses_manual_labels"] = False
        overall["best_C"] = np.nan
        summary_df = pd.concat([summary_df, pd.DataFrame([overall])], ignore_index=True)

    return pred_all, summary_df, coef_all


def evaluate_self_supervised_lomo(
    candidates: pd.DataFrame,
    feature_cols: Sequence[str],
    ranker: SelfSupervisedConsistencyRanker,
    *,
    experiment_id: str,
    model_name: str,
    feature_set_name: str,
    candidate_filter: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """LOMO for self-supervised rankers: fit on train movies without manual labels."""
    labelled = events_with_manual_present(candidates)
    all_events = candidates.copy()
    movies = sorted(labelled["movie"].unique())

    predictions: List[pd.DataFrame] = []
    summaries: List[Dict[str, Any]] = []
    coefficients: List[pd.DataFrame] = []

    for test_movie in movies:
        train_df = all_events[all_events["movie"] != test_movie].copy()
        test_df = labelled[labelled["movie"] == test_movie].copy()
        if test_df.empty:
            continue

        fold_ranker = SelfSupervisedConsistencyRanker(
            seed=ranker.seed,
            n_random_candidates=ranker.n_random_candidates,
            n_perturbation_variants=ranker.n_perturbation_variants,
            family_agreement_weight=ranker.family_agreement_weight,
            perturbation_weight=ranker.perturbation_weight,
            dropout_prob=ranker.dropout_prob,
            noise_sigma_frac=ranker.noise_sigma_frac,
            l2_weight=ranker.l2_weight,
            bio_weight_prior=ranker.bio_weight_prior,
        )
        fold_ranker.fit(train_df, feature_cols)
        pred = score_and_rank(test_df, fold_ranker, feature_cols)
        pred["experiment_id"] = experiment_id
        pred["model"] = model_name
        pred["feature_set"] = feature_set_name
        pred["candidate_filter"] = candidate_filter
        pred["test_movie"] = test_movie
        pred["best_C"] = np.nan
        pred["uses_manual_labels"] = False
        predictions.append(pred)

        summary = summarize_ranked_predictions(
            pred,
            model_name=model_name,
            feature_set=feature_set_name,
            candidate_filter=candidate_filter,
            test_movie=test_movie,
        )
        summary["experiment_id"] = experiment_id
        summary["uses_manual_labels"] = False
        summary["best_C"] = np.nan
        summaries.append(summary)

        coef = fold_ranker.coefficients(feature_cols)
        coef["experiment_id"] = experiment_id
        coef["model"] = model_name
        coef["feature_set"] = feature_set_name
        coef["candidate_filter"] = candidate_filter
        coef["test_movie"] = test_movie
        coefficients.append(coef)

    pred_all = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
    summary_df = pd.DataFrame(summaries)
    coef_all = pd.concat(coefficients, ignore_index=True) if coefficients else pd.DataFrame()

    if not pred_all.empty:
        overall = summarize_ranked_predictions(
            pred_all,
            model_name=model_name,
            feature_set=feature_set_name,
            candidate_filter=candidate_filter,
            test_movie="ALL",
        )
        overall["experiment_id"] = experiment_id
        overall["uses_manual_labels"] = False
        overall["best_C"] = np.nan
        summary_df = pd.concat([summary_df, pd.DataFrame([overall])], ignore_index=True)

    return pred_all, summary_df, coef_all


def run_single_experiment(
    candidates: pd.DataFrame,
    experiment: Mapping[str, object],
    feature_sets: Mapping[str, Sequence[str]],
    *,
    bio_weights: Mapping[str, float],
    self_supervised_cfg: Mapping[str, object],
    seed: int,
    C_values: Sequence[float],
    max_iter: int,
    class_weight: str | None,
    candidate_filter: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Dispatch one configured experiment to the appropriate evaluator."""
    experiment_id = str(experiment["id"])
    model_name = str(experiment["model"])
    feature_set_name = str(experiment["feature_set"])
    feature_cols = resolve_feature_cols(candidates, feature_set_name, feature_sets)

    if model_name in {"pairwise_logreg", "extra_trees", "extra_trees_normalized"}:
        return evaluate_supervised_lomo(
            candidates,
            feature_cols,
            experiment_id=experiment_id,
            model_name=model_name,
            feature_set_name=feature_set_name,
            candidate_filter=candidate_filter,
            seed=seed,
            C_values=C_values,
            max_iter=max_iter,
            class_weight=class_weight,
            tune_c=model_name == "pairwise_logreg",
        )

    if model_name in {"untrained_equal_energy", "untrained_bio_energy"}:
        ranker = build_label_free_ranker(
            model_name,
            bio_weights=bio_weights,
            seed=seed,
        )
        return evaluate_untrained_lomo(
            candidates,
            feature_cols,
            ranker,
            experiment_id=experiment_id,
            model_name=model_name,
            feature_set_name=feature_set_name,
            candidate_filter=candidate_filter,
        )

    if model_name == "self_supervised_consistency":
        ranker = build_label_free_ranker(
            model_name,
            seed=seed,
            self_supervised_cfg=self_supervised_cfg,
        )
        return evaluate_self_supervised_lomo(
            candidates,
            feature_cols,
            ranker,
            experiment_id=experiment_id,
            model_name=model_name,
            feature_set_name=feature_set_name,
            candidate_filter=candidate_filter,
        )

    raise KeyError(f"Unsupported experiment model {model_name!r}")
