"""Evaluation dispatch for the mother-ranking benchmark suite."""

from __future__ import annotations

from typing import Any, Mapping, Sequence, Tuple

import pandas as pd

from mother_assignment.experiments.label_free_ranking.evaluate import (
    evaluate_self_supervised_lomo,
    evaluate_supervised_lomo,
    evaluate_untrained_lomo,
    resolve_feature_cols,
)
from mother_assignment.experiments.label_free_ranking.rankers import (
    SelfSupervisedConsistencyRanker,
    build_label_free_ranker,
)

from .heuristic_rankers import RandomRanker, SingleFeatureRanker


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
    """Dispatch one benchmark experiment to the appropriate LOMO evaluator."""
    experiment_id = str(experiment["id"])
    model_name = str(experiment["model"])
    feature_set_name = str(experiment["feature_set"])
    feature_cols = resolve_feature_cols(candidates, feature_set_name, feature_sets)

    if model_name == "random":
        ranker = RandomRanker(seed=seed)
        return evaluate_untrained_lomo(
            candidates,
            feature_cols,
            ranker,
            experiment_id=experiment_id,
            model_name=model_name,
            feature_set_name=feature_set_name,
            candidate_filter=candidate_filter,
        )

    if model_name == "heuristic_single_feature":
        ranker = SingleFeatureRanker(
            feature=str(experiment["heuristic_feature"]),
            direction=(
                str(experiment["heuristic_direction"])
                if experiment.get("heuristic_direction") is not None
                else None
            ),
            scoring_mode=str(experiment.get("heuristic_scoring_mode", "percentile")),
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

    if model_name in {"pairwise_logreg", "logreg_classifier", "linear_svm", "extra_trees", "extra_trees_normalized"}:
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
            tune_c=model_name not in {"extra_trees", "extra_trees_normalized"},
        )

    if model_name in {"untrained_equal_energy", "untrained_bio_energy"}:
        ranker = build_label_free_ranker(model_name, bio_weights=bio_weights, seed=seed)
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

    raise KeyError(f"Unsupported benchmark model {model_name!r}")
