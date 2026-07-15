"""
Pairwise logistic ranker on train-fold-normalized interpretable features.

Uses the same feature-normalization policy as the non-linear classifiers, without
an additional StandardScaler on top of already-normalized values.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from pipeline.experiments.crop_detail_threshold.feature_normalization import (
    make_feature_preprocessor,
    prepare_xy,
    resolve_normalized_allowlist,
)
from pipeline.lineages.mother_assignment.models.data import events_with_manual_present
from pipeline.lineages.mother_assignment.models.evaluate import (
    event_top1_accuracy,
    summarize_ranked_predictions,
)


class NormalizedPairwiseLogisticRanker:
    """Pairwise logistic ranker on normalized candidate features."""

    model_name = "pairwise_logreg"

    def __init__(
        self,
        *,
        C: float = 1.0,
        seed: int = 7,
        max_iter: int = 100_000,
        feature_allowlist: list[str] | None = None,
    ):
        self.C = float(C)
        self.seed = int(seed)
        self.max_iter = int(max_iter)
        self.feature_allowlist = feature_allowlist
        self.preprocessor: Pipeline | None = None
        self.feature_cols: list[str] = []
        self.lr = LogisticRegression(
            C=self.C,
            solver="liblinear",
            class_weight=None,
            max_iter=self.max_iter,
            random_state=self.seed,
        )

    def _fit_preprocessor(self, train_df: pd.DataFrame) -> None:
        preprocessor, used = make_feature_preprocessor(
            train_df,
            feature_allowlist=self.feature_allowlist,
        )
        X_train, _ = prepare_xy(train_df, feature_allowlist=self.feature_allowlist)
        preprocessor.fit(X_train)
        self.preprocessor = preprocessor
        self.feature_cols = used

    def _transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.preprocessor is None:
            raise RuntimeError("Ranker must be fit before transform.")
        X, _ = prepare_xy(df, feature_allowlist=self.feature_allowlist)
        return self.preprocessor.transform(X)

    @staticmethod
    def build_pairwise_training_matrix(
        df: pd.DataFrame,
        ranker: "NormalizedPairwiseLogisticRanker",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Construct pairwise deltas, labels, and event-balanced weights."""
        labelled = events_with_manual_present(df)
        X_rows: list[np.ndarray] = []
        y_rows: list[int] = []
        w_rows: list[float] = []

        for _, g in labelled.groupby(["movie", "event_id"], sort=False):
            if g["is_manual_mother"].sum() != 1:
                continue
            X_g = ranker._transform(g)
            y = g["is_manual_mother"].astype(int).to_numpy()
            m_idx = int(np.where(y == 1)[0][0])
            x_m = X_g[m_idx]
            n_competitors = max(len(g) - 1, 1)
            pair_weight = 1.0 / (2.0 * n_competitors)

            for j in range(X_g.shape[0]):
                if j == m_idx:
                    continue
                delta = x_m - X_g[j]
                X_rows.append(delta)
                y_rows.append(1)
                w_rows.append(pair_weight)
                X_rows.append(-delta)
                y_rows.append(0)
                w_rows.append(pair_weight)

        if not X_rows:
            raise ValueError("No pairwise training examples could be constructed.")

        return (
            np.vstack(X_rows),
            np.asarray(y_rows, dtype=int),
            np.asarray(w_rows, dtype=float),
        )

    def fit(self, train_df: pd.DataFrame) -> "NormalizedPairwiseLogisticRanker":
        """Fit preprocessor on train rows, then pairwise logistic on normalized deltas."""
        self._fit_preprocessor(train_df)
        X_pair, y_pair, weights = self.build_pairwise_training_matrix(train_df, self)
        self.lr.fit(X_pair, y_pair, sample_weight=weights)
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Score candidates with pairwise utility on normalized features."""
        X_norm = self._transform(df)
        return self.lr.decision_function(X_norm).astype(float)

    def coefficients(self) -> pd.DataFrame:
        """Return learned coefficients aligned to normalized feature columns."""
        coef = self.lr.coef_.ravel()
        return pd.DataFrame(
            {"feature": list(self.feature_cols), "coefficient": coef},
        )


def score_and_rank_normalized(
    df: pd.DataFrame,
    ranker: NormalizedPairwiseLogisticRanker,
) -> pd.DataFrame:
    """Score and rank candidates within each event."""
    out = df.copy()
    out["model_score"] = ranker.score(out)
    out = out.sort_values(
        ["movie", "event_id", "model_score"],
        ascending=[True, True, False],
    ).copy()
    out["pred_rank"] = out.groupby(["movie", "event_id"]).cumcount() + 1
    return out


def choose_c_by_inner_lomo(
    train_df: pd.DataFrame,
    *,
    normalized_feature_set: str,
    C_values: Sequence[float],
    seed: int,
    max_iter: int,
) -> float:
    """Select C by inner leave-one-movie-out top-1 on normalized pairwise logreg."""
    feature_allowlist = resolve_normalized_allowlist(normalized_feature_set, train_df)
    movies = sorted(train_df["movie"].unique())
    if len(movies) < 3:
        return float(C_values[len(C_values) // 2])

    scored: list[tuple[float, float]] = []
    for C in C_values:
        fold_scores: list[float] = []
        for val_movie in movies:
            inner_train = train_df[train_df["movie"] != val_movie]
            inner_val = train_df[train_df["movie"] == val_movie]
            if inner_train["is_manual_mother"].nunique() < 2:
                continue

            ranker = NormalizedPairwiseLogisticRanker(
                C=float(C),
                seed=seed,
                max_iter=max_iter,
                feature_allowlist=feature_allowlist,
            )
            ranker.fit(inner_train)
            pred = score_and_rank_normalized(inner_val, ranker)
            fold_scores.append(event_top1_accuracy(pred))

        scored.append((float(np.nanmean(fold_scores)) if fold_scores else -1.0, float(C)))

    scored.sort(key=lambda x: (-x[0], x[1]))
    return scored[0][1]


def evaluate_normalized_pairwise_lomo(
    candidates: pd.DataFrame,
    *,
    normalized_feature_set: str,
    C_values: Sequence[float] = (0.001, 0.01, 0.1, 1.0, 10.0),
    seed: int = 7,
    max_iter: int = 100_000,
    tune_c: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Leave-one-movie-out evaluation for normalized pairwise logistic ranker."""
    labelled = events_with_manual_present(candidates)
    feature_allowlist = resolve_normalized_allowlist(normalized_feature_set, labelled)
    movies = sorted(labelled["movie"].unique())

    predictions: list[pd.DataFrame] = []
    summaries: list[dict] = []
    coefficients: list[pd.DataFrame] = []

    for test_movie in movies:
        train_df = labelled[labelled["movie"] != test_movie].copy()
        test_df = labelled[labelled["movie"] == test_movie].copy()
        if train_df["is_manual_mother"].nunique() < 2:
            continue

        best_C = (
            choose_c_by_inner_lomo(
                train_df,
                normalized_feature_set=normalized_feature_set,
                C_values=C_values,
                seed=seed,
                max_iter=max_iter,
            )
            if tune_c
            else float(C_values[0])
        )

        ranker = NormalizedPairwiseLogisticRanker(
            C=best_C,
            seed=seed,
            max_iter=max_iter,
            feature_allowlist=feature_allowlist,
        )
        ranker.fit(train_df)
        pred = score_and_rank_normalized(test_df, ranker)
        pred["model"] = "pairwise_logreg"
        pred["feature_set"] = normalized_feature_set
        pred["candidate_filter"] = "none"
        pred["test_movie"] = test_movie
        pred["best_C"] = best_C
        predictions.append(pred)

        summary = summarize_ranked_predictions(
            pred,
            model_name="pairwise_logreg",
            feature_set=normalized_feature_set,
            candidate_filter="none",
            test_movie=test_movie,
        )
        summary["best_C"] = best_C
        summaries.append(summary)

        coef = ranker.coefficients()
        coef["model"] = "pairwise_logreg"
        coef["feature_set"] = normalized_feature_set
        coef["candidate_filter"] = "none"
        coef["test_movie"] = test_movie
        coef["best_C"] = best_C
        coefficients.append(coef)

    pred_all = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
    summary = pd.DataFrame(summaries)
    coef_all = pd.concat(coefficients, ignore_index=True) if coefficients else pd.DataFrame()

    if not pred_all.empty:
        overall = summarize_ranked_predictions(
            pred_all,
            model_name="pairwise_logreg",
            feature_set=normalized_feature_set,
            candidate_filter="none",
            test_movie="ALL",
        )
        overall["best_C"] = np.nan
        summary = pd.concat([summary, pd.DataFrame([overall])], ignore_index=True)

    return pred_all, summary, coef_all
