"""
Trainable rankers for event-candidate mother assignment.

All rankers expose the same minimal interface:

    fit(df, feature_cols)
    score(df, feature_cols) -> np.ndarray
    coefficients(feature_cols) -> pd.DataFrame

At inference time, scores are ranked within each event.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .data import clean_feature_matrix, events_with_manual_present
from .feature_normalization import (
    NORMALIZED_FEATURE_SET_THESIS13,
    event_balanced_weights,
    make_feature_preprocessor,
    prepare_xy,
    resolve_normalized_allowlist,
)


@dataclass
class RankerConfig:
    """Hyperparameters shared by supported ranker implementations."""

    C: float = 1.0
    max_iter: int = 100000
    seed: int = 7
    class_weight: str | None = "balanced"
    svm_loss: str = "squared_hinge"
    svm_dual: str | bool = "auto"


class BaseRanker:
    """Minimal interface expected by evaluation and production ranking code."""

    model_name = "base"

    def fit(self, df: pd.DataFrame, feature_cols: Sequence[str]) -> "BaseRanker":
        """Fit ranker parameters from candidate rows and selected feature columns."""
        raise NotImplementedError

    def score(self, df: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
        """Return real-valued ranking scores for each candidate row in ``df``."""
        raise NotImplementedError

    def coefficients(self, feature_cols: Sequence[str]) -> pd.DataFrame:
        """Return per-feature model coefficients for interpretation/debugging."""
        raise NotImplementedError


class CandidateLogisticClassifier(BaseRanker):
    """Row-wise logistic classifier used as a candidate ranker."""

    model_name = "logreg_classifier"

    def __init__(self, config: RankerConfig | None = None):
        """Initialize a standardized logistic-regression candidate scorer."""
        self.config = config or RankerConfig()
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=float(self.config.C),
                solver="liblinear",
                class_weight=self.config.class_weight,
                max_iter=int(self.config.max_iter),
                random_state=int(self.config.seed),
            ),
        )

    def fit(self, df: pd.DataFrame, feature_cols: Sequence[str]) -> "CandidateLogisticClassifier":
        """Train logistic classifier on ``is_manual_mother`` labels."""
        X = clean_feature_matrix(df, feature_cols)
        y = df["is_manual_mother"].astype(int)
        self.model.fit(X, y)
        return self

    def score(self, df: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
        """Score candidates with logistic decision function (higher is better)."""
        X = clean_feature_matrix(df, feature_cols)
        return self.model.decision_function(X).astype(float)

    def coefficients(self, feature_cols: Sequence[str]) -> pd.DataFrame:
        """Expose learned logistic coefficients aligned to ``feature_cols``."""
        lr = self.model.named_steps["logisticregression"]
        coef = lr.coef_.ravel()
        return pd.DataFrame({"feature": list(feature_cols), "coefficient": coef})


class CandidateLinearSVM(BaseRanker):
    """Row-wise LinearSVC classifier used as a candidate ranker."""

    model_name = "linear_svm"

    def __init__(self, config: RankerConfig | None = None):
        """Initialize a standardized linear-SVM candidate scorer."""
        self.config = config or RankerConfig()
        self.model = make_pipeline(
            StandardScaler(),
            LinearSVC(
                C=float(self.config.C),
                loss=str(self.config.svm_loss),
                dual=self.config.svm_dual,
                class_weight=self.config.class_weight,
                max_iter=int(self.config.max_iter),
                random_state=int(self.config.seed),
            ),
        )

    def fit(self, df: pd.DataFrame, feature_cols: Sequence[str]) -> "CandidateLinearSVM":
        """Train linear SVM on ``is_manual_mother`` labels."""
        X = clean_feature_matrix(df, feature_cols)
        y = df["is_manual_mother"].astype(int)
        self.model.fit(X, y)
        return self

    def score(self, df: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
        """Score candidates with SVM decision function (higher is better)."""
        X = clean_feature_matrix(df, feature_cols)
        return self.model.decision_function(X).astype(float)

    def coefficients(self, feature_cols: Sequence[str]) -> pd.DataFrame:
        """Expose learned linear-SVM coefficients aligned to ``feature_cols``."""
        svm = self.model.named_steps["linearsvc"]
        coef = svm.coef_.ravel()
        return pd.DataFrame({"feature": list(feature_cols), "coefficient": coef})


class PairwiseLogisticRanker(BaseRanker):
    """Pairwise logistic ranker trained on manual-minus-competitor differences.

    For each labelled event, the manual mother row is paired against every other
    candidate row. The model sees both positive and negative difference examples:

        x_manual - x_competitor -> 1
        x_competitor - x_manual -> 0

    At inference time, the learned linear utility is applied directly to each
    candidate feature vector and candidates are ranked by utility.
    """

    model_name = "pairwise_logreg"

    def __init__(self, config: RankerConfig | None = None):
        """Initialize pairwise logistic model over candidate feature differences."""
        self.config = config or RankerConfig()
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=float(self.config.C),
                solver="liblinear",
                class_weight=None,
                max_iter=int(self.config.max_iter),
                random_state=int(self.config.seed),
            ),
        )

    @staticmethod
    def build_pairwise_training_matrix(
        df: pd.DataFrame,
        feature_cols: Sequence[str],
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Construct pairwise delta features and labels from manually labelled events."""
        labelled = events_with_manual_present(df)
        X_rows: List[np.ndarray] = []
        y_rows: List[int] = []

        for _, g in labelled.groupby(["movie", "event_id"], sort=False):
            if g["is_manual_mother"].sum() != 1:
                continue
            X = clean_feature_matrix(g, feature_cols).to_numpy(dtype=float)
            y = g["is_manual_mother"].astype(int).to_numpy()
            m_idx = int(np.where(y == 1)[0][0])
            x_m = X[m_idx]
            for j in range(X.shape[0]):
                if j == m_idx:
                    continue
                delta = x_m - X[j]
                X_rows.append(delta)
                y_rows.append(1)
                X_rows.append(-delta)
                y_rows.append(0)

        if not X_rows:
            raise ValueError("No pairwise training examples could be constructed.")

        X_pair = pd.DataFrame(np.vstack(X_rows), columns=list(feature_cols))
        y_pair = np.asarray(y_rows, dtype=int)
        return X_pair, y_pair

    def fit(self, df: pd.DataFrame, feature_cols: Sequence[str]) -> "PairwiseLogisticRanker":
        """Fit pairwise logistic model from event-level positive/negative pairs."""
        X_pair, y_pair = self.build_pairwise_training_matrix(df, feature_cols)
        self.model.fit(X_pair, y_pair)
        return self

    def score(self, df: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
        """Score each candidate using learned pairwise utility weights."""
        # The pairwise model is linear in feature differences, so applying its
        # decision function to raw candidate features gives a valid utility up
        # to an arbitrary constant.
        X = clean_feature_matrix(df, feature_cols)
        return self.model.decision_function(X).astype(float)

    def coefficients(self, feature_cols: Sequence[str]) -> pd.DataFrame:
        """Expose learned pairwise logistic coefficients aligned to ``feature_cols``."""
        lr = self.model.named_steps["logisticregression"]
        coef = lr.coef_.ravel()
        return pd.DataFrame({"feature": list(feature_cols), "coefficient": coef})


class NormalizedExtraTreesRanker(BaseRanker):
    """ExtraTrees on train-fold-normalized thesis interpretable features."""

    model_name = "extra_trees"
    normalized_feature_set = NORMALIZED_FEATURE_SET_THESIS13

    def __init__(self, config: RankerConfig | None = None):
        self.config = config or RankerConfig()
        self.preprocessor = None
        self.feature_cols: list[str] = []
        self.classifier = ExtraTreesClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            class_weight=None,
            random_state=int(self.config.seed),
            n_jobs=1,
        )

    def fit(self, df: pd.DataFrame, feature_cols: Sequence[str]) -> "NormalizedExtraTreesRanker":
        """Fit normalization policy on train rows, then ExtraTrees with event-balanced weights."""
        allowlist = list(feature_cols)
        preprocessor, used = make_feature_preprocessor(df, feature_allowlist=allowlist)
        X_train, y_train = prepare_xy(df, feature_allowlist=allowlist)
        preprocessor.fit(X_train)
        self.preprocessor = preprocessor
        self.feature_cols = used
        weights = event_balanced_weights(df)
        X_norm = preprocessor.transform(X_train)
        self.classifier.fit(X_norm, y_train, sample_weight=weights)
        return self

    def score(self, df: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
        """Return positive-class probabilities for ranking."""
        if self.preprocessor is None:
            raise RuntimeError("Ranker must be fit before scoring.")
        X, _ = prepare_xy(df, feature_allowlist=list(feature_cols))
        X_norm = self.preprocessor.transform(X)
        return self.classifier.predict_proba(X_norm)[:, 1].astype(float)

    def coefficients(self, feature_cols: Sequence[str]) -> pd.DataFrame:
        """Return Gini feature importances aligned to normalized feature columns."""
        if not self.feature_cols:
            return pd.DataFrame(columns=["feature", "coefficient"])
        return pd.DataFrame(
            {
                "feature": list(self.feature_cols),
                "coefficient": self.classifier.feature_importances_.astype(float),
            }
        )


def model_uses_c_tuning(model_name: str) -> bool:
    """Return whether inner-LOMO should tune a regularization ``C`` hyperparameter."""
    return model_name not in {"extra_trees", "extra_trees_normalized"}


def build_ranker(
    model_name: str,
    *,
    C: float = 1.0,
    max_iter: int = 100000,
    seed: int = 7,
    class_weight: str | None = "balanced",
    svm_loss: str = "squared_hinge",
    svm_dual: str | bool = "auto",
) -> BaseRanker:
    """Factory for rankers."""
    cfg = RankerConfig(
        C=C,
        max_iter=max_iter,
        seed=seed,
        class_weight=class_weight,
        svm_loss=svm_loss,
        svm_dual=svm_dual,
    )

    if model_name in {"logreg", "logreg_classifier", "candidate_logreg"}:
        return CandidateLogisticClassifier(cfg)
    if model_name in {"svm", "linear_svm", "candidate_svm"}:
        return CandidateLinearSVM(cfg)
    if model_name in {"pairwise_logreg", "pairwise"}:
        return PairwiseLogisticRanker(cfg)
    if model_name in {"extra_trees", "extra_trees_normalized"}:
        return NormalizedExtraTreesRanker(cfg)

    raise KeyError(
        f"Unknown model {model_name!r}. "
        "Use one of: logreg_classifier, linear_svm, pairwise_logreg, extra_trees."
    )
