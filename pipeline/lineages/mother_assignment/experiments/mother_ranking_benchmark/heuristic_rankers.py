"""Simple heuristic and sanity-check rankers for benchmark comparisons."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mother_assignment.experiments.label_free_ranking.rankers import (
    event_percentile_evidence,
    feature_direction,
)
from mother_assignment.models.data import clean_feature_matrix


@dataclass
class RandomRanker:
    """Assign deterministic pseudo-random scores per candidate (sanity lower bound)."""

    seed: int = 7
    model_name: str = "random"
    uses_manual_labels: bool = False

    def fit(self, df: pd.DataFrame, feature_cols: list[str] | tuple[str, ...]) -> RandomRanker:
        return self

    def score(self, df: pd.DataFrame, feature_cols: list[str] | tuple[str, ...]) -> np.ndarray:
        clean_feature_matrix(df, feature_cols)
        scores = pd.Series(np.nan, index=df.index, dtype=float)
        for (movie, event_id), g in df.groupby(["movie", "event_id"], sort=False):
            fold_rng = np.random.default_rng(int(self.seed) + hash((str(movie), event_id)) % 10_000_000)
            scores.loc[g.index] = fold_rng.random(len(g))
        return scores.to_numpy(dtype=float)

    def coefficients(self, feature_cols: list[str] | tuple[str, ...]) -> pd.DataFrame:
        return pd.DataFrame({"feature": list(feature_cols), "coefficient": [0.0] * len(feature_cols)})


@dataclass
class SingleFeatureRanker:
    """Rank by one interpretable feature within each event.

    Default ``scoring_mode='percentile'`` matches label-free bio energy: rank candidates
    by within-event percentile evidence, not raw feature magnitude (which is poorly
    calibrated across events).
    """

    feature: str
    direction: str | None = None
    scoring_mode: str = "percentile"
    model_name: str = "heuristic_single_feature"
    uses_manual_labels: bool = False

    def _resolved_direction(self) -> str:
        if self.direction is not None:
            return self.direction
        return feature_direction(self.feature)

    def fit(self, df: pd.DataFrame, feature_cols: list[str] | tuple[str, ...]) -> SingleFeatureRanker:
        if self.feature not in df.columns:
            raise KeyError(f"Missing heuristic feature column: {self.feature}")
        return self

    def score(self, df: pd.DataFrame, feature_cols: list[str] | tuple[str, ...]) -> np.ndarray:
        clean_feature_matrix(df, [self.feature])
        direction = self._resolved_direction()
        scores = pd.Series(np.nan, index=df.index, dtype=float)

        if self.scoring_mode == "raw":
            values = pd.to_numeric(df[self.feature], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if direction == "lower":
                return -values
            return values

        for (_, _), g in df.groupby(["movie", "event_id"], sort=False):
            evidence = event_percentile_evidence(g[self.feature], direction)
            scores.loc[g.index] = evidence
        return scores.to_numpy(dtype=float)

    def coefficients(self, feature_cols: list[str] | tuple[str, ...]) -> pd.DataFrame:
        sign = -1.0 if self.direction == "lower" else 1.0
        rows = [{"feature": f, "coefficient": sign if f == self.feature else 0.0} for f in feature_cols]
        return pd.DataFrame(rows)
