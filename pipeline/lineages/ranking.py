"""Shared ranking: sort by score, margin vs runner-up, confidence, status."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd


def rank_top_with_margin(
    cand_df: pd.DataFrame,
    score_col: str,
    margin_threshold: float,
    absolute_quality_fn: Callable[[pd.Series], float],
) -> tuple[pd.Series, float, str, pd.DataFrame]:
    """
    Sort by ``score_col`` descending; compute confidence = max(0, margin) + quality(best).

    ``margin`` is best[score_col] minus runner-up score (or best - 1 if alone).
    ``status`` is ``ambiguous`` when margin < ``margin_threshold``.
    """
    ranked = cand_df.sort_values(score_col, ascending=False).reset_index(drop=True)
    best = ranked.iloc[0]
    second_score = (
        float(ranked.iloc[1][score_col]) if len(ranked) > 1 else float(best[score_col]) - 1.0
    )
    margin = float(best[score_col] - second_score)
    absolute_quality = float(absolute_quality_fn(best))
    confidence = float(max(0.0, margin) + absolute_quality)
    status = "ok" if margin >= margin_threshold else "ambiguous"
    return best, confidence, status, ranked


def daughter_absolute_quality(row: pd.Series) -> float:
    """Compute absolute daughter quality from overlap and temporal-presence features."""
    return (
        0.5 * float(row["mean_overlap"])
        + 0.3 * float(row["max_overlap"])
        + 0.2 * float(row["consistent_presence"])
    )
