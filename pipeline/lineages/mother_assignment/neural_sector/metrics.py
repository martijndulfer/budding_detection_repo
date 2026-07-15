"""Evaluation metrics for sector-phase mother ranking."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def event_topk_accuracy(pred: pd.DataFrame, k: int) -> float:
    """Top-k mother accuracy from ranked candidate importance rows."""
    labelled = pred[pred["event_has_manual"] == 1].copy()
    if labelled.empty:
        return float("nan")
    hits = (
        labelled[labelled["pred_rank"] <= k]
        .groupby(["movie", "event_id"])["is_manual_mother"]
        .max()
    )
    return float(hits.mean()) if len(hits) else float("nan")


def summarize_mother_attribution(pred: pd.DataFrame) -> Dict[str, Any]:
    """Aggregate mother-attribution metrics aligned with interpretable rankers."""
    labelled = pred[pred["event_has_manual"] == 1].copy()
    if labelled.empty:
        return {
            "n_events": 0,
            "mean_candidates_per_event": np.nan,
            "candidate_recall": np.nan,
            "top1_accuracy": np.nan,
            "top2_accuracy": np.nan,
            "top3_accuracy": np.nan,
        }

    per_event = labelled.groupby(["movie", "event_id"])
    recall = float(labelled.groupby(["movie", "event_id"])["is_manual_mother"].max().mean())
    return {
        "n_events": int(per_event.ngroups),
        "mean_candidates_per_event": float(per_event.size().mean()),
        "candidate_recall": recall,
        "top1_accuracy": event_topk_accuracy(pred, 1),
        "top2_accuracy": event_topk_accuracy(pred, 2),
        "top3_accuracy": event_topk_accuracy(pred, 3),
    }
