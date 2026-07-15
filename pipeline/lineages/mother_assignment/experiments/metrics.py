"""Shared event-level ranking metrics for validation experiment outputs."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd


def _label_col(df: pd.DataFrame) -> str:
    """Choose manual-label indicator column from available schema variants."""
    if "is_hidden_manual_mother" in df.columns:
        return "is_hidden_manual_mother"
    if "is_manual_mother" in df.columns:
        return "is_manual_mother"
    raise KeyError("Prediction table needs is_manual_mother or is_hidden_manual_mother")


def _manual_event_col(df: pd.DataFrame) -> str:
    """Choose event-has-label flag column, or ``__all__`` when not provided."""
    if "event_has_hidden_manual" in df.columns:
        return "event_has_hidden_manual"
    if "event_has_manual" in df.columns:
        return "event_has_manual"
    return "__all__"


def labelled_events(df: pd.DataFrame) -> pd.DataFrame:
    """Return only rows belonging to labelled events under current schema."""
    event_col = _manual_event_col(df)
    if event_col == "__all__":
        return df.copy()
    return df[pd.to_numeric(df[event_col], errors="coerce").fillna(0).astype(int) == 1].copy()


def topk_accuracy(pred: pd.DataFrame, k: int) -> float:
    """Compute top-k event accuracy from ranked prediction rows."""
    if "pred_rank" not in pred.columns:
        raise KeyError("Prediction table needs pred_rank")
    ycol = _label_col(pred)
    lab = labelled_events(pred)
    if lab.empty:
        return float("nan")
    per_event = (
        lab[lab["pred_rank"] <= int(k)]
        .groupby(["movie", "event_id"])[ycol]
        .max()
    )
    return float(per_event.mean()) if len(per_event) else float("nan")


def candidate_recall(pred: pd.DataFrame) -> float:
    """Compute fraction of labelled events retaining a manual candidate row."""
    ycol = _label_col(pred)
    lab = labelled_events(pred)
    if lab.empty:
        return float("nan")
    per_event = lab.groupby(["movie", "event_id"])[ycol].max()
    return float(per_event.mean()) if len(per_event) else float("nan")


def summarize_prediction_table(pred: pd.DataFrame, prefix: str = "") -> Dict[str, float]:
    """Return a compact metrics dictionary for one prediction table."""
    lab = labelled_events(pred)
    n_events = int(lab.groupby(["movie", "event_id"]).ngroups) if not lab.empty else 0
    mean_candidates = (
        float(lab.groupby(["movie", "event_id"]).size().mean()) if n_events else float("nan")
    )
    recall = candidate_recall(pred)
    top1 = topk_accuracy(pred, 1)
    top2 = topk_accuracy(pred, 2)
    top3 = topk_accuracy(pred, 3)
    out = {
        f"{prefix}n_events": n_events,
        f"{prefix}mean_candidates_per_event": mean_candidates,
        f"{prefix}candidate_recall": recall,
        f"{prefix}top1_accuracy": top1,
        f"{prefix}top2_accuracy": top2,
        f"{prefix}top3_accuracy": top3,
        f"{prefix}strict_top1_estimate": recall * top1 if np.isfinite(recall) and np.isfinite(top1) else float("nan"),
        f"{prefix}strict_top2_estimate": recall * top2 if np.isfinite(recall) and np.isfinite(top2) else float("nan"),
    }
    return out


def event_correctness(pred: pd.DataFrame, k: int = 1) -> pd.DataFrame:
    """Return one row per event with binary top-k correctness."""
    ycol = _label_col(pred)
    lab = labelled_events(pred)
    if lab.empty:
        return pd.DataFrame(columns=["movie", "event_id", f"top{k}_correct"])
    rows = (
        lab[lab["pred_rank"] <= int(k)]
        .groupby(["movie", "event_id"])[ycol]
        .max()
        .reset_index()
        .rename(columns={ycol: f"top{k}_correct"})
    )
    rows[f"top{k}_correct"] = rows[f"top{k}_correct"].astype(int)
    return rows
