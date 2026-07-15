"""Accuracy, recall, confidence, and interval metrics."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from mother_assignment.experiments.metrics import summarize_prediction_table, topk_accuracy
from mother_assignment.validation.margin_calibration import write_margin_calibration_artifacts

logger = logging.getLogger(__name__)


def _meta_cols(crop_detail: str, track_version: str, model: str, feature_set: str, candidate_filter: str) -> Dict[str, str]:
    return {
        "crop_detail": crop_detail,
        "track_version": track_version,
        "model": model,
        "feature_set": feature_set,
        "candidate_filter": candidate_filter,
    }


def per_movie_accuracy_table(
    pred: pd.DataFrame,
    *,
    crop_detail: str,
    track_version: str,
    model: str,
    feature_set: str,
    candidate_filter: str,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    meta = _meta_cols(crop_detail, track_version, model, feature_set, candidate_filter)
    for movie, g in pred.groupby("movie", sort=True):
        s = summarize_prediction_table(g)
        rows.append({"movie": movie, **s, **meta})
    if rows:
        pooled = summarize_prediction_table(pred)
        rows.append({"movie": "ALL", **pooled, **meta})
    return pd.DataFrame(rows)


def compute_e2e_recall(
    *,
    bud_recall: Optional[float],
    candidate_recall: float,
    top1: float,
    top2: float,
) -> Dict[str, float]:
    if bud_recall is None or not np.isfinite(bud_recall):
        logger.warning("bud_recall unavailable; e2e metrics set to NaN")
        return {"e2e_top1": float("nan"), "e2e_top2": float("nan")}
    return {
        "e2e_top1": float(bud_recall * candidate_recall * top1),
        "e2e_top2": float(bud_recall * candidate_recall * top2),
    }


def write_condition_metrics(
    *,
    out_dir: Path,
    candidate_pred: pd.DataFrame,
    event_pred: pd.DataFrame,
    crop_detail: str,
    track_version: str,
    model: str,
    feature_set: str,
    candidate_filter: str,
    candidate_recall_value: Optional[float] = None,
    candidate_recall_details: Optional[Dict[str, Any]] = None,
    bud_recall: Optional[float] = None,
) -> dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = _meta_cols(crop_detail, track_version, model, feature_set, candidate_filter)

    acc = per_movie_accuracy_table(
        candidate_pred,
        crop_detail=crop_detail,
        track_version=track_version,
        model=model,
        feature_set=feature_set,
        candidate_filter=candidate_filter,
    )
    acc.to_csv(out_dir / "per_movie_accuracy.csv", index=False)
    pooled = acc[acc["movie"] == "ALL"].copy()
    pooled.to_csv(out_dir / "pooled_accuracy.csv", index=False)

    if candidate_recall_value is not None or candidate_recall_details:
        recall_row: Dict[str, Any] = {**meta}
        if candidate_recall_value is not None:
            recall_row["candidate_recall"] = candidate_recall_value
        if candidate_recall_details:
            recall_row.update(candidate_recall_details)
        pd.DataFrame([recall_row]).to_csv(
            out_dir / "candidate_recall.csv",
            index=False,
        )

    e2e = compute_e2e_recall(
        bud_recall=bud_recall,
        candidate_recall=float(candidate_recall_value) if candidate_recall_value is not None else float("nan"),
        top1=float(pooled["top1_accuracy"].iloc[0]) if not pooled.empty else float("nan"),
        top2=float(pooled["top2_accuracy"].iloc[0]) if not pooled.empty else float("nan"),
    )
    pd.DataFrame([{**e2e, **meta}]).to_csv(out_dir / "e2e_recall.csv", index=False)

    margin_paths = write_margin_calibration_artifacts(
        out_dir,
        candidate_pred=candidate_pred,
        event_pred=event_pred,
        meta=meta,
        title_prefix=f"{crop_detail} / {track_version} / {model}",
        write_plots=True,
    )

    if not event_pred.empty and "top1_correct" in event_pred.columns:
        hi = event_pred[event_pred.get("confidence_bin", pd.Series(dtype=str)) == "very_high"]
        summary_row = {
            "high_confidence_correct": int(hi["top1_correct"].sum()) if not hi.empty else 0,
            "high_confidence_wrong": int((1 - hi["top1_correct"]).sum()) if not hi.empty else 0,
            "low_margin_ambiguous": int(
                (event_pred["top1_minus_top2_margin"] < 0.5).sum()
            )
            if "top1_minus_top2_margin" in event_pred.columns
            else 0,
            **meta,
        }
        pd.DataFrame([summary_row]).to_csv(out_dir / "confidence_high_low_summary.csv", index=False)

    return margin_paths


def training_curve_from_combo_summary(
    combo_summary: pd.DataFrame,
    *,
    crop_detail: str,
    track_version: str,
) -> pd.DataFrame:
    if combo_summary.empty:
        return pd.DataFrame()
    df = combo_summary.copy()
    if "n_train_movies" not in df.columns and "train_movies" in df.columns:
        df["n_train_movies"] = df["train_movies"].astype(str).str.split("+").str.len()
    if "n_events" in df.columns:
        df["n_labelled_training_events_proxy"] = df["n_events"]
    agg = (
        df.groupby("n_train_movies", as_index=False)
        .agg(
            top1_accuracy=("top1_accuracy", "mean"),
            top2_accuracy=("top2_accuracy", "mean"),
            top3_accuracy=("top3_accuracy", "mean"),
            n_splits=("split_id", "nunique") if "split_id" in df.columns else ("heldout_k", "count"),
        )
    )
    agg["crop_detail"] = crop_detail
    agg["track_version"] = track_version
    return agg
