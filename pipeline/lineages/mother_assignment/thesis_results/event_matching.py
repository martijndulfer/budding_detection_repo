"""Hungarian event matching between predicted and ground-truth budding timelines."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from pipeline.experiments.crop_detail_threshold.research_inference.budfinder_plots import (
    aggregate_match_stats,
    extract_gt_mother_bud_frames,
    extract_pred_mother_bud_frames,
)


def hungarian_match_from_predictions(
    candidate_pred: pd.DataFrame,
    *,
    max_dt: int = 1,
    crop_detail: str,
    track_version: str,
    model: str,
    feature_set: str,
    candidate_filter: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    gt = extract_gt_mother_bud_frames_from_ranked(candidate_pred)
    pred = extract_pred_mother_bud_frames_from_ranked(candidate_pred)
    stats, events = aggregate_match_stats(gt, pred, max_dt=max_dt)
    meta = {
        "crop_detail": crop_detail,
        "track_version": track_version,
        "model": model,
        "feature_set": feature_set,
        "candidate_filter": candidate_filter,
        "max_dt": max_dt,
    }
    summary = pd.DataFrame([{**stats.to_dict(), **meta}])
    if not events.empty:
        events = events.assign(**meta)
    return summary, events


def extract_gt_mother_bud_frames_from_ranked(pred: pd.DataFrame) -> pd.DataFrame:
    manual = pred.loc[pred.get("is_manual_mother", 0).astype(int) == 1].copy()
    if manual.empty:
        manual = pred.loc[pred.get("event_has_manual", 0).astype(int) == 1].copy()
    manual = manual.dropna(subset=["manual_mother_cell_id", "t_birth"])
    out = (
        manual.groupby(["movie", "manual_mother_cell_id", "event_id"], as_index=False)["t_birth"]
        .first()
        .rename(columns={"manual_mother_cell_id": "mother_cell_id"})
    )
    out["mother_cell_id"] = out["mother_cell_id"].astype(int)
    out["t_birth"] = out["t_birth"].astype(int)
    return out


def extract_pred_mother_bud_frames_from_ranked(pred: pd.DataFrame) -> pd.DataFrame:
    top1 = pred.loc[pred["pred_rank"] == 1].copy()
    top1 = top1.dropna(subset=["candidate_cell_id", "t_birth"])
    out = top1[["movie", "candidate_cell_id", "event_id", "t_birth"]].copy()
    out = out.rename(columns={"candidate_cell_id": "mother_cell_id"})
    out["mother_cell_id"] = out["mother_cell_id"].astype(int)
    out["t_birth"] = out["t_birth"].astype(int)
    return out.drop_duplicates(subset=["movie", "mother_cell_id", "event_id"])


def write_hungarian_outputs(
    *,
    out_dir: Path,
    candidate_pred: pd.DataFrame,
    max_dt: int,
    crop_detail: str,
    track_version: str,
    model: str,
    feature_set: str,
    candidate_filter: str,
) -> None:
    summary, events = hungarian_match_from_predictions(
        candidate_pred,
        max_dt=max_dt,
        crop_detail=crop_detail,
        track_version=track_version,
        model=model,
        feature_set=feature_set,
        candidate_filter=candidate_filter,
    )
    summary.to_csv(out_dir / "hungarian_event_matching_summary.csv", index=False)
    events.to_csv(out_dir / "hungarian_event_matching_events.csv", index=False)
