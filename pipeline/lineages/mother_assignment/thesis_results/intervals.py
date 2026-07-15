"""Budding interval metrics (begin-begin and end-begin)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from pipeline.experiments.crop_detail_threshold.research_inference.metrics import (
    bud_event_span_table,
    compute_inter_budding_intervals,
    summarize_inter_budding_interval_distributions,
)
from pipeline.validation_paths import resolve_bud_regions_csv

from .bud_recall import resolve_movie_eval_dir
from .config import ThesisResultsConfig
from .discovery import ConditionInputs

logger = logging.getLogger(__name__)


def load_condition_bud_event_spans(
    cfg: ThesisResultsConfig,
    inputs: ConditionInputs,
) -> Optional[pd.DataFrame]:
    """Pool Step-4/5 bud region detections across movies (same source as Step 8)."""
    parts: list[pd.DataFrame] = []
    for movie in cfg.data.movies:
        try:
            eval_dir = resolve_movie_eval_dir(
                cfg,
                crop_detail=inputs.crop_detail,
                movie=movie,
            )
            regions_path = resolve_bud_regions_csv(eval_dir)
            if not regions_path.is_file():
                logger.warning(
                    "Missing bud regions for %s / %s / %s: %s",
                    inputs.crop_detail,
                    inputs.track_version,
                    movie,
                    regions_path,
                )
                continue
            regions = pd.read_csv(regions_path)
            if "movie" not in regions.columns:
                regions = regions.assign(movie=movie)
            else:
                regions = regions.copy()
                regions["movie"] = regions["movie"].astype(str)
            parts.append(regions)
        except Exception as exc:
            logger.warning(
                "Could not load bud regions for %s / %s / %s: %s",
                inputs.crop_detail,
                inputs.track_version,
                movie,
                exc,
            )
    if not parts:
        return None
    spans = bud_event_span_table(pd.concat(parts, ignore_index=True))
    return spans if not spans.empty else None


def write_interval_metrics(
    *,
    event_pred: pd.DataFrame,
    out_dir: Path,
    frame_interval_min: float,
    crop_detail: str,
    track_version: str,
    model: str,
    feature_set: str,
    candidate_filter: str,
    bud_event_spans: Optional[pd.DataFrame] = None,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if event_pred.empty:
        return
    intervals = compute_inter_budding_intervals(
        event_pred,
        frame_interval_min=frame_interval_min,
        confidence_tier="all",
        bud_event_spans=bud_event_spans,
    )
    meta = {
        "crop_detail": crop_detail,
        "track_version": track_version,
        "model": model,
        "feature_set": feature_set,
        "candidate_filter": candidate_filter,
    }
    if not intervals.empty:
        intervals = intervals.assign(**meta)
        bb = intervals.dropna(subset=["inter_budding_interval_birth_to_birth_frames"])
        eb = intervals.dropna(subset=["inter_budding_interval_end_to_begin_frames"])
        if not bb.empty:
            bb.to_csv(out_dir / "budding_intervals_begin_begin.csv", index=False)
        if not eb.empty:
            eb.to_csv(out_dir / "budding_intervals_end_begin.csv", index=False)
    summary = summarize_inter_budding_interval_distributions(intervals)
    (out_dir / "budding_interval_summary.json").write_text(
        json.dumps({**summary, **meta}, indent=2, default=str),
        encoding="utf-8",
    )
