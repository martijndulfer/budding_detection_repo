"""Mask-detail proxy metrics for seeded-detail sweep trials."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.metrics import event_features


def f1_score(recall: float, precision: float) -> float:
    if not math.isfinite(recall) or not math.isfinite(precision):
        return float("nan")
    denom = recall + precision
    if denom <= 0:
        return 0.0
    return 2.0 * recall * precision / denom


def compute_mask_detail_metrics(
    *,
    regions_csv: str | Path,
    budding_annotations_csv: str | Path,
) -> dict[str, Any]:
    """Aggregate mask/event detail proxies from linked detections."""
    regions = pd.read_csv(regions_csv)
    events = pd.read_csv(budding_annotations_csv)
    if regions.empty or events.empty:
        return {
            "mean_mask_area": float("nan"),
            "median_mask_area": float("nan"),
            "tiny_mask_fraction": float("nan"),
            "huge_mask_fraction": float("nan"),
            "mean_event_duration": float("nan"),
            "median_event_duration": float("nan"),
            "area_cv_within_tracks": float("nan"),
            "mean_perimeter_area_ratio": float("nan"),
            "n_detected_events": int(len(events)),
            "detail_score": float("nan"),
        }

    areas = pd.to_numeric(regions["area"], errors="coerce").dropna()
    feats = event_features(regions)
    durations = pd.to_numeric(events.get("duration", feats.get("duration")), errors="coerce").dropna()
    area_cv = pd.to_numeric(feats.get("area_cv"), errors="coerce").dropna()

    tiny_thr = 30.0
    huge_thr = 400.0
    tiny_frac = float((areas < tiny_thr).mean()) if len(areas) else float("nan")
    huge_frac = float((areas > huge_thr).mean()) if len(areas) else float("nan")
    mean_area = float(areas.mean()) if len(areas) else float("nan")
    median_area = float(areas.median()) if len(areas) else float("nan")
    mean_dur = float(durations.mean()) if len(durations) else float("nan")
    median_dur = float(durations.median()) if len(durations) else float("nan")
    mean_area_cv = float(area_cv.mean()) if len(area_cv) else float("nan")

    # Circle-equivalent perimeter/area ratio: P/A ≈ 2*sqrt(pi/A)
    perimeter_area = 2.0 * np.sqrt(np.pi / areas.clip(lower=1.0))
    mean_pa = float(perimeter_area.mean()) if len(perimeter_area) else float("nan")

    short_frac = float((durations <= 2).mean()) if len(durations) else 0.0
    detail_score = (
        2.0 * (tiny_frac if math.isfinite(tiny_frac) else 0.0)
        + 2.0 * (huge_frac if math.isfinite(huge_frac) else 0.0)
        + 1.5 * short_frac
        + 1.0 * (mean_area_cv if math.isfinite(mean_area_cv) else 0.0)
    )

    return {
        "mean_mask_area": mean_area,
        "median_mask_area": median_area,
        "tiny_mask_fraction": tiny_frac,
        "huge_mask_fraction": huge_frac,
        "mean_event_duration": mean_dur,
        "median_event_duration": median_dur,
        "area_cv_within_tracks": mean_area_cv,
        "mean_perimeter_area_ratio": mean_pa,
        "n_detected_events": int(len(events)),
        "detail_score": float(detail_score),
    }


def aggregate_detail_metrics(per_movie: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean detail metrics across movies (ignoring NaNs)."""
    keys = [
        "mean_mask_area",
        "median_mask_area",
        "tiny_mask_fraction",
        "huge_mask_fraction",
        "mean_event_duration",
        "median_event_duration",
        "area_cv_within_tracks",
        "mean_perimeter_area_ratio",
        "n_detected_events",
        "detail_score",
    ]
    out: dict[str, Any] = {}
    for key in keys:
        vals = [float(row[key]) for row in per_movie if key in row and math.isfinite(float(row[key]))]
        out[key] = float(np.mean(vals)) if vals else float("nan")
    out["n_detected_events"] = int(sum(int(row.get("n_detected_events", 0)) for row in per_movie))
    return out
