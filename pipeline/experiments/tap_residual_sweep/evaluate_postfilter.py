"""Post-TrackPy event filtering from cached regions.csv (no mask re-preprocess)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.bud_preprocess_optimization import cross_movie_metrics
from pipeline.experiments.bud_detection_sweep.postfilter import evaluate_postfilter_trial

logger = logging.getLogger(__name__)


def resolve_postfilter_params(
    trial_params: Mapping[str, Any],
    *,
    tp_reference: Mapping[str, Any],
    base_postfilter: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Expand grid params into concrete postfilter thresholds."""
    pf = dict(base_postfilter or {})
    pf.update(dict(trial_params))

    factor = float(pf.pop("min_mean_area_factor", 0.0))
    if factor > 0:
        median_area = float(tp_reference.get("median_mean_area", float("nan")))
        if not (median_area > 0):
            raise ValueError("Cannot apply min_mean_area_factor without TP median_mean_area")
        pf["min_mean_area"] = factor * median_area

    global_factor = float(pf.pop("min_global_mean_area_factor", 0.0))
    if global_factor > 0:
        global_mean = float(tp_reference.get("global_detection_mean_area", float("nan")))
        if global_mean > 0:
            current = float(pf.get("min_mean_area", 0.0))
            pf["min_mean_area"] = max(current, global_factor * global_mean)

    return pf


def evaluate_postfilter_grid_trial(
    *,
    trial_id: int,
    trial_params: Mapping[str, Any],
    movies: Sequence,
    anchor_trial_dir: str | Path,
    tp_reference: Mapping[str, Any],
    out_dir: str | Path,
    max_dist: float,
    max_dt: float,
    export_event_labels: bool = False,
) -> dict[str, Any]:
    """Run one postfilter grid point against anchor ``regions.csv`` files."""
    postfilter = resolve_postfilter_params(trial_params, tp_reference=tp_reference)
    trial_dir = Path(out_dir) / f"postfilter_{trial_id:03d}"

    result = evaluate_postfilter_trial(
        movies=movies,
        anchor_trial_dir=anchor_trial_dir,
        postfilter_params={"postfilter": postfilter},
        trial_dir=trial_dir,
        max_dist=max_dist,
        max_dt=max_dt,
        export_event_labels=export_event_labels,
    )
    aggregate = result["aggregate"]
    row: dict[str, Any] = {
        "trial_id": int(trial_id),
        "phase": "postfilter",
        "anchor_trial_dir": str(anchor_trial_dir),
        "trial_dir": str(trial_dir),
        "postfilter": postfilter,
        "R_macro": float(aggregate["R_macro"]),
        "P_macro": float(aggregate["P_macro"]),
        "R_micro": float(aggregate["R_micro"]),
        "P_micro": float(aggregate["P_micro"]),
        "R_min": float(aggregate["R_min"]),
        "P_min": float(aggregate["P_min"]),
        "true_positives": int(aggregate["true_positives"]),
        "false_negatives": int(aggregate["false_negatives"]),
        "false_positives": int(aggregate["false_positives"]),
        **{k: v for k, v in trial_params.items() if k not in postfilter},
    }
    for movie_summary in aggregate["per_movie"]:
        movie = str(movie_summary["movie"])
        row[f"{movie}_recall"] = float(movie_summary["recall"])
        row[f"{movie}_precision"] = float(movie_summary["precision"])
        row[f"{movie}_fp"] = int(movie_summary["false_positives"])

    (trial_dir / "trial_metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    logger.info(
        "Postfilter trial %03d: min_mean_area=%.1f max_area_cv=%s min_duration=%s | "
        "R_macro=%.3f P_macro=%.3f FP=%d",
        trial_id,
        float(postfilter.get("min_mean_area", 0.0)),
        postfilter.get("max_area_cv"),
        postfilter.get("min_duration"),
        row["R_macro"],
        row["P_macro"],
        row["false_positives"],
    )
    return row
