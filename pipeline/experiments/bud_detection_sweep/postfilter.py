"""Cheap post-TrackPy filtering from cached ``regions.csv`` (no re-preprocess)."""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from pipeline.bud_event_labels import export_labeled_events_for_trial
from pipeline.bud_preprocess_optimization import (
    MovieEvalSpec,
    cross_movie_metrics,
    validate_movie_specs,
    _compare_or_zero_summary,
)
from pipeline.experiments.bud_detection_sweep.objective import compute_objective, reference_event_count
from pipeline.metrics import event_features, summarize_events

logger = logging.getLogger(__name__)

POSTFILTER_BOUNDS: dict[str, tuple[float, float] | tuple[int, int]] = {
    "min_duration": (1, 5),
    "max_velocity": (2.0, 10.0),
    "max_area_cv": (0.5, 3.0),
    "max_gap": (1, 8),
    "min_density": (0.15, 1.0),
    "min_mean_area": (2.0, 40.0),
    "max_mean_area": (80.0, 400.0),
}


def _suggest_from_bounds(
    trial: Any,
    bounds: Mapping[str, tuple[float, float] | tuple[int, int]],
) -> dict[str, Any]:
    """Sample scalar parameters from numeric bounds using Optuna trial API."""
    params: dict[str, Any] = {}
    for name, limits in bounds.items():
        lo, hi = limits
        if isinstance(lo, int) and isinstance(hi, int):
            params[name] = trial.suggest_int(name, lo, hi)
        else:
            params[name] = trial.suggest_float(name, float(lo), float(hi))
    return params


def suggest_postfilter_params(
    trial: Any,
    *,
    bounds: Mapping[str, tuple[float, float] | tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Sample post-TrackPy event-level filter thresholds."""
    return {"postfilter": _suggest_from_bounds(trial, bounds or POSTFILTER_BOUNDS)}


def _finite_limit(value: Any, *, default: float) -> float:
    """Parse a numeric threshold; non-finite values disable the bound."""
    if value is None:
        return float(default)
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return float(default)
    return numeric if np.isfinite(numeric) else float("inf")


def apply_postfilter_to_regions(
    regions: pd.DataFrame,
    *,
    base_annotation: Mapping[str, Any] | None = None,
    postfilter: Mapping[str, Any],
) -> set[int]:
    """
    Return ``event_id`` values that pass base annotation filters plus postfilter thresholds.
    """
    base = dict(base_annotation or {})
    feats = event_features(regions)

    min_duration = int(
        _finite_limit(
            postfilter.get("min_duration", base.get("min_duration", 1)),
            default=1.0,
        )
    )
    max_velocity = _finite_limit(
        postfilter.get("max_velocity", base.get("max_velocity", np.inf)),
        default=np.inf,
    )
    max_area_cv = _finite_limit(
        postfilter.get("max_area_cv", base.get("max_area_cv", np.inf)),
        default=np.inf,
    )
    max_gap = _finite_limit(
        postfilter.get("max_gap", base.get("max_gap", np.inf)),
        default=np.inf,
    )
    min_density = float(postfilter.get("min_density", 0.0))
    min_mean_area = float(postfilter.get("min_mean_area", 0.0))
    max_mean_area = _finite_limit(
        postfilter.get("max_mean_area", base.get("max_mean_area", np.inf)),
        default=np.inf,
    )

    mask = (
        (feats["duration"] >= min_duration)
        & (feats["mean_velocity"] <= max_velocity)
        & (feats["area_cv"] <= max_area_cv)
        & (feats["density"] >= min_density)
        & (feats["mean_area"] >= min_mean_area)
        & (feats["mean_area"] <= max_mean_area)
    )
    if np.isfinite(max_gap):
        mask = mask & (feats["max_gap"] <= max_gap)
    return set(int(x) for x in feats.loc[mask, "event_id"].astype(int).tolist())


def _load_anchor_annotation(anchor_trial_dir: Path) -> dict[str, Any]:
    """Load baseline annotation thresholds from anchor trial artifacts when present."""
    for name in ("trial_metrics.json", "trial_config.json"):
        path = anchor_trial_dir / name
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if name == "trial_metrics.json":
            return dict(payload.get("param_overrides", {}).get("annotation", payload.get("annotation", {})))
        return dict(payload.get("annotation", {}))
    return {}


def _evaluate_postfilter_movie(
    *,
    movie: MovieEvalSpec,
    anchor_movie_dir: Path,
    trial_movie_dir: Path,
    postfilter: Mapping[str, Any],
    base_annotation: Mapping[str, Any],
    max_dist: float,
    max_dt: float,
) -> dict[str, Any]:
    """Apply postfilter to one movie and return comparison summary metrics."""
    regions_csv = anchor_movie_dir / "annotations" / "regions.csv"
    if not regions_csv.exists():
        raise FileNotFoundError(f"Anchor regions missing for {movie.name}: {regions_csv}")

    regions = pd.read_csv(regions_csv)
    good_ids = apply_postfilter_to_regions(
        regions,
        base_annotation=base_annotation,
        postfilter=postfilter,
    )
    regions_filtered = regions[regions["event_id"].astype(int).isin(good_ids)].copy()

    trial_ann_dir = trial_movie_dir / "annotations"
    trial_ann_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(regions_csv, trial_ann_dir / "regions.csv")

    anchor_masks = anchor_movie_dir / "budding_regions" / "budding_regions_detection_masks.npz"
    if anchor_masks.is_file():
        trial_bud_dir = trial_movie_dir / "budding_regions"
        trial_bud_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(anchor_masks, trial_bud_dir / "budding_regions_detection_masks.npz")

    if regions_filtered.empty:
        budding_df = pd.DataFrame(columns=["event_id"])
    else:
        budding_df = summarize_events(regions_filtered)
    budding_csv = trial_ann_dir / "budding_annotations.csv"
    budding_df.to_csv(budding_csv, index=False)

    return _compare_or_zero_summary(
        manual_csv=movie.manual_buds_csv,
        pipeline_events_csv=budding_csv,
        max_dist=max_dist,
        max_dt=max_dt,
        movie=movie.name,
        trial_movie_dir=trial_movie_dir,
        production_eval_dir=movie.eval_dir,
    )


def evaluate_postfilter_trial(
    *,
    movies: Sequence[MovieEvalSpec],
    anchor_trial_dir: str | Path,
    postfilter_params: Mapping[str, Any],
    trial_dir: str | Path,
    max_dist: float = 10.0,
    max_dt: float = 10.0,
    export_event_labels: bool = False,
) -> dict[str, Any]:
    """Evaluate postfilter thresholds against cached anchor ``regions.csv`` files."""
    validate_movie_specs(movies)
    anchor_trial_dir = Path(anchor_trial_dir)
    trial_dir = Path(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)

    postfilter = dict(postfilter_params.get("postfilter", postfilter_params))
    base_annotation = _load_anchor_annotation(anchor_trial_dir)

    t0 = time.perf_counter()
    per_movie: list[dict[str, Any]] = []
    for movie in movies:
        anchor_movie_dir = anchor_trial_dir / movie.name
        trial_movie_dir = trial_dir / movie.name
        per_movie.append(
            _evaluate_postfilter_movie(
                movie=movie,
                anchor_movie_dir=anchor_movie_dir,
                trial_movie_dir=trial_movie_dir,
                postfilter=postfilter,
                base_annotation=base_annotation,
                max_dist=max_dist,
                max_dt=max_dt,
            )
        )

    aggregate = cross_movie_metrics(per_movie)
    obj = compute_objective(
        aggregate,
        reference_events_total=reference_event_count(per_movie),
    )
    runtime_seconds = time.perf_counter() - t0

    result = {
        "trial_dir": str(trial_dir),
        "anchor_trial_dir": str(anchor_trial_dir),
        "aggregate": aggregate,
        "per_movie": per_movie,
        "postfilter": postfilter,
        "param_overrides": {"postfilter": postfilter},
        "runtime_seconds": runtime_seconds,
        **obj,
    }

    if export_event_labels:
        labels_df = export_labeled_events_for_trial(
            trial_dir=trial_dir,
            movies=[m.name for m in movies],
            max_dist=max_dist,
            max_dt=max_dt,
            manual_buds_by_movie={m.name: m.manual_buds_csv for m in movies},
            production_eval_by_movie={m.name: m.eval_dir for m in movies},
        )
        if not labels_df.empty:
            labels_df.to_csv(trial_dir / "pipeline_event_labels.csv", index=False)

    with (trial_dir / "trial_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result
