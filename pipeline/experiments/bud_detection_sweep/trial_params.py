"""Optuna trial parameter sampling for phased bud detection sweeps."""

from __future__ import annotations

from typing import Any, Mapping

from pipeline.config import AnnotationConfig, FeaturePreprocessConfig

# Fixed Stage-1 anchor defaults (overridable via CLI frozen config).
DEFAULT_STAGE1_ANCHOR: dict[str, Any] = {
    "threshold_value": 0.679,
    "tophat_size": 28,
    "pmax": 99.75,
    "min_region_area": 71,
    "min_circularity": 0.27,
}

RESCUE_BOUNDS: dict[str, tuple[float, float] | tuple[int, int]] = {
    "stage1_link_spatial_dilation_px": (1, 6),
    "stage1_link_temporal_gap": (1, 5),
    "stage2_temporal_before": (2, 8),
    "stage2_temporal_after": (4, 14),
    "stage2_spatial_pad_px": (4, 16),
    "stage2_roi_dilation_px": (2, 12),
    "stage2_threshold_value": (0.03, 0.20),
    "stage2_min_region_area": (2, 12),
    "stage2_min_circularity": (0.03, 0.25),
    "stage2_min_seed_frames": (1, 3),
    "stage2_max_added_components_per_event_frame": (3, 12),
}

JOINT_STAGE1_BOUNDS: dict[str, tuple[float, float] | tuple[int, int]] = {
    "threshold_value": (0.50, 0.80),
    "tophat_size": (16, 36),
    "pmax": (99.0, 99.9),
    "min_region_area": (30, 110),
    "min_circularity": (0.10, 0.45),
}

TRACKPY_BOUNDS: dict[str, tuple[float, float] | tuple[int, int]] = {
    "max_dist": (5, 12),
    "max_frame_gap": (1, 5),
    "min_duration": (1, 4),
    "max_velocity": (3.0, 8.0),
    "max_area_cv": (0.8, 2.5),
    "max_area_ratio": (2.0, 6.0),
    "max_area_shrink_ratio": (2.0, 8.0),
}


def _suggest_from_bounds(trial: Any, bounds: Mapping[str, tuple[float, float] | tuple[int, int]]) -> dict[str, Any]:
    """Sample mixed int/float parameters from bounds mapping."""
    params: dict[str, Any] = {}
    for name, limits in bounds.items():
        lo, hi = limits
        if isinstance(lo, int) and isinstance(hi, int):
            params[name] = trial.suggest_int(name, lo, hi)
        else:
            params[name] = trial.suggest_float(name, float(lo), float(hi))
    return params


def suggest_rescue_params(
    trial: Any,
    *,
    stage1_anchor: Mapping[str, Any] | None = None,
    rescue_bounds: Mapping[str, tuple[float, float] | tuple[int, int]] | None = None,
    narrowed_rescue: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Phase ``rescue``: fixed Stage 1 anchor + multistage rescue/linking."""
    anchor = dict(DEFAULT_STAGE1_ANCHOR)
    if stage1_anchor:
        anchor.update(stage1_anchor)

    params = dict(anchor)
    params["multistage_enabled"] = True
    params.update(_suggest_from_bounds(trial, rescue_bounds or RESCUE_BOUNDS))

    if narrowed_rescue:
        for key, center in narrowed_rescue.items():
            if key not in params:
                continue
            if isinstance(center, int):
                params[key] = trial.suggest_int(key, max(center - 2, int(RESCUE_BOUNDS.get(key, (center, center))[0])), center + 2)
            elif isinstance(center, float):
                lo, hi = RESCUE_BOUNDS.get(key, (center * 0.8, center * 1.2))
                span = (float(hi) - float(lo)) * 0.15
                params[key] = trial.suggest_float(key, max(float(lo), center - span), min(float(hi), center + span))
    return {"feature_preprocess": params}


def suggest_joint_params(
    trial: Any,
    *,
    stage1_bounds: Mapping[str, tuple[float, float] | tuple[int, int]] | None = None,
    fixed_rescue: Mapping[str, Any] | None = None,
    tune_rescue: bool = False,
    rescue_bounds: Mapping[str, tuple[float, float] | tuple[int, int]] | None = None,
    narrowed_rescue: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Phase ``joint``: Stage 1 + optional fixed/narrow rescue."""
    params = _suggest_from_bounds(trial, stage1_bounds or JOINT_STAGE1_BOUNDS)
    params["multistage_enabled"] = True
    if fixed_rescue:
        params.update(fixed_rescue)
    elif narrowed_rescue:
        bounds = dict(rescue_bounds or RESCUE_BOUNDS)
        for key, limits in bounds.items():
            center = narrowed_rescue.get(key)
            lo, hi = limits
            if center is None:
                if isinstance(lo, int) and isinstance(hi, int):
                    params[key] = trial.suggest_int(key, lo, hi)
                else:
                    params[key] = trial.suggest_float(key, float(lo), float(hi))
            elif isinstance(center, int):
                params[key] = trial.suggest_int(
                    key,
                    max(int(lo), center - 2),
                    min(int(hi), center + 2),
                )
            else:
                span = (float(hi) - float(lo)) * 0.15
                params[key] = trial.suggest_float(
                    key,
                    max(float(lo), float(center) - span),
                    min(float(hi), float(center) + span),
                )
    elif tune_rescue:
        params.update(_suggest_from_bounds(trial, rescue_bounds or RESCUE_BOUNDS))
    return {"feature_preprocess": params}


def suggest_trackpy_params(
    trial: Any,
    *,
    bounds: Mapping[str, tuple[float, float] | tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Phase ``trackpy``: annotation / TrackPy only."""
    use_bounds = dict(bounds or TRACKPY_BOUNDS)
    shrink_bounds = use_bounds.pop("max_area_shrink_ratio", (2.0, 8.0))
    sampled = _suggest_from_bounds(trial, use_bounds)
    if trial.suggest_categorical("enable_max_area_shrink_ratio", [False, True]):
        lo, hi = shrink_bounds
        sampled["max_area_shrink_ratio"] = trial.suggest_float("max_area_shrink_ratio", float(lo), float(hi))
    else:
        sampled["max_area_shrink_ratio"] = None
    return {"annotation": sampled}


def flatten_trial_params(trial_params: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten nested feature_preprocess/annotation/postfilter dicts for CSV export."""
    flat: dict[str, Any] = {}
    for section in ("feature_preprocess", "annotation", "postfilter"):
        if section in trial_params and isinstance(trial_params[section], dict):
            for key, value in trial_params[section].items():
                flat[f"{section}.{key}"] = value
    for key, value in trial_params.items():
        if key not in {"feature_preprocess", "annotation", "postfilter"}:
            flat[key] = value
    return flat
