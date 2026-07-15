"""Optuna trial parameter sampling for cell segmentation sweeps."""

from __future__ import annotations

from typing import Any, Mapping

from pipeline.config import CellTrackingConfig, CellposeConfig

CELLPOSE_BOUNDS: dict[str, tuple[float, float] | tuple[int, int]] = {
    "diameter": (22.0, 38.0),
    "flow_threshold": (0.10, 0.35),
    "segment_min_size": (8, 20),
    "mother_roi_padding": (10, 24),
    "mother_roi_min_area": (50, 120),
    "mother_roi_max_area": (1800, 3200),
    "mother_roi_min_halo_overlap": (10, 35),
    "mother_roi_max_existing_overlap": (0.35, 0.70),
    "bud_roi_dilation": (8, 16),
    "bud_roi_padding": (6, 14),
}

TRACKING_BOUNDS: dict[str, tuple[float, float] | tuple[int, int]] = {
    "max_dist": (10.0, 22.0),
    "max_frame_gap": (1, 4),
}


def _suggest_from_bounds(trial: Any, bounds: Mapping[str, tuple[float, float] | tuple[int, int]]) -> dict[str, Any]:
    """Sample bounded int/float parameters using Optuna trial methods."""
    params: dict[str, Any] = {}
    for name, limits in bounds.items():
        lo, hi = limits
        if isinstance(lo, int) and isinstance(hi, int):
            params[name] = trial.suggest_int(name, lo, hi)
        else:
            params[name] = trial.suggest_float(name, float(lo), float(hi))
    return params


def _validate_keys(params: Mapping[str, Any], config_cls: type) -> None:
    """Ensure override keys are valid dataclass fields for ``config_cls``."""
    allowed = {field.name for field in config_cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(f"Unknown overrides for {config_cls.__name__}: {unknown}")


def suggest_cell_seg_params(
    trial: Any,
    *,
    cellpose_bounds: Mapping[str, tuple[float, float] | tuple[int, int]] | None = None,
    tracking_bounds: Mapping[str, tuple[float, float] | tuple[int, int]] | None = None,
    base_cellpose: Mapping[str, Any] | None = None,
    base_tracking: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Sample cellpose + cell_tracking overrides around production defaults."""
    cellpose = dict(base_cellpose or {})
    cellpose.update(_suggest_from_bounds(trial, cellpose_bounds or CELLPOSE_BOUNDS))

    if trial.suggest_categorical("enable_mother_roi_diameter", [False, True]):
        lo, hi = (18.0, 40.0)
        cellpose["mother_roi_diameter"] = trial.suggest_float("mother_roi_diameter", lo, hi)
    else:
        cellpose["mother_roi_diameter"] = None

    tracking = dict(base_tracking or {})
    tracking.update(_suggest_from_bounds(trial, tracking_bounds or TRACKING_BOUNDS))

    _validate_keys(cellpose, CellposeConfig)
    _validate_keys(tracking, CellTrackingConfig)
    return {"cellpose": cellpose, "cell_tracking": tracking}


def flatten_trial_params(trial_params: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten nested cellpose/cell_tracking dicts for CSV export."""
    flat: dict[str, Any] = {}
    for section in ("feature_preprocess", "cellpose", "cell_tracking"):
        if section in trial_params and isinstance(trial_params[section], dict):
            for key, value in trial_params[section].items():
                flat[f"{section}.{key}"] = value
    for key, value in trial_params.items():
        if key not in {"feature_preprocess", "cellpose", "cell_tracking"}:
            flat[key] = value
    return flat
