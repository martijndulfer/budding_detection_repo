"""Parameter grid for TAP residual sigma / threshold sweeps."""

from __future__ import annotations

import itertools
from typing import Any

# ImageJ TAP workflow: σ≈5.78, brightest ~0.07% of blurred residual stack.
DEFAULT_SWEEP_GRID: dict[str, list[Any]] = {
    "tap_residual_blur_sigma": [5.53, 5.78, 6.03],
    "tap_residual_threshold_mode": ["stack_percentile"],
    "tap_residual_threshold_percentile": [0.05, 0.06, 0.07, 0.08, 0.09, 0.10],
}

# Re-link cached budding masks with relaxed/tightened TrackPy area splitting.
DEFAULT_TRACKPY_GRID: dict[str, list[Any]] = {
    "max_area_ratio": [4.0, 6.0, 8.0, "none"],
    "max_dist": [7, 9],
}

# Postfilter on cached regions.csv; min_mean_area_factor scales TP median mean_area.
DEFAULT_POSTFILTER_GRID: dict[str, list[Any]] = {
    "min_mean_area_factor": [0.0, 0.6, 0.8],
    "max_area_cv": [1.5, 1.0, 0.8],
    "min_duration": [2, 3],
}


def iter_grid(grid: dict[str, list[Any]] | None = None) -> list[dict[str, Any]]:
    """Return the Cartesian product of grid values as override dicts."""
    grid = dict(grid or DEFAULT_SWEEP_GRID)
    keys = sorted(grid.keys())
    combos = list(itertools.product(*(grid[key] for key in keys)))
    return [dict(zip(keys, combo)) for combo in combos]


def iter_threshold_grid(*, smoke_test: bool = False) -> list[dict[str, Any]]:
    """Threshold-only grid (assumes blurred residual cache is fixed at anchor sigma)."""
    if smoke_test:
        return [
            {
                "tap_residual_threshold_mode": "stack_percentile",
                "tap_residual_threshold_percentile": 0.07,
            },
            {
                "tap_residual_threshold_mode": "frame_percentile",
                "tap_residual_threshold_percentile": 0.07,
            },
        ]

    trials: list[dict[str, Any]] = []
    for survival_pct in (0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12):
        trials.append(
            {
                "tap_residual_threshold_mode": "stack_percentile",
                "tap_residual_threshold_percentile": survival_pct,
            }
        )
        trials.append(
            {
                "tap_residual_threshold_mode": "frame_percentile",
                "tap_residual_threshold_percentile": survival_pct,
            }
        )
    return trials


def trial_slug(params: dict[str, Any]) -> str:
    """Compact directory name for one grid point."""
    sigma = float(params["tap_residual_blur_sigma"])
    mode = str(params["tap_residual_threshold_mode"])
    if "percentile" in mode:
        survival = float(params.get("tap_residual_threshold_percentile", 0.07))
        return f"sigma{sigma:.2f}_{mode}_top{survival:g}pct"
    return f"sigma{sigma:.2f}_{mode}"
