"""Parameter grid for post-track TAP residual detail sweeps."""

from __future__ import annotations

import itertools
from typing import Any, Mapping


def build_smoke_grid(
    *,
    production_threshold_percentile: float = 0.06,
    default_min_region_area: int = 30,
    default_max_region_area: int = 500,
) -> list[dict[str, Any]]:
    """Default mov1/mov2 smoke grid: detail refinement only (production step 3 + TrackPy fixed)."""
    base_pct = float(production_threshold_percentile)
    detail_threshold_values = [
        base_pct,
        min(0.12, base_pct + 0.02),
        min(0.15, base_pct + 0.04),
    ]
    detail_threshold_values = sorted(set(round(v, 6) for v in detail_threshold_values))

    grid_axes = {
        "tap_residual_detail_blur_sigma": [0.5, 1.0, 2.0],
        "tap_residual_detail_threshold_mode": ["frame_percentile"],
        "tap_residual_detail_threshold_percentile": detail_threshold_values,
        "tap_residual_seed_min_overlap_px": [1, 3],
        "tap_residual_detail_crop_pad_px": [12, 20],
        "tap_residual_detail_min_region_area": [max(1, int(default_min_region_area // 2))],
        "tap_residual_detail_max_region_area": [
            int(default_max_region_area),
            int(round(default_max_region_area * 2.0)),
        ],
        "tap_residual_detail_min_circularity": [0.0],
        "tap_residual_detail_max_eccentricity": [0.95],
        "tap_residual_detail_max_aspect_ratio": [3.0],
    }
    keys = list(grid_axes.keys())
    combos = list(itertools.product(*(grid_axes[k] for k in keys)))
    trials: list[dict[str, Any]] = []
    for combo in combos:
        params = dict(zip(keys, combo))
        trials.append(params)
    return trials


def iter_grid_from_axes(grid_axes: Mapping[str, list[Any]]) -> list[dict[str, Any]]:
    """Cartesian product of arbitrary grid axes."""
    keys = list(grid_axes.keys())
    combos = list(itertools.product(*(grid_axes[k] for k in keys)))
    return [dict(zip(keys, combo)) for combo in combos]
