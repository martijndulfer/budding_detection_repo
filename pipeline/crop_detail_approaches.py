"""Post-TrackPy crop-detail threshold presets (shared by pipeline and experiments)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .config import BudExtractionConfig

POST_TRACK_DETAIL_DISABLED = "none"

# User-selectable modes; ``none`` keeps production TrackPy masks only.
POST_TRACK_DETAIL_MODES = (
    POST_TRACK_DETAIL_DISABLED,
    "crop_percentile",
    "crop_otsu",
    "sauvola",
    "local_mean",
    "blur_percentile",
)

_SHARED_DETAIL: dict[str, Any] = {
    "tap_residual_detail_threshold_percentile": 8.0,
    "tap_residual_detail_min_region_area": 15,
    "tap_residual_detail_max_region_area": 1000,
    "tap_residual_detail_min_circularity": 0.0,
    "tap_residual_detail_max_eccentricity": 0.95,
    "tap_residual_detail_max_aspect_ratio": 3.0,
    "tap_residual_seed_min_overlap_px": 1,
    "tap_residual_detail_crop_half_min_px": 24,
    "tap_residual_detail_crop_half_max_px": 32,
    "tap_residual_detail_crop_margin_px": 10,
    "tap_residual_detail_sauvola_window": 19,
    "tap_residual_detail_sauvola_k": 0.15,
    "tap_residual_detail_local_mean_window": 19,
    "tap_residual_detail_local_mean_k": 1.5,
}

APPROACH_PRESETS: dict[str, dict[str, Any]] = {
    "crop_percentile": {
        **_SHARED_DETAIL,
        "tap_residual_detail_crop_threshold_mode": "crop_percentile",
        "description": "Brightest 8% of pixels inside each centroid crop (local percentile).",
    },
    "crop_otsu": {
        **_SHARED_DETAIL,
        "tap_residual_detail_crop_threshold_mode": "crop_otsu",
        "description": "Otsu threshold on bright residual inside each crop.",
    },
    "sauvola": {
        **_SHARED_DETAIL,
        "tap_residual_detail_crop_threshold_mode": "sauvola",
        "description": "Sauvola adaptive threshold (window=19, k=0.15) on crop bright residual.",
    },
    "local_mean": {
        **_SHARED_DETAIL,
        "tap_residual_detail_crop_threshold_mode": "local_mean",
        "description": "Local mean-subtract residual > k*local_std (window=19, k=1.5).",
    },
}


def list_approaches() -> list[str]:
    """Named crop-detail approaches (excludes ``none``)."""
    return list(APPROACH_PRESETS.keys())


def post_track_detail_enabled(mode: str | None) -> bool:
    """Return True when post-track crop detail should run."""
    if not mode:
        return False
    return mode.strip().lower() not in (POST_TRACK_DETAIL_DISABLED, "disabled")


def resolve_post_track_detail_config(
    cfg: BudExtractionConfig,
) -> BudExtractionConfig | None:
    """Resolve bud extraction config for post-track detail, or None when disabled."""
    mode = str(cfg.tap_residual_detail_crop_threshold_mode or POST_TRACK_DETAIL_DISABLED)
    if not post_track_detail_enabled(mode):
        return None

    preset = APPROACH_PRESETS.get(mode)
    if preset is not None:
        overrides = {k: v for k, v in preset.items() if k != "description"}
        return replace(cfg, multistage_enabled=False, **overrides)

    if mode not in POST_TRACK_DETAIL_MODES:
        raise ValueError(
            f"Unknown tap_residual_detail_crop_threshold_mode {mode!r}. "
            f"Choose from: {', '.join(POST_TRACK_DETAIL_MODES)}"
        )
    return replace(cfg, multistage_enabled=False)
