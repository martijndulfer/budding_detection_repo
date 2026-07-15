"""Identity-safe TrackPy presets (Conditions A / B / C)."""

from __future__ import annotations

from pipeline.config import CellTrackingConfig
from pipeline.track_link_confidence import DisplacementSummary

# Shared area-shrink gate from production segmentation.
AREA_SHRINK_RATIO = 2.0

SWEEP_SEARCH_RANGES = [3, 4, 5, 6, 7, 8, 10, 12, 15]
SWEEP_MEMORY = [0, 1, 2, 3]


def condition_a_conservative(disp: DisplacementSummary) -> CellTrackingConfig:
    """Small search_range from p95 displacement; memory 0–1."""
    return CellTrackingConfig(
        max_dist=float(disp.recommended_conservative_px),
        max_frame_gap=1,
        max_duration=None,
        max_area_ratio=None,
        max_area_shrink_ratio=AREA_SHRINK_RATIO,
        adaptive_stop=None,
        adaptive_step=None,
    )


def condition_b_balanced(disp: DisplacementSummary) -> CellTrackingConfig:
    """Moderate search_range from p99; memory 2; adaptive search in dense regions."""
    return CellTrackingConfig(
        max_dist=float(disp.recommended_search_range_px),
        max_frame_gap=2,
        max_duration=None,
        max_area_ratio=None,
        max_area_shrink_ratio=AREA_SHRINK_RATIO,
        adaptive_stop=3.0,
        adaptive_step=0.90,
    )


def condition_a_from_production() -> CellTrackingConfig:
    """Production delta_1 cell tracking defaults."""
    return CellTrackingConfig(
        max_dist=15.0,
        max_frame_gap=2,
        max_duration=None,
        max_area_ratio=None,
        max_area_shrink_ratio=AREA_SHRINK_RATIO,
    )


CONDITION_NAMES = ("A_conservative", "B_balanced", "C_repair")
