"""TrackPy parameter presets for longer cell trajectories.

Diagnostic / upper-bound only — do not use as production pipeline settings.
Prefer ``experiments/run_identity_tracking_pipeline.py`` (Conditions A/B/C).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from pipeline.config import CellTrackingConfig

# Production baseline from delta_1 eval_mov1 segmentation/run_config.yaml.
PRODUCTION_BASELINE = CellTrackingConfig(
    max_dist=15.0,
    max_frame_gap=2,
    max_duration=None,
    max_area_ratio=None,
    max_area_shrink_ratio=2.0,
)

LOOSE_TRACKPY_PRESETS: dict[str, CellTrackingConfig] = {
  # Re-link with production params (sanity check vs symlinked baseline).
    "relink_baseline": PRODUCTION_BASELINE,
    # Loosen search range and memory only; keep area-shrink splits.
    "loose_gap": CellTrackingConfig(
        max_dist=25.0,
        max_frame_gap=4,
        max_duration=None,
        max_area_ratio=None,
        max_area_shrink_ratio=2.0,
    ),
    # Loosen distance, gap, and area-shrink splitting.
    "loose": CellTrackingConfig(
        max_dist=25.0,
        max_frame_gap=4,
        max_duration=None,
        max_area_ratio=None,
        max_area_shrink_ratio=4.0,
    ),
    # Aggressive linking: large search, long memory, no area-based splits.
    "very_loose": CellTrackingConfig(
        max_dist=35.0,
        max_frame_gap=6,
        max_duration=None,
        max_area_ratio=None,
        max_area_shrink_ratio=None,
    ),
}


def baseline_cell_tracking_from_run_config(run_config_path: Path) -> CellTrackingConfig:
    """Read ``cell_tracking`` block from a segmentation ``run_config.yaml``."""
    data: dict[str, Any] = yaml.safe_load(Path(run_config_path).read_text(encoding="utf-8"))
    raw = data.get("cell_tracking", {})
    return CellTrackingConfig(
        max_dist=float(raw.get("max_dist", PRODUCTION_BASELINE.max_dist)),
        max_frame_gap=int(raw.get("max_frame_gap", PRODUCTION_BASELINE.max_frame_gap)),
        max_duration=raw.get("max_duration", PRODUCTION_BASELINE.max_duration),
        max_area_ratio=raw.get("max_area_ratio", PRODUCTION_BASELINE.max_area_ratio),
        max_area_shrink_ratio=raw.get(
            "max_area_shrink_ratio", PRODUCTION_BASELINE.max_area_shrink_ratio
        ),
    )
