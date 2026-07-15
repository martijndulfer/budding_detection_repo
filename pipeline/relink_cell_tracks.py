"""Re-link cell detections with TrackPy using alternate ``CellTrackingConfig`` parameters."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CellTrackingConfig
from .trackPY_clustering import track_events_trackpy


def relink_regions_table(
    regions: pd.DataFrame,
    *,
    cell_tracking: CellTrackingConfig,
) -> pd.DataFrame:
    """Assign fresh ``cell_id`` values by re-running TrackPy on an existing regions table.

    Detection geometry (``frame``, ``x``, ``y``, ``area``, ``detection_id``) is preserved;
    only trajectory labels are replaced.
    """
    work = regions.copy()
    if "cell_id" in work.columns:
        work = work.drop(columns=["cell_id"])
    work["cell_id"] = track_events_trackpy(
        work,
        max_dist=float(cell_tracking.max_dist),
        max_frame_gap=int(cell_tracking.max_frame_gap),
        max_duration=cell_tracking.max_duration,
        max_area_ratio=cell_tracking.max_area_ratio,
        max_area_shrink_ratio=cell_tracking.max_area_shrink_ratio,
        adaptive_stop=cell_tracking.adaptive_stop,
        adaptive_step=cell_tracking.adaptive_step,
    )
    return work


def detection_id_cell_id_map(regions: pd.DataFrame) -> dict[str, int]:
    """Map ``detection_id`` → ``cell_id`` (one row per detection)."""
    if "detection_id" not in regions.columns:
        raise ValueError("regions table is missing detection_id")
    sub = regions[["detection_id", "cell_id"]].drop_duplicates(subset=["detection_id"])
    return dict(zip(sub["detection_id"].astype(str), sub["cell_id"].astype(int)))


def map_baseline_cell_ids(
    baseline_regions: pd.DataFrame,
    relinked_regions: pd.DataFrame,
) -> dict[int, set[int]]:
    """Map each baseline ``cell_id`` to the set of new ``cell_id`` labels on the same detections."""
    base_map = detection_id_cell_id_map(baseline_regions)
    relink_map = detection_id_cell_id_map(relinked_regions)
    out: dict[int, set[int]] = {}
    for det_id, old_cid in base_map.items():
        new_cid = relink_map.get(det_id)
        if new_cid is None:
            continue
        out.setdefault(int(old_cid), set()).add(int(new_cid))
    return out


def count_suspicious_jumps(
    regions: pd.DataFrame,
    *,
    id_col: str = "cell_id",
    jump_threshold_px: float = 25.0,
    area_ratio_threshold: float = 8.0,
) -> int:
    """Count consecutive same-track frame pairs with large centroid jumps or area ratios."""
    work = regions.sort_values([id_col, "frame"]).copy()
    prev_x = work.groupby(id_col)["x"].shift(1)
    prev_y = work.groupby(id_col)["y"].shift(1)
    prev_frame = work.groupby(id_col)["frame"].shift(1)
    prev_area = work.groupby(id_col)["area"].shift(1)
    same_track = prev_frame.notna() & (work["frame"] - prev_frame == 1)
    jump = np.hypot(work["x"] - prev_x, work["y"] - prev_y)
    area_ratio = np.maximum(work["area"], prev_area) / np.maximum(
        1e-6, np.minimum(work["area"], prev_area)
    )
    suspicious = same_track & (
        (jump > float(jump_threshold_px))
        | (prev_area.notna() & (area_ratio > float(area_ratio_threshold)))
    )
    return int(suspicious.sum())
