"""Event- and cell-level summary feature builders for postprocessing filters."""

import numpy as np
import pandas as pd


def event_features(regions: pd.DataFrame) -> pd.DataFrame:
    """Compute per-event descriptive features used by post-filter heuristics.

    Args:
        regions: Long-form event table with at least ``event_id``, ``frame``,
            ``x``, ``y``, and ``area`` columns.

    Returns:
        One row per ``event_id`` with temporal coverage, motion, and size
        stability metrics.
    """

    def max_gap(frames):
        f = np.sort(frames.to_numpy())
        return int(np.diff(f).max()) if len(f) > 1 else 0

    def mean_velocity(g):
        g = g.sort_values("frame")
        dx = np.diff(g["x"].to_numpy())
        dy = np.diff(g["y"].to_numpy())
        dt = np.diff(g["frame"].to_numpy())
        if len(dt) == 0:
            return 0.0
        v = np.sqrt(dx * dx + dy * dy) / np.maximum(dt, 1)
        return float(np.mean(v))

    def area_cv(g):
        m = g["area"].mean()
        if m == 0 or np.isnan(m):
            return np.inf
        return float(g["area"].std() / m)

    base = regions.groupby("event_id", sort=False)

    feats = base.agg(
        min_frame=("frame", "min"),
        max_frame=("frame", "max"),
        n=("frame", "count"),
        mean_area=("area", "mean"),
        min_area=("area", "min"),
        max_gap=("frame", max_gap),
        mean_x=("x", "mean"),
        mean_y=("y", "mean"),
    ).reset_index()

    feats["duration"] = feats["max_frame"] - feats["min_frame"] + 1
    feats["density"] = feats["n"] / feats["duration"]

    feats = feats.merge(base.apply(mean_velocity).reset_index(name="mean_velocity"), on="event_id", how="left")
    feats = feats.merge(base.apply(area_cv).reset_index(name="area_cv"), on="event_id", how="left")
    return feats


def summarize_events(regions_filtered: pd.DataFrame) -> pd.DataFrame:
    """Aggregate event tracks into compact summary rows.

    Args:
        regions_filtered: Event-level detections containing ``event_id`` and
            per-frame geometry fields.

    Returns:
        DataFrame indexed by event identity with temporal span and average
        geometry statistics.
    """

    def max_frame_gap(frames):
        frames = np.sort(frames.to_numpy())
        return int(np.diff(frames).max()) if len(frames) > 1 else 0

    return (
        regions_filtered.groupby("event_id")
        .agg(
            min_frame=("frame", "min"),
            max_frame=("frame", "max"),
            frame=("frame", "mean"),
            duration=("frame", lambda x: x.max() - x.min() + 1),
            n=("frame", "count"),
            max_gap=("frame", max_frame_gap),
            x=("x", "mean"),
            y=("y", "mean"),
            mean_area=("area", "mean"),
        )
        .reset_index()
    )

def summarize_cells(regions_filtered: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cell tracks into compact summary rows.

    Args:
        regions_filtered: Cell-level detections containing ``cell_id`` and
            per-frame geometry fields.

    Returns:
        DataFrame indexed by cell identity with temporal span and average
        geometry statistics.
    """

    def max_frame_gap(frames):
        frames = np.sort(frames.to_numpy())
        return int(np.diff(frames).max()) if len(frames) > 1 else 0

    return (
        regions_filtered.groupby("cell_id")
        .agg(
            min_frame=("frame", "min"),
            max_frame=("frame", "max"),
            frame=("frame", "mean"),
            duration=("frame", lambda x: x.max() - x.min() + 1),
            n=("frame", "count"),
            max_gap=("frame", max_frame_gap),
            x=("x", "mean"),
            y=("y", "mean"),
            mean_area=("area", "mean"),
        )
        .reset_index()
    )
