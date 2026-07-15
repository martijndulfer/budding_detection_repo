"""Temporal linking of per-frame detections with TrackPy.

``track_events_trackpy`` wraps :func:`trackpy.link_df` and applies optional
post-filters that split trajectories when areas change implausibly or when a
track exceeds a maximum duration. The same function is used for budding
``event_id`` assignment and for cell ``cell_id`` assignment; only the column you
assign the result to differs.
"""

import numpy as np
import pandas as pd
import trackpy as tp


def track_events_trackpy(
    regions: pd.DataFrame,
    max_dist: float = 8.0,
    max_frame_gap: int = 2,
    max_duration: int | None = 20,
    max_area_ratio: float | None = 4.0,
    max_area_shrink_ratio: float | None = None,
    adaptive_stop: float | None = None,
    adaptive_step: float | None = None,
) -> pd.Series:
    """Link rows across frames into trajectories using nearest-neighbor assignment.

    Requires columns ``frame``, ``x``, ``y``. If ``area`` is present and ratio
    thresholds are enabled, tracks may be **split** when consecutive detections
    imply an unrealistic area jump or shrink (e.g. identity swap after division).

    Parameters
    ----------
    regions
        Detection table (one row per connected component per frame).
    max_dist
        Maximum centroid displacement (pixels) between consecutive frames for
        TrackPy to consider the same particle (``search_range``).
    max_frame_gap
        ``memory`` in TrackPy: allow a particle to disappear for up to this many
        frames and still be linked to the same track when it reappears.
    max_duration
        If set, split each trajectory into chunks of at most this many linked
        rows (after area-based splitting). ``None`` disables this step.
    max_area_ratio
        If set and positive, split when
        ``max(area, prev_area) / min(area, prev_area)`` exceeds this value.
        Pass ``None`` or ``<= 0`` to disable symmetric area checks.
    max_area_shrink_ratio
        If set and positive, split when area drops by more than this factor vs the
        previous frame (``area < prev_area / ratio``). Useful to break tracks when
        a daughter leaves the ROI. ``None`` disables.

    Returns
    -------
    pandas.Series
        Integer trajectory labels, aligned with ``regions.index``. Assign to
        ``regions["event_id"]`` or ``regions["cell_id"]`` depending on context.

    Notes
    -----
    TrackPy names linked IDs ``particle`` internally; this function renames the
    concept to ``event_id`` in downstream code paths while returning a bare Series.
    Frame indices must be **consistent** with movie indexing elsewhere (pipeline
    uses 1-based ``frame`` labels; see ``bud_region_extraction.frame_base``).
    """
    if regions.empty:
        return pd.Series(dtype=int, index=regions.index, name="event_id")

    df = regions.copy()
    df["frame"] = df["frame"].astype(int)

    link_kwargs: dict[str, float] = {}
    if adaptive_stop is not None:
        link_kwargs["adaptive_stop"] = float(adaptive_stop)
        if adaptive_step is not None:
            link_kwargs["adaptive_step"] = float(adaptive_step)
    elif float(max_dist) > 20.0:
        # Avoid SubnetOversizeException on crowded frames when search_range is large.
        link_kwargs["adaptive_stop"] = 0.2

    linked = tp.link_df(
        df,
        search_range=max_dist,
        memory=max_frame_gap,
        pos_columns=["x", "y"],
        t_column="frame",
        **link_kwargs,
    )

    linked["event_id"] = linked["particle"].astype(int)

    use_symmetric = max_area_ratio is not None and float(max_area_ratio) > 0
    use_shrink = max_area_shrink_ratio is not None and float(max_area_shrink_ratio) > 0

    # Break tracks on large area jumps (symmetric) and/or excessive shrink only.
    if (use_symmetric or use_shrink) and "area" in linked.columns:
        linked = linked.sort_values(["event_id", "frame"])
        prev_area = linked.groupby("event_id")["area"].shift(1)
        breaks = prev_area.isna()

        if use_symmetric:
            ratio = np.maximum(linked["area"], prev_area) / np.maximum(
                1e-6, np.minimum(linked["area"], prev_area)
            )
            breaks = breaks | (prev_area.notna() & (ratio > float(max_area_ratio)))

        if use_shrink:
            thr = float(max_area_shrink_ratio)
            breaks = breaks | (
                prev_area.notna()
                & (prev_area > 1e-6)
                & (linked["area"] < prev_area / thr)
            )

        seg = breaks.groupby(linked["event_id"]).cumsum() - 1
        seg = seg.clip(lower=0).astype(int)

        keys = pd.MultiIndex.from_arrays([linked["event_id"].to_numpy(), seg.to_numpy()])
        linked["event_id"] = pd.factorize(keys)[0]

    if max_duration is not None:
        linked = linked.sort_values(["event_id", "frame"])
        chunk = (linked.groupby("event_id").cumcount() // int(max_duration)).astype(int)

        keys = pd.MultiIndex.from_arrays([linked["event_id"].to_numpy(), chunk.to_numpy()])
        linked["event_id"] = pd.factorize(keys)[0]

    out = linked["event_id"].rename("event_id")
    return out.reindex(regions.index)
