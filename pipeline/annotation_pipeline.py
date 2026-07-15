"""High-level wrappers: connected components → TrackPy → event/cell summaries.

Two parallel flows share :func:`pipeline.trackPY_clustering.track_events_trackpy`:

1. **Budding events** — binary TAP-derived masks (:func:`extract_regions_from_masks`)
   assign persistent ``event_id`` trajectories, then quality filters yield a kept set.

2. **Cells** — Cellpose instance labels (:func:`extract_regions_from_uint16_instances`)
   assign ``cell_id`` with optional area-based track splitting for segmentation tables.

Both flows expect ``frame`` in the detection tables to follow the same convention as
:mod:`pipeline.bud_region_extraction` (default **1-based** ``frame`` labels).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .bud_region_extraction import extract_regions_from_masks, extract_regions_from_uint16_instances
from .metrics import event_features, summarize_cells, summarize_events
from .trackPY_clustering import track_events_trackpy


def annotation_pipeline_budding_events(
    tap_masks: str | Path,
    max_dist: float = 7,
    max_frame_gap: int = 3,
    max_duration: int | None = None,
    max_area_ratio: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Segment budding TIFF masks into detections, link with TrackPy, summarize events.

    Writes per-detection crops to a sibling ``bud_detection_masks.npz`` by substituting
    the filename ``budding_regions.tif`` (legacy string replace, same as historical scripts).

    Parameters
    ----------
    tap_masks:
        Path to a budding mask stack; typically named ``budding_regions.tif``.
    max_dist, max_frame_gap, max_duration, max_area_ratio:
        Forwarded to :func:`track_events_trackpy`.

    Returns
    -------
    events_df
        One row per surviving ``event_id`` after :func:`pipeline.metrics.event_features`
        filtering hooks (see caller ``step5`` / config).
    regions
        Full detection table including ``event_id`` per row (may include filtered-out IDs in ``event_id_filtered``).
    """
    regions = extract_regions_from_masks(
        tap_masks,
        min_area=20,
        frame_base=1,
        save_masks_npz=str(tap_masks).replace("budding_regions.tif", "bud_detection_masks.npz"),
    )

    regions["event_id"] = track_events_trackpy(
        regions,
        max_dist=max_dist,
        max_frame_gap=max_frame_gap,
        max_duration=max_duration,
        max_area_ratio=max_area_ratio,
    )

    feats = event_features(regions)

    good = feats["event_id"]

    regions["event_id_filtered"] = regions["event_id"].where(regions["event_id"].isin(good), np.nan)

    regions_filtered = regions[regions["event_id"].isin(good)].copy()

    members = (
        regions_filtered.reset_index(names="detection_idx")
        .groupby("event_id")["detection_idx"]
        .apply(list)
        .rename("detection_indices")
        .reset_index()
    )

    events_df = summarize_events(regions_filtered)

    events_df = events_df.merge(members, on="event_id", how="left")
    return events_df, regions


def annotation_pipeline_cells(
    tap_masks: str | Path,
    max_dist: float = 20,
    max_frame_gap: int = 2,
    max_duration: int | None = None,
    max_area_ratio: float | None = None,
    max_area_shrink_ratio: float | None = None,
    min_area: int = 20,
    regions: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Link Cellpose instance regions with TrackPy and summarize cells.

    Parameters
    ----------
    tap_masks:
        Path to uint16 instance segmentation TIFF when ``regions`` is ``None``.
    max_dist, max_frame_gap, max_duration, max_area_ratio, max_area_shrink_ratio:
        Forwarded to :func:`track_events_trackpy`.
    min_area:
        Minimum detection area when extracting from ``tap_masks`` via
        :func:`extract_regions_from_uint16_instances`.
    regions:
        Optional pre-built detection table (e.g. from step 4) to avoid re-reading TIFF.

    Returns
    -------
    events_df
        Per-``cell_id`` summary from :func:`pipeline.metrics.summarize_cells`.
    regions
        Detection rows with ``cell_id`` column populated.

    Notes
    -----
    TrackPy uses the ``frame`` column as time (``t_column``); it must stay aligned
    with movie slice indexing via ``frame_base`` from extraction (**1-based** in this pipeline).

    ``max_area_shrink_ratio`` splits a trajectory when area vs the previous linked
    frame drops sharply (mitosis / daughter exit). See :func:`track_events_trackpy`.
    """
    if regions is None:
        regions = extract_regions_from_uint16_instances(
            tap_masks,
            min_area=min_area,
            frame_base=1,
            save_masks_npz=str(tap_masks).replace(".tif", ".npz"),
        )
    else:
        regions = regions.copy()

    regions["cell_id"] = track_events_trackpy(
        regions,
        max_dist=max_dist,
        max_frame_gap=max_frame_gap,
        max_duration=max_duration,
        max_area_ratio=max_area_ratio,
        max_area_shrink_ratio=max_area_shrink_ratio,
    )

    members = (
        regions.reset_index(names="detection_idx")
        .groupby("cell_id")["detection_idx"]
        .apply(list)
        .rename("detection_indices")
        .reset_index()
    )

    events_df = summarize_cells(regions)

    events_df = events_df.merge(members, on="cell_id", how="left")
    return events_df, regions
