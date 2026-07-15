"""Spatial mother-at-birth validation from centroid / propagated ROI anchor CSVs."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .compare_annotations_to_tracks import (
    _first_existing,
    _resolve_manual_bud_event_column,
    _unnamed_leading_column,
)
from .propagated_roi_anchors import (
    STATIC_CENTROID_ANNOTATIONS_FILENAME,
    collapse_propagated_to_static_anchors,
    extract_mother_coords_at_frame,
    is_propagated_long_format,
    is_propagated_roi_anchors_path,
    is_spatial_mother_anchor_path,
    is_static_centroid_annotations_path,
    load_anchor_table,
    lookup_propagated_frame_row,
    MOTHER_ANCHORED_STATUS,
    PROPAGATED_ROIS_FILENAME,
)

logger = logging.getLogger(__name__)

MOTHER_CENTROID_ANNOTATIONS_FILENAME = STATIC_CENTROID_ANNOTATIONS_FILENAME


def is_mother_centroid_annotations_path(path: str | Path) -> bool:
    """True when ``path`` is the static spatial mother-centroid annotation CSV."""
    return is_static_centroid_annotations_path(path)


def _load_mother_centroid_rows(path: str | Path) -> pd.DataFrame:
    """Load static/propagated mother-anchor CSV into canonical centroid-row schema."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Mother centroid annotations not found: {path}")

    raw = pd.read_csv(path).copy()
    if is_propagated_long_format(raw):
        out = collapse_propagated_to_static_anchors(raw).rename(
            columns={
                "bud_x": "x",
                "bud_y": "y",
                "bud_frame": "t",
            }
        )
        if "movie" not in out.columns:
            out["movie"] = "unknown"
        if "anchor_index" not in out.columns and "anchor_id" in out.columns:
            out = out.rename(columns={"anchor_id": "anchor_index"})
        return out

    df = raw.copy()
    event_col = _first_existing(df, ["anchor_index", "event_id"])
    if event_col is None:
        event_col = _resolve_manual_bud_event_column(df)
    if event_col is None:
        leading = _unnamed_leading_column(df)
        event_col = leading

    required = {
        "event": event_col,
        "x": _first_existing(df, ["x", "X"]),
        "y": _first_existing(df, ["y", "Y"]),
        "t": _first_existing(df, ["t", "frame", "min_frame", "birth_frame"]),
        "mother_x": _first_existing(df, ["mother_x"]),
        "mother_y": _first_existing(df, ["mother_y"]),
        "mother_roi_x": _first_existing(df, ["mother_roi_x"]),
        "mother_roi_y": _first_existing(df, ["mother_roi_y"]),
        "mother_roi_w": _first_existing(df, ["mother_roi_w"]),
        "mother_roi_h": _first_existing(df, ["mother_roi_h"]),
    }
    missing = [name for name, col in required.items() if col is None]
    if missing:
        raise ValueError(
            f"{path} missing required mother-centroid columns: {', '.join(missing)}"
        )

    status_col = _first_existing(df, ["mother_status", "annotation_status"])
    radius_col = _first_existing(df, ["mother_radius_px", "mother_radius"])

    out = df[
        [event_col, required["x"], required["y"], required["t"],
         required["mother_x"], required["mother_y"],
         required["mother_roi_x"], required["mother_roi_y"],
         required["mother_roi_w"], required["mother_roi_h"]]
    ].copy()
    out.columns = [
        "anchor_index", "x", "y", "t",
        "mother_x", "mother_y",
        "mother_roi_x", "mother_roi_y", "mother_roi_w", "mother_roi_h",
    ]
    if "movie" in df.columns:
        out["movie"] = df["movie"].astype(str)
    else:
        out["movie"] = "unknown"
    for col in ("anchor_index", "x", "y", "t", "mother_x", "mother_y",
                "mother_roi_x", "mother_roi_y", "mother_roi_w", "mother_roi_h"):
        out[col] = pd.to_numeric(out[col], errors="coerce")

    if status_col is not None:
        out["mother_status"] = df[status_col].astype(str)
    else:
        out["mother_status"] = MOTHER_ANCHORED_STATUS

    if radius_col is not None:
        out["mother_radius_px"] = pd.to_numeric(df[radius_col], errors="coerce")
    else:
        out["mother_radius_px"] = np.nan

    out = out.dropna(subset=["anchor_index", "x", "y", "t"]).copy()
    out["anchor_index"] = out["anchor_index"].astype(int)
    out["t"] = out["t"].astype(int)
    return out.reset_index(drop=True)


def _load_cell_regions(regions_csv: str | Path) -> pd.DataFrame:
    """Load ``segmentation/regions.csv`` with required typed columns for lookup."""
    path = Path(regions_csv)
    if not path.exists():
        raise FileNotFoundError(f"Cell regions CSV not found: {path}")
    regions = pd.read_csv(path).copy()
    for col in ("frame", "cell_id"):
        if col not in regions.columns:
            raise ValueError(f"{path} missing required column: {col}")
    if "x" not in regions.columns or "y" not in regions.columns:
        if {"x0", "x1", "y0", "y1"}.issubset(regions.columns):
            regions["x"] = (
                pd.to_numeric(regions["x0"], errors="coerce")
                + pd.to_numeric(regions["x1"], errors="coerce")
            ) / 2.0
            regions["y"] = (
                pd.to_numeric(regions["y0"], errors="coerce")
                + pd.to_numeric(regions["y1"], errors="coerce")
            ) / 2.0
        else:
            raise ValueError(f"{path} missing required centroid columns: x,y")
    if not {"x0", "x1", "y0", "y1"}.issubset(regions.columns):
        # Fallback for tables that only expose centroids.
        regions["x0"] = pd.to_numeric(regions["x"], errors="coerce") - 0.5
        regions["x1"] = pd.to_numeric(regions["x"], errors="coerce") + 0.5
        regions["y0"] = pd.to_numeric(regions["y"], errors="coerce") - 0.5
        regions["y1"] = pd.to_numeric(regions["y"], errors="coerce") + 0.5
    regions["frame"] = pd.to_numeric(regions["frame"], errors="coerce").astype(int)
    regions["cell_id"] = pd.to_numeric(regions["cell_id"], errors="coerce")
    regions["x"] = pd.to_numeric(regions["x"], errors="coerce")
    regions["y"] = pd.to_numeric(regions["y"], errors="coerce")
    regions["x0"] = pd.to_numeric(regions["x0"], errors="coerce")
    regions["x1"] = pd.to_numeric(regions["x1"], errors="coerce")
    regions["y0"] = pd.to_numeric(regions["y0"], errors="coerce")
    regions["y1"] = pd.to_numeric(regions["y1"], errors="coerce")
    return regions.dropna(subset=["frame", "cell_id", "x", "y", "x0", "x1", "y0", "y1"]).copy()


def _load_event_t_birth(candidate_features_csv: str | Path) -> pd.DataFrame:
    """Return per-event birth frame table from mother-candidate features CSV."""
    path = Path(candidate_features_csv)
    if not path.exists():
        raise FileNotFoundError(f"Mother candidate features not found: {path}")
    feat = pd.read_csv(path).copy()
    movie_col = _first_existing(feat, ["movie"])
    event_col = _first_existing(feat, ["event_id"])
    t_col = _first_existing(feat, ["t_birth", "min_frame", "birth_frame"])
    if event_col is None or t_col is None:
        raise ValueError(f"{path} must contain event_id and t_birth (or min_frame)")
    if movie_col is not None:
        out = feat[[movie_col, event_col, t_col]].copy()
        out.columns = ["movie", "event_id", "t_birth"]
        out["movie"] = out["movie"].astype(str)
    else:
        out = feat[[event_col, t_col]].copy()
        out.columns = ["event_id", "t_birth"]
        out["movie"] = "unknown"
    out["event_id"] = pd.to_numeric(out["event_id"], errors="coerce")
    out["t_birth"] = pd.to_numeric(out["t_birth"], errors="coerce")
    out = out.dropna(subset=["event_id", "t_birth"]).copy()
    out["event_id"] = out["event_id"].astype(int)
    out["t_birth"] = out["t_birth"].astype(int)
    return out.groupby(["movie", "event_id"], as_index=False)["t_birth"].min()


def derive_cell_id_at_birth_frame(
    regions: pd.DataFrame,
    *,
    t_birth: int,
    mother_roi_x: float,
    mother_roi_y: float,
    mother_roi_w: float,
    mother_roi_h: float,
    mother_x: float,
    mother_y: float,
    mother_radius_px: float | None = None,
) -> tuple[int | None, dict[str, Any]]:
    """
    Map the single-frame mother ROI to a tracked ``cell_id`` at ``t_birth``.

    The ROI was annotated at bud birth; ``t_birth`` is the lookup frame in
    ``segmentation/regions.csv`` (1-based, same convention as pipeline tables).
    """
    frame_rows = regions.loc[regions["frame"] == int(t_birth)].copy()
    meta: dict[str, Any] = {
        "lookup_frame": int(t_birth),
        "n_cells_at_frame": int(len(frame_rows)),
        "derivation_method": None,
    }
    if frame_rows.empty:
        meta["derivation_method"] = "no_cells_at_frame"
        return None, meta

    roi_x1 = float(mother_roi_x)
    roi_y1 = float(mother_roi_y)
    roi_x2 = roi_x1 + float(mother_roi_w)
    roi_y2 = roi_y1 + float(mother_roi_h)
    roi_area = max(1e-9, (roi_x2 - roi_x1) * (roi_y2 - roi_y1))

    overlap_hits: list[tuple[float, float, float, int]] = []
    in_roi: list[tuple[float, int]] = []
    for _, row in frame_rows.iterrows():
        x = float(row["x"])
        y = float(row["y"])
        x0 = float(row["x0"])
        x1 = float(row["x1"])
        y0 = float(row["y0"])
        y1 = float(row["y1"])
        inter_w = max(0.0, min(roi_x2, x1) - max(roi_x1, x0))
        inter_h = max(0.0, min(roi_y2, y1) - max(roi_y1, y0))
        inter = inter_w * inter_h
        if inter > 0.0:
            cell_area = max(1e-9, (x1 - x0) * (y1 - y0))
            overlap_cell = inter / cell_area
            overlap_roi = inter / roi_area
            dist = float(np.hypot(x - float(mother_x), y - float(mother_y)))
            overlap_hits.append((overlap_cell, overlap_roi, dist, int(row["cell_id"])))
        if roi_x1 <= x < roi_x2 and roi_y1 <= y < roi_y2:
            dist = float(np.hypot(x - float(mother_x), y - float(mother_y)))
            in_roi.append((dist, int(row["cell_id"])))

    if overlap_hits:
        overlap_hits.sort(key=lambda item: (-item[0], -item[1], item[2]))
        best_overlap_cell, best_overlap_roi, best_dist, best_cell_id = overlap_hits[0]
        meta["derivation_method"] = "roi_overlap_hit"
        meta["centroid_distance_px"] = best_dist
        meta["roi_overlap_fraction_cell"] = best_overlap_cell
        meta["roi_overlap_fraction_roi"] = best_overlap_roi
        return best_cell_id, meta

    if in_roi:
        in_roi.sort(key=lambda item: item[0])
        meta["derivation_method"] = "centroid_in_roi_fallback"
        meta["centroid_distance_px"] = in_roi[0][0]
        meta["roi_overlap_fraction_cell"] = 0.0
        meta["roi_overlap_fraction_roi"] = 0.0
        return in_roi[0][1], meta

    if mother_radius_px is not None and np.isfinite(mother_radius_px) and float(mother_radius_px) > 0:
        radius = float(mother_radius_px)
        near: list[tuple[float, int]] = []
        for _, row in frame_rows.iterrows():
            dist = float(np.hypot(float(row["x"]) - float(mother_x), float(row["y"]) - float(mother_y)))
            if dist <= radius:
                near.append((dist, int(row["cell_id"])))
        if near:
            near.sort(key=lambda item: item[0])
            meta["derivation_method"] = "radius_fallback"
            meta["centroid_distance_px"] = near[0][0]
            meta["roi_overlap_fraction_cell"] = 0.0
            meta["roi_overlap_fraction_roi"] = 0.0
            return near[0][1], meta

    meta["derivation_method"] = "no_match"
    meta["centroid_distance_px"] = float("nan")
    meta["roi_overlap_fraction_cell"] = float("nan")
    meta["roi_overlap_fraction_roi"] = float("nan")
    return None, meta


def _prepare_bud_regions_for_matching(bud_regions_csv: str | Path) -> pd.DataFrame:
    """Normalize bud regions into movie/event/frame centroid rows for matching."""
    regions = pd.read_csv(bud_regions_csv).copy()
    if "event_id" not in regions.columns:
        raise ValueError(f"{bud_regions_csv} missing event_id column")
    if "frame" not in regions.columns:
        for alt in ("t", "min_frame", "birth_frame"):
            if alt in regions.columns:
                regions = regions.rename(columns={alt: "frame"})
                break
    if "frame" not in regions.columns:
        raise ValueError(f"{bud_regions_csv} missing frame column")

    if "movie" not in regions.columns:
        regions["movie"] = "unknown"
    if "x" not in regions.columns or "y" not in regions.columns:
        if {"y0", "y1", "x0", "x1"}.issubset(regions.columns):
            regions["x"] = (pd.to_numeric(regions["x0"], errors="coerce") + pd.to_numeric(regions["x1"], errors="coerce")) / 2.0
            regions["y"] = (pd.to_numeric(regions["y0"], errors="coerce") + pd.to_numeric(regions["y1"], errors="coerce")) / 2.0
        else:
            raise ValueError(f"{bud_regions_csv} missing x/y or bbox columns")

    out = regions[["movie", "event_id", "frame", "x", "y"]].copy()
    out["movie"] = out["movie"].astype(str)
    out["event_id"] = pd.to_numeric(out["event_id"], errors="coerce")
    out["frame"] = pd.to_numeric(out["frame"], errors="coerce")
    out["x"] = pd.to_numeric(out["x"], errors="coerce")
    out["y"] = pd.to_numeric(out["y"], errors="coerce")
    out = out.dropna().copy()
    out["event_id"] = out["event_id"].astype(int)
    out["frame"] = out["frame"].astype(int)
    return out.rename(columns={"x": "centroid_x", "y": "centroid_y"})


def build_manual_mother_labels_from_centroids(
    *,
    centroid_csv: str | Path,
    pipeline_bud_events_csv: str | Path,
    cell_regions_csv: str | Path,
    candidate_features_csv: str | Path,
    bud_regions_csv: str | Path | None = None,
    bud_masks_npz: str | Path | None = None,
    cell_masks_npz: str | Path | None = None,
    movie: str | None = None,
    max_dist: float | None = None,
    max_dt: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convert spatial mother-centroid annotations into Step-8-compatible labels.

    Delegates to ``build_event_labels_from_centroid_anchors`` so validation uses
    the same candidate-projection path as production and experiments.

    Returns
    -------
    manual_labels:
        Columns ``movie``, ``event_id``, ``manual_mother_cell_id``, ``annotation_status``.
    match_details:
        Per-anchor diagnostics (bud match, mother candidate, lookup frame).
    """
    from pipeline.lineages.mother_assignment.features.label_candidates_from_centroid_anchors import (
        CENTROID_ANCHOR_LABEL_DEFAULTS,
        _resolve_eval_mask_paths,
        build_event_labels_from_centroid_anchors,
    )

    del pipeline_bud_events_csv  # retained for API compatibility; matching uses bud regions

    bud_masks_path, cell_masks_path, bud_regions_path = _resolve_eval_mask_paths(
        candidate_features_csv,
        bud_masks_npz=bud_masks_npz,
        cell_masks_npz=cell_masks_npz,
        bud_regions_csv=bud_regions_csv,
    )

    label_params = dict(CENTROID_ANCHOR_LABEL_DEFAULTS)
    if max_dist is not None:
        label_params["bud_match_radius_px"] = float(max_dist)
    if max_dt is not None:
        label_params["temporal_tolerance_frames"] = int(max_dt)

    manual_labels, match_details, _ = build_event_labels_from_centroid_anchors(
        anchors_csv=centroid_csv,
        candidates_csv=candidate_features_csv,
        bud_regions_csv=bud_regions_path,
        bud_masks_npz=bud_masks_path,
        cell_regions_csv=cell_regions_csv,
        cell_masks_npz=cell_masks_path,
        movie=movie,
        label_params=label_params,
    )
    return manual_labels, match_details
