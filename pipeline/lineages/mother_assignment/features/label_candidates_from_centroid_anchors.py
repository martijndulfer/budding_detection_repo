#!/usr/bin/env python3
"""
Label interpretable candidate tables from manual bud/mother centroid anchors.

Converts spatial anchor annotations into ``event_has_manual`` / ``is_manual_mother``
labels projected onto a specific pipeline run's detected events and candidate cells.
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from pipeline.propagated_roi_anchors import (
    BudAnchorEventMatch,
    anchor_annotation_status_map,
    collapse_propagated_to_static_anchors,
    extract_mother_coords_at_frame,
    is_propagated_long_format,
    load_anchor_table,
    lookup_propagated_frame_row,
    match_anchors_to_events_one_to_one,
)

from ..models.data import (
    MOTHER_RANKER_EXCLUDED_ANNOTATION_STATUSES,
    candidate_recall_stats,
    validate_candidate_table,
)
from .interpretable_v2 import get_npz_mask, load_npz, parse_detection_id_value

logger = logging.getLogger(__name__)

MOTHER_ANCHORED_STATUS = "mother_anchored"

# Shared defaults for centroid-anchor labelling (production, Step 8, experiments).
CENTROID_ANCHOR_LABEL_DEFAULTS: dict[str, Any] = {
    "bud_match_radius_px": 15.0,
    "mother_match_radius_px": 25.0,
    "temporal_tolerance_frames": 3,
    "segmentation_frame_offset": 0,
    "drop_unmatched_anchors": False,
    "require_mother_within_radius": True,
    "min_mother_roi_overlap_fraction_cell": 0.5,
    "min_mother_roi_overlap_fraction_roi": 0.3,
    "mother_overlap_scan_propagated_frames": True,
}

ANCHOR_REQUIRED_COLUMNS = (
    "movie",
    "anchor_id",
    "bud_x",
    "bud_y",
    "bud_frame",
    "mother_x",
    "mother_y",
    "mother_frame",
    "mother_status",
)

DIAGNOSTIC_COLUMNS = (
    "anchor_id",
    "anchor_bud_x",
    "anchor_bud_y",
    "anchor_bud_frame",
    "anchor_mother_x",
    "anchor_mother_y",
    "anchor_mother_frame",
    "anchor_bud_match_distance_px",
    "anchor_mother_match_distance_px",
    "anchor_label_source",
    "anchor_lookup_frame",
)


@dataclass(frozen=True)
class AnchorRow:
    """One manual anchor describing bud and mother centroid targets for an event."""

    movie: str
    anchor_id: int
    bud_x: float
    bud_y: float
    bud_frame: int
    mother_x: float
    mother_y: float
    mother_frame: int
    mother_radius_px: float | None
    mother_status: str


@dataclass
class _AnchorSources:
    """Anchor payload split into static rows and optional propagated-long table."""

    anchors: list[AnchorRow]
    propagated: pd.DataFrame | None
    static_by_anchor: pd.DataFrame


@dataclass
class BudMatch:
    """Result of matching an anchor bud centroid to a detected event id."""

    anchor: AnchorRow
    event_id: int
    bud_match_distance_px: float


@dataclass
class AnchorLabelResult:
    """Accepted mother label mapped onto one event/candidate in the table."""

    anchor: AnchorRow
    event_id: int
    candidate_cell_id: int
    bud_match_distance_px: float
    mother_match_distance_px: float
    manual_in_candidates: bool


def _first_existing(df: pd.DataFrame, names: Sequence[str]) -> str | None:
    """Return first column name present in ``df`` from an ordered candidate list."""
    for name in names:
        if name in df.columns:
            return name
    return None


def _canonicalize_regions(
    df: pd.DataFrame,
    *,
    object_col_names: Sequence[str],
    default_movie: str | None = None,
) -> pd.DataFrame:
    """Normalize region tables to a canonical schema needed for anchor matching."""
    out = df.copy()
    if "movie" not in out.columns:
        out["movie"] = default_movie if default_movie else "unknown"

    object_col = _first_existing(out, list(object_col_names))
    if object_col is None:
        raise ValueError(f"Region table missing object id column; tried {object_col_names}")

    if object_col != object_col_names[0]:
        out = out.rename(columns={object_col: object_col_names[0]})

    if "frame" not in out.columns:
        for alt in ("t", "min_frame", "birth_frame"):
            if alt in out.columns:
                out = out.rename(columns={alt: "frame"})
                break
    if "frame" not in out.columns:
        raise ValueError("Region table missing frame column")

    if "detection_id" not in out.columns:
        for alt in ("mask_key", "detection_idx", "detection_index"):
            if alt in out.columns:
                out = out.rename(columns={alt: "detection_id"})
                break

    if "detection_id" not in out.columns:
        out["detection_id"] = np.arange(len(out), dtype=int)

    if not {"y0", "y1", "x0", "x1"}.issubset(out.columns):
        bbox_col = _first_existing(out, ["bbox", "BoundingBox", "bounding_box"])
        if bbox_col is not None:
            parts = out[bbox_col].astype(str).str.split(",", expand=True)
            if parts.shape[1] >= 4:
                out["y0"] = pd.to_numeric(parts[0], errors="coerce")
                out["x0"] = pd.to_numeric(parts[1], errors="coerce")
                out["y1"] = pd.to_numeric(parts[2], errors="coerce")
                out["x1"] = pd.to_numeric(parts[3], errors="coerce")
        elif {"x", "y"}.issubset(out.columns):
            half = 2
            out["x0"] = pd.to_numeric(out["x"], errors="coerce") - half
            out["x1"] = pd.to_numeric(out["x"], errors="coerce") + half
            out["y0"] = pd.to_numeric(out["y"], errors="coerce") - half
            out["y1"] = pd.to_numeric(out["y"], errors="coerce") + half

    required = ["movie", "frame", object_col_names[0], "detection_id", "y0", "y1", "x0", "x1"]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"Region table missing columns {missing}")

    out["movie"] = out["movie"].astype(str)
    out["detection_id"] = out["detection_id"].map(parse_detection_id_value)
    for col in ("frame", object_col_names[0], "y0", "y1", "x0", "x1"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["frame", object_col_names[0], "detection_id", "y0", "y1", "x0", "x1"]).copy()
    for col in ("frame", object_col_names[0], "detection_id", "y0", "y1", "x0", "x1"):
        out[col] = out[col].astype(int)
    return out.reset_index(drop=True)


def _load_anchor_sources(path: str | Path, *, movie: str | None = None) -> _AnchorSources:
    """Load anchor table and derive static/propagated sources for matching."""
    raw = load_anchor_table(path, movie=movie)
    propagated = raw if is_propagated_long_format(raw) else None
    if propagated is not None:
        static_df = collapse_propagated_to_static_anchors(raw, movie=movie)
    else:
        static_df = raw.loc[raw["mother_status"] == MOTHER_ANCHORED_STATUS].copy()

    anchors: list[AnchorRow] = []
    for _, row in static_df.iterrows():
        if movie is not None and str(row["movie"]) != str(movie):
            continue
        anchors.append(
            AnchorRow(
                movie=str(row["movie"]),
                anchor_id=int(row["anchor_id"]),
                bud_x=float(row["bud_x"]),
                bud_y=float(row["bud_y"]),
                bud_frame=int(row["bud_frame"]),
                mother_x=float(row["mother_x"]),
                mother_y=float(row["mother_y"]),
                mother_frame=int(row["mother_frame"]),
                mother_radius_px=float(row["mother_radius_px"])
                if pd.notna(row.get("mother_radius_px"))
                else None,
                mother_status=str(row["mother_status"]),
            )
        )

    static_by_anchor = static_df.set_index("anchor_id", drop=False)
    return _AnchorSources(anchors=anchors, propagated=propagated, static_by_anchor=static_by_anchor)


def _load_anchors(path: str | Path, *, movie: str | None = None) -> list[AnchorRow]:
    """Compatibility helper returning only parsed static anchors."""
    return _load_anchor_sources(path, movie=movie).anchors


def _centroid_from_row(
    masks: Mapping[str, np.ndarray],
    *,
    detection_id: int,
    y0: int,
    x0: int,
    y1: int,
    x1: int,
) -> tuple[float, float]:
    """Get mask centroid for one detection row, falling back to bbox center if missing."""
    try:
        mask = get_npz_mask(masks, detection_id)
        ys, xs = np.nonzero(mask)
        if ys.size:
            # NPZ masks are cropped to detection bbox; convert centroid back to
            # full-frame coordinates using the bbox origin.
            return float(y0) + float(ys.mean()), float(x0) + float(xs.mean())
    except KeyError:
        pass
    return (float(y0) + float(y1)) / 2.0, (float(x0) + float(x1)) / 2.0


def _prepare_bud_centroids(
    bud_regions: pd.DataFrame,
    bud_masks: Mapping[str, np.ndarray],
) -> pd.DataFrame:
    """Build per-bud centroid table used to align anchors with detected events."""
    rows: list[dict[str, Any]] = []
    for _, row in bud_regions.iterrows():
        cy, cx = _centroid_from_row(
            bud_masks,
            detection_id=int(row["detection_id"]),
            y0=int(row["y0"]),
            x0=int(row["x0"]),
            y1=int(row["y1"]),
            x1=int(row["x1"]),
        )
        rows.append(
            {
                "movie": str(row["movie"]),
                "event_id": int(row["event_id"]),
                "frame": int(row["frame"]),
                "centroid_y": cy,
                "centroid_x": cx,
            }
        )
    return pd.DataFrame(rows)


def _match_anchor_to_event(
    anchor: AnchorRow,
    bud_centroids: pd.DataFrame,
    *,
    temporal_tolerance: int,
    bud_match_radius_px: float,
) -> BudMatch | None:
    """Match one anchor to nearest event centroid track within space/time tolerances."""
    movie_rows = bud_centroids.loc[bud_centroids["movie"] == anchor.movie].copy()
    if movie_rows.empty:
        return None

    frame_lo = anchor.bud_frame - int(temporal_tolerance)
    frame_hi = anchor.bud_frame + int(temporal_tolerance)
    in_window = movie_rows.loc[(movie_rows["frame"] >= frame_lo) & (movie_rows["frame"] <= frame_hi)].copy()
    if in_window.empty:
        return None

    in_window["dist"] = np.hypot(
        in_window["centroid_x"] - anchor.bud_x,
        in_window["centroid_y"] - anchor.bud_y,
    )

    best_event = None
    best_dist = float("inf")
    for event_id, group in in_window.groupby("event_id"):
        dist = float(group["dist"].min())
        if dist < best_dist:
            best_dist = dist
            best_event = int(event_id)

    if best_event is None or best_dist > float(bud_match_radius_px):
        return None
    return BudMatch(anchor=anchor, event_id=best_event, bud_match_distance_px=best_dist)


def _cell_centroid_at_frame(
    cell_regions: pd.DataFrame,
    cell_masks: Mapping[str, np.ndarray],
    *,
    movie: str,
    cell_id: int,
    target_frame: int,
) -> tuple[float, float] | None:
    """Return a candidate cell centroid near the requested frame for distance matching."""
    rows = cell_regions.loc[
        (cell_regions["movie"] == movie) & (cell_regions["cell_id"] == int(cell_id))
    ].copy()
    if rows.empty:
        return None
    rows["frame_delta"] = (rows["frame"] - int(target_frame)).abs()
    row = rows.sort_values("frame_delta").iloc[0]
    return _centroid_from_row(
        cell_masks,
        detection_id=int(row["detection_id"]),
        y0=int(row["y0"]),
        x0=int(row["x0"]),
        y1=int(row["y1"]),
        x1=int(row["x1"]),
    )


def _cell_regions_with_centroids(cell_regions: pd.DataFrame) -> pd.DataFrame:
    """Ensure region table has centroid ``x``/``y`` columns derived from bboxes if needed."""
    out = cell_regions.copy()
    if "x" not in out.columns or "y" not in out.columns:
        out["x"] = (pd.to_numeric(out["x0"], errors="coerce") + pd.to_numeric(out["x1"], errors="coerce")) / 2.0
        out["y"] = (pd.to_numeric(out["y0"], errors="coerce") + pd.to_numeric(out["y1"], errors="coerce")) / 2.0
    return out


def _bbox_roi_overlap_fractions(
    roi_x: float,
    roi_y: float,
    roi_w: float,
    roi_h: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> tuple[float, float]:
    """Return ``(overlap_fraction_cell, overlap_fraction_roi)`` for one bbox vs ROI."""
    roi_x2 = float(roi_x) + float(roi_w)
    roi_y2 = float(roi_y) + float(roi_h)
    inter_w = max(0.0, min(roi_x2, float(x1)) - max(float(roi_x), float(x0)))
    inter_h = max(0.0, min(roi_y2, float(y1)) - max(float(roi_y), float(y0)))
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0, 0.0
    cell_area = max(1e-9, (float(x1) - float(x0)) * (float(y1) - float(y0)))
    roi_area = max(1e-9, float(roi_w) * float(roi_h))
    return inter / cell_area, inter / roi_area


def _frames_to_scan_for_mother_overlap(
    target_frame: int,
    propagated: pd.DataFrame | None,
    *,
    anchor_id: int,
    temporal_tolerance: int,
    scan_propagated: bool,
) -> list[int]:
    """Return pipeline ``t_birth`` plus propagated annotated frames to scan for mother overlap."""
    frames = [int(target_frame)]
    if not scan_propagated or propagated is None or propagated.empty:
        return frames
    frame_col = (
        "pipeline_frame"
        if "pipeline_frame" in propagated.columns
        else ("annotated_slice" if "annotated_slice" in propagated.columns else "annotated_frame")
    )
    if frame_col not in propagated.columns:
        return frames

    subset = propagated.loc[propagated["anchor_id"] == int(anchor_id)].copy()
    if subset.empty:
        return frames

    ann = pd.to_numeric(subset[frame_col], errors="coerce").dropna().astype(int)
    extras = sorted({int(f) for f in ann}, key=lambda f: (abs(f - int(target_frame)), f))
    for frame in extras:
        if frame not in frames:
            frames.append(frame)
    return frames


def _cell_region_at_exact_frame(
    cell_regions: pd.DataFrame,
    *,
    movie: str,
    cell_id: int,
    frame: int,
) -> pd.Series | None:
    """Return one cell-region row at an exact frame, if present."""
    rows = cell_regions.loc[
        (cell_regions["movie"] == str(movie))
        & (cell_regions["cell_id"] == int(cell_id))
        & (cell_regions["frame"] == int(frame))
    ]
    if rows.empty:
        return None
    return rows.iloc[0]


def _choose_mother_candidate(
    anchor: AnchorRow,
    candidates: pd.DataFrame,
    cell_regions: pd.DataFrame,
    cell_masks: Mapping[str, np.ndarray],
    *,
    event_id: int,
    segmentation_frame_offset: int,
    mother_match_radius_px: float,
    require_mother_within_radius: bool,
    mother_coords: Mapping[str, Any] | None = None,
    lookup_frame: int | None = None,
    propagated: pd.DataFrame | None = None,
    static_row: pd.Series | None = None,
    temporal_tolerance_frames: int = 3,
    min_mother_roi_overlap_fraction_cell: float = 0.5,
    min_mother_roi_overlap_fraction_roi: float = 0.3,
    mother_overlap_scan_propagated_frames: bool = True,
) -> tuple[int | None, float, bool]:
    """Select the shortlisted candidate with strongest mother-ROI bbox overlap."""
    event_rows = candidates.loc[
        (candidates["movie"] == anchor.movie) & (candidates["event_id"] == int(event_id))
    ].copy()
    if event_rows.empty:
        return None, float("nan"), False

    if lookup_frame is None:
        lookup_frame = int(anchor.mother_frame)
    target_frame = int(lookup_frame) + int(segmentation_frame_offset)

    candidate_ids = [int(c) for c in event_rows["candidate_cell_id"].astype(int).unique()]
    scan_frames = _frames_to_scan_for_mother_overlap(
        target_frame,
        propagated,
        anchor_id=int(anchor.anchor_id),
        temporal_tolerance=int(temporal_tolerance_frames),
        scan_propagated=bool(mother_overlap_scan_propagated_frames),
    )

    best: tuple[float, float, float, int, int] | None = None
    for scan_frame in scan_frames:
        frame_row = None
        if propagated is not None:
            frame_row = lookup_propagated_frame_row(
                propagated,
                anchor_id=int(anchor.anchor_id),
                target_frame=int(scan_frame),
            )
        coords = extract_mother_coords_at_frame(frame_row, static_row=static_row)
        if mother_coords is not None and int(scan_frame) == int(target_frame):
            # Keep the ROI row chosen for pipeline t_birth when scanning that frame.
            coords = dict(mother_coords)

        roi_x = coords.get("mother_roi_x")
        roi_y = coords.get("mother_roi_y")
        roi_w = coords.get("mother_roi_w")
        roi_h = coords.get("mother_roi_h")
        mother_x = coords.get("mother_x")
        mother_y = coords.get("mother_y")
        if None in (roi_x, roi_y, roi_w, roi_h, mother_x, mother_y):
            continue

        seg_frame = int(scan_frame) + int(segmentation_frame_offset)
        for cell_id in candidate_ids:
            row = _cell_region_at_exact_frame(
                cell_regions,
                movie=anchor.movie,
                cell_id=int(cell_id),
                frame=seg_frame,
            )
            if row is None:
                continue

            overlap_cell, overlap_roi = _bbox_roi_overlap_fractions(
                float(roi_x),
                float(roi_y),
                float(roi_w),
                float(roi_h),
                float(row["x0"]),
                float(row["y0"]),
                float(row["x1"]),
                float(row["y1"]),
            )
            if overlap_cell < float(min_mother_roi_overlap_fraction_cell):
                continue
            if overlap_roi < float(min_mother_roi_overlap_fraction_roi):
                continue

            centroid = _centroid_from_row(
                cell_masks,
                detection_id=int(row["detection_id"]),
                y0=int(row["y0"]),
                x0=int(row["x0"]),
                y1=int(row["y1"]),
                x1=int(row["x1"]),
            )
            dist = float(np.hypot(centroid[1] - float(mother_x), centroid[0] - float(mother_y)))
            score = (float(overlap_cell), float(overlap_roi), -dist, -abs(int(scan_frame) - int(target_frame)), int(cell_id))
            if best is None or score > best:
                best = score

    if best is None:
        return None, float("nan"), False

    _, _, best_dist_neg, _, best_cell = best
    best_dist = float(-best_dist_neg)
    in_candidates = bool((event_rows["candidate_cell_id"].astype(int) == int(best_cell)).any())

    mother_radius = None
    if mother_coords is not None:
        mother_radius = mother_coords.get("mother_radius_px")
    if mother_radius is None:
        mother_radius = anchor.mother_radius_px
    radius = float(mother_match_radius_px)
    if mother_radius is not None and np.isfinite(mother_radius):
        radius = max(radius, float(mother_radius))
    if require_mother_within_radius and best_dist > radius:
        return None, best_dist, in_candidates

    return int(best_cell), best_dist, in_candidates


def label_candidates_from_centroid_anchors(
    *,
    anchors_csv: str | Path,
    candidates_csv: str | Path,
    bud_regions_csv: str | Path,
    bud_masks_npz: str | Path,
    cell_regions_csv: str | Path,
    cell_masks_npz: str | Path,
    out_csv: str | Path,
    movie: str | None = None,
    bud_match_radius_px: float = 15.0,
    mother_match_radius_px: float = 25.0,
    temporal_tolerance_frames: int = 3,
    segmentation_frame_offset: int = 0,
    drop_unmatched_anchors: bool = False,
    require_mother_within_radius: bool = True,
    min_mother_roi_overlap_fraction_cell: float = 0.5,
    min_mother_roi_overlap_fraction_roi: float = 0.3,
    mother_overlap_scan_propagated_frames: bool = True,
) -> dict[str, Any]:
    """Project centroid anchors onto a candidate table and write labelled outputs."""
    sources = _load_anchor_sources(anchors_csv, movie=movie)
    anchors = sources.anchors
    candidates = pd.read_csv(candidates_csv).copy()
    default_movie = movie or (anchors[0].movie if anchors else None)

    if "t_birth" not in candidates.columns:
        raise ValueError("Candidate table must contain t_birth for frame-aligned anchor labelling")
    t_birth_by_event = (
        candidates.groupby(["movie", "event_id"], as_index=False)["t_birth"].min().astype({"t_birth": int})
    )
    t_birth_lookup = {
        (str(row["movie"]), int(row["event_id"])): int(row["t_birth"])
        for _, row in t_birth_by_event.iterrows()
    }

    bud_regions = _canonicalize_regions(
        pd.read_csv(bud_regions_csv),
        object_col_names=("event_id", "track_id", "object_id"),
        default_movie=default_movie,
    )
    cell_regions = _canonicalize_regions(
        pd.read_csv(cell_regions_csv),
        object_col_names=("cell_id", "track_id", "lineage_id", "object_id"),
        default_movie=default_movie,
    )
    bud_masks = load_npz(Path(bud_masks_npz))
    cell_masks = load_npz(Path(cell_masks_npz))
    bud_centroids = _prepare_bud_centroids(bud_regions, bud_masks)

    for col in ("manual_mother_cell_id", "is_manual_mother", "event_has_manual"):
        if col not in candidates.columns:
            candidates[col] = 0
    for col in DIAGNOSTIC_COLUMNS:
        if col not in candidates.columns:
            if col == "anchor_label_source":
                candidates[col] = pd.Series([None] * len(candidates), dtype=object)
            else:
                candidates[col] = np.nan
    if "manual_in_initial_candidates" not in candidates.columns:
        candidates["manual_in_initial_candidates"] = 0
    if "annotation_status" not in candidates.columns:
        candidates["annotation_status"] = np.nan

    labelled = candidates.copy()
    anchor_status_by_id = anchor_annotation_status_map(anchors_csv, movie=movie)
    match_rows: list[dict[str, Any]] = []
    unmatched_rows: list[dict[str, Any]] = []
    mother_missing_rows: list[dict[str, Any]] = []
    accepted: list[AnchorLabelResult] = []

    candidate_events_by_movie: dict[str, list[int]] = {}
    for mov, ev in t_birth_lookup:
        candidate_events_by_movie.setdefault(str(mov), []).append(int(ev))
    for mov in candidate_events_by_movie:
        candidate_events_by_movie[mov] = sorted(set(candidate_events_by_movie[mov]))

    bud_match_by_anchor: dict[tuple[str, int], BudAnchorEventMatch] = {}
    anchors_by_movie: dict[str, list[AnchorRow]] = {}
    for anchor in anchors:
        anchors_by_movie.setdefault(anchor.movie, []).append(anchor)

    for mov, movie_anchors in anchors_by_movie.items():
        event_ids = candidate_events_by_movie.get(mov, [])
        bud_frames = {int(a.anchor_id): int(a.bud_frame) for a in movie_anchors}
        matches, unmatched_ids = match_anchors_to_events_one_to_one(
            movie=mov,
            anchor_ids=[int(a.anchor_id) for a in movie_anchors],
            anchor_bud_frames=bud_frames,
            bud_centroids=bud_centroids,
            event_ids=event_ids,
            propagated=sources.propagated,
            static_by_anchor=sources.static_by_anchor,
            temporal_tolerance=temporal_tolerance_frames,
            bud_match_radius_px=bud_match_radius_px,
        )
        for match in matches:
            bud_match_by_anchor[(mov, int(match.anchor_id))] = match
        unmatched_set = {int(a) for a in unmatched_ids}
        for anchor in movie_anchors:
            if int(anchor.anchor_id) in unmatched_set:
                unmatched_rows.append(
                    {
                        "movie": anchor.movie,
                        "anchor_id": anchor.anchor_id,
                        "reason": "bud_event_not_matched",
                        "bud_x": anchor.bud_x,
                        "bud_y": anchor.bud_y,
                        "bud_frame": anchor.bud_frame,
                        "matched_frame": np.nan,
                    }
                )

    for anchor in anchors:
        anchor_status = str(
            anchor_status_by_id.get(int(anchor.anchor_id), MOTHER_ANCHORED_STATUS)
        )
        if anchor_status in MOTHER_RANKER_EXCLUDED_ANNOTATION_STATUSES:
            continue

        static_row = (
            sources.static_by_anchor.loc[int(anchor.anchor_id)]
            if int(anchor.anchor_id) in sources.static_by_anchor.index
            else None
        )
        bud_assignment = bud_match_by_anchor.get((anchor.movie, int(anchor.anchor_id)))
        if bud_assignment is None:
            continue

        bud_match = BudMatch(
            anchor=anchor,
            event_id=int(bud_assignment.event_id),
            bud_match_distance_px=float(bud_assignment.bud_match_distance_px),
        )
        matched_frame = bud_assignment.matched_frame

        lookup_frame = t_birth_lookup.get((anchor.movie, int(bud_match.event_id)))
        frame_row = None
        if lookup_frame is not None and sources.propagated is not None:
            frame_row = lookup_propagated_frame_row(
                sources.propagated,
                anchor_id=int(anchor.anchor_id),
                target_frame=int(lookup_frame),
            )
        mother_coords = extract_mother_coords_at_frame(frame_row, static_row=static_row)
        label_source = (
            "propagated_roi_anchor"
            if sources.propagated is not None and mother_coords.get("source") == "propagated_frame"
            else "centroid_anchor"
        )

        mother_cell, mother_dist, in_candidates = _choose_mother_candidate(
            anchor,
            labelled,
            cell_regions,
            cell_masks,
            event_id=bud_match.event_id,
            segmentation_frame_offset=segmentation_frame_offset,
            mother_match_radius_px=mother_match_radius_px,
            require_mother_within_radius=require_mother_within_radius,
            mother_coords=mother_coords,
            lookup_frame=lookup_frame,
            propagated=sources.propagated,
            static_row=static_row,
            temporal_tolerance_frames=temporal_tolerance_frames,
            min_mother_roi_overlap_fraction_cell=min_mother_roi_overlap_fraction_cell,
            min_mother_roi_overlap_fraction_roi=min_mother_roi_overlap_fraction_roi,
            mother_overlap_scan_propagated_frames=mother_overlap_scan_propagated_frames,
        )

        match_rows.append(
            {
                "movie": anchor.movie,
                "anchor_id": anchor.anchor_id,
                "matched_event_id": bud_match.event_id,
                "bud_match_distance_px": bud_match.bud_match_distance_px,
                "mother_match_distance_px": mother_dist,
                "manual_in_candidates": in_candidates,
                "accepted": mother_cell is not None,
                "matched_bud_frame": matched_frame,
                "mother_lookup_frame": lookup_frame,
                "mother_anchor_source": mother_coords.get("source"),
                "bud_match_one_to_one": True,
            }
        )

        if mother_cell is None:
            mother_missing_rows.append(
                {
                    "movie": anchor.movie,
                    "anchor_id": anchor.anchor_id,
                    "matched_event_id": bud_match.event_id,
                    "mother_match_distance_px": mother_dist,
                    "manual_in_candidates": in_candidates,
                    "mother_x": anchor.mother_x,
                    "mother_y": anchor.mother_y,
                    "mother_frame": anchor.mother_frame,
                }
            )
            continue

        accepted.append(
            AnchorLabelResult(
                anchor=anchor,
                event_id=bud_match.event_id,
                candidate_cell_id=int(mother_cell),
                bud_match_distance_px=bud_match.bud_match_distance_px,
                mother_match_distance_px=float(mother_dist),
                manual_in_candidates=in_candidates,
            )
        )

        event_mask = (labelled["movie"] == anchor.movie) & (labelled["event_id"] == bud_match.event_id)
        labelled.loc[event_mask, "event_has_manual"] = 1
        labelled.loc[event_mask, "manual_mother_cell_id"] = int(mother_cell)
        labelled.loc[event_mask, "is_manual_mother"] = 0
        labelled.loc[event_mask, "manual_in_initial_candidates"] = int(bool(in_candidates))
        labelled.loc[event_mask, "annotation_status"] = anchor_status
        labelled.loc[
            event_mask & (labelled["candidate_cell_id"].astype(int) == int(mother_cell)),
            "is_manual_mother",
        ] = 1

        for col, value in (
            ("anchor_id", anchor.anchor_id),
            ("anchor_bud_x", anchor.bud_x),
            ("anchor_bud_y", anchor.bud_y),
            ("anchor_bud_frame", anchor.bud_frame),
            ("anchor_mother_x", mother_coords.get("mother_x", anchor.mother_x)),
            ("anchor_mother_y", mother_coords.get("mother_y", anchor.mother_y)),
            ("anchor_mother_frame", lookup_frame if lookup_frame is not None else anchor.mother_frame),
            ("anchor_bud_match_distance_px", bud_match.bud_match_distance_px),
            ("anchor_mother_match_distance_px", mother_dist),
            ("anchor_label_source", label_source),
            ("anchor_lookup_frame", lookup_frame),
        ):
            labelled.loc[event_mask, col] = value

    if drop_unmatched_anchors:
        keep_events = {(r.anchor.movie, r.event_id) for r in accepted}
        if keep_events:
            keep_mask = labelled.apply(
                lambda row: (str(row["movie"]), int(row["event_id"])) in keep_events,
                axis=1,
            )
            labelled = labelled.loc[keep_mask].copy()

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stem = out_path.with_suffix("")
    validate_candidate_table(labelled)

    labelled.to_csv(out_path, index=False)
    pd.DataFrame(match_rows).to_csv(stem.with_name(stem.name + "_anchor_match_summary.csv"), index=False)
    pd.DataFrame(unmatched_rows).to_csv(stem.with_name(stem.name + "_unmatched_anchors.csv"), index=False)
    pd.DataFrame(mother_missing_rows).to_csv(
        stem.with_name(stem.name + "_mother_missing_from_candidates.csv"),
        index=False,
    )

    recall = candidate_recall_stats(
        candidates,
        labelled,
        unlabelled=candidates,
        anchor_counts={
            "n_mother_labels_accepted": len(accepted),
            "n_mother_missing_from_candidates": len(mother_missing_rows),
            "n_bud_matches": len(match_rows),
            "n_unmatched_anchors": len(unmatched_rows),
        },
        match_rows=pd.DataFrame(match_rows) if match_rows else None,
    )
    summary = {
        "anchors_csv": str(anchors_csv),
        "candidates_csv": str(candidates_csv),
        "out_csv": str(out_path),
        "n_anchors_input": len(anchors),
        "n_bud_matches": len(match_rows),
        "n_mother_labels_accepted": len(accepted),
        "n_unmatched_anchors": len(unmatched_rows),
        "n_mother_missing_from_candidates": len(mother_missing_rows),
        "candidate_recall": recall,
        "params": {
            "movie": movie,
            "anchors_format": "propagated_long" if sources.propagated is not None else "static_centroid",
            "bud_match_radius_px": bud_match_radius_px,
            "mother_match_radius_px": mother_match_radius_px,
            "temporal_tolerance_frames": temporal_tolerance_frames,
            "segmentation_frame_offset": segmentation_frame_offset,
            "drop_unmatched_anchors": drop_unmatched_anchors,
            "require_mother_within_radius": require_mother_within_radius,
            "min_mother_roi_overlap_fraction_cell": min_mother_roi_overlap_fraction_cell,
            "min_mother_roi_overlap_fraction_roi": min_mother_roi_overlap_fraction_roi,
            "mother_overlap_scan_propagated_frames": mother_overlap_scan_propagated_frames,
        },
    }
    summary_path = stem.with_name(stem.name + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["summary_json"] = str(summary_path)
    summary["anchor_match_summary_csv"] = str(stem.with_name(stem.name + "_anchor_match_summary.csv"))
    summary["unmatched_anchors_csv"] = str(stem.with_name(stem.name + "_unmatched_anchors.csv"))
    summary["mother_missing_from_candidates_csv"] = str(
        stem.with_name(stem.name + "_mother_missing_from_candidates.csv")
    )
    logger.info(
        "Wrote %d anchor labels to %s (%d/%d anchors accepted)",
        len(accepted),
        out_path,
        len(accepted),
        len(anchors),
    )
    return summary


def _resolve_eval_mask_paths(
    candidate_features_csv: str | Path,
    *,
    bud_masks_npz: str | Path | None,
    cell_masks_npz: str | Path | None,
    bud_regions_csv: str | Path | None,
) -> tuple[Path, Path, Path]:
    """Resolve mask and bud-region paths from an eval directory layout when omitted."""
    feats_path = Path(candidate_features_csv)
    eval_dir = feats_path.parent.parent

    if bud_masks_npz is None:
        bud_masks_npz = eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"
    if cell_masks_npz is None:
        cell_masks_npz = eval_dir / "segmentation" / "cell_detection_masks.npz"
    if bud_regions_csv is None:
        bud_regions_csv = eval_dir / "annotations" / "regions.csv"

    bud_masks_path = Path(bud_masks_npz)
    cell_masks_path = Path(cell_masks_npz)
    bud_regions_path = Path(bud_regions_csv)
    missing = [
        str(path)
        for path in (bud_masks_path, cell_masks_path, bud_regions_path)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Centroid-anchor labelling requires bud/cell mask NPZs and bud regions CSV. "
            f"Missing: {missing}"
        )
    return bud_masks_path, cell_masks_path, bud_regions_path


def _event_labels_from_labelled_candidates(labelled: pd.DataFrame) -> pd.DataFrame:
    """Collapse labelled candidate rows to one Step-8-compatible event label each."""
    rows: list[dict[str, Any]] = []
    labelled_events = labelled.loc[labelled["event_has_manual"] == 1]
    for (movie, event_id), grp in labelled_events.groupby(["movie", "event_id"], sort=False):
        winners = grp.loc[grp["is_manual_mother"] == 1]
        if winners.empty:
            continue
        winner = winners.iloc[0]
        lookup_frame = winner.get("anchor_lookup_frame", np.nan)
        if pd.isna(lookup_frame):
            lookup_frame = grp["t_birth"].min()
        rows.append(
            {
                "movie": str(movie),
                "event_id": int(event_id),
                "manual_mother_cell_id": int(winner["candidate_cell_id"]),
                "annotation_status": (
                    str(winner["annotation_status"])
                    if pd.notna(winner.get("annotation_status"))
                    else MOTHER_ANCHORED_STATUS
                ),
                "anchor_index": int(winner["anchor_id"]) if pd.notna(winner.get("anchor_id")) else np.nan,
                "lookup_frame_t_birth": int(lookup_frame),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.drop_duplicates(subset=["movie", "event_id"], keep="last").reset_index(drop=True)


def _read_optional_csv(path: Path) -> pd.DataFrame:
    """Read a CSV when present and non-empty; otherwise return an empty frame."""
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    return df if not df.empty else pd.DataFrame()


def _match_details_from_label_summary(summary: Mapping[str, Any]) -> pd.DataFrame:
    """Build per-anchor diagnostics compatible with Step-8 derivation details CSV."""
    rows: list[dict[str, Any]] = []
    stem = Path(str(summary["out_csv"])).with_suffix("")

    match_csv = Path(str(summary.get("anchor_match_summary_csv", stem.name + "_anchor_match_summary.csv")))
    matches = _read_optional_csv(match_csv)
    if not matches.empty:
        for _, row in matches.iterrows():
            accepted = bool(row.get("accepted", False))
            rows.append(
                {
                    "anchor_index": int(row["anchor_id"]),
                    "movie": str(row.get("movie", "unknown")),
                    "pipeline_event_id": int(row["matched_event_id"])
                    if pd.notna(row.get("matched_event_id"))
                    else np.nan,
                    "bud_match_distance_px": float(row["bud_match_distance_px"])
                    if pd.notna(row.get("bud_match_distance_px"))
                    else np.nan,
                    "mother_match_distance_px": float(row["mother_match_distance_px"])
                    if pd.notna(row.get("mother_match_distance_px"))
                    else np.nan,
                    "manual_in_candidates": bool(row.get("manual_in_candidates", False)),
                    "bud_match_ok": accepted,
                    "lookup_frame_t_birth": int(row["mother_lookup_frame"])
                    if pd.notna(row.get("mother_lookup_frame"))
                    else np.nan,
                    "matched_bud_frame": int(row["matched_bud_frame"])
                    if pd.notna(row.get("matched_bud_frame"))
                    else np.nan,
                    "mother_anchor_source": row.get("mother_anchor_source"),
                    "annotation_status": "mother_anchored" if accepted else "mother_cell_derivation_failed",
                }
            )

    unmatched_csv = Path(str(summary.get("unmatched_anchors_csv", stem.name + "_unmatched_anchors.csv")))
    unmatched = _read_optional_csv(unmatched_csv)
    if not unmatched.empty:
        for _, row in unmatched.iterrows():
            rows.append(
                {
                    "anchor_index": int(row["anchor_id"]),
                    "movie": str(row.get("movie", "unknown")),
                    "pipeline_event_id": np.nan,
                    "bud_match_ok": False,
                    "annotation_status": "bud_match_failed",
                    "bud_match_failure_reason": str(row.get("reason", "bud_event_not_matched")),
                }
            )

    mother_missing_csv = Path(
        str(summary.get("mother_missing_from_candidates_csv", stem.name + "_mother_missing_from_candidates.csv"))
    )
    missing = _read_optional_csv(mother_missing_csv)
    if not missing.empty:
        for _, row in missing.iterrows():
            rows.append(
                {
                    "anchor_index": int(row["anchor_id"]),
                    "movie": str(row.get("movie", "unknown")),
                    "pipeline_event_id": int(row["matched_event_id"])
                    if pd.notna(row.get("matched_event_id"))
                    else np.nan,
                    "bud_match_ok": True,
                    "mother_match_distance_px": float(row["mother_match_distance_px"])
                    if pd.notna(row.get("mother_match_distance_px"))
                    else np.nan,
                    "manual_in_candidates": bool(row.get("manual_in_candidates", False)),
                    "annotation_status": "mother_cell_derivation_failed",
                }
            )

    return pd.DataFrame(rows)


def build_event_labels_from_centroid_anchors(
    *,
    anchors_csv: str | Path,
    candidates_csv: str | Path,
    bud_regions_csv: str | Path,
    bud_masks_npz: str | Path,
    cell_regions_csv: str | Path,
    cell_masks_npz: str | Path,
    movie: str | None = None,
    label_params: Mapping[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Project centroid anchors onto a candidate table and return Step-8 event labels.

    This is the canonical labelling path shared by production, experiments, and
    Step-8 mother-ranker validation.
    """
    params = dict(CENTROID_ANCHOR_LABEL_DEFAULTS)
    if label_params:
        for key, value in label_params.items():
            if key in params:
                params[key] = value

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "labelled_candidates.csv"
        summary = label_candidates_from_centroid_anchors(
            anchors_csv=anchors_csv,
            candidates_csv=candidates_csv,
            bud_regions_csv=bud_regions_csv,
            bud_masks_npz=bud_masks_npz,
            cell_regions_csv=cell_regions_csv,
            cell_masks_npz=cell_masks_npz,
            out_csv=out_path,
            movie=movie,
            **params,
        )
        labelled = pd.read_csv(out_path)
        match_details = _match_details_from_label_summary(summary)

    manual_labels = _event_labels_from_labelled_candidates(labelled)
    logger.info(
        "Centroid-anchor event labels: %d accepted anchors -> %d event labels",
        int(summary.get("n_mother_labels_accepted", 0)),
        len(manual_labels),
    )
    return manual_labels, match_details, summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Build and parse CLI arguments for single-table anchor projection."""
    parser = argparse.ArgumentParser(
        description="Project manual bud/mother centroid anchors onto a candidate feature table.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--anchors", required=True, type=Path, help="Centroid anchor CSV")
    parser.add_argument("--candidates", required=True, type=Path, help="interpretable_candidates.csv")
    parser.add_argument("--bud-regions-csv", required=True, type=Path, help="Bud regions CSV")
    parser.add_argument("--bud-masks-npz", required=True, type=Path, help="Bud detection masks NPZ")
    parser.add_argument("--cell-regions-csv", required=True, type=Path, help="Cell regions CSV")
    parser.add_argument("--cell-masks-npz", required=True, type=Path, help="Cell detection masks NPZ")
    parser.add_argument("--out", required=True, type=Path, help="Output labelled candidate CSV")
    parser.add_argument("--movie", default=None, help="Restrict anchors to one movie")
    parser.add_argument("--bud-match-radius-px", type=float, default=15.0)
    parser.add_argument("--mother-match-radius-px", type=float, default=25.0)
    parser.add_argument("--temporal-tolerance-frames", type=int, default=3)
    parser.add_argument("--segmentation-frame-offset", type=int, default=0)
    parser.add_argument("--drop-unmatched-anchors", action="store_true")
    parser.add_argument(
        "--no-require-mother-within-radius",
        action="store_true",
        help="Accept nearest candidate even if outside mother_match_radius_px",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for anchor-based candidate-table relabelling."""
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    label_candidates_from_centroid_anchors(
        anchors_csv=args.anchors,
        candidates_csv=args.candidates,
        bud_regions_csv=args.bud_regions_csv,
        bud_masks_npz=args.bud_masks_npz,
        cell_regions_csv=args.cell_regions_csv,
        cell_masks_npz=args.cell_masks_npz,
        out_csv=args.out,
        movie=args.movie,
        bud_match_radius_px=args.bud_match_radius_px,
        mother_match_radius_px=args.mother_match_radius_px,
        temporal_tolerance_frames=args.temporal_tolerance_frames,
        segmentation_frame_offset=args.segmentation_frame_offset,
        drop_unmatched_anchors=args.drop_unmatched_anchors,
        require_mother_within_radius=not args.no_require_mother_within_radius,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
