"""Frame-propagated bud/mother ROI anchors for training and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

PROPAGATED_ROIS_FILENAME = "bud_mother_rois_propagated_long.csv"
STATIC_CENTROID_ANNOTATIONS_FILENAME = "mother_centroid_annotations.csv"
MOTHER_ANCHORED_STATUS = "mother_anchored"
OUT_OF_SCOPE_MOTHER_RANKER_STATUS = "out_of_scope_mother_ranker"
INVALID_BUD_STATUSES = frozenset({"", "not_saved_pre_birth", "nan", "none"})


def is_propagated_roi_anchors_path(path: str | Path) -> bool:
    """True when ``path`` points to propagated long-format ROI anchors CSV."""
    return Path(path).name == PROPAGATED_ROIS_FILENAME


def is_static_centroid_annotations_path(path: str | Path) -> bool:
    """True when ``path`` points to static centroid anchor annotations CSV."""
    return Path(path).name == STATIC_CENTROID_ANNOTATIONS_FILENAME


def is_spatial_mother_anchor_path(path: str | Path) -> bool:
    """True for static centroid or propagated ROI anchor CSVs."""
    name = Path(path).name
    return name in (PROPAGATED_ROIS_FILENAME, STATIC_CENTROID_ANNOTATIONS_FILENAME)


def is_propagated_long_format(df: pd.DataFrame) -> bool:
    """Return True when ``df`` already follows propagated per-frame anchor schema."""
    return "annotated_frame" in df.columns and "mother_x_frame" in df.columns


def _add_pipeline_frame_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add ``pipeline_frame``: the 1-based frame label used by pipeline ``regions.csv``.

    Legacy Fiji exports used 0-based ``annotated_frame`` and 1-based ``annotated_slice``.
    New exports (``zeroBasedFrames=false``) set both columns to the same 1-based value.
    When only ``annotated_frame`` is present (unit tests), it is treated as 1-based.
    """
    out = df.copy()
    if "pipeline_frame" in out.columns:
        return out
    if "annotated_slice" in out.columns:
        out["pipeline_frame"] = pd.to_numeric(out["annotated_slice"], errors="coerce")
    elif "annotated_frame" in out.columns:
        out["pipeline_frame"] = pd.to_numeric(out["annotated_frame"], errors="coerce")
    return out


def _pipeline_frame_from_row(row: pd.Series) -> float | None:
    """Read the canonical 1-based pipeline frame from one propagated row."""
    frame = _numeric(row, "pipeline_frame")
    if frame is not None:
        return frame
    frame = _numeric(row, "annotated_slice")
    if frame is not None:
        return frame
    return _numeric(row, "annotated_frame")


def _first_existing(df: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    """Return the first column from ``names`` present in ``df``."""
    for name in names:
        if name in df.columns:
            return name
    return None


def _normalize_anchor_columns(df: pd.DataFrame, *, movie: str | None = None) -> pd.DataFrame:
    """Normalize heterogeneous anchor exports into canonical propagated/static columns."""
    out = df.copy()
    rename = {
        "anchor_index": "anchor_id",
        "x": "bud_x",
        "y": "bud_y",
        "t": "bud_frame",
        "frame": "bud_frame",
        "min_frame": "bud_frame",
    }
    for src, dst in rename.items():
        if src in out.columns and dst not in out.columns:
            out = out.rename(columns={src: dst})

    if "anchor_id" not in out.columns:
        leading = _first_existing(out, ("Unnamed: 0",))
        if leading is not None:
            out = out.rename(columns={leading: "anchor_id"})

    if "movie" not in out.columns:
        out["movie"] = movie if movie is not None else "unknown"

    if "mother_frame" not in out.columns:
        for alt in ("mother_t", "mother_birth_frame"):
            if alt in out.columns:
                out = out.rename(columns={alt: "mother_frame"})
                break
    if "mother_frame" not in out.columns and "bud_frame" in out.columns:
        out["mother_frame"] = out["bud_frame"]

    if "mother_status" not in out.columns:
        status_col = _first_existing(out, ("annotation_status",))
        if status_col is not None:
            out["mother_status"] = out[status_col].astype(str)
        else:
            out["mother_status"] = MOTHER_ANCHORED_STATUS

    if "mother_radius_px" not in out.columns:
        out["mother_radius_px"] = np.nan

    if "annotated_frame" in out.columns:
        out["annotated_frame"] = pd.to_numeric(out["annotated_frame"], errors="coerce")
    if "annotated_slice" in out.columns:
        out["annotated_slice"] = pd.to_numeric(out["annotated_slice"], errors="coerce")
    if is_propagated_long_format(out):
        out = _add_pipeline_frame_column(out)

    for col in ("anchor_id", "bud_x", "bud_y", "bud_frame", "mother_x", "mother_y", "mother_frame"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    out["movie"] = out["movie"].astype(str)
    out["mother_status"] = out["mother_status"].astype(str)
    if "annotation_status" in out.columns:
        out["annotation_status"] = out["annotation_status"].astype(str)
    return out


def anchor_annotation_status_map(
    path: str | Path,
    *,
    movie: str | None = None,
) -> dict[int, str]:
    """Return ``anchor_id -> annotation_status`` from a propagated/static anchor CSV."""
    table = load_anchor_table(path, movie=movie)
    if "annotation_status" not in table.columns:
        return {}

    subset = table.dropna(subset=["anchor_id"]).copy()
    if movie is not None:
        subset = subset.loc[subset["movie"] == str(movie)].copy()
    if subset.empty:
        return {}

    result: dict[int, str] = {}
    for aid, grp in subset.groupby(subset["anchor_id"].astype(int)):
        statuses = (
            grp["annotation_status"]
            .dropna()
            .astype(str)
            .str.strip()
        )
        statuses = statuses[(statuses != "") & (~statuses.str.lower().isin({"nan", "none", "<na>"}))]
        if not statuses.empty:
            result[int(aid)] = statuses.iloc[0]
    return result


def load_anchor_table(path: str | Path, *, movie: str | None = None) -> pd.DataFrame:
    """Load static or propagated anchor CSV with normalized column names."""
    df = _normalize_anchor_columns(pd.read_csv(path), movie=movie)
    if "anchor_id" not in df.columns:
        raise ValueError(f"Anchor CSV missing anchor_id/anchor_index: {path}")
    df = df.dropna(subset=["anchor_id"]).copy()
    df["anchor_id"] = df["anchor_id"].astype(int)
    return df.reset_index(drop=True)


def collapse_propagated_to_static_anchors(df: pd.DataFrame, *, movie: str | None = None) -> pd.DataFrame:
    """Return one static birth snapshot row per ``anchor_id``."""
    table = _normalize_anchor_columns(df, movie=movie)
    table = table.loc[table["mother_status"] == MOTHER_ANCHORED_STATUS].copy()
    if movie is not None:
        table = table.loc[table["movie"] == str(movie)].copy()
    if table.empty:
        return table

    static_cols = [
        "movie",
        "anchor_id",
        "bud_x",
        "bud_y",
        "bud_frame",
        "mother_x",
        "mother_y",
        "mother_frame",
        "mother_roi_x",
        "mother_roi_y",
        "mother_roi_w",
        "mother_roi_h",
        "mother_radius_px",
        "mother_status",
    ]
    present = [c for c in static_cols if c in table.columns]
    sort_cols = (
        ["anchor_id", "pipeline_frame"]
        if "pipeline_frame" in table.columns
        else (["anchor_id", "annotated_frame"] if "annotated_frame" in table.columns else ["anchor_id"])
    )
    grouped = table.sort_values(sort_cols)
    return grouped.groupby("anchor_id", as_index=False)[present].first().reset_index(drop=True)


def lookup_propagated_frame_row(
    propagated: pd.DataFrame,
    *,
    anchor_id: int,
    target_frame: int,
) -> pd.Series | None:
    """Return the propagated row at ``target_frame``, or the nearest pipeline frame."""
    if propagated.empty or not is_propagated_long_format(propagated):
        return None

    subset = propagated.loc[propagated["anchor_id"] == int(anchor_id)].copy()
    if subset.empty:
        return None

    subset = _add_pipeline_frame_column(subset)
    subset["pipeline_frame"] = pd.to_numeric(subset["pipeline_frame"], errors="coerce")
    subset = subset.dropna(subset=["pipeline_frame"]).copy()
    if subset.empty:
        return None

    exact = subset.loc[subset["pipeline_frame"] == int(target_frame)]
    if not exact.empty:
        return exact.iloc[0]

    subset["_frame_delta"] = (subset["pipeline_frame"] - int(target_frame)).abs()
    return subset.sort_values("_frame_delta").iloc[0]


def _numeric(row: pd.Series, key: str) -> float | None:
    """Read ``row[key]`` as finite float; return None for missing/NaN values."""
    if key not in row.index:
        return None
    value = row[key]
    if pd.isna(value):
        return None
    return float(value)


def extract_bud_coords_at_frame(
    frame_row: pd.Series | None,
    *,
    static_row: pd.Series | None = None,
) -> tuple[float, float, int] | None:
    """Return ``(bud_x, bud_y, frame)`` preferring propagated frame columns."""
    if frame_row is not None:
        bx = _numeric(frame_row, "bud_x_frame")
        by = _numeric(frame_row, "bud_y_frame")
        frame = _pipeline_frame_from_row(frame_row)
        status = str(frame_row.get("bud_status", "")).strip().lower()
        if bx is not None and by is not None and frame is not None:
            if status not in INVALID_BUD_STATUSES:
                return bx, by, int(frame)

    if static_row is not None:
        bx = _numeric(static_row, "bud_x")
        by = _numeric(static_row, "bud_y")
        frame = _numeric(static_row, "bud_frame")
        if bx is not None and by is not None and frame is not None:
            return bx, by, int(frame)
    return None


def extract_bud_roi_at_frame(
    frame_row: pd.Series | None,
    *,
    static_row: pd.Series | None = None,
) -> dict[str, Any]:
    """Return bud centroid/ROI fields preferring propagated per-frame columns."""
    out: dict[str, Any] = {
        "bud_x": None,
        "bud_y": None,
        "bud_roi_x": None,
        "bud_roi_y": None,
        "bud_roi_w": None,
        "bud_roi_h": None,
        "lookup_frame": None,
        "bud_status": None,
        "source": "static",
    }

    if frame_row is not None:
        lookup_frame = _pipeline_frame_from_row(frame_row)
        status = str(frame_row.get("bud_status", "")).strip().lower()
        bud_x = _numeric(frame_row, "bud_x_frame")
        bud_y = _numeric(frame_row, "bud_y_frame")
        if bud_x is None:
            bud_x = _numeric(frame_row, "bud_x")
        if bud_y is None:
            bud_y = _numeric(frame_row, "bud_y")
        roi_x = _numeric(frame_row, "bud_roi_x_frame")
        roi_y = _numeric(frame_row, "bud_roi_y_frame")
        roi_w = _numeric(frame_row, "bud_roi_w_frame")
        roi_h = _numeric(frame_row, "bud_roi_h_frame")
        if roi_x is None:
            roi_x = _numeric(frame_row, "bud_roi_x")
        if roi_y is None:
            roi_y = _numeric(frame_row, "bud_roi_y")
        if roi_w is None:
            roi_w = _numeric(frame_row, "bud_roi_w")
        if roi_h is None:
            roi_h = _numeric(frame_row, "bud_roi_h")

        if status not in INVALID_BUD_STATUSES and None not in (bud_x, bud_y, roi_x, roi_y, roi_w, roi_h):
            out.update(
                {
                    "bud_x": bud_x,
                    "bud_y": bud_y,
                    "bud_roi_x": roi_x,
                    "bud_roi_y": roi_y,
                    "bud_roi_w": roi_w,
                    "bud_roi_h": roi_h,
                    "lookup_frame": int(lookup_frame) if lookup_frame is not None else None,
                    "bud_status": status,
                    "source": "propagated_frame",
                }
            )
            return out

    if static_row is not None:
        status = str(static_row.get("bud_status", "")).strip().lower()
        bud_x = _numeric(static_row, "bud_x")
        bud_y = _numeric(static_row, "bud_y")
        roi_x = _numeric(static_row, "bud_roi_x")
        roi_y = _numeric(static_row, "bud_roi_y")
        roi_w = _numeric(static_row, "bud_roi_w")
        roi_h = _numeric(static_row, "bud_roi_h")
        frame = _numeric(static_row, "bud_frame")
        if status not in INVALID_BUD_STATUSES and None not in (bud_x, bud_y, roi_x, roi_y, roi_w, roi_h):
            out.update(
                {
                    "bud_x": bud_x,
                    "bud_y": bud_y,
                    "bud_roi_x": roi_x,
                    "bud_roi_y": roi_y,
                    "bud_roi_w": roi_w,
                    "bud_roi_h": roi_h,
                    "lookup_frame": int(frame) if frame is not None else None,
                    "bud_status": status,
                    "source": "static",
                }
            )
    return out


def extract_mother_coords_at_frame(
    frame_row: pd.Series | None,
    *,
    static_row: pd.Series | None = None,
) -> dict[str, Any]:
    """Return mother centroid/ROI fields preferring propagated ``*_frame`` columns."""
    out: dict[str, Any] = {
        "mother_x": None,
        "mother_y": None,
        "mother_roi_x": None,
        "mother_roi_y": None,
        "mother_roi_w": None,
        "mother_roi_h": None,
        "mother_radius_px": None,
        "lookup_frame": None,
        "source": "static",
    }

    if frame_row is not None:
        lookup_frame = _pipeline_frame_from_row(frame_row)
        mother_x = _numeric(frame_row, "mother_x_frame")
        mother_y = _numeric(frame_row, "mother_y_frame")
        roi_x = _numeric(frame_row, "mother_roi_x_frame")
        roi_y = _numeric(frame_row, "mother_roi_y_frame")
        roi_w = _numeric(frame_row, "mother_roi_w_frame")
        roi_h = _numeric(frame_row, "mother_roi_h_frame")
        radius = _numeric(frame_row, "mother_radius_px_frame")
        if mother_x is None:
            mother_x = _numeric(frame_row, "mother_x")
        if mother_y is None:
            mother_y = _numeric(frame_row, "mother_y")
        if roi_x is None:
            roi_x = _numeric(frame_row, "mother_roi_x")
        if roi_y is None:
            roi_y = _numeric(frame_row, "mother_roi_y")
        if roi_w is None:
            roi_w = _numeric(frame_row, "mother_roi_w")
        if roi_h is None:
            roi_h = _numeric(frame_row, "mother_roi_h")
        if radius is None:
            radius = _numeric(frame_row, "mother_radius_px")

        if mother_x is not None and mother_y is not None:
            out.update(
                {
                    "mother_x": mother_x,
                    "mother_y": mother_y,
                    "mother_roi_x": roi_x,
                    "mother_roi_y": roi_y,
                    "mother_roi_w": roi_w,
                    "mother_roi_h": roi_h,
                    "mother_radius_px": radius,
                    "lookup_frame": int(lookup_frame) if lookup_frame is not None else None,
                    "source": "propagated_frame",
                }
            )
            return out

    if static_row is not None:
        out.update(
            {
                "mother_x": _numeric(static_row, "mother_x"),
                "mother_y": _numeric(static_row, "mother_y"),
                "mother_roi_x": _numeric(static_row, "mother_roi_x"),
                "mother_roi_y": _numeric(static_row, "mother_roi_y"),
                "mother_roi_w": _numeric(static_row, "mother_roi_w"),
                "mother_roi_h": _numeric(static_row, "mother_roi_h"),
                "mother_radius_px": _numeric(static_row, "mother_radius_px"),
                "lookup_frame": int(_numeric(static_row, "mother_frame"))
                if _numeric(static_row, "mother_frame") is not None
                else None,
                "source": "static",
            }
        )
    return out


def iter_propagated_bud_observations(
    propagated: pd.DataFrame,
    *,
    anchor_id: int,
    frame_lo: int | None = None,
    frame_hi: int | None = None,
) -> list[tuple[float, float, int]]:
    """Yield valid propagated bud centroids for one anchor within an optional frame window."""
    subset = propagated.loc[propagated["anchor_id"] == int(anchor_id)].copy()
    if subset.empty:
        return []

    observations: list[tuple[float, float, int]] = []
    for _, row in subset.iterrows():
        coords = extract_bud_coords_at_frame(row)
        if coords is None:
            continue
        bx, by, frame = coords
        if frame_lo is not None and frame < int(frame_lo):
            continue
        if frame_hi is not None and frame > int(frame_hi):
            continue
        observations.append((bx, by, frame))
    return observations


_BUD_MATCH_COST_INF = 1e9


@dataclass(frozen=True)
class BudAnchorEventMatch:
    """One-to-one bud match between a manual anchor and a pipeline event."""

    anchor_id: int
    event_id: int
    bud_match_distance_px: float
    matched_frame: int | None


def _bud_match_cost_to_event(
    *,
    movie: str,
    bud_centroids: pd.DataFrame,
    bud_observations: Sequence[tuple[float, float, int]],
    static_bud: tuple[float, float, int] | None,
    event_id: int,
    temporal_tolerance: int,
) -> tuple[float, int | None]:
    """Return ``(distance_px, matched_frame)`` for one anchor observation set vs one event."""
    movie_rows = bud_centroids.loc[bud_centroids["movie"] == str(movie)].copy()
    event_rows = movie_rows.loc[movie_rows["event_id"] == int(event_id)].copy()
    if event_rows.empty:
        return _BUD_MATCH_COST_INF, None

    obs = list(bud_observations)
    if static_bud is not None and static_bud not in obs:
        obs.append(static_bud)
    if not obs:
        return _BUD_MATCH_COST_INF, None

    best_dist = _BUD_MATCH_COST_INF
    best_frame: int | None = None
    for bx, by, frame in obs:
        frame_lo = int(frame) - int(temporal_tolerance)
        frame_hi = int(frame) + int(temporal_tolerance)
        in_window = event_rows.loc[
            (event_rows["frame"] >= frame_lo) & (event_rows["frame"] <= frame_hi)
        ].copy()
        if in_window.empty:
            continue
        in_window["dist"] = np.hypot(in_window["centroid_x"] - bx, in_window["centroid_y"] - by)
        row = in_window.loc[in_window["dist"].idxmin()]
        dist = float(row["dist"])
        if dist < best_dist:
            best_dist = dist
            best_frame = int(row["frame"])
    return best_dist, best_frame


def match_event_by_bud_centroids(
    *,
    movie: str,
    bud_centroids: pd.DataFrame,
    bud_observations: list[tuple[float, float, int]],
    static_bud: tuple[float, float, int] | None,
    temporal_tolerance: int,
    bud_match_radius_px: float,
) -> tuple[int | None, float, int | None]:
    """
    Match propagated/static bud observations to a pipeline event.

    Returns ``(event_id, distance_px, matched_frame)``.
    """
    movie_rows = bud_centroids.loc[bud_centroids["movie"] == str(movie)].copy()
    if movie_rows.empty:
        return None, float("nan"), None

    event_ids = sorted(movie_rows["event_id"].astype(int).unique())
    best_event = None
    best_dist = float("inf")
    best_frame: int | None = None
    for event_id in event_ids:
        dist, matched_frame = _bud_match_cost_to_event(
            movie=movie,
            bud_centroids=bud_centroids,
            bud_observations=bud_observations,
            static_bud=static_bud,
            event_id=int(event_id),
            temporal_tolerance=temporal_tolerance,
        )
        if dist < best_dist:
            best_dist = dist
            best_event = int(event_id)
            best_frame = matched_frame

    if best_event is None or best_dist >= _BUD_MATCH_COST_INF:
        return None, float("nan"), None
    if best_dist > float(bud_match_radius_px):
        return None, best_dist, best_frame
    return best_event, best_dist, best_frame


def match_anchors_to_events_one_to_one(
    *,
    movie: str,
    anchor_ids: Sequence[int],
    anchor_bud_frames: Mapping[int, int],
    bud_centroids: pd.DataFrame,
    event_ids: Sequence[int],
    propagated: pd.DataFrame | None,
    static_by_anchor: pd.DataFrame,
    temporal_tolerance: int,
    bud_match_radius_px: float,
) -> tuple[list[BudAnchorEventMatch], list[int]]:
    """
    Globally assign anchors to pipeline events with at most one match each way.

    Returns ``(matches, unmatched_anchor_ids)``.
    """
    anchor_ids = [int(a) for a in anchor_ids]
    event_ids = [int(e) for e in event_ids]
    if not anchor_ids or not event_ids:
        return [], list(anchor_ids)

    m = len(anchor_ids)
    n = len(event_ids)
    cost = np.full((m, n), _BUD_MATCH_COST_INF, dtype=float)
    matched_frames: dict[tuple[int, int], int | None] = {}

    for i, anchor_id in enumerate(anchor_ids):
        static_row = (
            static_by_anchor.loc[int(anchor_id)]
            if not static_by_anchor.empty and int(anchor_id) in static_by_anchor.index
            else None
        )
        if propagated is not None:
            static_bud = extract_bud_coords_at_frame(None, static_row=static_row)
            bud_frame = int(anchor_bud_frames[int(anchor_id)])
            observations = iter_propagated_bud_observations(
                propagated,
                anchor_id=int(anchor_id),
                frame_lo=bud_frame - int(temporal_tolerance),
                frame_hi=bud_frame + int(temporal_tolerance),
            )
        else:
            static_bud = None
            observations = []
            if static_row is not None:
                observations = [
                    (
                        float(static_row["bud_x"]),
                        float(static_row["bud_y"]),
                        int(static_row["bud_frame"]),
                    )
                ]
                static_bud = observations[0]

        for j, event_id in enumerate(event_ids):
            dist, frame = _bud_match_cost_to_event(
                movie=movie,
                bud_centroids=bud_centroids,
                bud_observations=observations,
                static_bud=static_bud,
                event_id=int(event_id),
                temporal_tolerance=temporal_tolerance,
            )
            if dist > float(bud_match_radius_px):
                dist = _BUD_MATCH_COST_INF
            cost[i, j] = dist
            matched_frames[(i, j)] = frame

    cost_aug = np.hstack([cost, np.full((m, m), _BUD_MATCH_COST_INF, dtype=float)])
    row_ind, col_ind = linear_sum_assignment(cost_aug)

    matches: list[BudAnchorEventMatch] = []
    matched_anchor_ids: set[int] = set()
    for i, j in zip(row_ind, col_ind):
        if i >= m or j >= n:
            continue
        anchor_id = int(anchor_ids[i])
        dist = float(cost[i, j])
        if dist >= _BUD_MATCH_COST_INF or dist > float(bud_match_radius_px):
            continue
        matches.append(
            BudAnchorEventMatch(
                anchor_id=anchor_id,
                event_id=int(event_ids[j]),
                bud_match_distance_px=dist,
                matched_frame=matched_frames.get((i, j)),
            )
        )
        matched_anchor_ids.add(anchor_id)

    unmatched = [int(a) for a in anchor_ids if int(a) not in matched_anchor_ids]
    return matches, unmatched
