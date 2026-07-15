"""
Match manual budding annotations to pipeline bud events via Hungarian assignment.

Used by Step 8 budding validation and the legacy multi-movie ``annotation_comparison``
helper.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from pipeline.lineages.mother_assignment.features.interpretable_v2 import load_npz
from pipeline.lineages.mother_assignment.features.label_candidates_from_centroid_anchors import (
    CENTROID_ANCHOR_LABEL_DEFAULTS,
    _canonicalize_regions,
    _load_anchor_sources,
    _prepare_bud_centroids,
)
from pipeline.propagated_roi_anchors import BudAnchorEventMatch, match_anchors_to_events_one_to_one
from pipeline.validation_paths import (
    resolve_bud_masks_npz,
    resolve_bud_regions_csv,
    resolve_centroid_anchor_training_csv,
    resolve_lineage_candidates_csv,
    resolve_manual_bud_like_exclusions_csv,
)

logger = logging.getLogger(__name__)

BUD_EXCLUSION_NOT_A_BUD = "not_a_bud"

_EVENT_TO_EXCLUSION_CATEGORY = {
    "notabud": BUD_EXCLUSION_NOT_A_BUD,
}


def _budding_f1(recall: float, precision: float) -> float:
    """Compute finite-safe F1 from recall and precision."""
    if not (math.isfinite(recall) and math.isfinite(precision)):
        return float("nan")
    if recall + precision <= 0:
        return 0.0
    return 2.0 * recall * precision / (recall + precision)


def _finalize_budding_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Add ``f1`` when recall/precision are present in a budding match summary."""
    recall = float(summary.get("recall", float("nan")))
    precision = float(summary.get("precision", float("nan")))
    summary["f1"] = _budding_f1(recall, precision)
    return summary


def _log_step8_budding_metrics(input_name: str, summary: Mapping[str, Any]) -> None:
    """Log headline budding annotation metrics for Step 8."""
    forgiven = int(summary.get("forgiven_false_positives", 0) or 0)
    suffix = f" forgiven_fp={forgiven}" if forgiven > 0 else ""
    logger.info(
        "Step 8 budding validation (%s, %s): TP=%d recall=%.3f false_positives=%d "
        "precision=%.3f f1=%.3f (FN=%d)%s",
        input_name,
        summary.get("matcher", "unknown"),
        int(summary.get("true_positives", 0)),
        float(summary.get("recall", float("nan"))),
        int(summary.get("false_positives", 0)),
        float(summary.get("precision", float("nan"))),
        float(summary.get("f1", float("nan"))),
        int(summary.get("false_negatives", 0)),
        suffix,
    )


def global_optimized_best_fit(
    points_manual,
    points_tap,
    w_space=1.0,
    w_time=1.0,
    max_dist=5,
    max_dt=5,
    big=1e9,
):
    """
    One-to-one assignment of pipeline buds to manual buds via global optimization.

    cost = w_space * euclidean_distance + w_time * abs(dt)
    """
    M = points_manual.shape[0]
    N = points_tap.shape[0]

    dx = points_manual[:, None, 0] - points_tap[None, :, 0]
    dy = points_manual[:, None, 1] - points_tap[None, :, 1]
    dist = np.sqrt(dx * dx + dy * dy)
    dt = points_manual[:, None, 2] - points_tap[None, :, 2]
    cost = w_space * dist + w_time * np.abs(dt)

    cost[(dist > max_dist) | (np.abs(dt) > max_dt)] = big
    cost_aug = np.hstack([cost, np.full((M, M), big)])

    row_ind, col_ind = linear_sum_assignment(cost_aug)

    best = []
    for i, j in zip(row_ind, col_ind):
        if j < N and cost_aug[i, j] < big:
            best.append(
                [
                    i,
                    j,
                    (points_manual[i, 0], points_manual[i, 1]),
                    (points_tap[j, 0], points_tap[j, 1]),
                    float(dist[i, j]),
                    float(dt[i, j]),
                ]
            )
        else:
            best.append(
                [
                    i,
                    -1000,
                    (points_manual[i, 0], points_manual[i, 1]),
                    (-1000, -1000),
                    10000.0,
                    1000.0,
                ]
            )
    return best


def _first_existing(df: pd.DataFrame, names: list[str]) -> str | None:
    """Return the first column name from ``names`` that exists in ``df``."""
    for name in names:
        if name in df.columns:
            return name
    return None


def _numeric_fraction(series: pd.Series) -> float:
    """Fraction of values coercible to numeric in ``series``."""
    if series.empty:
        return 0.0
    return float(pd.to_numeric(series, errors="coerce").notna().mean())


def _unnamed_leading_column(df: pd.DataFrame) -> str | None:
    """Return first unnamed/index-like column label, if present."""
    for col in df.columns:
        text = str(col).strip()
        if text == "" or text.startswith("Unnamed:"):
            return col
    return None


def _resolve_manual_bud_event_column(df: pd.DataFrame) -> str | None:
    """
    Pick the column that holds numeric budding event ids.

    Legacy exports often use ``Event`` for a categorical label (e.g. ``Bud``) and
    store ids in a leading unnamed/index column.
    """
    for name in ("event_id", "event", "Event"):
        if name in df.columns and _numeric_fraction(df[name]) >= 0.5:
            return name

    leading = _unnamed_leading_column(df)
    if leading is not None and _numeric_fraction(df[leading]) >= 0.5:
        return leading

    if len(df.columns) > 0:
        first = df.columns[0]
        coord_names = {"x", "X", "y", "Y", "t", "frame", "min_frame", "birth_frame"}
        if str(first) not in coord_names and _numeric_fraction(df[first]) >= 0.5:
            return first
    return None


def _json_sanitize(value: Any) -> Any:
    """Recursively convert numpy/pandas scalars into JSON-safe builtins."""
    if isinstance(value, dict):
        return {str(k): _json_sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_sanitize(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        v = float(value)
        return v if np.isfinite(v) else None
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if value is pd.NA:
        return None
    return value


def _load_manual_bud_points(manual_csv: str | Path) -> tuple[np.ndarray, pd.Series]:
    """Load manual bud points as ``(x, y, frame)`` array plus aligned event ids."""
    manual_path = Path(manual_csv)
    if not manual_path.exists():
        raise FileNotFoundError(f"Manual budding CSV not found: {manual_path}")

    df = pd.read_csv(manual_path).copy()
    event_col = _resolve_manual_bud_event_column(df)
    x_col = _first_existing(df, ["x", "X"])
    y_col = _first_existing(df, ["y", "Y"])
    t_col = _first_existing(df, ["t", "frame", "min_frame", "birth_frame"])

    missing = [
        name
        for name, col in [("event", event_col), ("x", x_col), ("y", y_col), ("t/frame", t_col)]
        if col is None
    ]
    if missing:
        raise ValueError(
            f"{manual_path} missing required budding columns: {', '.join(missing)}. "
            "Expected numeric event ids (event_id/event or leading index column), x, y, and t/frame."
        )

    out = df[[event_col, x_col, y_col, t_col]].copy()
    out.columns = ["event_id", "x", "y", "frame"]
    out["event_id"] = pd.to_numeric(out["event_id"], errors="coerce")
    out["x"] = pd.to_numeric(out["x"], errors="coerce")
    out["y"] = pd.to_numeric(out["y"], errors="coerce")
    out["frame"] = pd.to_numeric(out["frame"], errors="coerce")
    out = out.dropna(subset=["event_id", "x", "y", "frame"]).copy()
    out["event_id"] = out["event_id"].astype(int)
    out["frame"] = out["frame"].astype(int)

    points = out[["x", "y", "frame"]].to_numpy(dtype=float)
    event_ids = out["event_id"].astype(int)
    return points, event_ids


def _load_pipeline_bud_points(pipeline_csv: str | Path) -> tuple[np.ndarray, pd.Series]:
    """Load pipeline bud event points as ``(x, y, frame)`` plus event ids."""
    pipeline_path = Path(pipeline_csv)
    if not pipeline_path.exists():
        raise FileNotFoundError(f"Pipeline budding events CSV not found: {pipeline_path}")

    df = pd.read_csv(pipeline_path).copy()
    event_col = _first_existing(df, ["event_id", "Event", "event"])
    x_col = _first_existing(df, ["x", "X"])
    y_col = _first_existing(df, ["y", "Y"])
    frame_col = _first_existing(df, ["min_frame", "frame", "t", "birth_frame"])

    missing = [
        name
        for name, col in [("event_id", event_col), ("x", x_col), ("y", y_col), ("frame", frame_col)]
        if col is None
    ]
    if missing:
        raise ValueError(
            f"{pipeline_path} missing required budding columns: {', '.join(missing)}. "
            "Expected event_id, x, y, and min_frame/frame."
        )

    out = df[[event_col, x_col, y_col, frame_col]].copy()
    out.columns = ["event_id", "x", "y", "frame"]
    out["event_id"] = pd.to_numeric(out["event_id"], errors="coerce")
    out["x"] = pd.to_numeric(out["x"], errors="coerce")
    out["y"] = pd.to_numeric(out["y"], errors="coerce")
    out["frame"] = pd.to_numeric(out["frame"], errors="coerce").round().astype("Int64")
    out = out.dropna(subset=["event_id", "x", "y", "frame"]).copy()
    out["event_id"] = out["event_id"].astype(int)
    out["frame"] = out["frame"].astype(int)

    points = out[["x", "y", "frame"]].to_numpy(dtype=float)
    event_ids = out["event_id"].astype(int)
    return points, event_ids


def _normalize_exclusion_category(value: object) -> str | None:
    """Map ImageJ Event/Category strings to canonical exclusion category ids."""
    text = str(value).strip()
    if not text or text.lower() in {"nan", "<na>", "none"}:
        return None
    lowered = text.lower().replace("-", "_").replace(" ", "_")
    if lowered == BUD_EXCLUSION_NOT_A_BUD:
        return lowered
    compact = lowered.replace("_", "")
    return _EVENT_TO_EXCLUSION_CATEGORY.get(compact)


def _load_bud_like_exclusion_points(
    exclusions_csv: str | Path,
    *,
    categories: set[str] | None = None,
) -> np.ndarray:
    """Load exclusion clicks as ``(x, y, frame)`` for selected categories."""
    path = Path(exclusions_csv)
    if not path.exists():
        return np.empty((0, 3), dtype=float)

    df = pd.read_csv(path).copy()
    category_col = _first_existing(df, ["Category", "category", "exclusion_category"])
    event_col = _first_existing(df, ["Event", "event"])
    x_col = _first_existing(df, ["x", "X"])
    y_col = _first_existing(df, ["y", "Y"])
    t_col = _first_existing(df, ["t", "frame", "min_frame", "birth_frame"])

    if x_col is None or y_col is None or t_col is None:
        raise ValueError(
            f"{path} missing required exclusion columns: x, y, and t/frame."
        )

    out = df[[x_col, y_col, t_col]].copy()
    out.columns = ["x", "y", "frame"]
    out["x"] = pd.to_numeric(out["x"], errors="coerce")
    out["y"] = pd.to_numeric(out["y"], errors="coerce")
    out["frame"] = pd.to_numeric(out["frame"], errors="coerce")
    out = out.dropna(subset=["x", "y", "frame"]).copy()

    resolved: list[str | None]
    if category_col is not None:
        resolved = [
            _normalize_exclusion_category(v)
            for v in df.loc[out.index, category_col].tolist()
        ]
    elif event_col is not None:
        resolved = [
            _normalize_exclusion_category(v) for v in df.loc[out.index, event_col].tolist()
        ]
    else:
        raise ValueError(f"{path} missing Category or Event column.")

    out["category"] = resolved
    out = out.loc[out["category"].notna()].copy()
    if categories is not None:
        out = out.loc[out["category"].isin(categories)].copy()
    if out.empty:
        return np.empty((0, 3), dtype=float)
    return out[["x", "y", "frame"]].to_numpy(dtype=float)


def _indices_near_points(
    points: np.ndarray,
    reference: np.ndarray,
    *,
    max_dist: float,
    max_dt: float,
) -> set[int]:
    """Return indices in ``points`` that lie within spatiotemporal match windows."""
    if len(points) == 0 or len(reference) == 0:
        return set()
    near: set[int] = set()
    for idx, point in enumerate(points):
        dx = reference[:, 0] - point[0]
        dy = reference[:, 1] - point[1]
        dt = reference[:, 2] - point[2]
        dist = np.sqrt(dx * dx + dy * dy)
        if np.any((dist <= max_dist) & (np.abs(dt) <= max_dt)):
            near.add(idx)
    return near


def _event_ids_near_exclusion_points(
    *,
    pipeline_points: np.ndarray,
    pipeline_event_ids: pd.Series,
    exclusion_points: np.ndarray,
    max_dist: float,
    max_dt: float,
) -> set[int]:
    """Return pipeline event ids whose bud coordinates match exclusion clicks."""
    if len(exclusion_points) == 0:
        return set()
    near = _indices_near_points(
        pipeline_points,
        exclusion_points,
        max_dist=max_dist,
        max_dt=max_dt,
    )
    return {int(pipeline_event_ids.iloc[i]) for i in near}


def _apply_not_a_bud_exclusions_to_summary(
    summary: dict[str, Any],
    *,
    pipeline_points: np.ndarray,
    pipeline_event_ids: pd.Series,
    tp_event_ids: set[int],
    exclusions_csv: str | Path | None,
    max_dist: float,
    max_dt: float,
) -> dict[str, Any]:
    """Forgive unmatched pipeline events that match ``not_a_bud`` exclusion clicks."""
    if exclusions_csv is None:
        return summary

    path = Path(exclusions_csv)
    if not path.exists():
        return summary

    exclusion_points = _load_bud_like_exclusion_points(
        path,
        categories={BUD_EXCLUSION_NOT_A_BUD},
    )
    forgiven_ids = _event_ids_near_exclusion_points(
        pipeline_points=pipeline_points,
        pipeline_event_ids=pipeline_event_ids,
        exclusion_points=exclusion_points,
        max_dist=max_dist,
        max_dt=max_dt,
    )
    all_ids = {int(x) for x in pipeline_event_ids.tolist()}
    fp_ids = all_ids - tp_event_ids
    forgiven_fp_ids = fp_ids & forgiven_ids
    n_forgiven = len(forgiven_fp_ids)
    summary["bud_like_exclusions_csv"] = str(path)
    summary["forgiven_false_positives"] = n_forgiven
    if n_forgiven == 0:
        return _finalize_budding_summary(summary)

    tp = int(summary.get("true_positives", 0))
    fp = max(0, len(fp_ids) - n_forgiven)
    n_pipeline = max(0, len(all_ids) - n_forgiven)
    summary.update(
        {
            "forgiven_false_positive_event_ids": sorted(forgiven_fp_ids),
            "false_positives": fp,
            "n_pipeline_events_scored": n_pipeline,
            "precision": (tp / n_pipeline) if n_pipeline else float("nan"),
            "detection_rate_percent": (tp / n_pipeline * 100.0) if n_pipeline else 0.0,
        }
    )
    return _finalize_budding_summary(summary)


def compare_bud_annotations(
    *,
    manual_csv: str | Path,
    pipeline_events_csv: str | Path,
    max_dist: float = 10.0,
    max_dt: float = 10.0,
    w_space: float = 1.0,
    w_time: float = 1.0,
    exclusions_csv: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Match manual budding points to pipeline budding events and compute metrics.

    Returns
    -------
    matches_df:
        One row per manual event with assignment columns (i_manual, j_pipeline, distance, dt).
    summary:
        Headline TP/FN/FP, recall, precision, and distance statistics.
    """
    points_manual, manual_event_ids = _load_manual_bud_points(manual_csv)
    points_pipeline, pipeline_event_ids = _load_pipeline_bud_points(pipeline_events_csv)

    if len(points_manual) == 0:
        raise ValueError(f"No manual budding events found in {manual_csv}")
    if len(points_pipeline) == 0:
        raise ValueError(f"No pipeline budding events found in {pipeline_events_csv}")

    matches = global_optimized_best_fit(
        points_manual,
        points_pipeline,
        w_space=w_space,
        w_time=w_time,
        max_dist=max_dist,
        max_dt=max_dt,
    )
    matches_df = pd.DataFrame(
        matches,
        columns=["i_manual", "j_pipeline", "manual_xy", "pipeline_xy", "distance", "dt"],
    )
    matches_df["manual_event_id"] = manual_event_ids.to_numpy()
    pipeline_event_id = np.full(len(matches_df), np.nan)
    valid = matches_df["j_pipeline"] >= 0
    if valid.any():
        pipeline_event_id[valid.to_numpy()] = pipeline_event_ids.iloc[
            matches_df.loc[valid, "j_pipeline"].astype(int).to_numpy()
        ].to_numpy()
    matches_df["pipeline_event_id"] = pipeline_event_id

    matched = (
        (matches_df["j_pipeline"] >= 0)
        & (matches_df["distance"] <= max_dist)
        & (matches_df["dt"].abs() <= max_dt)
    )
    tp = int(matched.sum())
    fn = int(len(matches_df) - tp)
    fp = int(len(points_pipeline) - tp)

    matched_any = matches_df["j_pipeline"] >= 0
    summary: dict[str, Any] = {
        "manual_buds_csv": str(manual_csv),
        "pipeline_bud_events_csv": str(pipeline_events_csv),
        "max_match_dist": float(max_dist),
        "max_match_dt": float(max_dt),
        "n_manual_events": int(len(points_manual)),
        "n_pipeline_events": int(len(points_pipeline)),
        "true_positives": tp,
        "false_negatives": fn,
        "false_positives": fp,
        "recall": (tp / len(points_manual)) if len(points_manual) else float("nan"),
        "precision": (tp / len(points_pipeline)) if len(points_pipeline) else float("nan"),
        "detection_rate_percent": (tp / len(points_pipeline) * 100.0) if len(points_pipeline) else 0.0,
        "mean_distance_matched": float(matches_df.loc[matched_any, "distance"].mean())
        if matched_any.any()
        else float("nan"),
        "std_distance_matched": float(matches_df.loc[matched_any, "distance"].std())
        if matched_any.any()
        else float("nan"),
        "mean_frame_distance_matched": float(matches_df.loc[matched_any, "dt"].mean())
        if matched_any.any()
        else float("nan"),
    }
    tp_event_ids = {
        int(x)
        for x in matches_df.loc[matched, "pipeline_event_id"].dropna().astype(int).tolist()
    }
    summary = _apply_not_a_bud_exclusions_to_summary(
        summary,
        pipeline_points=points_pipeline,
        pipeline_event_ids=pipeline_event_ids,
        tp_event_ids=tp_event_ids,
        exclusions_csv=exclusions_csv,
        max_dist=max_dist,
        max_dt=max_dt,
    )
    return matches_df, _finalize_budding_summary(summary)


def _canonical_match_params(
    *,
    max_dist: float | None,
    max_dt: float | None,
) -> tuple[float, int]:
    """Map legacy Step-8 distance knobs onto canonical matcher defaults."""
    radius = (
        float(max_dist)
        if max_dist is not None
        else float(CENTROID_ANCHOR_LABEL_DEFAULTS["bud_match_radius_px"])
    )
    tolerance = (
        int(max_dt)
        if max_dt is not None
        else int(CENTROID_ANCHOR_LABEL_DEFAULTS["temporal_tolerance_frames"])
    )
    return radius, tolerance


def compare_bud_matches(
    *,
    movie: str,
    pipeline_events_csv: str | Path,
    manual_buds_csv: str | Path | None = None,
    eval_dir: str | Path | None = None,
    anchors_csv: str | Path | None = None,
    candidates_csv: str | Path | None = None,
    bud_regions_csv: str | Path | None = None,
    bud_masks_npz: str | Path | None = None,
    max_dist: float | None = None,
    max_dt: float | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Compare manual/propagated buds to pipeline events.

    Uses the canonical one-to-one anchor matcher when ROI anchors and candidate
    tables are available; otherwise falls back to legacy static-point matching.
    """
    pipeline_path = Path(pipeline_events_csv)
    eval_root = Path(eval_dir) if eval_dir is not None else None

    anchors_path = Path(anchors_csv) if anchors_csv is not None else None
    candidates_path = Path(candidates_csv) if candidates_csv is not None else None
    bud_regions_path = Path(bud_regions_csv) if bud_regions_csv is not None else None
    bud_masks_path = Path(bud_masks_npz) if bud_masks_npz is not None else None

    if eval_root is not None:
        if anchors_path is None:
            anchors_path = resolve_centroid_anchor_training_csv(eval_root)
        if candidates_path is None:
            candidates_path = resolve_lineage_candidates_csv(eval_root)
        if bud_regions_path is None:
            bud_regions_path = resolve_bud_regions_csv(eval_root)
        if bud_masks_path is None:
            bud_masks_path = resolve_bud_masks_npz(eval_root)

    use_canonical = (
        anchors_path is not None
        and anchors_path.exists()
        and candidates_path is not None
        and candidates_path.exists()
        and bud_regions_path is not None
        and bud_regions_path.exists()
        and bud_masks_path is not None
        and bud_masks_path.exists()
    )

    radius, tolerance = _canonical_match_params(max_dist=max_dist, max_dt=max_dt)
    exclusions_path = (
        resolve_manual_bud_like_exclusions_csv(eval_root)
        if eval_root is not None
        else None
    )
    if use_canonical:
        matches_df, summary = compare_anchor_buds_one_to_one(
            anchors_csv=anchors_path,
            candidates_csv=candidates_path,
            bud_regions_csv=bud_regions_path,
            bud_masks_npz=bud_masks_path,
            movie=str(movie),
            bud_match_radius_px=radius,
            temporal_tolerance_frames=tolerance,
        )
        summary["matcher"] = "anchor_buds_one_to_one"
        summary["pipeline_bud_events_csv"] = str(pipeline_path)
        if pipeline_path.exists():
            pipeline_points, pipeline_event_ids = _load_pipeline_bud_points(pipeline_path)
            tp_event_ids = tp_event_ids_from_matches(matches_df, summary)
            summary = _apply_not_a_bud_exclusions_to_summary(
                summary,
                pipeline_points=pipeline_points,
                pipeline_event_ids=pipeline_event_ids,
                tp_event_ids=tp_event_ids,
                exclusions_csv=exclusions_path,
                max_dist=radius,
                max_dt=float(tolerance),
            )
        return matches_df, _finalize_budding_summary(summary)

    manual_path = Path(manual_buds_csv) if manual_buds_csv is not None else None
    if manual_path is None or not manual_path.exists():
        raise ValueError(
            "Canonical bud-match inputs unavailable and no legacy manual buds CSV found. "
            f"movie={movie!r} eval_dir={eval_root}"
        )
    matches_df, summary = compare_bud_annotations(
        manual_csv=manual_path,
        pipeline_events_csv=pipeline_path,
        max_dist=radius,
        max_dt=float(tolerance),
        exclusions_csv=exclusions_path,
    )
    summary["matcher"] = "legacy_static_points"
    return matches_df, summary


def tp_event_ids_from_matches(matches_df: pd.DataFrame, summary: Mapping[str, Any]) -> set[int]:
    """Return pipeline event IDs counted as true positives from either matcher output."""
    matcher = str(summary.get("matcher", "legacy_static_points"))
    if matcher == "anchor_buds_one_to_one":
        matched = matches_df.loc[matches_df["matched"] == True]
        return {
            int(eid)
            for eid in matched["pipeline_event_id"].dropna().astype(int).tolist()
        }

    max_dist = float(summary.get("max_match_dist", summary.get("bud_match_radius_px", 10.0)))
    max_dt = float(summary.get("max_match_dt", summary.get("temporal_tolerance_frames", 10.0)))
    matched = (
        (matches_df["j_pipeline"] >= 0)
        & (matches_df["distance"] <= max_dist)
        & (matches_df["dt"].abs() <= max_dt)
        & matches_df["pipeline_event_id"].notna()
    )
    return {int(x) for x in matches_df.loc[matched, "pipeline_event_id"].astype(int).tolist()}


def bud_matches_by_anchor(
    *,
    movie: str,
    anchors_csv: str | Path,
    candidates_csv: str | Path,
    bud_regions_csv: str | Path,
    bud_masks_npz: str | Path,
    bud_match_radius_px: float | None = None,
    temporal_tolerance_frames: int | None = None,
) -> dict[int, BudAnchorEventMatch]:
    """Run canonical one-to-one bud matching and index results by anchor id."""
    sources = _load_anchor_sources(anchors_csv, movie=movie)
    anchors = [a for a in sources.anchors if str(a.movie) == str(movie)]
    candidates = pd.read_csv(candidates_csv)
    event_ids = sorted(
        {
            int(row["event_id"])
            for _, row in candidates.loc[candidates["movie"].astype(str) == str(movie)].iterrows()
            if pd.notna(row.get("event_id"))
        }
    )
    bud_regions = _canonicalize_regions(
        pd.read_csv(bud_regions_csv),
        object_col_names=("event_id", "track_id", "object_id"),
        default_movie=movie,
    )
    bud_masks = load_npz(Path(bud_masks_npz))
    bud_centroids = _prepare_bud_centroids(bud_regions, bud_masks)
    radius, tolerance = _canonical_match_params(
        max_dist=bud_match_radius_px,
        max_dt=temporal_tolerance_frames,
    )
    matches, _ = match_anchors_to_events_one_to_one(
        movie=str(movie),
        anchor_ids=[int(a.anchor_id) for a in anchors],
        anchor_bud_frames={int(a.anchor_id): int(a.bud_frame) for a in anchors},
        bud_centroids=bud_centroids,
        event_ids=event_ids,
        propagated=sources.propagated,
        static_by_anchor=sources.static_by_anchor,
        temporal_tolerance=tolerance,
        bud_match_radius_px=radius,
    )
    return {int(match.anchor_id): match for match in matches}


def compare_anchor_buds_one_to_one(
    *,
    anchors_csv: str | Path,
    candidates_csv: str | Path,
    bud_regions_csv: str | Path,
    bud_masks_npz: str | Path,
    movie: str,
    bud_match_radius_px: float | None = None,
    temporal_tolerance_frames: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Match propagated ROI anchors to candidate-table pipeline events (canonical labelling path).

    Uses the same one-to-one Hungarian matcher as centroid-anchor labelling.
    """
    radius = (
        float(bud_match_radius_px)
        if bud_match_radius_px is not None
        else float(CENTROID_ANCHOR_LABEL_DEFAULTS["bud_match_radius_px"])
    )
    tolerance = (
        int(temporal_tolerance_frames)
        if temporal_tolerance_frames is not None
        else int(CENTROID_ANCHOR_LABEL_DEFAULTS["temporal_tolerance_frames"])
    )

    sources = _load_anchor_sources(anchors_csv, movie=movie)
    anchors = [a for a in sources.anchors if str(a.movie) == str(movie)]
    if not anchors:
        raise ValueError(f"No anchors found for movie={movie!r} in {anchors_csv}")

    candidates = pd.read_csv(candidates_csv)
    event_ids = sorted(
        {
            int(ev)
            for _, row in candidates.loc[candidates["movie"].astype(str) == str(movie)].iterrows()
            if pd.notna(row.get("event_id"))
            for ev in [row["event_id"]]
        }
    )
    if not event_ids:
        raise ValueError(f"No candidate events found for movie={movie!r} in {candidates_csv}")

    bud_regions = _canonicalize_regions(
        pd.read_csv(bud_regions_csv),
        object_col_names=("event_id", "track_id", "object_id"),
        default_movie=movie,
    )
    bud_masks = load_npz(Path(bud_masks_npz))
    bud_centroids = _prepare_bud_centroids(bud_regions, bud_masks)

    anchor_ids = [int(a.anchor_id) for a in anchors]
    bud_frames = {int(a.anchor_id): int(a.bud_frame) for a in anchors}
    matches, unmatched_ids = match_anchors_to_events_one_to_one(
        movie=str(movie),
        anchor_ids=anchor_ids,
        anchor_bud_frames=bud_frames,
        bud_centroids=bud_centroids,
        event_ids=event_ids,
        propagated=sources.propagated,
        static_by_anchor=sources.static_by_anchor,
        temporal_tolerance=tolerance,
        bud_match_radius_px=radius,
    )

    match_by_anchor = {int(m.anchor_id): m for m in matches}
    rows: list[dict[str, Any]] = []
    for anchor in anchors:
        aid = int(anchor.anchor_id)
        assignment = match_by_anchor.get(aid)
        matched = assignment is not None
        matched_frame = assignment.matched_frame if assignment is not None else np.nan
        dt = (
            float(int(matched_frame) - int(anchor.bud_frame))
            if matched and pd.notna(matched_frame)
            else np.nan
        )
        rows.append(
            {
                "anchor_id": aid,
                "manual_bud_frame": int(anchor.bud_frame),
                "manual_bud_x": float(anchor.bud_x),
                "manual_bud_y": float(anchor.bud_y),
                "pipeline_event_id": int(assignment.event_id) if matched else np.nan,
                "bud_match_distance_px": float(assignment.bud_match_distance_px) if matched else np.nan,
                "matched_bud_frame": matched_frame,
                "dt": dt,
                "matched": matched,
            }
        )

    matches_df = pd.DataFrame(rows)
    tp = int(matches_df["matched"].sum())
    fn = int(len(matches_df) - tp)
    matched_event_ids = {
        int(eid) for eid in matches_df.loc[matches_df["matched"], "pipeline_event_id"].dropna().astype(int)
    }
    fp = int(len(event_ids) - len(matched_event_ids))

    matched_any = matches_df["matched"]
    summary: dict[str, Any] = {
        "matcher": "anchor_buds_one_to_one",
        "anchors_csv": str(anchors_csv),
        "candidates_csv": str(candidates_csv),
        "bud_regions_csv": str(bud_regions_csv),
        "bud_masks_npz": str(bud_masks_npz),
        "movie": str(movie),
        "bud_match_radius_px": radius,
        "temporal_tolerance_frames": tolerance,
        "n_manual_anchors": int(len(anchors)),
        "n_pipeline_events": int(len(event_ids)),
        "n_manual_events": int(len(anchors)),
        "true_positives": tp,
        "false_negatives": fn,
        "false_positives": fp,
        "recall": (tp / len(anchors)) if anchors else float("nan"),
        "precision": (tp / len(event_ids)) if event_ids else float("nan"),
        "detection_rate_percent": (tp / len(event_ids) * 100.0) if event_ids else 0.0,
        "mean_distance_matched": float(matches_df.loc[matched_any, "bud_match_distance_px"].mean())
        if matched_any.any()
        else float("nan"),
        "std_distance_matched": float(matches_df.loc[matched_any, "bud_match_distance_px"].std())
        if matched_any.any()
        else float("nan"),
        "mean_frame_distance_matched": float(matches_df.loc[matched_any, "dt"].mean())
        if matched_any.any()
        else float("nan"),
        "unmatched_anchor_ids": [int(a) for a in unmatched_ids],
    }
    return matches_df, summary


def run_step8_budding_annotation_validation(
    *,
    input_name: str,
    manual_buds_csv: str | Path,
    pipeline_bud_events_csv: str | Path,
    output_dir: str | Path,
    max_dist: float = 10.0,
    max_dt: float = 10.0,
    eval_dir: str | Path | None = None,
    anchors_csv: str | Path | None = None,
    candidates_csv: str | Path | None = None,
    bud_regions_csv: str | Path | None = None,
    bud_masks_npz: str | Path | None = None,
) -> dict[str, Any]:
    """
    Step 8 budding validation: compare manual budding labels to pipeline events.

    When propagated ROI anchors and candidate tables are available, uses the same
    one-to-one anchor matcher as centroid-anchor labelling. Otherwise falls back
    to legacy static-point ``compare_bud_annotations``.

    Writes ``step8_budding_annotation_validation_summary.json`` / ``.csv`` and
    ``step8_budding_annotation_matches.csv`` under ``output_dir``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manual_path = Path(manual_buds_csv)
    pipeline_path = Path(pipeline_bud_events_csv)
    eval_root = Path(eval_dir) if eval_dir is not None else pipeline_path.parent.parent

    summary: dict[str, Any] = {
        "input_name": str(input_name),
        "manual_buds_csv": str(manual_path),
        "pipeline_bud_events_csv": str(pipeline_path),
        "manual_buds_found": manual_path.exists(),
        "pipeline_bud_events_found": pipeline_path.exists(),
        "max_match_dist": float(max_dist),
        "max_match_dt": float(max_dt),
    }

    matches_df: pd.DataFrame | None = None
    if not pipeline_path.exists():
        logger.warning(
            "Step 8 budding validation: pipeline budding events not found at %s; skipping comparison",
            pipeline_path,
        )
    else:
        try:
            matches_df, compare_summary = compare_bud_matches(
                movie=str(input_name),
                pipeline_events_csv=pipeline_path,
                manual_buds_csv=manual_path if manual_path.exists() else None,
                eval_dir=eval_root if eval_root.exists() else None,
                anchors_csv=anchors_csv,
                candidates_csv=candidates_csv,
                bud_regions_csv=bud_regions_csv,
                bud_masks_npz=bud_masks_npz,
                max_dist=max_dist,
                max_dt=max_dt,
            )
            summary.update(compare_summary)
            _log_step8_budding_metrics(str(input_name), summary)
        except ValueError as exc:
            logger.warning("Step 8 budding validation skipped: %s", exc)

    summary_json = output_dir / "step8_budding_annotation_validation_summary.json"
    summary_csv = output_dir / "step8_budding_annotation_validation_summary.csv"
    matches_csv = output_dir / "step8_budding_annotation_matches.csv"

    summary_payload = _json_sanitize(summary)
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, allow_nan=False)
    pd.DataFrame([summary]).to_csv(summary_csv, index=False)
    if matches_df is not None:
        matches_df.to_csv(matches_csv, index=False)
    else:
        pd.DataFrame(
            columns=[
                "anchor_id",
                "manual_bud_frame",
                "manual_bud_x",
                "manual_bud_y",
                "pipeline_event_id",
                "bud_match_distance_px",
                "matched_bud_frame",
                "dt",
                "matched",
            ]
        ).to_csv(matches_csv, index=False)

    logger.info("Step 8 budding validation summary written: %s", summary_json)
    return {
        "summary": summary_payload,
        "budding_validation_summary_json": str(summary_json),
        "budding_validation_summary_csv": str(summary_csv),
        "budding_annotation_matches_csv": str(matches_csv),
    }


def annotation_comparison(
    path_manual,
    path_tap,
    D=10,
    T=10,
    num_movies=3,
    root="/home/martijndulfer/PycharmProjects/bud_detection",
    version="",
):
    """Legacy multi-movie comparison helper (unchanged output layout)."""
    metrics_mat = np.empty((num_movies, 10))
    metrics = pd.DataFrame(
        metrics_mat,
        columns=[
            "movie",
            "mean distance",
            "std_deviation",
            "mean frame distance",
            "true positive",
            "false negative",
            "true positive rate",
            "total_detections",
            "% correct (tp/detections)",
            "total_manual",
        ],
    )
    for i in range(1, num_movies + 1):
        manual_csv = Path(root) / path_manual.lstrip("/") / f"mov{i}" / "early_manual_buds.csv"
        tap_csv = Path(root) / path_tap.lstrip("/") / f"mov{i}" / "extracted_events.csv"
        matches_df, movie_summary = compare_bud_annotations(
            manual_csv=manual_csv,
            pipeline_events_csv=tap_csv,
            max_dist=D,
            max_dt=T,
        )
        df = matches_df.rename(columns={"j_pipeline": "j_tap", "pipeline_xy": "tap (x,y)"})
        df = df.rename(columns={"manual_xy": "manual (x,y)"})

        metrics.loc[i - 1, "true positive"] = movie_summary["true_positives"]
        metrics.loc[i - 1, "false negative"] = movie_summary["false_negatives"]
        metrics.loc[i - 1, "true positive rate"] = movie_summary["recall"]
        metrics.loc[i - 1, "total_detections"] = movie_summary["n_pipeline_events"]
        metrics.loc[i - 1, "total_manual"] = movie_summary["n_manual_events"]
        metrics.loc[i - 1, "% correct (tp/detections)"] = movie_summary["detection_rate_percent"]
        metrics.loc[i - 1, "mean distance"] = round(movie_summary["mean_distance_matched"], 3)
        metrics.loc[i - 1, "std_deviation"] = round(movie_summary["std_distance_matched"], 3)
        metrics.loc[i - 1, "mean frame distance"] = round(movie_summary["mean_frame_distance_matched"], 3)
        metrics.loc[i - 1, "movie"] = int(i)
        df.to_csv(f"comparison{version}/distances_track_mov{i}.csv")

    metrics.to_csv(f"comparison{version}/track_summary.csv")
