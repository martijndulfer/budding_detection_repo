"""Per-link confidence scoring and displacement calibration for cell TrackPy tracks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .track_repair import compute_track_metrics

EPS = 1e-9


@dataclass
class TrackLinkConfidenceConfig:
    """Weights and gates for scoring consecutive detections within a track."""

    search_range_px: float = 15.0
    max_area_ratio: float = 1.7
    min_area_ratio: float = 0.6
    impossible_area_ratio: float = 8.0
    suspicious_distance_px: float = 25.0
    low_confidence_threshold: float = 0.5
    ambiguity_search_px: float | None = None
    weight_distance: float = 0.35
    weight_area: float = 0.25
    weight_gap: float = 0.20
    weight_ambiguity: float = 0.20


@dataclass
class DisplacementSummary:
    n_pairs: int
    p50_px: float
    p95_px: float
    p99_px: float
    mean_px: float
    max_px: float
    recommended_search_range_px: float
    recommended_conservative_px: float


def _prepare_regions(regions: pd.DataFrame, *, id_col: str = "cell_id") -> pd.DataFrame:
    work = regions.copy()
    if "x" not in work.columns or "y" not in work.columns:
        work["x"] = (work["x0"] + work["x1"]) / 2.0
        work["y"] = (work["y0"] + work["y1"]) / 2.0
    if "area" not in work.columns:
        work["area"] = (work["y1"] - work["y0"]) * (work["x1"] - work["x0"])
    return work.sort_values([id_col, "frame"]).reset_index(drop=True)


def compute_reliable_one_frame_displacements(
    regions: pd.DataFrame,
    *,
    id_col: str = "cell_id",
    max_reliable_px: float = 20.0,
    max_reliable_area_ratio: float = 2.0,
) -> pd.Series:
    """Centroid jumps on consecutive same-track frames, excluding obvious outliers."""
    work = _prepare_regions(regions, id_col=id_col)
    prev_x = work.groupby(id_col)["x"].shift(1)
    prev_y = work.groupby(id_col)["y"].shift(1)
    prev_frame = work.groupby(id_col)["frame"].shift(1)
    prev_area = work.groupby(id_col)["area"].shift(1)
    consecutive = prev_frame.notna() & (work["frame"] - prev_frame == 1)
    jump = np.hypot(work["x"] - prev_x, work["y"] - prev_y)
    area_ratio = np.maximum(work["area"], prev_area) / np.maximum(
        1e-6, np.minimum(work["area"], prev_area)
    )
    reliable = consecutive & (jump <= max_reliable_px) & (area_ratio <= max_reliable_area_ratio)
    return jump.loc[reliable].astype(float)


def summarize_displacements(
    regions: pd.DataFrame,
    *,
    id_col: str = "cell_id",
) -> DisplacementSummary:
    """Percentiles of reliable one-frame displacements for calibrating search_range."""
    jumps = compute_reliable_one_frame_displacements(regions, id_col=id_col)
    if jumps.empty:
        return DisplacementSummary(
            n_pairs=0,
            p50_px=5.0,
            p95_px=8.0,
            p99_px=10.0,
            mean_px=5.0,
            max_px=10.0,
            recommended_search_range_px=8.0,
            recommended_conservative_px=6.0,
        )
    return DisplacementSummary(
        n_pairs=int(len(jumps)),
        p50_px=float(jumps.quantile(0.50)),
        p95_px=float(jumps.quantile(0.95)),
        p99_px=float(jumps.quantile(0.99)),
        mean_px=float(jumps.mean()),
        max_px=float(jumps.max()),
        recommended_search_range_px=float(max(3.0, math.ceil(jumps.quantile(0.99)))),
        recommended_conservative_px=float(max(3.0, math.ceil(jumps.quantile(0.95)))),
    )


def _distance_score(dist_px: float, search_range: float) -> float:
    if dist_px > search_range:
        return 0.0
    sigma = max(EPS, search_range / 2.0)
    return float(math.exp(-0.5 * (dist_px / sigma) ** 2))


def _area_score(area_a: float, area_b: float, cfg: TrackLinkConfidenceConfig) -> float:
    if area_a <= 0 or area_b <= 0:
        return 0.0
    ratio = float(area_b / area_a)
    if ratio < cfg.min_area_ratio or ratio > cfg.max_area_ratio:
        return 0.0
    return float(min(ratio, 1.0 / ratio))


def _gap_score(frame_gap: int, memory: int) -> float:
    if frame_gap <= 0:
        return 0.0
    if frame_gap == 1:
        return 1.0
    if memory <= 0 or frame_gap > memory + 1:
        return 0.0
    return float(math.exp(-(frame_gap - 1) / max(EPS, float(memory))))


def _ambiguity_penalty(
    regions: pd.DataFrame,
    *,
    frame: int,
    x: float,
    y: float,
    exclude_detection_id: str | None,
    search_px: float,
) -> float:
    """Fraction of same-frame detections within search_px (higher = more ambiguous)."""
    same = regions.loc[regions["frame"] == int(frame)]
    if same.empty:
        return 0.0
    dist = np.hypot(same["x"].astype(float) - x, same["y"].astype(float) - y)
    near = dist <= float(search_px)
    if exclude_detection_id is not None and "detection_id" in same.columns:
        near = near & (same["detection_id"].astype(str) != str(exclude_detection_id))
    n_comp = int(near.sum())
    if n_comp <= 0:
        return 0.0
    return float(np.clip(n_comp / 5.0, 0.0, 1.0))


def build_track_link_table(
    regions: pd.DataFrame,
    *,
    id_col: str = "cell_id",
    cfg: TrackLinkConfidenceConfig | None = None,
    memory: int = 2,
) -> pd.DataFrame:
    """One row per consecutive detection pair within a track, with confidence scores."""
    cfg = cfg or TrackLinkConfidenceConfig()
    work = _prepare_regions(regions, id_col=id_col)
    search_px = float(cfg.ambiguity_search_px or cfg.search_range_px)
    rows: list[dict[str, object]] = []

    for track_id, grp in work.groupby(id_col, sort=False):
        grp = grp.sort_values("frame")
        prev = None
        for _, row in grp.iterrows():
            if prev is None:
                prev = row
                continue
            frame_gap = int(row["frame"]) - int(prev["frame"])
            if frame_gap <= 0:
                prev = row
                continue
            dist_px = float(np.hypot(row["x"] - prev["x"], row["y"] - prev["y"]))
            area_ratio = float(row["area"] / max(EPS, float(prev["area"])))
            sym_ratio = float(
                max(row["area"], prev["area"]) / max(EPS, min(row["area"], prev["area"]))
            )
            dist_s = _distance_score(dist_px, float(cfg.search_range_px))
            area_s = _area_score(float(prev["area"]), float(row["area"]), cfg)
            gap_s = _gap_score(frame_gap, int(memory))
            amb = _ambiguity_penalty(
                work,
                frame=int(row["frame"]),
                x=float(row["x"]),
                y=float(row["y"]),
                exclude_detection_id=str(row["detection_id"]) if "detection_id" in row.index else None,
                search_px=search_px,
            )
            amb_s = 1.0 - amb
            if min(dist_s, area_s, gap_s) <= 0.0:
                link_conf = 0.0
            else:
                w = (
                    cfg.weight_distance * dist_s
                    + cfg.weight_area * area_s
                    + cfg.weight_gap * gap_s
                    + cfg.weight_ambiguity * amb_s
                )
                total_w = cfg.weight_distance + cfg.weight_area + cfg.weight_gap + cfg.weight_ambiguity
                link_conf = float(np.clip(w / max(EPS, total_w), 0.0, 1.0))

            passes_hard_gates = (
                dist_px <= float(cfg.search_range_px)
                and cfg.min_area_ratio <= area_ratio <= cfg.max_area_ratio
            )
            suspicious = (
                (frame_gap == 1 and dist_px > float(cfg.suspicious_distance_px))
                or sym_ratio > float(cfg.impossible_area_ratio)
            )
            rows.append(
                {
                    id_col: int(track_id),
                    "from_detection_id": prev.get("detection_id"),
                    "to_detection_id": row.get("detection_id"),
                    "from_frame": int(prev["frame"]),
                    "to_frame": int(row["frame"]),
                    "frame_gap": frame_gap,
                    "distance_px": dist_px,
                    "area_ratio": area_ratio,
                    "sym_area_ratio": sym_ratio,
                    "distance_score": dist_s,
                    "area_score": area_s,
                    "gap_score": gap_s,
                    "ambiguity_penalty": amb,
                    "link_confidence": link_conf,
                    "passes_hard_gates": bool(passes_hard_gates),
                    "is_gap_link": frame_gap > 1,
                    "is_suspicious": bool(suspicious),
                    "is_low_confidence": link_conf < float(cfg.low_confidence_threshold),
                }
            )
            prev = row

    return pd.DataFrame(rows)


def summarize_track_confidence(
    link_table: pd.DataFrame,
    regions: pd.DataFrame,
    *,
    id_col: str = "cell_id",
) -> pd.DataFrame:
    """Per-track link-confidence aggregates joined with span metrics."""
    if link_table.empty:
        return pd.DataFrame(
            columns=[
                id_col,
                "track_span_frames",
                "track_pct_of_max",
                "mean_link_confidence",
                "min_link_confidence",
                "n_links",
                "n_gap_links",
                "n_low_confidence_links",
                "n_suspicious_links",
                "n_ambiguous_links",
            ]
        )

    movie_last = int(regions["frame"].max())
    per_track = (
        link_table.groupby(id_col)
        .agg(
            mean_link_confidence=("link_confidence", "mean"),
            min_link_confidence=("link_confidence", "min"),
            n_links=("link_confidence", "count"),
            n_gap_links=("is_gap_link", "sum"),
            n_low_confidence_links=("is_low_confidence", "sum"),
            n_suspicious_links=("is_suspicious", "sum"),
            n_ambiguous_links=("ambiguity_penalty", lambda s: int((s > 0.2).sum())),
        )
        .reset_index()
    )
    span = (
        regions.groupby(id_col)["frame"]
        .agg(first_frame="min", last_frame="max")
        .reset_index()
    )
    span["track_span_frames"] = span["last_frame"] - span["first_frame"] + 1
    span["track_pct_of_max"] = (
        100.0 * span["track_span_frames"] / (movie_last - span["first_frame"] + 1).clip(lower=1)
    )
    return per_track.merge(span[[id_col, "track_span_frames", "track_pct_of_max"]], on=id_col, how="left")


def annotate_regions_with_link_confidence(
    regions: pd.DataFrame,
    link_table: pd.DataFrame,
    *,
    id_col: str = "cell_id",
) -> pd.DataFrame:
    """Attach per-detection ``link_confidence`` (confidence of link *into* this detection)."""
    work = regions.copy()
    if link_table.empty:
        work["link_confidence"] = np.nan
        return work

    incoming = link_table[[id_col, "to_detection_id", "link_confidence"]].rename(
        columns={"to_detection_id": "detection_id", "link_confidence": "link_confidence"}
    )
    if "detection_id" not in work.columns:
        work["link_confidence"] = np.nan
        return work
    work = work.merge(incoming, on=["detection_id", id_col], how="left")
    return work


def mother_track_confidence_up_to_frame(
    cell_regions: pd.DataFrame,
    candidate_cell_id: int,
    up_to_frame: int,
    *,
    id_col: str = "cell_id",
) -> float:
    """Minimum link confidence on candidate track detections up to ``up_to_frame``."""
    if "link_confidence" not in cell_regions.columns:
        return 1.0
    sub = cell_regions.loc[
        (cell_regions[id_col] == int(candidate_cell_id))
        & (cell_regions["frame"] <= int(up_to_frame))
    ]
    vals = sub["link_confidence"].dropna()
    if vals.empty:
        return 1.0
    return float(vals.min())


def identity_safe_metrics(
    regions: pd.DataFrame,
    link_table: pd.DataFrame,
    *,
    id_col: str = "cell_id",
    high_confidence_threshold: float = 0.6,
) -> dict[str, float]:
    """Aggregate identity-oriented tracking metrics for parameter comparison."""
    base = compute_track_metrics(regions, id_col=id_col)
    track_conf = summarize_track_confidence(link_table, regions, id_col=id_col)
    n_links = max(1, len(link_table))
    hi = track_conf.loc[track_conf["min_link_confidence"] >= high_confidence_threshold]
    return {
        **base,
        "n_links": float(len(link_table)),
        "n_gap_links": float(link_table["is_gap_link"].sum()) if not link_table.empty else 0.0,
        "n_suspicious_links": float(link_table["is_suspicious"].sum()) if not link_table.empty else 0.0,
        "n_low_confidence_links": float(link_table["is_low_confidence"].sum()) if not link_table.empty else 0.0,
        "n_ambiguous_links": float((link_table["ambiguity_penalty"] > 0.2).sum()) if not link_table.empty else 0.0,
        "mean_link_confidence": float(link_table["link_confidence"].mean()) if not link_table.empty else 1.0,
        "suspicious_link_rate": float(link_table["is_suspicious"].sum()) / n_links if not link_table.empty else 0.0,
        "low_confidence_link_rate": float(link_table["is_low_confidence"].sum()) / n_links if not link_table.empty else 0.0,
        "mean_track_pct_high_conf": float(hi["track_pct_of_max"].mean()) if not hi.empty else 0.0,
        "fraction_tracks_gt80pct_max": float((track_conf["track_pct_of_max"] >= 80.0).mean())
        if not track_conf.empty
        else 0.0,
        "fraction_tracks_gt95pct_max": float((track_conf["track_pct_of_max"] >= 95.0).mean())
        if not track_conf.empty
        else 0.0,
        "fraction_high_conf_tracks": float(
            (track_conf["min_link_confidence"] >= high_confidence_threshold).mean()
        )
        if not track_conf.empty
        else 0.0,
    }


def identity_safe_composite_score(metrics: dict[str, float]) -> float:
    """Higher is better: reward completeness on high-confidence tracks, penalize bad links."""
    return float(
        0.35 * metrics.get("mean_track_pct_high_conf", 0.0)
        + 0.25 * metrics.get("fraction_tracks_gt80pct_max", 0.0)
        + 0.20 * metrics.get("mean_link_confidence", 0.0)
        + 0.10 * metrics.get("fraction_high_conf_tracks", 0.0)
        - 25.0 * metrics.get("suspicious_link_rate", 0.0)
        - 15.0 * metrics.get("low_confidence_link_rate", 0.0)
        - 0.05 * metrics.get("n_ambiguous_links", 0.0)
    )
