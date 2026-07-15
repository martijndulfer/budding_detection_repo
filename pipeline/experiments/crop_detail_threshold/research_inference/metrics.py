"""Biological metrics for research inference runs (spec-aligned schemas)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

TIER_ORDER = ("all", "Q50", "Q75", "Q90")

# Literature budding cycle time (S. cerevisiae mother cells), minutes → hours.
LITERATURE_INTER_BUD_MIN_MIN = 90.0
LITERATURE_INTER_BUD_MAX_MIN = 100.0
LITERATURE_INTER_BUD_MIN_H = LITERATURE_INTER_BUD_MIN_MIN / 60.0
LITERATURE_INTER_BUD_MAX_H = LITERATURE_INTER_BUD_MAX_MIN / 60.0

INTER_BUD_COL_BIRTH_TO_BIRTH_H = "inter_budding_interval_birth_to_birth_h"
INTER_BUD_COL_END_TO_BEGIN_H = "inter_budding_interval_end_to_begin_h"


def add_event_margins_label_free(scored: pd.DataFrame) -> pd.DataFrame:
    if scored.empty:
        return pd.DataFrame()
    rank_col = "pred_rank" if "pred_rank" in scored.columns else "rank"
    rows: list[dict[str, object]] = []
    for (movie, event_id), grp in scored.groupby(["movie", "event_id"], sort=False):
        ranked = grp.sort_values(rank_col)
        if ranked.empty:
            continue
        top1 = ranked.iloc[0]
        top2 = ranked.iloc[1] if len(ranked) > 1 else None
        score2 = float(top2["model_score"]) if top2 is not None else float("nan")
        rows.append(
            {
                "movie": str(movie),
                "event_id": int(event_id),
                "t_birth": int(top1["t_birth"]) if "t_birth" in ranked.columns and pd.notna(top1["t_birth"]) else np.nan,
                "top1_candidate_cell_id": int(top1["candidate_cell_id"]),
                "top2_candidate_cell_id": int(top2["candidate_cell_id"]) if top2 is not None else np.nan,
                "top1_score": float(top1["model_score"]),
                "top2_score": score2,
                "margin": float(top1["model_score"]) - score2 if np.isfinite(score2) else float("nan"),
                "n_candidates": int(len(grp)),
            }
        )
    return pd.DataFrame(rows)


def _margin_quantile_rank(margin: float, all_margins: pd.Series) -> float:
    finite = all_margins.dropna()
    if not np.isfinite(margin) or finite.empty:
        return float("nan")
    return float((finite <= margin).mean())


def _confidence_tier(margin: float, thresholds: dict[str, float]) -> str:
    if not np.isfinite(margin):
        return "below_Q50"
    if margin >= thresholds.get("Q90", float("inf")):
        return "Q90"
    if margin >= thresholds.get("Q75", float("inf")):
        return "Q75"
    if margin >= thresholds.get("Q50", float("inf")):
        return "Q50"
    return "below_Q50"


def _tier_filter(tier: str) -> Callable[[pd.DataFrame], pd.DataFrame]:
    if tier == "all":
        return lambda df: df
    col = f"assigned_{tier}"
    return lambda df: df[df[col] == 1] if col in df.columns else df.iloc[0:0]


def infer_daughter_cell_ids(event_margins: pd.DataFrame, cell_regions: pd.DataFrame) -> pd.DataFrame:
    if event_margins.empty or cell_regions.empty:
        return pd.DataFrame(columns=["movie", "event_id", "daughter_cell_id"])
    births = (
        cell_regions.groupby(["movie", "cell_id"], sort=False)["frame"]
        .min()
        .reset_index()
        .rename(columns={"frame": "first_frame"})
    )
    rows: list[dict[str, Any]] = []
    for row in event_margins.itertuples():
        if not np.isfinite(getattr(row, "t_birth", np.nan)):
            continue
        sub = births[(births["movie"] == row.movie) & (births["first_frame"] == int(row.t_birth))]
        if sub.empty:
            continue
        rows.append(
            {"movie": str(row.movie), "event_id": int(row.event_id), "daughter_cell_id": int(sub["cell_id"].min())}
        )
    return pd.DataFrame(rows)


def build_event_summary(
    ranked: pd.DataFrame,
    *,
    margin_thresholds: dict[str, float],
    daughter_lookup: pd.DataFrame | None = None,
    active_tiers: list[str] | None = None,
) -> pd.DataFrame:
    events = add_event_margins_label_free(ranked)
    if events.empty:
        return events
    if daughter_lookup is not None and not daughter_lookup.empty:
        events = events.merge(daughter_lookup, on=["movie", "event_id"], how="left")
    elif "daughter_cell_id" not in events.columns:
        events["daughter_cell_id"] = np.nan

    all_margins = events["margin"]
    active = active_tiers or ["all", "Q50", "Q75", "Q90"]
    rows: list[dict[str, Any]] = []
    for row in events.itertuples():
        thr = margin_thresholds or {}
        margin = float(row.margin)
        tier = _confidence_tier(margin, thr)
        rec: dict[str, Any] = {
            "movie": str(row.movie),
            "event_id": int(row.event_id),
            "t_birth": int(row.t_birth) if np.isfinite(row.t_birth) else np.nan,
            "daughter_cell_id": int(row.daughter_cell_id) if pd.notna(getattr(row, "daughter_cell_id", np.nan)) else np.nan,
            "predicted_mother_cell_id": int(row.top1_candidate_cell_id),
            "top1_score": float(row.top1_score),
            "top2_score": float(row.top2_score) if np.isfinite(row.top2_score) else np.nan,
            "margin": margin,
            "margin_quantile": _margin_quantile_rank(margin, all_margins),
            "confidence_tier": tier,
            "n_candidates": int(row.n_candidates),
        }
        for t in ("Q50", "Q75", "Q90"):
            if t in active or t in thr:
                rec[f"assigned_{t}"] = int(np.isfinite(margin) and margin >= thr.get(t, np.inf))
        rows.append(rec)
    return pd.DataFrame(rows)


def compute_cell_track_summary(regions: pd.DataFrame, *, frame_interval_min: float) -> pd.DataFrame:
    rows = []
    for (movie, cell_id), g in regions.groupby(["movie", "cell_id"], sort=False):
        frames = g["frame"].astype(int)
        rows.append(
            {
                "movie": str(movie),
                "cell_id": int(cell_id),
                "first_frame": int(frames.min()),
                "last_frame": int(frames.max()),
                "track_duration_frames": int(frames.max() - frames.min() + 1),
                "track_duration_h": float((frames.max() - frames.min() + 1) * frame_interval_min / 60.0),
            }
        )
    return pd.DataFrame(rows)


def _mother_id_col(df: pd.DataFrame) -> str:
    if "predicted_mother_cell_id" in df.columns:
        return "predicted_mother_cell_id"
    if "mother_cell_id" in df.columns:
        return "mother_cell_id"
    raise ValueError("event table missing predicted_mother_cell_id / mother_cell_id")


def _normalize_event_table(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    if "predicted_mother_cell_id" not in work.columns and "mother_cell_id" in work.columns:
        work["predicted_mother_cell_id"] = work["mother_cell_id"]
    return work


def bud_event_span_table(bud_regions: pd.DataFrame) -> pd.DataFrame:
    """Per (movie, event_id) budding span: min_frame, max_frame, duration."""
    if bud_regions.empty:
        return pd.DataFrame(
            columns=["movie", "event_id", "min_frame", "max_frame", "duration_frames"]
        )
    work = bud_regions.copy()
    if "movie" not in work.columns or "event_id" not in work.columns:
        return pd.DataFrame(columns=["movie", "event_id", "min_frame", "max_frame", "duration_frames"])
    if "min_frame" in work.columns and "max_frame" in work.columns:
        span = work.groupby(["movie", "event_id"], as_index=False).agg(
            min_frame=("min_frame", "min"),
            max_frame=("max_frame", "max"),
        )
    elif "frame" in work.columns:
        span = work.groupby(["movie", "event_id"], as_index=False).agg(
            min_frame=("frame", "min"),
            max_frame=("frame", "max"),
        )
    else:
        return pd.DataFrame(columns=["movie", "event_id", "min_frame", "max_frame", "duration_frames"])
    span["movie"] = span["movie"].astype(str)
    span["event_id"] = span["event_id"].astype(int)
    span["duration_frames"] = span["max_frame"].astype(int) - span["min_frame"].astype(int) + 1
    return span


def _series_stats_hours(series: pd.Series) -> dict[str, float | int]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return {"n": 0}
    return {
        "n": int(len(s)),
        "mean_h": float(s.mean()),
        "median_h": float(s.median()),
        "p75_h": float(s.quantile(0.75)),
        "p90_h": float(s.quantile(0.90)),
        "p95_h": float(s.quantile(0.95)),
        "max_h": float(s.max()),
        "frac_above_literature_max": float((s > LITERATURE_INTER_BUD_MAX_H).mean()),
        "frac_below_literature_min": float((s < LITERATURE_INTER_BUD_MIN_H).mean()),
        "mean_h_excluding_above_literature_max": float(s[s <= LITERATURE_INTER_BUD_MAX_H].mean())
        if (s <= LITERATURE_INTER_BUD_MAX_H).any()
        else float("nan"),
    }


def summarize_inter_budding_interval_distributions(intervals: pd.DataFrame) -> dict[str, Any]:
    """Pool summary for both interval definitions vs literature 90–100 min."""
    if intervals.empty:
        return {"literature_range_min_h": LITERATURE_INTER_BUD_MIN_H, "literature_range_max_h": LITERATURE_INTER_BUD_MAX_H}
    out: dict[str, Any] = {
        "literature_range_min_h": LITERATURE_INTER_BUD_MIN_H,
        "literature_range_max_h": LITERATURE_INTER_BUD_MAX_H,
        "literature_range_min_min": LITERATURE_INTER_BUD_MIN_MIN,
        "literature_range_max_min": LITERATURE_INTER_BUD_MAX_MIN,
        "n_intervals": int(len(intervals)),
    }
    if INTER_BUD_COL_BIRTH_TO_BIRTH_H in intervals.columns:
        out["birth_to_birth"] = _series_stats_hours(intervals[INTER_BUD_COL_BIRTH_TO_BIRTH_H])
    if INTER_BUD_COL_END_TO_BEGIN_H in intervals.columns:
        out["end_to_begin"] = _series_stats_hours(intervals[INTER_BUD_COL_END_TO_BEGIN_H].dropna())
    return out


def inter_budding_interval_outliers(
    intervals: pd.DataFrame,
    *,
    interval_col: str = INTER_BUD_COL_END_TO_BEGIN_H,
    literature_max_h: float = LITERATURE_INTER_BUD_MAX_H,
) -> pd.DataFrame:
    """Intervals longer than the literature upper bound (default 100 min)."""
    if intervals.empty or interval_col not in intervals.columns:
        return pd.DataFrame()
    sub = intervals.loc[pd.to_numeric(intervals[interval_col], errors="coerce") > literature_max_h].copy()
    if sub.empty:
        return sub
    sub["excess_above_literature_h"] = sub[interval_col].astype(float) - literature_max_h
    return sub.sort_values(interval_col, ascending=False)


def compute_movie_level_metrics(
    *,
    movie: str,
    budding_events: pd.DataFrame,
    event_summary: pd.DataFrame,
    cell_tracks: pd.DataFrame,
    frame_interval_min: float,
    active_tiers: list[str],
    bud_event_spans: pd.DataFrame | None = None,
) -> dict[str, Any]:
    n_frames = int(cell_tracks["last_frame"].max()) if not cell_tracks.empty else np.nan
    out: dict[str, Any] = {
        "movie": movie,
        "n_frames": n_frames,
        "frame_interval_min": frame_interval_min,
        "duration_h": float(n_frames * frame_interval_min / 60.0) if np.isfinite(n_frames) else np.nan,
        "n_unique_cells": int(cell_tracks["cell_id"].nunique()) if not cell_tracks.empty else 0,
        "n_cell_tracks": int(len(cell_tracks)),
        "n_budding_events_detected": int(len(budding_events)),
        "n_budding_events_assigned": int(len(event_summary)),
    }
    n_cells = max(len(cell_tracks), 1)
    for tier in active_tiers:
        sub = _tier_filter(tier)(event_summary[event_summary["movie"] == movie]) if not event_summary.empty else event_summary
        suffix = tier if tier != "all" else "all"
        mothers = sub.groupby("predicted_mother_cell_id").size() if not sub.empty else pd.Series(dtype=int)
        n_mothers = int(mothers.index.nunique()) if len(mothers) else 0
        intervals = compute_inter_budding_intervals(
            sub,
            frame_interval_min=frame_interval_min,
            confidence_tier=tier,
            bud_event_spans=bud_event_spans,
        )
        out[f"n_budding_events_by_confidence_tier_{suffix}"] = int(len(sub))
        out[f"n_budding_cells_by_confidence_tier_{suffix}"] = n_mothers
        out[f"mean_buds_per_cell_by_confidence_tier_{suffix}"] = float(len(sub) / n_cells) if n_cells else 0.0
        out[f"mean_buds_per_budding_cell_by_confidence_tier_{suffix}"] = (
            float(len(sub) / max(n_mothers, 1)) if n_mothers else 0.0
        )
        out[f"mean_inter_budding_interval_h_by_confidence_tier_{suffix}"] = (
            float(intervals[INTER_BUD_COL_BIRTH_TO_BIRTH_H].mean()) if not intervals.empty else np.nan
        )
        out[f"median_inter_budding_interval_h_by_confidence_tier_{suffix}"] = (
            float(intervals[INTER_BUD_COL_BIRTH_TO_BIRTH_H].median()) if not intervals.empty else np.nan
        )
        out[f"mean_inter_budding_interval_end_to_begin_h_by_confidence_tier_{suffix}"] = (
            float(intervals[INTER_BUD_COL_END_TO_BEGIN_H].mean()) if not intervals.empty else np.nan
        )
        out[f"median_inter_budding_interval_end_to_begin_h_by_confidence_tier_{suffix}"] = (
            float(intervals[INTER_BUD_COL_END_TO_BEGIN_H].median()) if not intervals.empty else np.nan
        )
    return out


def _merge_interval_means(
    out: pd.DataFrame,
    intervals: pd.DataFrame,
    *,
    suffix: str,
    birth_col: str,
    end_col: str,
    birth_out: str,
    end_out: str,
) -> pd.DataFrame:
    if intervals.empty:
        out[birth_out] = np.nan
        out[end_out] = np.nan
        return out
    for col, name in ((birth_col, birth_out), (end_col, end_out)):
        if col not in intervals.columns:
            out[name] = np.nan
            continue
        iv = (
            intervals.groupby(["movie", "mother_cell_id"])[col]
            .mean()
            .reset_index()
            .rename(columns={"mother_cell_id": "cell_id", col: name})
        )
        out = out.merge(iv, on=["movie", "cell_id"], how="left")
    return out


def compute_cell_level_metrics(
    event_summary: pd.DataFrame,
    cell_tracks: pd.DataFrame,
    *,
    frame_interval_min: float,
    active_tiers: list[str],
    bud_event_spans: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if cell_tracks.empty:
        return pd.DataFrame()
    out = cell_tracks.copy()
    for tier in active_tiers:
        suffix = tier if tier != "all" else "all"
        sub = _tier_filter(tier)(event_summary)
        if sub.empty:
            out[f"n_budding_events_as_mother_{suffix}"] = 0
            out[f"is_budding_cell_{suffix}"] = False
            out[f"mean_inter_budding_interval_h_{suffix}"] = np.nan
            out[f"mean_inter_budding_interval_end_to_begin_h_{suffix}"] = np.nan
            continue
        mother = (
            sub.groupby(["movie", "predicted_mother_cell_id"])
            .size()
            .reset_index(name=f"n_budding_events_as_mother_{suffix}")
            .rename(columns={"predicted_mother_cell_id": "cell_id"})
        )
        out = out.merge(mother, on=["movie", "cell_id"], how="left")
        out[f"n_budding_events_as_mother_{suffix}"] = out[f"n_budding_events_as_mother_{suffix}"].fillna(0).astype(int)
        out[f"is_budding_cell_{suffix}"] = out[f"n_budding_events_as_mother_{suffix}"] > 0
        intervals = compute_inter_budding_intervals(
            sub,
            frame_interval_min=frame_interval_min,
            confidence_tier=tier,
            bud_event_spans=bud_event_spans,
        )
        out = _merge_interval_means(
            out,
            intervals,
            suffix=suffix,
            birth_col=INTER_BUD_COL_BIRTH_TO_BIRTH_H,
            end_col=INTER_BUD_COL_END_TO_BEGIN_H,
            birth_out=f"mean_inter_budding_interval_h_{suffix}",
            end_out=f"mean_inter_budding_interval_end_to_begin_h_{suffix}",
        )
    return out


def compute_inter_budding_intervals(
    event_summary: pd.DataFrame,
    *,
    frame_interval_min: float = 5.0,
    confidence_tier: str = "all",
    bud_event_spans: pd.DataFrame | None = None,
) -> pd.DataFrame:
    work = _normalize_event_table(event_summary)
    if work.empty or "t_birth" not in work.columns:
        return pd.DataFrame()
    if work["t_birth"].isna().all():
        return pd.DataFrame()

    if bud_event_spans is not None and not bud_event_spans.empty:
        spans = bud_event_spans[["movie", "event_id", "max_frame", "duration_frames"]].copy()
        spans["movie"] = spans["movie"].astype(str)
        spans = spans.rename(columns={"max_frame": "t_end", "duration_frames": "budding_duration_frames"})
        work = work.merge(spans, on=["movie", "event_id"], how="left")
    elif "t_end" not in work.columns:
        work["t_end"] = np.nan
        work["budding_duration_frames"] = np.nan

    mother_col = _mother_id_col(work)
    rows: list[dict[str, Any]] = []
    for (movie, mother_id), g in work.groupby(["movie", mother_col], sort=False):
        ordered = g.dropna(subset=["t_birth"]).sort_values("t_birth")
        if len(ordered) < 2:
            continue
        for i in range(len(ordered) - 1):
            prev, nxt = ordered.iloc[i], ordered.iloc[i + 1]
            dt_bb = int(nxt["t_birth"]) - int(prev["t_birth"])
            rec: dict[str, Any] = {
                "movie": str(movie),
                "confidence_tier": confidence_tier,
                "mother_cell_id": int(mother_id),
                "event_id_prev": int(prev["event_id"]),
                "event_id_next": int(nxt["event_id"]),
                "t_birth_prev": int(prev["t_birth"]),
                "t_birth_next": int(nxt["t_birth"]),
                "inter_budding_interval_birth_to_birth_frames": dt_bb,
                "inter_budding_interval_birth_to_birth_min": dt_bb * frame_interval_min,
                INTER_BUD_COL_BIRTH_TO_BIRTH_H: dt_bb * frame_interval_min / 60.0,
                # Backward-compatible aliases (birth-to-birth).
                "inter_budding_interval_frames": dt_bb,
                "inter_budding_interval_min": dt_bb * frame_interval_min,
                "inter_budding_interval_h": dt_bb * frame_interval_min / 60.0,
            }
            if pd.notna(prev.get("t_end")):
                t_end_prev = int(prev["t_end"])
                dt_eb = int(nxt["t_birth"]) - t_end_prev
                rec.update(
                    {
                        "t_end_prev": t_end_prev,
                        "prev_budding_duration_frames": int(prev["budding_duration_frames"])
                        if pd.notna(prev.get("budding_duration_frames"))
                        else np.nan,
                        "buds_overlap": bool(t_end_prev >= int(nxt["t_birth"])),
                        "inter_budding_interval_end_to_begin_frames": dt_eb,
                        "inter_budding_interval_end_to_begin_min": dt_eb * frame_interval_min,
                        INTER_BUD_COL_END_TO_BEGIN_H: dt_eb * frame_interval_min / 60.0,
                    }
                )
            else:
                rec.update(
                    {
                        "t_end_prev": np.nan,
                        "prev_budding_duration_frames": np.nan,
                        "buds_overlap": np.nan,
                        "inter_budding_interval_end_to_begin_frames": np.nan,
                        "inter_budding_interval_end_to_begin_min": np.nan,
                        INTER_BUD_COL_END_TO_BEGIN_H: np.nan,
                    }
                )
            rows.append(rec)
    return pd.DataFrame(rows)


def compute_all_inter_budding_intervals(
    event_summary: pd.DataFrame,
    *,
    frame_interval_min: float,
    active_tiers: list[str],
    bud_event_spans: pd.DataFrame | None = None,
) -> pd.DataFrame:
    parts = [
        compute_inter_budding_intervals(
            _tier_filter(tier)(event_summary),
            frame_interval_min=frame_interval_min,
            confidence_tier=tier,
            bud_event_spans=bud_event_spans,
        )
        for tier in active_tiers
    ]
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def compute_confidence_stratified_metrics(
    event_summary: pd.DataFrame,
    cell_tracks: pd.DataFrame,
    *,
    frame_interval_min: float = 5.0,
    active_tiers: list[str] | None = None,
    bud_event_spans: pd.DataFrame | None = None,
) -> pd.DataFrame:
    tiers = active_tiers or ["all", "Q50", "Q75", "Q90"]
    n_cells = max(len(cell_tracks), 1)
    rows = []
    for tier in tiers:
        sub = _tier_filter(tier)(event_summary)
        mothers = sub.groupby(["movie", "predicted_mother_cell_id"]).size() if not sub.empty else pd.Series(dtype=int)
        n_mothers = int(mothers.index.nunique()) if len(mothers) else 0
        intervals = compute_inter_budding_intervals(
            sub,
            frame_interval_min=frame_interval_min,
            confidence_tier=tier,
            bud_event_spans=bud_event_spans,
        )
        bb = intervals[INTER_BUD_COL_BIRTH_TO_BIRTH_H] if not intervals.empty else pd.Series(dtype=float)
        eb = intervals[INTER_BUD_COL_END_TO_BEGIN_H] if not intervals.empty else pd.Series(dtype=float)
        rows.append(
            {
                "confidence_tier": tier,
                "n_assigned_events": int(len(sub)),
                "n_budding_cells": n_mothers,
                "fraction_cells_budding": float(n_mothers / n_cells),
                "mean_buds_per_budding_cell": float(len(sub) / max(n_mothers, 1)) if n_mothers else 0.0,
                "mean_buds_per_all_cells": float(len(sub) / n_cells),
                "mean_inter_budding_interval_h": float(bb.mean()) if not bb.empty else np.nan,
                "median_inter_budding_interval_h": float(bb.median()) if not bb.empty else np.nan,
                "mean_inter_budding_interval_end_to_begin_h": float(eb.mean()) if not eb.empty else np.nan,
                "median_inter_budding_interval_end_to_begin_h": float(eb.median()) if not eb.empty else np.nan,
            }
        )
    return pd.DataFrame(rows)
