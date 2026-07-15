"""Longest and frequent budding track interval analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pipeline.experiments.crop_detail_threshold.research_inference.metrics import (
    INTER_BUD_COL_BIRTH_TO_BIRTH_H,
    INTER_BUD_COL_END_TO_BEGIN_H,
    compute_inter_budding_intervals,
)


def _recalc_intervals_for_mother(
    events: pd.DataFrame,
    *,
    movie: str,
    mother_id: int,
    frame_interval_min: float,
    tier: str = "all",
    bud_event_spans: pd.DataFrame | None = None,
) -> pd.DataFrame:
    sub = events[(events["movie"] == movie) & (events["predicted_mother_cell_id"] == mother_id)].copy()
    if tier != "all" and f"assigned_{tier}" in sub.columns:
        sub = sub[sub[f"assigned_{tier}"] == 1]
    return compute_inter_budding_intervals(
        sub,
        frame_interval_min=frame_interval_min,
        confidence_tier=tier,
        bud_event_spans=bud_event_spans,
    )


def _interval_stats(iv: pd.DataFrame, col: str) -> dict[str, float]:
    if iv.empty or col not in iv.columns:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "std": float("nan"),
        }
    s = iv[col].dropna()
    if s.empty:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "std": float("nan"),
        }
    return {
        "mean": float(s.mean()),
        "median": float(s.median()),
        "min": float(s.min()),
        "max": float(s.max()),
        "std": float(s.std()),
    }


def _analyze_track_cohort(
    cell_tracks: pd.DataFrame,
    events: pd.DataFrame,
    track_rows: pd.DataFrame,
    *,
    frame_interval_min: float,
    cohort_label: str,
    bud_event_spans: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (interval_summary, pairwise_intervals) for a track cohort."""
    summary_rows: list[dict[str, Any]] = []
    interval_frames: list[pd.DataFrame] = []

    for _, tr in track_rows.iterrows():
        movie = str(tr["movie"])
        cid = int(tr["cell_id"])
        iv_all = _recalc_intervals_for_mother(
            events,
            movie=movie,
            mother_id=cid,
            frame_interval_min=frame_interval_min,
            tier="all",
            bud_event_spans=bud_event_spans,
        )
        iv_q50 = _recalc_intervals_for_mother(
            events,
            movie=movie,
            mother_id=cid,
            frame_interval_min=frame_interval_min,
            tier="Q50",
            bud_event_spans=bud_event_spans,
        )
        iv_q75 = _recalc_intervals_for_mother(
            events,
            movie=movie,
            mother_id=cid,
            frame_interval_min=frame_interval_min,
            tier="Q75",
            bud_event_spans=bud_event_spans,
        )

        n_buds = int(tr.get("n_budding_events_as_mother_all", 0))
        dur_h = float(tr.get("track_duration_h", np.nan))
        buds_per_h = n_buds / dur_h if dur_h > 0 else np.nan

        row: dict[str, Any] = {
            "cohort": cohort_label,
            "movie": movie,
            "cell_id": cid,
            "track_duration_h": dur_h,
            "n_buds_all": n_buds,
            "buds_per_hour": buds_per_h,
            "n_intervals_all": len(iv_all),
        }
        if iv_all.empty:
            row.update(
                {
                    "mean_interval_h": np.nan,
                    "median_interval_h": np.nan,
                    "mean_interval_end_to_begin_h": np.nan,
                    "median_interval_end_to_begin_h": np.nan,
                    "min_interval_h": np.nan,
                    "max_interval_h": np.nan,
                    "std_interval_h": np.nan,
                    "n_buds_Q50": int(tr.get("n_budding_events_as_mother_Q50", 0)),
                    "n_intervals_Q50": 0,
                    "mean_interval_h_Q50": np.nan,
                    "n_buds_Q75": int(tr.get("n_budding_events_as_mother_Q75", 0)),
                    "n_intervals_Q75": 0,
                    "mean_interval_h_Q75": np.nan,
                }
            )
        else:
            bb = _interval_stats(iv_all, INTER_BUD_COL_BIRTH_TO_BIRTH_H)
            eb = _interval_stats(iv_all, INTER_BUD_COL_END_TO_BEGIN_H)
            row.update(
                {
                    "mean_interval_h": bb["mean"],
                    "median_interval_h": bb["median"],
                    "mean_interval_end_to_begin_h": eb["mean"],
                    "median_interval_end_to_begin_h": eb["median"],
                    "min_interval_h": bb["min"],
                    "max_interval_h": bb["max"],
                    "std_interval_h": bb["std"],
                    "n_buds_Q50": int(tr.get("n_budding_events_as_mother_Q50", 0)),
                    "n_intervals_Q50": len(iv_q50),
                    "mean_interval_h_Q50": _interval_stats(iv_q50, INTER_BUD_COL_BIRTH_TO_BIRTH_H)["mean"],
                    "n_buds_Q75": int(tr.get("n_budding_events_as_mother_Q75", 0)),
                    "n_intervals_Q75": len(iv_q75),
                    "mean_interval_h_Q75": _interval_stats(iv_q75, INTER_BUD_COL_BIRTH_TO_BIRTH_H)["mean"],
                }
            )
            iv_all = iv_all.assign(
                cohort=cohort_label,
                track_duration_h=dur_h,
                n_buds_all=n_buds,
            )
            interval_frames.append(iv_all)

        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    intervals = pd.concat(interval_frames, ignore_index=True) if interval_frames else pd.DataFrame()
    return summary, intervals


def analyze_longest_budding_tracks(
    cell_tracks: pd.DataFrame,
    events: pd.DataFrame,
    *,
    frame_interval_min: float,
    top_n: int = 15,
    bud_event_spans: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    budding = cell_tracks[cell_tracks.get("is_budding_cell_all", False)].copy()
    if budding.empty:
        return pd.DataFrame(), pd.DataFrame()
    budding = budding.sort_values(["track_duration_h", "n_budding_events_as_mother_all"], ascending=[False, False])
    cohort = budding.head(top_n)
    return _analyze_track_cohort(
        cell_tracks,
        events,
        cohort,
        frame_interval_min=frame_interval_min,
        cohort_label="longest_budding",
        bud_event_spans=bud_event_spans,
    )


def analyze_frequent_budding_tracks(
    cell_tracks: pd.DataFrame,
    events: pd.DataFrame,
    *,
    frame_interval_min: float,
    min_buds: int = 4,
    bud_event_spans: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    budding = cell_tracks[cell_tracks.get("is_budding_cell_all", False)].copy()
    if budding.empty:
        return pd.DataFrame(), pd.DataFrame()
    cohort = budding[budding["n_budding_events_as_mother_all"] >= min_buds].sort_values(
        ["n_budding_events_as_mother_all", "track_duration_h"],
        ascending=[False, False],
    )
    return _analyze_track_cohort(
        cell_tracks,
        events,
        cohort,
        frame_interval_min=frame_interval_min,
        cohort_label="frequent_budding",
        bud_event_spans=bud_event_spans,
    )
