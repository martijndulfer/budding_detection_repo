"""Rolling-window temporal metrics: budding frequency, errors, cell count, relative age."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def load_cell_regions(inference_root: Path) -> pd.DataFrame:
    path = Path(inference_root) / "_staging" / "cell_regions_all.csv"
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(path, low_memory=False)
    if "movie" not in df.columns or "frame" not in df.columns:
        return pd.DataFrame()
    id_col = "cell_id" if "cell_id" in df.columns else None
    if id_col is None:
        return pd.DataFrame()
    return df[["movie", "frame", id_col]].rename(columns={id_col: "cell_id"}).drop_duplicates()


def _movie_frame_bounds(
    cell_regions: pd.DataFrame,
    cell_level_metrics: pd.DataFrame | None,
) -> dict[str, int]:
    bounds: dict[str, int] = {}
    if cell_level_metrics is not None and not cell_level_metrics.empty and "last_frame" in cell_level_metrics.columns:
        for movie, g in cell_level_metrics.groupby("movie"):
            bounds[str(movie)] = int(g["last_frame"].max())
    if cell_regions is not None and not cell_regions.empty:
        for movie, g in cell_regions.groupby("movie"):
            bounds[str(movie)] = max(bounds.get(str(movie), 0), int(g["frame"].max()))
    return bounds


def _window_frame_bounds(center_rel: float, width_rel: float, max_frame: int) -> tuple[int, int]:
    half = width_rel / 2.0
    lo = max(0, int(np.floor((center_rel - half) * max_frame)))
    hi = min(max_frame, int(np.ceil((center_rel + half) * max_frame)))
    return lo, hi


def build_cells_per_frame(
    cell_regions: pd.DataFrame,
    movie_bounds: dict[str, int],
) -> pd.DataFrame:
    """Unique tracked cells per (movie, frame) and movie-relative time."""
    if cell_regions.empty:
        return pd.DataFrame()
    rows = []
    for (movie, frame), g in cell_regions.groupby(["movie", "frame"]):
        mmax = movie_bounds.get(str(movie), int(frame))
        rows.append(
            {
                "movie": str(movie),
                "frame": int(frame),
                "movie_rel_frame": float(frame) / max(mmax, 1),
                "n_cells": int(g["cell_id"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def build_relative_age_samples(
    cell_regions: pd.DataFrame,
    cell_level_metrics: pd.DataFrame | None,
    movie_bounds: dict[str, int],
) -> pd.DataFrame:
    """
    Per (movie, frame, cell): relative age within that cell's tracked life (0→1).
    """
    if cell_regions.empty or cell_level_metrics is None or cell_level_metrics.empty:
        return pd.DataFrame()
    clm = cell_level_metrics.rename(columns={"cell_id": "cell_id"})
    life = clm.set_index(["movie", "cell_id"])[["first_frame", "last_frame"]]
    rows = []
    for movie, frame, cell_id in cell_regions[["movie", "frame", "cell_id"]].itertuples(index=False):
        key = (str(movie), int(cell_id))
        if key not in life.index:
            continue
        first_f = int(life.loc[key, "first_frame"])
        last_f = int(life.loc[key, "last_frame"])
        span = max(last_f - first_f + 1, 1)
        mmax = movie_bounds.get(str(movie), last_f)
        rows.append(
            {
                "movie": str(movie),
                "frame": int(frame),
                "cell_id": int(cell_id),
                "movie_rel_frame": float(frame) / max(mmax, 1),
                "relative_age": float(int(frame) - first_f) / span,
            }
        )
    return pd.DataFrame(rows)


def build_rolling_window_table(
    *,
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    events: pd.DataFrame,
    cell_regions: pd.DataFrame,
    cell_level_metrics: pd.DataFrame | None,
    window_width: float = 0.15,
    step: float = 0.05,
    frame_interval_min: float = 5.0,
) -> pd.DataFrame:
    """Rolling-window budding frequency, relative frequency, errors, and n_cells."""
    movie_bounds = _movie_frame_bounds(cell_regions, cell_level_metrics)
    if not movie_bounds:
        return pd.DataFrame()

    centers = np.arange(window_width / 2, 1.0 - window_width / 2 + 1e-9, step)
    rows: list[dict[str, Any]] = []

    cells_pf = build_cells_per_frame(cell_regions, movie_bounds) if not cell_regions.empty else pd.DataFrame()
    age_samples = build_relative_age_samples(cell_regions, cell_level_metrics, movie_bounds)

    global_gt_rate = np.nan
    if not gt.empty:
        total_gt = len(gt)
        total_cell_frames = len(cell_regions) if not cell_regions.empty else np.nan
        if total_cell_frames:
            global_gt_rate = total_gt / total_cell_frames

    for movie, mmax in movie_bounds.items():
        gt_m = gt.loc[gt["movie"].astype(str) == movie]
        pred_m = pred.loc[pred["movie"].astype(str) == movie]
        ev_m = events.loc[events["movie"].astype(str) == movie]
        cpf_m = cells_pf.loc[cells_pf["movie"] == movie] if not cells_pf.empty else pd.DataFrame()
        age_m = age_samples.loc[age_samples["movie"] == movie] if not age_samples.empty else pd.DataFrame()

        for center in centers:
            lo, hi = _window_frame_bounds(float(center), window_width, mmax)
            if hi <= lo:
                continue
            window_frames = hi - lo + 1
            window_h = window_frames * frame_interval_min / 60.0

            if not cpf_m.empty:
                in_win = cpf_m.loc[(cpf_m["frame"] >= lo) & (cpf_m["frame"] <= hi)]
                n_cell_frames = int(in_win["n_cells"].sum())
                mean_cells_per_frame = float(in_win["n_cells"].mean()) if len(in_win) else 0.0
            else:
                n_cell_frames = 0
                mean_cells_per_frame = 0.0

            n_gt = int(((gt_m["t_birth"] >= lo) & (gt_m["t_birth"] <= hi)).sum()) if not gt_m.empty else 0
            n_pred = int(((pred_m["t_birth"] >= lo) & (pred_m["t_birth"] <= hi)).sum()) if not pred_m.empty else 0

            ev_win = ev_m.loc[(ev_m["t_birth"] >= lo) & (ev_m["t_birth"] <= hi)] if not ev_m.empty else pd.DataFrame()
            n_gt_ev = int((ev_win["source"] == "gt").sum()) if not ev_win.empty else 0
            n_miss = int(ev_win.loc[ev_win["source"] == "gt", "is_error"].sum()) if n_gt_ev else 0
            n_pred_ev = int((ev_win["source"] == "pred").sum()) if not ev_win.empty else 0
            n_fp = int(ev_win.loc[ev_win["source"] == "pred", "is_error"].sum()) if n_pred_ev else 0

            buds_per_cell_frame_gt = float(n_gt / n_cell_frames) if n_cell_frames else np.nan
            buds_per_cell_frame_pred = float(n_pred / n_cell_frames) if n_cell_frames else np.nan
            rel_freq_gt = (
                float(buds_per_cell_frame_gt / global_gt_rate) if global_gt_rate and np.isfinite(buds_per_cell_frame_gt) else np.nan
            )
            buds_per_hour_gt = float(n_gt / (mean_cells_per_frame * window_h)) if mean_cells_per_frame > 0 and window_h > 0 else np.nan
            buds_per_hour_pred = float(n_pred / (mean_cells_per_frame * window_h)) if mean_cells_per_frame > 0 and window_h > 0 else np.nan

            mean_rel_age = float(age_m.loc[(age_m["frame"] >= lo) & (age_m["frame"] <= hi), "relative_age"].mean()) if not age_m.empty else np.nan
            med_rel_age = float(age_m.loc[(age_m["frame"] >= lo) & (age_m["frame"] <= hi), "relative_age"].median()) if not age_m.empty else np.nan

            rows.append(
                {
                    "movie": movie,
                    "window_center": float(center),
                    "window_lo_frame": lo,
                    "window_hi_frame": hi,
                    "n_cells_mean_per_frame": mean_cells_per_frame,
                    "n_cell_frames": n_cell_frames,
                    "n_gt_buds": n_gt,
                    "n_pred_buds": n_pred,
                    "buds_per_cell_frame_gt": buds_per_cell_frame_gt,
                    "buds_per_cell_frame_pred": buds_per_cell_frame_pred,
                    "relative_budding_freq_gt": rel_freq_gt,
                    "buds_per_hour_gt": buds_per_hour_gt,
                    "buds_per_hour_pred": buds_per_hour_pred,
                    "gt_miss_rate": float(n_miss / n_gt_ev) if n_gt_ev else np.nan,
                    "pred_fp_rate": float(n_fp / n_pred_ev) if n_pred_ev else np.nan,
                    "relative_error_rate": float((n_miss + n_fp) / (n_gt_ev + n_pred_ev))
                    if (n_gt_ev + n_pred_ev)
                    else np.nan,
                    "mean_relative_age": mean_rel_age,
                    "median_relative_age": med_rel_age,
                }
            )

    tab = pd.DataFrame(rows)
    if tab.empty:
        return tab
    pooled = (
        tab.groupby("window_center", as_index=False)
        .agg(
            n_movies=("movie", "nunique"),
            n_cells_mean_per_frame=("n_cells_mean_per_frame", "mean"),
            relative_budding_freq_gt=("relative_budding_freq_gt", "mean"),
            buds_per_hour_gt=("buds_per_hour_gt", "mean"),
            buds_per_hour_pred=("buds_per_hour_pred", "mean"),
            gt_miss_rate=("gt_miss_rate", "mean"),
            pred_fp_rate=("pred_fp_rate", "mean"),
            relative_error_rate=("relative_error_rate", "mean"),
            mean_relative_age=("mean_relative_age", "mean"),
            median_relative_age=("median_relative_age", "mean"),
        )
        .assign(movie="__pooled__")
    )
    return pd.concat([tab, pooled], ignore_index=True)


def aggregate_cells_per_frame_pooled(cells_pf: pd.DataFrame) -> pd.DataFrame:
    if cells_pf.empty:
        return pd.DataFrame()
    bins = np.linspace(0, 1, 41)
    cpf = cells_pf.copy()
    cpf["bin_center"] = ((cpf["movie_rel_frame"] * 40).astype(int).clip(0, 39) + 0.5) / 40
    return (
        cpf.groupby(["movie", "bin_center"], as_index=False)
        .agg(n_cells_mean=("n_cells", "mean"), n_cells_median=("n_cells", "median"))
    )
