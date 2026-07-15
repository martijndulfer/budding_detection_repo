"""Spatial heatmaps of budding, false positives, false negatives, and error density."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.experiments.crop_detail_threshold.research_inference.budfinder_plots import (
    hungarian_match_frames,
)


def load_bud_regions(inference_root: Path) -> pd.DataFrame:
    path = Path(inference_root) / "_staging" / "bud_regions_all.csv"
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(path, low_memory=False)
    need = {"movie", "event_id", "x", "y"}
    if not need.issubset(df.columns):
        return pd.DataFrame()
    return df[list(need) + [c for c in ("frame", "t_birth") if c in df.columns]].copy()


def _movie_spatial_bounds(bud_regions: pd.DataFrame) -> pd.DataFrame:
    return (
        bud_regions.groupby("movie")
        .agg(x_min=("x", "min"), x_max=("x", "max"), y_min=("y", "min"), y_max=("y", "max"))
        .reset_index()
    )


def _normalize_coords(df: pd.DataFrame, bounds: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(bounds, on="movie", how="left")
    x_span = (out["x_max"] - out["x_min"]).replace(0, np.nan)
    y_span = (out["y_max"] - out["y_min"]).replace(0, np.nan)
    out["x_norm"] = ((out["x"] - out["x_min"]) / x_span).clip(0, 1)
    out["y_norm"] = ((out["y"] - out["y_min"]) / y_span).clip(0, 1)
    return out


def build_spatial_event_table(
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    bud_regions: pd.DataFrame,
    *,
    max_dt: int = 1,
) -> pd.DataFrame:
    """Per budding event with normalized spatial coords and error class (match / FN / FP)."""
    if bud_regions.empty:
        return pd.DataFrame()

    coords = bud_regions.drop_duplicates(subset=["movie", "event_id"]).set_index(["movie", "event_id"])
    bounds = _movie_spatial_bounds(bud_regions)
    rows: list[dict[str, Any]] = []

    mothers = set(zip(gt["movie"].astype(str), gt["mother_cell_id"].astype(int))) | set(
        zip(pred["movie"].astype(str), pred["mother_cell_id"].astype(int))
    )

    for movie, mother_id in sorted(mothers):
        gt_m = gt.loc[(gt["movie"].astype(str) == movie) & (gt["mother_cell_id"] == mother_id)]
        pred_m = pred.loc[(pred["movie"].astype(str) == movie) & (pred["mother_cell_id"] == mother_id)]

        g_frames = sorted(int(f) for f in gt_m["t_birth"].tolist())
        p_frames = sorted(int(f) for f in pred_m["t_birth"].tolist())
        _, matches = hungarian_match_frames(g_frames, p_frames, max_dt=max_dt)
        matched_gt = {m["gt_frame"] for m in matches}
        matched_pred = {m["pred_frame"] for m in matches}

        for _, row in gt_m.iterrows():
            t = int(row["t_birth"])
            eid = int(row["event_id"])
            key = (str(movie), eid)
            if key not in coords.index:
                continue
            err_type = "match" if t in matched_gt else "false_negative"
            rows.append(
                {
                    "movie": str(movie),
                    "mother_cell_id": int(mother_id),
                    "event_id": eid,
                    "t_birth": t,
                    "source": "gt",
                    "error_type": err_type,
                    "x": float(coords.loc[key, "x"]),
                    "y": float(coords.loc[key, "y"]),
                }
            )

        for _, row in pred_m.iterrows():
            t = int(row["t_birth"])
            if t in matched_pred:
                continue
            eid = int(row["event_id"])
            key = (str(movie), eid)
            if key not in coords.index:
                continue
            rows.append(
                {
                    "movie": str(movie),
                    "mother_cell_id": int(mother_id),
                    "event_id": eid,
                    "t_birth": t,
                    "source": "pred",
                    "error_type": "false_positive",
                    "x": float(coords.loc[key, "x"]),
                    "y": float(coords.loc[key, "y"]),
                }
            )

    if not rows:
        return pd.DataFrame()
    return _normalize_coords(pd.DataFrame(rows), bounds)


def spatial_density_grid(
    events: pd.DataFrame,
    *,
    mask: pd.Series | None = None,
    n_bins: int = 40,
) -> np.ndarray:
    sub = events.loc[mask] if mask is not None else events
    if sub.empty:
        return np.zeros((n_bins, n_bins))
    h, _, _ = np.histogram2d(
        sub["x_norm"].astype(float),
        sub["y_norm"].astype(float),
        bins=n_bins,
        range=[[0, 1], [0, 1]],
    )
    return h


def build_spatial_summary_table(
    spatial: pd.DataFrame,
    *,
    n_bins: int = 40,
) -> pd.DataFrame:
    """Per-bin counts for GT, pred-equivalent, FN, FP, and error rate."""
    if spatial.empty:
        return pd.DataFrame()

    rows = []
    for i in range(n_bins):
        for j in range(n_bins):
            xlo, xhi = i / n_bins, (i + 1) / n_bins
            ylo, yhi = j / n_bins, (j + 1) / n_bins
            in_bin = (
                (spatial["x_norm"] >= xlo)
                & (spatial["x_norm"] < xhi if i < n_bins - 1 else spatial["x_norm"] <= xhi)
                & (spatial["y_norm"] >= ylo)
                & (spatial["y_norm"] < yhi if j < n_bins - 1 else spatial["y_norm"] <= yhi)
            )
            sub = spatial.loc[in_bin]
            n_gt = int((sub["source"] == "gt").sum())
            n_fn = int((sub["error_type"] == "false_negative").sum())
            n_fp = int((sub["error_type"] == "false_positive").sum())
            n_match = int((sub["error_type"] == "match").sum())
            rows.append(
                {
                    "bin_x": i,
                    "bin_y": j,
                    "x_center": (xlo + xhi) / 2,
                    "y_center": (ylo + yhi) / 2,
                    "n_gt": n_gt,
                    "n_match": n_match,
                    "n_false_negative": n_fn,
                    "n_false_positive": n_fp,
                    "error_rate": float((n_fn + n_fp) / (n_gt + n_fp)) if (n_gt + n_fp) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def run_spatial_analysis(
    *,
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    inference_root: Path,
    out_dir: Path,
    max_dt: int = 1,
    model_name: str = "",
    n_bins: int = 40,
    movie_tif_paths: dict[str, str | Path] | None = None,
    yeast_data_dir: Path | None = None,
) -> dict[str, Any]:
    from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.spatial_plots import (
        plot_spatial_error_heatmaps,
        plot_spatial_hotspots_on_temporal_background,
        plot_spatial_hotspots_per_movie_on_temporal_background,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bud_regions = load_bud_regions(inference_root)
    spatial = build_spatial_event_table(gt, pred, bud_regions, max_dt=max_dt)
    if spatial.empty:
        return {"spatial_events": 0}

    spatial.to_csv(out_dir / "spatial_events.csv", index=False)
    summary_bins = build_spatial_summary_table(spatial, n_bins=n_bins)
    summary_bins.to_csv(out_dir / "spatial_error_bins.csv", index=False)

    plot_spatial_error_heatmaps(spatial=spatial, summary_bins=summary_bins, model_name=model_name, out_dir=out_dir)

    bounds = _movie_spatial_bounds(bud_regions)
    background_stats: dict[str, Any] = {}
    try:
        from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.spatial_intensity_background import (
            build_per_movie_temporal_backgrounds,
            build_six_movie_temporal_aggregate,
        )

        background, movies_used = build_six_movie_temporal_aggregate(
            bounds,
            movie_tif_paths=movie_tif_paths,
            yeast_data_dir=yeast_data_dir,
            n_bins=n_bins,
        )
        per_movie_backgrounds = build_per_movie_temporal_backgrounds(
            bounds,
            movie_tif_paths=movie_tif_paths,
            yeast_data_dir=yeast_data_dir,
            n_bins=n_bins,
        )
        np.save(out_dir / "spatial_temporal_mean_background.npy", background)
        plot_spatial_hotspots_on_temporal_background(
            spatial=spatial,
            background=background,
            model_name=model_name,
            out_dir=out_dir,
            n_bins=n_bins,
        )
        plot_spatial_hotspots_per_movie_on_temporal_background(
            spatial=spatial,
            backgrounds=per_movie_backgrounds,
            model_name=model_name,
            out_dir=out_dir,
            n_bins=n_bins,
        )
        background_stats = {
            "temporal_background_movies": movies_used,
            "temporal_background_mean": float(background.mean()),
            "per_movie_temporal_backgrounds": sorted(per_movie_backgrounds.keys()),
        }
    except (FileNotFoundError, ValueError, OSError) as exc:
        background_stats = {"temporal_background_error": str(exc)}

    gt_only = spatial.loc[spatial["source"] == "gt"]
    fn = spatial.loc[spatial["error_type"] == "false_negative"]
    fp = spatial.loc[spatial["error_type"] == "false_positive"]
    match = spatial.loc[spatial["error_type"] == "match"]

    stats = {
        "spatial_events": int(len(spatial)),
        "n_gt_spatial": int(len(gt_only)),
        "n_match": int(len(match)),
        "n_false_negative": int(len(fn)),
        "n_false_positive": int(len(fp)),
        "fn_fraction_of_gt": float(len(fn) / len(gt_only)) if len(gt_only) else float("nan"),
        "fp_fraction_of_pred_errors": float(len(fp) / (len(fp) + len(match))) if (len(fp) + len(match)) else float("nan"),
        **background_stats,
    }
    return stats
