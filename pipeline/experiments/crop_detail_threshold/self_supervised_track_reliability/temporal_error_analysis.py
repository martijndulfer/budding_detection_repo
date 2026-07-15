"""Temporal error and budding-region clustering analysis (validation uses manual GT)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.experiments.crop_detail_threshold.research_inference.budfinder_plots import (
    hungarian_match_frames,
)


def _movie_max_frames(cell_level_metrics: pd.DataFrame | None) -> dict[str, int]:
    if cell_level_metrics is None or cell_level_metrics.empty:
        return {}
    clm = cell_level_metrics.copy()
    if "last_frame" not in clm.columns:
        return {}
    return {str(m): int(g["last_frame"].max()) for m, g in clm.groupby("movie")}


def _mother_life_bounds(
    movie: str,
    mother_id: int,
    gt_frames: list[int],
    cell_level_metrics: pd.DataFrame | None,
) -> tuple[int, int]:
    if cell_level_metrics is not None and not cell_level_metrics.empty:
        clm = cell_level_metrics
        id_col = "mother_cell_id" if "mother_cell_id" in clm.columns else "cell_id"
        row = clm.loc[
            (clm["movie"].astype(str) == movie) & (clm[id_col].astype(int) == int(mother_id))
        ]
        if not row.empty and "first_frame" in row.columns:
            return int(row["first_frame"].iloc[0]), int(row["last_frame"].iloc[0])
    if gt_frames:
        return int(min(gt_frames)), int(max(gt_frames))
    return 0, 1


def build_event_level_error_table(
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    *,
    track_meta: pd.DataFrame | None = None,
    cell_level_metrics: pd.DataFrame | None = None,
    max_dt: int = 1,
) -> pd.DataFrame:
    """One row per GT or unmatched-pred event with relative temporal positions."""
    movie_max = _movie_max_frames(cell_level_metrics)
    meta = track_meta.copy() if track_meta is not None else pd.DataFrame()
    if not meta.empty and "mother_cell_id" in meta.columns:
        meta = meta.set_index(["movie", "mother_cell_id"], drop=False)

    clm = None
    if cell_level_metrics is not None and not cell_level_metrics.empty:
        clm = cell_level_metrics.copy()
        if "cell_id" in clm.columns and "mother_cell_id" not in clm.columns:
            clm = clm.rename(columns={"cell_id": "mother_cell_id"})

    rows: list[dict[str, Any]] = []
    mothers = set(zip(gt["movie"].astype(str), gt["mother_cell_id"].astype(int)))

    for movie, mother_id in sorted(mothers):
        g_frames = sorted(
            int(f)
            for f in gt.loc[
                (gt["movie"].astype(str) == movie) & (gt["mother_cell_id"] == mother_id), "t_birth"
            ].tolist()
        )
        p_frames = sorted(
            int(f)
            for f in pred.loc[
                (pred["movie"].astype(str) == movie) & (pred["mother_cell_id"] == mother_id), "t_birth"
            ].tolist()
        )
        if not g_frames and not p_frames:
            continue

        mmax = movie_max.get(movie, max(g_frames + p_frames + [1]))
        first_f, last_f = _mother_life_bounds(movie, mother_id, g_frames, clm)
        life_span = max(last_f - first_f + 1, 1)

        rel_life = np.nan
        track_dur_h = np.nan
        if not meta.empty:
            key = (movie, int(mother_id))
            if key in meta.index:
                rel_life = float(meta.loc[key].get("relative_track_lifespan", np.nan))
                track_dur_h = float(meta.loc[key].get("track_duration_h", np.nan))

        stats, matches = hungarian_match_frames(g_frames, p_frames, max_dt=max_dt)
        matched_pred_set = {m["pred_frame"] for m in matches}
        matched_gt_set = {m["gt_frame"] for m in matches}

        for i, gf in enumerate(g_frames):
            movie_rel = float(gf) / max(mmax, 1)
            mother_rel = float(gf - first_f) / life_span
            gt_ord = float(i) / max(len(g_frames) - 1, 1) if len(g_frames) > 1 else 0.0
            is_match = gf in matched_gt_set
            match_row = next((m for m in matches if m["gt_frame"] == gf), None)
            rows.append(
                {
                    "movie": movie,
                    "mother_cell_id": int(mother_id),
                    "source": "gt",
                    "t_birth": gf,
                    "movie_rel_frame": movie_rel,
                    "mother_rel_life": mother_rel,
                    "gt_event_ord_rel": gt_ord,
                    "is_error": not is_match,
                    "error_type": "miss" if not is_match else "match",
                    "match_dt": int(match_row["dt"]) if match_row else np.nan,
                    "relative_track_lifespan": rel_life,
                    "track_duration_h": track_dur_h,
                    "is_long_track": bool(rel_life >= 0.35) if np.isfinite(rel_life) else False,
                }
            )

        for m in matches:
            pf = int(m["pred_frame"])
            gf = int(m["gt_frame"])
            movie_rel = float(pf) / max(mmax, 1)
            mother_rel = float(pf - first_f) / life_span
            rows.append(
                {
                    "movie": movie,
                    "mother_cell_id": int(mother_id),
                    "source": "pred",
                    "t_birth": pf,
                    "movie_rel_frame": movie_rel,
                    "mother_rel_life": mother_rel,
                    "gt_event_ord_rel": np.nan,
                    "is_error": False,
                    "error_type": "match",
                    "match_dt": int(m["dt"]),
                    "relative_track_lifespan": rel_life,
                    "track_duration_h": track_dur_h,
                    "is_long_track": bool(rel_life >= 0.35) if np.isfinite(rel_life) else False,
                }
            )

        for pf in p_frames:
            if pf in matched_pred_set:
                continue
            movie_rel = float(pf) / max(mmax, 1)
            mother_rel = float(pf - first_f) / life_span
            rows.append(
                {
                    "movie": movie,
                    "mother_cell_id": int(mother_id),
                    "source": "pred",
                    "t_birth": pf,
                    "movie_rel_frame": movie_rel,
                    "mother_rel_life": mother_rel,
                    "gt_event_ord_rel": np.nan,
                    "is_error": True,
                    "error_type": "false_positive",
                    "match_dt": np.nan,
                    "relative_track_lifespan": rel_life,
                    "track_duration_h": track_dur_h,
                    "is_long_track": bool(rel_life >= 0.35) if np.isfinite(rel_life) else False,
                }
            )

    return pd.DataFrame(rows)


def summarize_relative_error_rates(
    events: pd.DataFrame,
    *,
    n_bins: int = 10,
    long_tracks_only: bool = False,
) -> dict[str, pd.DataFrame]:
    """Bin by movie-relative frame and mother-relative life; return error rates per bin."""
    df = events.copy()
    if long_tracks_only:
        df = df.loc[df["is_long_track"]]

    out: dict[str, pd.DataFrame] = {}
    for axis, col in (
        ("movie_rel_frame", "movie_rel_frame"),
        ("mother_rel_life", "mother_rel_life"),
        ("gt_event_ord_rel", "gt_event_ord_rel"),
    ):
        sub = df.dropna(subset=[col])
        if sub.empty:
            continue
        bins = np.linspace(0, 1, n_bins + 1)
        sub = sub.copy()
        sub["bin"] = pd.cut(sub[col], bins=bins, include_lowest=True, labels=False)
        bin_centers = (bins[:-1] + bins[1:]) / 2

        gt_sub = sub.loc[sub["source"] == "gt"]
        pred_sub = sub.loc[sub["source"] == "pred"]

        rows = []
        for b in range(n_bins):
            g = gt_sub.loc[gt_sub["bin"] == b]
            p = pred_sub.loc[pred_sub["bin"] == b]
            n_gt = len(g)
            n_pred = len(p)
            n_miss = int(g["is_error"].sum()) if n_gt else 0
            n_fp = int(p["is_error"].sum()) if n_pred else 0
            rows.append(
                {
                    "axis": axis,
                    "bin": b,
                    "bin_center": float(bin_centers[b]),
                    "n_gt_events": n_gt,
                    "n_pred_events": n_pred,
                    "n_miss": n_miss,
                    "n_false_positive": n_fp,
                    "gt_miss_rate": float(n_miss / n_gt) if n_gt else np.nan,
                    "pred_fp_rate": float(n_fp / n_pred) if n_pred else np.nan,
                    "relative_error_rate": float((n_miss + n_fp) / (n_gt + n_pred))
                    if (n_gt + n_pred)
                    else np.nan,
                }
            )
        out[axis] = pd.DataFrame(rows)
    return out


def budding_density_by_movie_region(
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    *,
    cell_level_metrics: pd.DataFrame | None = None,
    n_bins: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Count budding events per (movie, frame-region bin) for GT and predictions."""
    movie_max = _movie_max_frames(cell_level_metrics)

    def _count_table(buds: pd.DataFrame, label: str) -> pd.DataFrame:
        rows = []
        for movie, g in buds.groupby("movie"):
            mmax = movie_max.get(str(movie), int(g["t_birth"].max()) if len(g) else 1)
            for t in g["t_birth"].astype(int):
                rel = float(t) / max(mmax, 1)
                bin_idx = min(int(rel * n_bins), n_bins - 1)
                rows.append({"movie": str(movie), "frame_bin": bin_idx, "frame_bin_center": (bin_idx + 0.5) / n_bins})
        if not rows:
            return pd.DataFrame()
        tab = pd.DataFrame(rows).groupby(["movie", "frame_bin", "frame_bin_center"], as_index=False).size()
        tab = tab.rename(columns={"size": "n_events"})
        tab["source"] = label
        return tab

    gt_tab = _count_table(gt, "gt")
    pred_tab = _count_table(pred, "pred")
    return gt_tab, pred_tab


def long_track_budding_matrix(
    events: pd.DataFrame,
    *,
    source: str = "gt",
    n_bins: int = 20,
    min_relative_lifespan: float = 0.35,
) -> pd.DataFrame:
    """Mother × movie-frame-bin matrix for long tracks (budding frequency clusters)."""
    df = events.loc[
        (events["source"] == source)
        & (events["is_long_track"])
        & (events["relative_track_lifespan"] >= min_relative_lifespan)
    ].copy()
    if df.empty:
        return pd.DataFrame()
    df["frame_bin"] = (df["movie_rel_frame"] * n_bins).astype(int).clip(0, n_bins - 1)
    df["mother_label"] = df.apply(lambda r: f"{r['movie']} cell {int(r['mother_cell_id'])}", axis=1)
    mat = (
        df.groupby(["mother_label", "frame_bin"], as_index=False)
        .size()
        .rename(columns={"size": "n_buds"})
    )
    return mat


def run_temporal_analysis(
    *,
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    track_meta: pd.DataFrame | None,
    cell_level_metrics: pd.DataFrame | None,
    out_dir: Path,
    max_dt: int = 1,
    model_name: str = "",
    inference_root: Path | None = None,
    frame_interval_min: float = 5.0,
    crop_run_root: Path | None = None,
    approach: str = "crop_otsu",
    movie_mask_paths: dict[str, str | Path] | None = None,
    movie_tif_paths: dict[str, str | Path] | None = None,
    yeast_data_dir: Path | None = None,
) -> dict[str, Any]:
    """Build tables, summaries, and plots for temporal error / region clustering."""
    from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.rolling_window_analysis import (
        aggregate_cells_per_frame_pooled,
        build_cells_per_frame,
        build_relative_age_samples,
        build_rolling_window_table,
        load_cell_regions,
    )
    from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.spatial_error_analysis import (
        run_spatial_analysis,
    )
    from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.temporal_plots import (
        plot_rolling_window_analysis,
        plot_temporal_error_analysis,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    events = build_event_level_error_table(
        gt,
        pred,
        track_meta=track_meta,
        cell_level_metrics=cell_level_metrics,
        max_dt=max_dt,
    )
    events.to_csv(out_dir / "event_level_errors.csv", index=False)

    rate_tables = summarize_relative_error_rates(events, n_bins=10, long_tracks_only=False)
    rate_tables_long = summarize_relative_error_rates(events, n_bins=10, long_tracks_only=True)
    rate_all = pd.concat(rate_tables.values(), ignore_index=True) if rate_tables else pd.DataFrame()
    rate_long = pd.concat(rate_tables_long.values(), ignore_index=True) if rate_tables_long else pd.DataFrame()
    if not rate_all.empty:
        rate_all.to_csv(out_dir / "relative_error_rate_by_position.csv", index=False)
    if not rate_long.empty:
        rate_long.to_csv(out_dir / "relative_error_rate_long_tracks.csv", index=False)

    gt_tab, pred_tab = budding_density_by_movie_region(
        gt, pred, cell_level_metrics=cell_level_metrics, n_bins=20
    )
    if not gt_tab.empty:
        gt_tab.to_csv(out_dir / "budding_density_gt_by_region.csv", index=False)
    if not pred_tab.empty:
        pred_tab.to_csv(out_dir / "budding_density_pred_by_region.csv", index=False)

    gt_mat = long_track_budding_matrix(events, source="gt")
    pred_mat = long_track_budding_matrix(events, source="pred")
    if not gt_mat.empty:
        gt_mat.to_csv(out_dir / "long_track_budding_matrix_gt.csv", index=False)
    if not pred_mat.empty:
        pred_mat.to_csv(out_dir / "long_track_budding_matrix_pred.csv", index=False)

    summary = _build_temporal_summary(events, rate_all, rate_long)

    plot_temporal_error_analysis(
        events=events,
        rate_all=rate_all,
        rate_long=rate_long,
        gt_tab=gt_tab,
        pred_tab=pred_tab,
        gt_mat=gt_mat,
        pred_mat=pred_mat,
        model_name=model_name,
        out_dir=out_dir,
    )

    cell_regions = load_cell_regions(inference_root) if inference_root is not None else pd.DataFrame()
    movie_bounds = _movie_max_frames(cell_level_metrics)
    if cell_regions is not None and not cell_regions.empty:
        for movie, g in cell_regions.groupby("movie"):
            movie_bounds[str(movie)] = max(movie_bounds.get(str(movie), 0), int(g["frame"].max()))

    rolling = build_rolling_window_table(
        gt=gt,
        pred=pred,
        events=events,
        cell_regions=cell_regions,
        cell_level_metrics=cell_level_metrics,
        frame_interval_min=frame_interval_min,
    )
    cells_pf = build_cells_per_frame(cell_regions, movie_bounds) if not cell_regions.empty else pd.DataFrame()
    cells_pf_pooled = aggregate_cells_per_frame_pooled(cells_pf) if not cells_pf.empty else pd.DataFrame()
    age_samples = build_relative_age_samples(cell_regions, cell_level_metrics, movie_bounds)

    if not rolling.empty:
        rolling.to_csv(out_dir / "rolling_window_metrics.csv", index=False)
    if not cells_pf.empty:
        cells_pf.to_csv(out_dir / "cells_per_frame.csv", index=False)
    if not age_samples.empty:
        age_samples.to_csv(out_dir / "relative_age_samples.csv", index=False)

    plot_rolling_window_analysis(
        rolling=rolling,
        cells_pf=cells_pf,
        cells_pf_pooled=cells_pf_pooled,
        age_samples=age_samples,
        model_name=model_name,
        out_dir=out_dir,
    )

    summary["rolling_window"] = {}
    pooled_rw = rolling.loc[rolling["movie"] == "__pooled__"] if not rolling.empty else pd.DataFrame()
    if not pooled_rw.empty:
        early = pooled_rw.loc[pooled_rw["window_center"] <= 0.35]
        late = pooled_rw.loc[pooled_rw["window_center"] >= 0.65]
        summary["rolling_window"] = {
            "early_rel_budding_freq_gt": float(early["relative_budding_freq_gt"].mean()),
            "late_rel_budding_freq_gt": float(late["relative_budding_freq_gt"].mean()),
            "early_error_rate": float(early["relative_error_rate"].mean()),
            "late_error_rate": float(late["relative_error_rate"].mean()),
            "early_mean_relative_age": float(early["mean_relative_age"].mean()),
            "late_mean_relative_age": float(late["mean_relative_age"].mean()),
        }

    if inference_root is not None:
        spatial_stats = run_spatial_analysis(
            gt=gt,
            pred=pred,
            inference_root=inference_root,
            out_dir=out_dir,
            max_dt=max_dt,
            model_name=model_name,
        )
        summary["spatial"] = spatial_stats

        try:
            from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.cell_track_spatial import (
                run_cell_track_spatial_analysis,
            )

            cell_track_stats = run_cell_track_spatial_analysis(
                inference_root=inference_root,
                out_dir=out_dir,
                model_name=model_name,
                crop_run_root=crop_run_root,
                approach=approach,
                movie_mask_paths=movie_mask_paths,
                movie_tif_paths=movie_tif_paths,
                yeast_data_dir=yeast_data_dir,
            )
            summary["cell_track_spatial"] = cell_track_stats
        except (FileNotFoundError, ValueError, OSError) as exc:
            summary["cell_track_spatial"] = {"error": str(exc)}

        try:
            from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.track_spatial_correlation import (
                run_track_spatial_correlation_analysis,
            )

            corr_stats = run_track_spatial_correlation_analysis(
                inference_root=inference_root,
                out_dir=out_dir,
                model_name=model_name,
                crop_run_root=crop_run_root,
                approach=approach,
                movie_mask_paths=movie_mask_paths,
                movie_tif_paths=movie_tif_paths,
                yeast_data_dir=yeast_data_dir,
            )
            summary["track_spatial_correlation"] = corr_stats
        except (FileNotFoundError, ValueError, OSError) as exc:
            summary["track_spatial_correlation"] = {"error": str(exc)}

        try:
            from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.track_split_prediction import (
                run_track_split_prediction_analysis,
            )

            split_stats = run_track_split_prediction_analysis(
                inference_root=inference_root,
                out_dir=out_dir,
                model_name=model_name,
                crop_run_root=crop_run_root,
                approach=approach,
                movie_mask_paths=movie_mask_paths,
            )
            summary["track_split_prediction"] = split_stats
        except (FileNotFoundError, ValueError, OSError) as exc:
            summary["track_split_prediction"] = {"error": str(exc)}

    (out_dir / "temporal_analysis_summary.json").write_text(
        __import__("json").dumps(summary, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    return summary


def _build_temporal_summary(
    events: pd.DataFrame,
    rate_all: pd.DataFrame,
    rate_long: pd.DataFrame,
) -> dict[str, Any]:
    gt_ev = events.loc[events["source"] == "gt"]
    long_gt = gt_ev.loc[gt_ev["is_long_track"]]

    def _late_vs_early(tab: pd.DataFrame, axis: str) -> dict[str, float]:
        sub = tab.loc[tab["axis"] == axis].dropna(subset=["relative_error_rate"])
        if len(sub) < 4:
            return {}
        early = sub.loc[sub["bin_center"] <= 0.35, "relative_error_rate"].mean()
        late = sub.loc[sub["bin_center"] >= 0.65, "relative_error_rate"].mean()
        return {"early_bin_error_rate": float(early), "late_bin_error_rate": float(late), "late_minus_early": float(late - early)}

    return {
        "n_gt_events": int(len(gt_ev)),
        "n_long_track_gt_events": int(len(long_gt)),
        "overall_gt_miss_rate": float(gt_ev["is_error"].mean()) if len(gt_ev) else float("nan"),
        "long_track_gt_miss_rate": float(long_gt["is_error"].mean()) if len(long_gt) else float("nan"),
        "all_tracks": _late_vs_early(rate_all, "movie_rel_frame"),
        "long_tracks": _late_vs_early(rate_long, "movie_rel_frame"),
        "mother_life_axis_long": _late_vs_early(rate_long, "mother_rel_life"),
        "gt_event_order_long": _late_vs_early(rate_long, "gt_event_ord_rel"),
    }
