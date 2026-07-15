"""Plots for track spatial correlation and prior-trajectory fit."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.track_spatial_correlation import (
    build_prior_occupancy_maps,
    build_velocity_field,
    predict_centroid_path,
)


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_track_spatial_correlation(
    *,
    prior_fit: pd.DataFrame,
    pairs: pd.DataFrame,
    lag_summary: pd.DataFrame,
    null_summary: pd.DataFrame,
    grids_by_movie: dict[str, dict],
    track_meta: pd.DataFrame,
    regions: pd.DataFrame,
    backgrounds: dict[str, np.ndarray],
    model_name: str,
    out_dir: Path,
) -> None:
    out_dir = Path(out_dir)

    # --- Prior fit vs birth time ---
    sub = prior_fit.loc[prior_fit["n_prior_tracks"] > 0].copy()
    if not sub.empty:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        axes[0, 0].scatter(sub["rel_birth_frame"], sub["prior_overlap_fraction"], s=12, alpha=0.5, c="steelblue")
        axes[0, 0].set_xlabel("Relative birth frame")
        axes[0, 0].set_ylabel("Prior footprint overlap")
        axes[0, 0].set_title("Track fit to earlier-track occupancy")

        axes[0, 1].scatter(sub["rel_birth_frame"], sub["path_prior_score"], s=12, alpha=0.5, c="darkorange")
        axes[0, 1].set_xlabel("Relative birth frame")
        axes[0, 1].set_ylabel("Path prior score")
        axes[0, 1].set_title("Centroid path vs prior density")

        traj = sub.dropna(subset=["trajectory_r"])
        if not traj.empty:
            axes[1, 0].scatter(traj["rel_birth_frame"], traj["trajectory_r"], s=12, alpha=0.5, c="seagreen")
            axes[1, 0].set_xlabel("Relative birth frame")
            axes[1, 0].set_ylabel("Flow-predicted path r")
            axes[1, 0].set_title("Trajectory correlation with earlier-track flow")
            axes[1, 0].axhline(0, color="gray", ls="--", lw=0.8)

            axes[1, 1].scatter(traj["trajectory_rmse"], traj["trajectory_r"], s=12, alpha=0.5, c="purple")
            axes[1, 1].set_xlabel("Trajectory RMSE (px)")
            axes[1, 1].set_ylabel("Flow-predicted path r")
            axes[1, 1].set_title("Prediction error vs correlation")
        else:
            axes[1, 0].set_axis_off()
            axes[1, 1].set_axis_off()

        fig.suptitle(f"Track prior-fit and flow-predicted trajectories — {model_name}", fontsize=12)
        fig.tight_layout()
        _save(fig, out_dir / "track_prior_fit_scatter.png")

    # --- Spatial correlation vs temporal lag ---
    if not lag_summary.empty:
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        ax2.errorbar(
            lag_summary["lag_center_frames"],
            lag_summary["mean_jaccard"],
            fmt="o-",
            capsize=3,
            color="crimson",
        )
        ax2.set_xlabel("Temporal lag between track births (frames)")
        ax2.set_ylabel("Mean footprint Jaccard")
        ax2.set_title("Spatial correlation of tracks vs temporal separation")
        fig2.suptitle(model_name, fontsize=11)
        fig2.tight_layout()
        _save(fig2, out_dir / "track_spatial_correlation_by_lag.png")

    # --- Null test bar chart ---
    if not null_summary.empty:
        fig3, ax3 = plt.subplots(figsize=(8, 4.5))
        x = np.arange(len(null_summary))
        ax3.bar(x - 0.15, null_summary["observed_mean_prior_overlap"], width=0.3, label="Observed", color="steelblue")
        ax3.bar(
            x + 0.15,
            null_summary["null_mean_prior_overlap"],
            width=0.3,
            yerr=null_summary["null_std_prior_overlap"],
            label="Permutation null",
            color="lightgray",
            capsize=3,
        )
        ax3.set_xticks(x)
        ax3.set_xticklabels(null_summary["movie"])
        ax3.set_ylabel("Mean prior overlap fraction")
        ax3.set_title("Observed vs shuffled-birth-order null")
        ax3.legend()
        fig3.suptitle(model_name, fontsize=11)
        fig3.tight_layout()
        _save(fig3, out_dir / "track_prior_overlap_null.png")

    # --- Per-movie example: early vs late track on prior map ---
    movies = sorted(track_meta["movie"].unique())
    n = len(movies)
    fig4, axes4 = plt.subplots(n, 2, figsize=(11, 3.2 * n), squeeze=False)
    for i, movie in enumerate(movies):
        meta_m = track_meta.loc[track_meta["movie"] == movie].sort_values("first_frame")
        footprints = grids_by_movie[movie]["per_track_footprint"]
        prior_maps = build_prior_occupancy_maps(footprints, meta_m)
        bg = backgrounds.get(movie)
        later = meta_m.loc[meta_m.index >= len(meta_m) // 2].head(1)
        early = meta_m.head(1)

        for j, (pick, title) in enumerate([(early, "Early track"), (later, "Late track + prior")]):
            ax = axes4[i, j]
            if pick.empty:
                ax.set_axis_off()
                continue
            row = pick.iloc[0]
            cid = int(row["cell_id"])
            foot = footprints.get(cid)
            prior = prior_maps.get(cid, np.zeros_like(next(iter(footprints.values()))))
            if bg is not None:
                lo, hi = np.percentile(bg, [2, 98])
                ax.imshow(bg, origin="upper", cmap="gray", vmin=lo, vmax=hi)
            if foot is not None and foot.any():
                masked = np.ma.masked_where(~foot, foot.astype(float))
                ax.imshow(masked, origin="upper", cmap="Greens", alpha=0.45)
            if j == 1 and prior.max() > 0:
                norm = prior.astype(float) / prior.max()
                ax.imshow(norm, origin="upper", cmap="YlOrRd", alpha=0.35)
            ax.set_title(f"{title}" if i == 0 else "", fontsize=9)
            if j == 0:
                ax.set_ylabel(movie, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

    fig4.suptitle(f"Example tracks on prior occupancy from earlier tracks — {model_name}", fontsize=12)
    fig4.tight_layout()
    _save(fig4, out_dir / "track_prior_fit_examples.png")

    # --- Flow prediction example for one movie ---
    if not prior_fit.empty:
        movie = movies[0]
        meta_m = track_meta.loc[track_meta["movie"] == movie].sort_values("first_frame")
        later_rows = prior_fit.loc[(prior_fit["movie"] == movie) & (prior_fit["n_prior_tracks"] >= 5)]
        if not later_rows.empty:
            pick = later_rows.sort_values("trajectory_r", ascending=False).iloc[0]
            cid = int(pick["cell_id"])
            g = regions.loc[(regions["movie"] == movie) & (regions["cell_id"] == cid)].sort_values("frame")
            path = np.column_stack([g["x"].to_numpy(), g["y"].to_numpy()])
            earlier_ids = set(
                meta_m.loc[meta_m["first_frame"] < int(pick["first_frame"]), "cell_id"].astype(int)
            )
            shape = grids_by_movie[movie]["occupancy_count"].shape
            vx, vy, xe, ye = build_velocity_field(
                regions.loc[regions["movie"] == movie], earlier_ids, shape=shape
            )
            pred = predict_centroid_path((float(path[0, 0]), float(path[0, 1])), len(path), vx, vy, xe, ye)

            fig5, ax5 = plt.subplots(figsize=(7, 6))
            bg = backgrounds.get(movie)
            if bg is not None:
                lo, hi = np.percentile(bg, [2, 98])
                ax5.imshow(bg, origin="upper", cmap="gray", vmin=lo, vmax=hi)
            ax5.plot(path[:, 0], path[:, 1], "c-", lw=2, label="Actual centroid path")
            ax5.plot(pred[:, 0], pred[:, 1], "r--", lw=2, label="Flow-predicted from earlier tracks")
            ax5.scatter(path[0, 0], path[0, 1], c="lime", s=40, zorder=5, label="Birth")
            ax5.set_title(
                f"{movie} cell {cid}: r={pick['trajectory_r']:.2f}, RMSE={pick['trajectory_rmse']:.1f}px"
            )
            ax5.legend(loc="upper right", fontsize=9)
            ax5.set_xticks([])
            ax5.set_yticks([])
            fig5.suptitle(f"Trajectory prediction from earlier-track flow — {model_name}", fontsize=11)
            fig5.tight_layout()
            _save(fig5, out_dir / "track_flow_prediction_example.png")
