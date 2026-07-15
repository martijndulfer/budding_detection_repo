"""Plots for temporal error and budding-region clustering."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GT_COLOR = "#2166AC"
PRED_COLOR = "#E67E22"
ERR_COLOR = "#D62728"
MATCH_COLOR = "#2CA02C"


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _pivot_density(tab: pd.DataFrame, n_bins: int = 20) -> pd.DataFrame:
    if tab.empty:
        return pd.DataFrame()
    movies = sorted(tab["movie"].unique())
    mat = np.zeros((len(movies), n_bins))
    for i, movie in enumerate(movies):
        sub = tab.loc[tab["movie"] == movie]
        for _, row in sub.iterrows():
            b = int(row["frame_bin"])
            if 0 <= b < n_bins:
                mat[i, b] = row["n_events"]
    return pd.DataFrame(mat, index=movies, columns=[f"{(j+0.5)/n_bins:.2f}" for j in range(n_bins)])


def _pivot_mother_matrix(mat: pd.DataFrame, n_bins: int = 20) -> pd.DataFrame:
    if mat.empty:
        return pd.DataFrame()
    mothers = sorted(mat["mother_label"].unique())
    out = np.zeros((len(mothers), n_bins))
    for i, ml in enumerate(mothers):
        sub = mat.loc[mat["mother_label"] == ml]
        for _, row in sub.iterrows():
            b = int(row["frame_bin"])
            if 0 <= b < n_bins:
                out[i, b] = row["n_buds"]
    cols = [f"{(j+0.5)/n_bins:.2f}" for j in range(n_bins)]
    return pd.DataFrame(out, index=mothers, columns=cols)


def plot_temporal_error_analysis(
    *,
    events: pd.DataFrame,
    rate_all: pd.DataFrame,
    rate_long: pd.DataFrame,
    gt_tab: pd.DataFrame,
    pred_tab: pd.DataFrame,
    gt_mat: pd.DataFrame,
    pred_mat: pd.DataFrame,
    model_name: str,
    out_dir: Path,
) -> None:
    out_dir = Path(out_dir)

    # --- Figure 1: relative error rate curves ---
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axis_titles = {
        "movie_rel_frame": "Position in movie (0=start, 1=end)",
        "mother_rel_life": "Position in mother life (0=birth, 1=exit)",
        "gt_event_ord_rel": "GT bud order (0=first, 1=last)",
    }
    for col, title in enumerate(["All tracks", "Long tracks (≥35% movie)"]):
        tab = rate_all if col == 0 else rate_long
        for row, axis in enumerate(("movie_rel_frame", "mother_rel_life", "gt_event_ord_rel")):
            ax = axes[col, row]
            sub = tab.loc[tab["axis"] == axis] if not tab.empty else pd.DataFrame()
            if sub.empty:
                ax.set_axis_off()
                continue
            ax.plot(sub["bin_center"], sub["gt_miss_rate"], "o-", color=GT_COLOR, label="GT miss rate", ms=5)
            ax.plot(sub["bin_center"], sub["pred_fp_rate"], "s-", color=PRED_COLOR, label="Pred FP rate", ms=5)
            ax.plot(sub["bin_center"], sub["relative_error_rate"], "^--", color=ERR_COLOR, label="Combined error rate", ms=4)
            ax.set_ylim(-0.02, 1.05)
            ax.set_xlabel(axis_titles.get(axis, axis), fontsize=8)
            ax.set_ylabel("Rate", fontsize=8)
            ax.set_title(f"{title}\n{axis_titles.get(axis, axis).split('(')[0].strip()}", fontsize=9)
            if col == 0 and row == 0:
                ax.legend(fontsize=7)
    fig.suptitle(f"Relative error rate vs temporal position — {model_name}", fontsize=12, y=1.01)
    fig.tight_layout()
    _save(fig, out_dir / "temporal_error_rates.png")

    # --- Figure 2: event-level scatter (long tracks) ---
    long_ev = events.loc[events["is_long_track"]].copy()
    if not long_ev.empty:
        fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
        mothers = sorted(long_ev["mother_label"].unique()) if "mother_label" in long_ev.columns else []
        if not mothers:
            long_ev["mother_label"] = long_ev.apply(
                lambda r: f"{r['movie']} cell {int(r['mother_cell_id'])}", axis=1
            )
            mothers = sorted(long_ev["mother_label"].unique())
        y_map = {m: i for i, m in enumerate(mothers)}

        for ax, xcol, xlab in zip(
            axes2,
            ["movie_rel_frame", "mother_rel_life"],
            ["Movie-relative frame", "Mother-life-relative frame"],
        ):
            for source, err, color, label in (
                ("gt", False, MATCH_COLOR, "GT matched"),
                ("gt", True, ERR_COLOR, "GT miss"),
                ("pred", True, PRED_COLOR, "Pred FP"),
            ):
                if source == "gt":
                    sub = long_ev.loc[(long_ev["source"] == "gt") & (long_ev["is_error"] == err)]
                else:
                    sub = long_ev.loc[(long_ev["source"] == "pred") & (long_ev["is_error"])]
                if sub.empty:
                    continue
                y = sub["mother_label"].map(y_map).astype(float)
                jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(sub))
                ax.scatter(
                    sub[xcol],
                    y + jitter,
                    c=color,
                    s=32,
                    alpha=0.8,
                    label=label if xcol == "movie_rel_frame" else None,
                )
            ax.set_yticks(list(range(len(mothers))))
            ax.set_yticklabels(mothers, fontsize=5)
            ax.set_xlabel(xlab)
            ax.set_ylabel("Long-track mother")
            ax.set_title(xlab)
        axes2[0].legend(fontsize=7, loc="upper left")
        fig2.suptitle(f"Event errors along timeline (long tracks) — {model_name}", fontsize=12)
        fig2.tight_layout()
        _save(fig2, out_dir / "temporal_error_events_long.png")

    # --- Figure 3: budding density heatmaps by movie region ---
    if not gt_tab.empty or not pred_tab.empty:
        fig3, axes3 = plt.subplots(1, 2, figsize=(13, 4))
        for ax, tab, title in zip(
            axes3,
            [gt_tab, pred_tab],
            ["Ground truth", "Predictions"],
        ):
            piv = _pivot_density(tab)
            if piv.empty:
                ax.set_axis_off()
                continue
            im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="YlOrRd", interpolation="nearest")
            ax.set_yticks(np.arange(len(piv.index)))
            ax.set_yticklabels(piv.index, fontsize=8)
            ncols = piv.shape[1]
            ax.set_xticks(np.linspace(0, ncols - 1, 5))
            ax.set_xticklabels([f"{i/ncols:.1f}" for i in np.linspace(0, ncols - 1, 5).astype(int)], fontsize=8)
            ax.set_xlabel("Movie frame region (0→1)")
            ax.set_title(f"Budding density — {title}")
            fig3.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Events / bin")
        fig3.suptitle(f"Budding frequency clusters across movie regions — {model_name}", fontsize=12)
        fig3.tight_layout()
        _save(fig3, out_dir / "budding_region_heatmap.png")

    # --- Figure 4: long-track mother × region matrices ---
    if not gt_mat.empty or not pred_mat.empty:
        fig4, axes4 = plt.subplots(1, 2, figsize=(13, max(4, 0.22 * max(len(gt_mat["mother_label"].unique() if not gt_mat.empty else []), 1))))
        for ax, mat_df, title in zip(axes4, [gt_mat, pred_mat], ["GT long tracks", "Pred long tracks"]):
            piv = _pivot_mother_matrix(mat_df)
            if piv.empty:
                ax.set_axis_off()
                continue
            im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="Blues", interpolation="nearest", vmin=0)
            ax.set_yticks(np.arange(len(piv.index)))
            ax.set_yticklabels(piv.index, fontsize=6)
            ncols = piv.shape[1]
            ax.set_xticks(np.linspace(0, ncols - 1, 5))
            ax.set_xticklabels([f"{i/ncols:.1f}" for i in np.linspace(0, ncols - 1, 5).astype(int)], fontsize=8)
            ax.set_xlabel("Movie frame region")
            ax.set_title(title)
            fig4.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Buds")
        fig4.suptitle(f"Per-mother budding clusters (long tracks) — {model_name}", fontsize=12)
        fig4.tight_layout()
        _save(fig4, out_dir / "long_track_budding_clusters.png")


def plot_rolling_window_analysis(
    *,
    rolling: pd.DataFrame,
    cells_pf: pd.DataFrame,
    cells_pf_pooled: pd.DataFrame,
    age_samples: pd.DataFrame,
    model_name: str,
    out_dir: Path,
) -> None:
    """Rolling-window budding frequency, errors, n_cells, and relative age vs movie time."""
    out_dir = Path(out_dir)
    pooled = rolling.loc[rolling["movie"] == "__pooled__"].sort_values("window_center") if not rolling.empty else pd.DataFrame()
    if pooled.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0, 0]
    ax.plot(pooled["window_center"], pooled["relative_budding_freq_gt"], "o-", color=GT_COLOR, label="GT rel. freq", ms=4)
    if "buds_per_hour_pred" in pooled.columns:
        gt_h = pooled["buds_per_hour_gt"]
        pr_h = pooled["buds_per_hour_pred"]
        norm = gt_h.mean() if gt_h.notna().any() else 1.0
        ax.plot(pooled["window_center"], pr_h / norm, "s-", color=PRED_COLOR, label="Pred rel. freq", ms=4)
    ax.axhline(1.0, color="#888", ls=":", lw=0.8)
    ax.set_xlabel("Movie time (rolling window center)")
    ax.set_ylabel("Relative budding frequency")
    ax.set_title("Budding frequency (rolling window)")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(pooled["window_center"], pooled["gt_miss_rate"], "o-", color=GT_COLOR, label="GT miss", ms=4)
    ax.plot(pooled["window_center"], pooled["pred_fp_rate"], "s-", color=PRED_COLOR, label="Pred FP", ms=4)
    ax.plot(pooled["window_center"], pooled["relative_error_rate"], "^--", color=ERR_COLOR, label="Combined", ms=4)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Movie time (rolling window center)")
    ax.set_ylabel("Error rate")
    ax.set_title("Errors vs rolling window")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    if not cells_pf_pooled.empty:
        for movie, sub in cells_pf_pooled.groupby("movie"):
            ax.plot(sub["bin_center"], sub["n_cells_mean"], alpha=0.55, lw=1.2, label=str(movie))
        mean_line = cells_pf_pooled.groupby("bin_center")["n_cells_mean"].mean().reset_index()
        ax.plot(mean_line["bin_center"], mean_line["n_cells_mean"], color="black", lw=2.5, label="Mean")
    ax.set_xlabel("Movie time (normalized)")
    ax.set_ylabel("Tracked cells per frame")
    ax.set_title("n_cells vs frame")
    ax.legend(fontsize=6, ncol=2, loc="upper right")

    ax = axes[1, 1]
    ax.plot(pooled["window_center"], pooled["mean_relative_age"], "o-", color=GT_COLOR, label="Mean rel. age", ms=4)
    ax.plot(pooled["window_center"], pooled["median_relative_age"], "s-", color=PRED_COLOR, label="Median rel. age", ms=4)
    if not age_samples.empty:
        bins = np.linspace(0, 1, 21)
        age_samples = age_samples.copy()
        age_samples["bin"] = pd.cut(age_samples["movie_rel_frame"], bins=bins, labels=False, include_lowest=True)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        dens = age_samples.groupby("bin")["relative_age"].mean()
        ax.fill_between(
            [bin_centers[int(i)] for i in dens.index if np.isfinite(i)],
            0,
            [dens.loc[i] for i in dens.index if np.isfinite(i)],
            color=GT_COLOR,
            alpha=0.12,
        )
    ax.set_xlabel("Movie time")
    ax.set_ylabel("Relative cell age (0=birth, 1=exit)")
    ax.set_title("Relative age vs movie time")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)

    fig.suptitle(f"Rolling-window temporal metrics — {model_name}", fontsize=12, y=1.01)
    fig.tight_layout()
    _save(fig, out_dir / "rolling_window_metrics.png")

    # Per-movie faceted rolling curves
    per_movie = rolling.loc[rolling["movie"] != "__pooled__"]
    if not per_movie.empty:
        movies = sorted(per_movie["movie"].unique())
        n = len(movies)
        fig2, axes2 = plt.subplots(n, 2, figsize=(11, 2.2 * n), squeeze=False)
        for i, movie in enumerate(movies):
            sub = per_movie.loc[per_movie["movie"] == movie].sort_values("window_center")
            axes2[i, 0].plot(sub["window_center"], sub["relative_budding_freq_gt"], "o-", ms=3, color=GT_COLOR)
            axes2[i, 0].axhline(1.0, color="#ccc", ls=":")
            axes2[i, 0].set_ylabel(movie)
            axes2[i, 1].plot(sub["window_center"], sub["relative_error_rate"], "^-", ms=3, color=ERR_COLOR)
            if i == 0:
                axes2[i, 0].set_title("Rel. budding freq")
                axes2[i, 1].set_title("Error rate")
            if i == n - 1:
                axes2[i, 0].set_xlabel("Movie time")
                axes2[i, 1].set_xlabel("Movie time")
        fig2.suptitle(f"Per-movie rolling windows — {model_name}", fontsize=12)
        fig2.tight_layout()
        _save(fig2, out_dir / "rolling_window_per_movie.png")

