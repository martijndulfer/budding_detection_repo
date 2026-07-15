"""Spatial heatmap plots for budding and assignment errors."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GT_COLORMAP = "YlOrRd"
FN_COLORMAP = "Reds"
FP_COLORMAP = "Oranges"
ERR_COLORMAP = "magma"


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _heatmap(ax, grid: np.ndarray, title: str, cmap: str, vmax: float | None = None) -> None:
    vmax = vmax if vmax is not None else max(float(grid.max()), 1.0)
    im = ax.imshow(
        grid.T,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        vmin=0,
        vmax=vmax,
        extent=[0, 1, 0, 1],
    )
    ax.set_xlabel("Normalized x (aggregated mov1–6)")
    ax.set_ylabel("Normalized y")
    ax.set_title(title, fontsize=10)
    return im


def plot_spatial_error_heatmaps(
    *,
    spatial: pd.DataFrame,
    summary_bins: pd.DataFrame,
    model_name: str,
    out_dir: Path,
    n_bins: int = 40,
) -> None:
    from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.spatial_error_analysis import (
        spatial_density_grid,
    )

    out_dir = Path(out_dir)
    gt_all = spatial.loc[spatial["source"] == "gt"]
    fn = spatial.loc[spatial["error_type"] == "false_negative"]
    fp = spatial.loc[spatial["error_type"] == "false_positive"]
    match = spatial.loc[spatial["error_type"] == "match"]
    errors = spatial.loc[spatial["error_type"].isin(("false_negative", "false_positive"))]

    grids = {
        "gt_all": spatial_density_grid(spatial, mask=spatial["source"] == "gt"),
        "matched": spatial_density_grid(spatial, mask=spatial["error_type"] == "match"),
        "false_negative": spatial_density_grid(spatial, mask=spatial["error_type"] == "false_negative"),
        "false_positive": spatial_density_grid(spatial, mask=spatial["error_type"] == "false_positive"),
        "all_errors": spatial_density_grid(
            spatial, mask=spatial["error_type"].isin(("false_negative", "false_positive"))
        ),
    }

    # Error rate grid from summary bins
    err_rate = np.full((n_bins, n_bins), np.nan)
    if not summary_bins.empty:
        for _, row in summary_bins.iterrows():
            err_rate[int(row["bin_x"]), int(row["bin_y"])] = row["error_rate"]

    # --- Main 2x3 panel ---
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    panels = [
        (axes[0, 0], grids["gt_all"], "GT budding (all)", GT_COLORMAP),
        (axes[0, 1], grids["matched"], "Correct assignments", "Greens"),
        (axes[0, 2], grids["all_errors"], "All errors (FN+FP)", ERR_COLORMAP),
        (axes[1, 0], grids["false_negative"], "False negatives (missed GT)", FN_COLORMAP),
        (axes[1, 1], grids["false_positive"], "False positives", FP_COLORMAP),
        (axes[1, 2], err_rate, "Local error rate", ERR_COLORMAP),
    ]
    for ax, grid, title, cmap in panels:
        if title == "Local error rate":
            im = ax.imshow(
                np.ma.masked_invalid(grid.T),
                origin="lower",
                aspect="auto",
                cmap=cmap,
                vmin=0,
                vmax=1,
                extent=[0, 1, 0, 1],
            )
            ax.set_xlabel("Normalized x")
            ax.set_ylabel("Normalized y")
            ax.set_title(title, fontsize=10)
        else:
            vmax = np.percentile(grid[grid > 0], 99) if (grid > 0).any() else 1.0
            im = _heatmap(ax, grid, title, cmap, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Spatial budding & errors (mov1–6 aggregate, per-movie normalized coords) — {model_name}",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    _save(fig, out_dir / "spatial_error_heatmaps.png")

    # --- FN / FP overlay on GT density ---
    fig2, ax2 = plt.subplots(figsize=(8, 7))
    base = grids["gt_all"]
    vmax = np.percentile(base[base > 0], 99) if (base > 0).any() else 1.0
    ax2.imshow(base.T, origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=vmax, extent=[0, 1, 0, 1], alpha=0.85)
    if not fn.empty:
        ax2.scatter(fn["x_norm"], fn["y_norm"], c="red", s=18, alpha=0.7, label=f"FN (n={len(fn)})", edgecolors="none")
    if not fp.empty:
        ax2.scatter(fp["x_norm"], fp["y_norm"], c="orange", s=18, alpha=0.7, label=f"FP (n={len(fp)})", edgecolors="none")
    ax2.set_xlabel("Normalized x (mov1–6)")
    ax2.set_ylabel("Normalized y")
    ax2.set_title("GT budding density with FN (red) and FP (orange) overlay")
    ax2.legend(loc="upper right", fontsize=9)
    fig2.suptitle(model_name, fontsize=11)
    fig2.tight_layout()
    _save(fig2, out_dir / "spatial_fn_fp_overlay.png")

    # --- Per-movie small multiples (GT + errors) ---
    movies = sorted(spatial["movie"].unique())
    n = len(movies)
    fig3, axes3 = plt.subplots(n, 3, figsize=(11, 2.4 * n), squeeze=False)
    for i, movie in enumerate(movies):
        sub = spatial.loc[spatial["movie"] == movie]
        for j, (mask, title, cmap) in enumerate(
            [
                (sub["source"] == "gt", "GT", GT_COLORMAP),
                (sub["error_type"] == "false_negative", "FN", FN_COLORMAP),
                (sub["error_type"] == "false_positive", "FP", FP_COLORMAP),
            ]
        ):
            ax = axes3[i, j]
            pts = sub.loc[mask]
            if pts.empty:
                ax.set_axis_off()
                continue
            h, _, _ = np.histogram2d(pts["x_norm"], pts["y_norm"], bins=30, range=[[0, 1], [0, 1]])
            ax.imshow(h.T, origin="lower", aspect="auto", cmap=cmap, extent=[0, 1, 0, 1])
            if j == 0:
                ax.set_ylabel(movie, fontsize=9)
            if i == 0:
                ax.set_title(title)
            if i == n - 1:
                ax.set_xlabel("x norm")
    fig3.suptitle(f"Per-movie spatial patterns (normalized) — {model_name}", fontsize=12)
    fig3.tight_layout()
    _save(fig3, out_dir / "spatial_per_movie.png")


def _show_norm_background(ax, background: np.ndarray, *, cmap: str = "gray") -> tuple[float, float]:
    """Display background grid with shape (y_bin, x_bin) on normalized [0,1] axes."""
    lo, hi = np.percentile(background, [2, 98])
    ax.imshow(
        background,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        vmin=lo,
        vmax=hi,
        extent=[0, 1, 0, 1],
    )
    return lo, hi


def _overlay_density_on_background(
    ax,
    background: np.ndarray,
    density: np.ndarray,
    *,
    title: str,
    cmap: str,
    vmax: float | None = None,
    xlabel: str = "Normalized x",
    ylabel: str = "Normalized y",
    show_xlabel: bool = True,
) -> None:
    _show_norm_background(ax, background)
    if (density > 0).any():
        vmax = vmax if vmax is not None else float(np.percentile(density[density > 0], 99))
        # histogram2d returns (x_bin, y_bin); transpose for imshow (row=y, col=x).
        ax.imshow(
            density.T,
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=0,
            vmax=max(vmax, 1.0),
            extent=[0, 1, 0, 1],
            alpha=0.55,
        )
    if show_xlabel:
        ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)


def plot_spatial_hotspots_on_temporal_background(
    *,
    spatial: pd.DataFrame,
    background: np.ndarray,
    model_name: str,
    out_dir: Path,
    n_bins: int = 40,
) -> None:
    """Overlay budding / error density on 6-movie temporal-mean intensity aggregate."""
    from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.spatial_error_analysis import (
        spatial_density_grid,
    )

    out_dir = Path(out_dir)
    grids = {
        "gt_all": spatial_density_grid(spatial, mask=spatial["source"] == "gt", n_bins=n_bins),
        "false_negative": spatial_density_grid(spatial, mask=spatial["error_type"] == "false_negative", n_bins=n_bins),
        "false_positive": spatial_density_grid(spatial, mask=spatial["error_type"] == "false_positive", n_bins=n_bins),
        "all_errors": spatial_density_grid(
            spatial, mask=spatial["error_type"].isin(("false_negative", "false_positive")), n_bins=n_bins
        ),
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    panels = [
        (axes[0, 0], grids["gt_all"], "GT budding hotspots", GT_COLORMAP),
        (axes[0, 1], grids["false_negative"], "False negatives", FN_COLORMAP),
        (axes[1, 0], grids["false_positive"], "False positives", FP_COLORMAP),
        (axes[1, 1], grids["all_errors"], "All errors (FN+FP)", ERR_COLORMAP),
    ]
    for ax, grid, title, cmap in panels:
        _overlay_density_on_background(ax, background, grid, title=title, cmap=cmap)

    fig.suptitle(
        "Spatial hotspots on 6-movie temporal-mean intensity (per-movie norm, then averaged)\n"
        f"{model_name}",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    _save(fig, out_dir / "spatial_hotspots_on_temporal_background.png")

    fn = spatial.loc[spatial["error_type"] == "false_negative"]
    fp = spatial.loc[spatial["error_type"] == "false_positive"]
    fig2, ax2 = plt.subplots(figsize=(8, 7))
    _show_norm_background(ax2, background)
    gt_grid = grids["gt_all"]
    if (gt_grid > 0).any():
        vmax = float(np.percentile(gt_grid[gt_grid > 0], 99))
        ax2.imshow(
            gt_grid.T,
            origin="lower",
            aspect="auto",
            cmap=GT_COLORMAP,
            vmin=0,
            vmax=max(vmax, 1.0),
            extent=[0, 1, 0, 1],
            alpha=0.45,
        )
    if not fn.empty:
        ax2.scatter(fn["x_norm"], fn["y_norm"], c="red", s=20, alpha=0.75, label=f"FN (n={len(fn)})", edgecolors="none")
    if not fp.empty:
        ax2.scatter(fp["x_norm"], fp["y_norm"], c="cyan", s=20, alpha=0.75, label=f"FP (n={len(fp)})", edgecolors="none")
    ax2.set_xlabel("Normalized x (mov1–6)")
    ax2.set_ylabel("Normalized y")
    ax2.set_title("GT density + FN/FP on temporal-mean background")
    ax2.legend(loc="upper right", fontsize=9)
    fig2.suptitle(model_name, fontsize=11)
    fig2.tight_layout()
    _save(fig2, out_dir / "spatial_fn_fp_on_temporal_background.png")


def plot_spatial_hotspots_per_movie_on_temporal_background(
    *,
    spatial: pd.DataFrame,
    backgrounds: dict[str, np.ndarray],
    model_name: str,
    out_dir: Path,
    n_bins: int = 40,
) -> None:
    """Per-movie GT / FN / FP / error hotspots on each movie's temporal-mean background."""
    from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.spatial_error_analysis import (
        spatial_density_grid,
    )

    out_dir = Path(out_dir)
    movies = [m for m in sorted(spatial["movie"].unique()) if m in backgrounds]
    if not movies:
        return

    n = len(movies)
    fig, axes = plt.subplots(n, 4, figsize=(14, 2.8 * n), squeeze=False)
    panel_specs = [
        (lambda s: s["source"] == "gt", "GT budding", GT_COLORMAP),
        (lambda s: s["error_type"] == "false_negative", "False negatives", FN_COLORMAP),
        (lambda s: s["error_type"] == "false_positive", "False positives", FP_COLORMAP),
        (
            lambda s: s["error_type"].isin(("false_negative", "false_positive")),
            "All errors",
            ERR_COLORMAP,
        ),
    ]

    for i, movie in enumerate(movies):
        sub = spatial.loc[spatial["movie"] == movie]
        bg = backgrounds[movie]
        for j, (mask_fn, title, cmap) in enumerate(panel_specs):
            ax = axes[i, j]
            density_mask = mask_fn(sub)
            grid = spatial_density_grid(sub, mask=density_mask, n_bins=n_bins) if not sub.empty else np.zeros((n_bins, n_bins))
            _overlay_density_on_background(
                ax,
                bg,
                grid,
                title=title if i == 0 else "",
                cmap=cmap,
                ylabel=movie if j == 0 else "",
                show_xlabel=i == n - 1,
            )

    fig.suptitle(
        f"Per-movie spatial hotspots on temporal-mean intensity — {model_name}",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    _save(fig, out_dir / "spatial_per_movie_on_temporal_background.png")

    fig2, axes2 = plt.subplots(n, 1, figsize=(8, 2.8 * n), squeeze=False)
    for i, movie in enumerate(movies):
        ax = axes2[i, 0]
        sub = spatial.loc[spatial["movie"] == movie]
        fn = sub.loc[sub["error_type"] == "false_negative"]
        fp = sub.loc[sub["error_type"] == "false_positive"]
        bg = backgrounds[movie]
        _show_norm_background(ax, bg)
        gt_grid = spatial_density_grid(sub, mask=sub["source"] == "gt", n_bins=n_bins)
        if (gt_grid > 0).any():
            vmax = float(np.percentile(gt_grid[gt_grid > 0], 99))
            ax.imshow(
                gt_grid.T,
                origin="lower",
                aspect="auto",
                cmap=GT_COLORMAP,
                vmin=0,
                vmax=max(vmax, 1.0),
                extent=[0, 1, 0, 1],
                alpha=0.45,
            )
        if not fn.empty:
            ax.scatter(fn["x_norm"], fn["y_norm"], c="red", s=16, alpha=0.75, label=f"FN (n={len(fn)})", edgecolors="none")
        if not fp.empty:
            ax.scatter(fp["x_norm"], fp["y_norm"], c="cyan", s=16, alpha=0.75, label=f"FP (n={len(fp)})", edgecolors="none")
        ax.set_ylabel(movie, fontsize=9)
        ax.set_title("GT density + FN/FP" if i == 0 else "", fontsize=10)
        if i == n - 1:
            ax.set_xlabel("Normalized x")
        if not fn.empty or not fp.empty:
            ax.legend(loc="upper right", fontsize=8)

    fig2.suptitle(f"Per-movie GT + errors on temporal-mean background — {model_name}", fontsize=12)
    fig2.tight_layout()
    _save(fig2, out_dir / "spatial_fn_fp_per_movie_on_temporal_background.png")
