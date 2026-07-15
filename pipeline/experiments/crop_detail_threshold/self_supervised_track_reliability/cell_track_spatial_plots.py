"""Plots for temporally collapsed cell-track spatial maps."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _show_background(ax, background: np.ndarray | None) -> None:
    if background is None:
        ax.set_facecolor("black")
        return
    lo, hi = np.percentile(background, [2, 98])
    ax.imshow(background, origin="upper", cmap="gray", vmin=lo, vmax=hi)


def _overlay_grid(
    ax,
    background: np.ndarray | None,
    grid: np.ndarray,
    *,
    title: str,
    cmap: str,
    vmax: float | None = None,
    alpha: float = 0.55,
) -> None:
    _show_background(ax, background)
    if grid.dtype == bool:
        masked = np.ma.masked_where(~grid, grid.astype(float))
        ax.imshow(masked, origin="upper", cmap=cmap, alpha=alpha, vmin=0, vmax=1)
    elif (grid > 0).any():
        vmax = vmax if vmax is not None else float(np.percentile(grid[grid > 0], 99))
        masked = np.ma.masked_where(grid <= 0, grid)
        ax.imshow(masked, origin="upper", cmap=cmap, alpha=alpha, vmin=0, vmax=max(vmax, 1.0))
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_cell_track_spatial_per_movie(
    *,
    grids_by_movie: dict[str, dict[str, np.ndarray]],
    backgrounds: dict[str, np.ndarray],
    model_name: str,
    out_dir: Path,
) -> None:
    """Per-movie panels: occupancy and unique-track counts on temporal-mean background."""
    out_dir = Path(out_dir)
    movies = sorted(grids_by_movie.keys())
    if not movies:
        return

    n = len(movies)
    fig, axes = plt.subplots(n, 3, figsize=(14, 3.2 * n), squeeze=False)
    for i, movie in enumerate(movies):
        grids = grids_by_movie[movie]
        bg = backgrounds.get(movie)
        occ = grids["occupancy_count"]
        uniq = grids["unique_track_count"]
        union = grids["footprint_union"]

        _overlay_grid(
            axes[i, 0],
            bg,
            union.astype(float),
            title="Track footprint union" if i == 0 else "",
            cmap="Greens",
            alpha=0.45,
        )
        _overlay_grid(
            axes[i, 1],
            bg,
            occ,
            title="Detection-frame occupancy" if i == 0 else "",
            cmap="YlOrRd",
        )
        _overlay_grid(
            axes[i, 2],
            bg,
            uniq,
            title="Unique tracks per pixel" if i == 0 else "",
            cmap="plasma",
        )
        axes[i, 0].set_ylabel(movie, fontsize=9)

    fig.suptitle(
        "Per-movie cell-track spatial maps (temporal collapse, native mask shapes)\n"
        f"{model_name}",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    _save(fig, out_dir / "cell_track_spatial_per_movie.png")

    for movie in movies:
        grids = grids_by_movie[movie]
        bg = backgrounds.get(movie)
        fig_m, axes_m = plt.subplots(1, 3, figsize=(14, 4.5))
        _overlay_grid(axes_m[0], bg, grids["footprint_union"].astype(float), title="Footprint union", cmap="Greens", alpha=0.45)
        _overlay_grid(axes_m[1], bg, grids["occupancy_count"], title="Detection-frame occupancy", cmap="YlOrRd")
        _overlay_grid(axes_m[2], bg, grids["unique_track_count"], title="Unique tracks / pixel", cmap="plasma")
        fig_m.suptitle(f"{movie} — cell-track spatial map — {model_name}", fontsize=11)
        fig_m.tight_layout()
        _save(fig_m, out_dir / f"cell_track_spatial_{movie}.png")
