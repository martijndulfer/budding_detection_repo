"""Temporal-mean microscopy background for spatial error overlays."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import zoom

from pipeline.paths import expand_path


def default_movie_edge_tif(movie: str, *, yeast_data_dir: Path | None = None) -> Path:
    base = expand_path(yeast_data_dir) if yeast_data_dir is not None else Path("/scratch/p324228/data/yeast")
    return base / f"{movie}_edge_2.tif"


def resolve_movie_edge_tifs(
    movies: list[str],
    *,
    movie_tif_paths: Mapping[str, str | Path] | None = None,
    yeast_data_dir: Path | None = None,
) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for movie in movies:
        if movie_tif_paths and movie in movie_tif_paths:
            path = expand_path(movie_tif_paths[movie])
        else:
            path = default_movie_edge_tif(movie, yeast_data_dir=yeast_data_dir)
        if path is None or not path.is_file():
            raise FileNotFoundError(f"Missing edge movie for {movie}: {path}")
        out[movie] = path
    return out


def load_temporal_mean_image(tif_path: str | Path, *, channel: int = 0) -> np.ndarray:
    stack = tifffile.imread(str(tif_path))
    if stack.ndim == 4:
        stack = stack[:, channel]
    elif stack.ndim != 3:
        raise ValueError(f"Expected (T, H, W) or (T, C, H, W) stack, got shape {stack.shape}")
    return stack.mean(axis=0).astype(np.float32)


def crop_to_norm_grid(
    image: np.ndarray,
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    n_bins: int,
) -> np.ndarray:
    """Crop pixel image to bud-region bounds and resample to n_bins x n_bins."""
    h, w = image.shape
    x0 = int(np.floor(max(0, x_min)))
    x1 = int(np.ceil(min(w - 1, x_max)))
    y0 = int(np.floor(max(0, y_min)))
    y1 = int(np.ceil(min(h - 1, y_max)))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((n_bins, n_bins), dtype=np.float32)
    crop = image[y0 : y1 + 1, x0 : x1 + 1]
    if crop.size == 0:
        return np.zeros((n_bins, n_bins), dtype=np.float32)
    zy = n_bins / crop.shape[0]
    zx = n_bins / crop.shape[1]
    # Return (y_bin, x_bin) to match imshow row=y, col=x with origin='lower'.
    return zoom(crop, (zy, zx), order=1).astype(np.float32)


def build_six_movie_temporal_aggregate(
    bounds: pd.DataFrame,
    *,
    movie_tif_paths: Mapping[str, str | Path] | None = None,
    yeast_data_dir: Path | None = None,
    n_bins: int = 40,
    channel: int = 0,
) -> tuple[np.ndarray, list[str]]:
    """Per-movie temporal mean → normalized grid → mean across movies."""
    movies = sorted(bounds["movie"].astype(str).unique())
    paths = resolve_movie_edge_tifs(movies, movie_tif_paths=movie_tif_paths, yeast_data_dir=yeast_data_dir)
    grids: list[np.ndarray] = []
    used: list[str] = []
    for movie in movies:
        row = bounds.loc[bounds["movie"].astype(str) == movie].iloc[0]
        tmean = load_temporal_mean_image(paths[movie], channel=channel)
        grid = crop_to_norm_grid(
            tmean,
            x_min=float(row["x_min"]),
            x_max=float(row["x_max"]),
            y_min=float(row["y_min"]),
            y_max=float(row["y_max"]),
            n_bins=n_bins,
        )
        grids.append(grid)
        used.append(movie)
    if not grids:
        return np.zeros((n_bins, n_bins), dtype=np.float32), []
    stack = np.stack(grids, axis=0)
    return stack.mean(axis=0).astype(np.float32), used


def build_movie_temporal_background(
    movie: str,
    bounds: pd.DataFrame,
    *,
    movie_tif_paths: Mapping[str, str | Path] | None = None,
    yeast_data_dir: Path | None = None,
    n_bins: int = 40,
    channel: int = 0,
) -> np.ndarray:
    """Single-movie temporal mean on normalized bud-region grid."""
    row = bounds.loc[bounds["movie"].astype(str) == movie].iloc[0]
    paths = resolve_movie_edge_tifs([movie], movie_tif_paths=movie_tif_paths, yeast_data_dir=yeast_data_dir)
    tmean = load_temporal_mean_image(paths[movie], channel=channel)
    return crop_to_norm_grid(
        tmean,
        x_min=float(row["x_min"]),
        x_max=float(row["x_max"]),
        y_min=float(row["y_min"]),
        y_max=float(row["y_max"]),
        n_bins=n_bins,
    )


def build_per_movie_temporal_backgrounds(
    bounds: pd.DataFrame,
    *,
    movie_tif_paths: Mapping[str, str | Path] | None = None,
    yeast_data_dir: Path | None = None,
    n_bins: int = 40,
    channel: int = 0,
) -> dict[str, np.ndarray]:
    movies = sorted(bounds["movie"].astype(str).unique())
    return {
        movie: build_movie_temporal_background(
            movie,
            bounds,
            movie_tif_paths=movie_tif_paths,
            yeast_data_dir=yeast_data_dir,
            n_bins=n_bins,
            channel=channel,
        )
        for movie in movies
    }
