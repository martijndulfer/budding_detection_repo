"""Per-movie spatial maps of tracked cells (temporal collapse of mask footprints)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from pipeline.lineages.data import crop_to_bool_mask, normalize_detection_key
from pipeline.paths import expand_path


def load_full_cell_regions(inference_root: Path) -> pd.DataFrame:
    """Load staged cell regions with geometry columns needed for mask placement."""
    path = Path(inference_root) / "_staging" / "cell_regions_all.csv"
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(path, low_memory=False)
    need = {"movie", "frame", "cell_id", "detection_id", "y0", "y1", "x0", "x1", "label"}
    if not need.issubset(df.columns):
        return pd.DataFrame()
    out = df.copy()
    out["movie"] = out["movie"].astype(str)
    out["frame"] = pd.to_numeric(out["frame"], errors="coerce").astype(int)
    out["cell_id"] = pd.to_numeric(out["cell_id"], errors="coerce").astype(int)
    out["mask_key"] = out["detection_id"].map(normalize_detection_key)
    return out


def resolve_movie_mask_npz_paths(
    movies: list[str],
    *,
    movie_mask_paths: Mapping[str, str | Path] | None = None,
    crop_run_root: Path | None = None,
    approach: str = "crop_otsu",
) -> dict[str, Path]:
    """Resolve per-movie ``cell_detection_masks.npz`` paths."""
    out: dict[str, Path] = {}
    for movie in movies:
        if movie_mask_paths and movie in movie_mask_paths:
            path = expand_path(movie_mask_paths[movie])
            if path is None or not path.is_file():
                raise FileNotFoundError(f"Missing cell masks for {movie}: {path}")
            out[movie] = path
            continue
        if crop_run_root is None:
            raise ValueError(
                f"No mask path for {movie}; pass movie_mask_paths or crop_run_root + approach"
            )
        path = expand_path(crop_run_root) / approach / f"eval_{movie}" / "segmentation" / "cell_detection_masks.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing cell masks for {movie}: {path}")
        out[movie] = path
    return out


def _infer_canvas_shape(regions: pd.DataFrame, *, fallback: tuple[int, int] = (512, 512)) -> tuple[int, int]:
    if regions.empty:
        return fallback
    h = int(max(regions["y1"].max(), regions["y0"].max() + 1))
    w = int(max(regions["x1"].max(), regions["x0"].max() + 1))
    return max(h, 1), max(w, 1)


def _crop_mask_for_row(
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    label: int,
    mask_key: str,
    masks: Mapping[str, np.ndarray],
) -> tuple[np.ndarray | None, int, int]:
    if mask_key not in masks:
        return None, y1, x1
    crop_mask = crop_to_bool_mask(masks[mask_key], label=label)
    if crop_mask.sum() == 0:
        return None, y1, x1

    h = y1 - y0
    w = x1 - x0
    if crop_mask.shape != (h, w):
        if crop_mask.shape == (h + 1, w + 1):
            y1 = y0 + crop_mask.shape[0]
            x1 = x0 + crop_mask.shape[1]
        else:
            return None, y1, x1
    return crop_mask.astype(bool), y1, x1


def _place_mask_on_canvas(
    canvas: np.ndarray,
    crop_mask: np.ndarray,
    y0: int,
    x0: int,
    *,
    mode: str,
) -> None:
    y1 = min(y0 + crop_mask.shape[0], canvas.shape[0])
    x1 = min(x0 + crop_mask.shape[1], canvas.shape[1])
    patch = crop_mask[: y1 - y0, : x1 - x0]
    if not patch.any():
        return
    region = canvas[y0:y1, x0:x1]
    if mode == "count":
        region[patch] = region[patch] + 1
    elif mode == "or":
        region[patch] = True
    else:
        raise ValueError(f"Unknown placement mode: {mode}")


def _load_masks_silent(npz_path: Path) -> dict[str, np.ndarray]:
    data = np.load(npz_path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def build_movie_track_grids(
    regions: pd.DataFrame,
    masks: Mapping[str, np.ndarray],
    *,
    shape: tuple[int, int] | None = None,
) -> dict[str, np.ndarray]:
    """
    Temporally collapse all cell-track detections for one movie onto native pixel grids.

    Returns
    -------
    occupancy_count
        Per-pixel count of detection-frames covering the pixel (preserves mask shape/size).
    unique_track_count
        Per-pixel count of distinct ``cell_id`` footprints covering the pixel.
    footprint_union
        Binary union of all collapsed track footprints.
    per_track_footprint
        ``cell_id -> (H, W)`` boolean footprint per track.
    """
    if regions.empty:
        h, w = shape or (512, 512)
        empty = np.zeros((h, w), dtype=np.uint16)
        return {
            "occupancy_count": empty.copy(),
            "unique_track_count": empty.copy(),
            "footprint_union": np.zeros((h, w), dtype=bool),
            "per_track_footprint": {},
        }

    h, w = shape or _infer_canvas_shape(regions)
    occupancy = np.zeros((h, w), dtype=np.uint32)
    per_track: dict[int, np.ndarray] = {}

    for row in regions.itertuples(index=False):
        y0, y1, x0, x1 = int(row.y0), int(row.y1), int(row.x0), int(row.x1)
        crop_mask, y1, x1 = _crop_mask_for_row(
            y0, y1, x0, x1, int(row.label), str(row.mask_key), masks
        )
        if crop_mask is None:
            continue
        _place_mask_on_canvas(occupancy, crop_mask, y0, x0, mode="count")

        cell_id = int(row.cell_id)
        if cell_id not in per_track:
            per_track[cell_id] = np.zeros((h, w), dtype=bool)
        _place_mask_on_canvas(per_track[cell_id], crop_mask, y0, x0, mode="or")

    unique_track_count = np.zeros((h, w), dtype=np.uint16)
    for foot in per_track.values():
        unique_track_count[foot] += 1

    return {
        "occupancy_count": occupancy.astype(np.uint16),
        "unique_track_count": unique_track_count,
        "footprint_union": unique_track_count > 0,
        "per_track_footprint": per_track,
    }


def summarize_movie_track_grids(
    movie: str,
    regions: pd.DataFrame,
    grids: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Per-movie summary stats for collapsed track grids."""
    h, w = grids["occupancy_count"].shape
    union = grids["footprint_union"]
    return {
        "movie": movie,
        "n_detections": int(len(regions)),
        "n_tracks": int(regions["cell_id"].nunique()) if not regions.empty else 0,
        "canvas_height": h,
        "canvas_width": w,
        "footprint_pixels": int(union.sum()),
        "footprint_fraction": float(union.mean()),
        "max_occupancy": int(grids["occupancy_count"].max()),
        "max_unique_tracks": int(grids["unique_track_count"].max()),
        "mean_occupancy_on_footprint": float(
            grids["occupancy_count"][union].mean()
        )
        if union.any()
        else 0.0,
    }


def run_cell_track_spatial_analysis(
    *,
    inference_root: Path,
    out_dir: Path,
    model_name: str = "",
    crop_run_root: Path | None = None,
    approach: str = "crop_otsu",
    movie_mask_paths: Mapping[str, str | Path] | None = None,
    movie_tif_paths: Mapping[str, str | Path] | None = None,
    yeast_data_dir: Path | None = None,
) -> dict[str, Any]:
    from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.cell_track_spatial_plots import (
        plot_cell_track_spatial_per_movie,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    regions = load_full_cell_regions(inference_root)
    if regions.empty:
        return {"cell_track_spatial": 0}

    movies = sorted(regions["movie"].unique())
    mask_paths = resolve_movie_mask_npz_paths(
        movies,
        movie_mask_paths=movie_mask_paths,
        crop_run_root=crop_run_root,
        approach=approach,
    )

    grids_by_movie: dict[str, dict[str, np.ndarray]] = {}
    summaries: list[dict[str, Any]] = []

    for movie in movies:
        sub = regions.loc[regions["movie"] == movie]
        masks = _load_masks_silent(mask_paths[movie])
        grids = build_movie_track_grids(sub, masks)
        grids_by_movie[movie] = grids
        summaries.append(summarize_movie_track_grids(movie, sub, grids))

        np.save(out_dir / f"{movie}_occupancy_count.npy", grids["occupancy_count"])
        np.save(out_dir / f"{movie}_unique_track_count.npy", grids["unique_track_count"])
        np.save(out_dir / f"{movie}_footprint_union.npy", grids["footprint_union"])

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_dir / "cell_track_spatial_summary.csv", index=False)

    backgrounds: dict[str, np.ndarray] = {}
    try:
        from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.spatial_intensity_background import (
            load_temporal_mean_image,
            resolve_movie_edge_tifs,
        )

        tif_paths = resolve_movie_edge_tifs(
            movies,
            movie_tif_paths=movie_tif_paths,
            yeast_data_dir=yeast_data_dir,
        )
        for movie in movies:
            backgrounds[movie] = load_temporal_mean_image(tif_paths[movie])
    except (FileNotFoundError, ValueError, OSError):
        backgrounds = {}

    plot_cell_track_spatial_per_movie(
        grids_by_movie=grids_by_movie,
        backgrounds=backgrounds,
        model_name=model_name,
        out_dir=out_dir,
    )

    return {
        "cell_track_spatial_movies": movies,
        "cell_track_spatial_n_detections": int(len(regions)),
        "cell_track_spatial_n_tracks": int(regions.groupby("movie")["cell_id"].nunique().sum()),
        "cell_track_spatial_summaries": summaries,
    }
