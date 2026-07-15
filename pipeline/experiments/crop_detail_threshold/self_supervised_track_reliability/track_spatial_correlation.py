"""Spatial correlation of cell tracks and fit to trajectories predicted from earlier tracks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.cell_track_spatial import (
    _infer_canvas_shape,
    _load_masks_silent,
    build_movie_track_grids,
    load_full_cell_regions,
    resolve_movie_mask_npz_paths,
)


def build_track_metadata(regions: pd.DataFrame) -> pd.DataFrame:
    """Per-track birth frame, lifespan, and centroid summaries."""
    if regions.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for (movie, cell_id), g in regions.groupby(["movie", "cell_id"], sort=False):
        g = g.sort_values("frame")
        first_f = int(g["frame"].iloc[0])
        last_f = int(g["frame"].iloc[-1])
        birth = g.iloc[0]
        rows.append(
            {
                "movie": str(movie),
                "cell_id": int(cell_id),
                "first_frame": first_f,
                "last_frame": last_f,
                "n_frames": int(g["frame"].nunique()),
                "birth_x": float(birth["x"]),
                "birth_y": float(birth["y"]),
                "mean_x": float(g["x"].mean()),
                "mean_y": float(g["y"].mean()),
            }
        )
    meta = pd.DataFrame(rows)
    movie_max = meta.groupby("movie")["last_frame"].transform("max").clip(lower=1)
    meta["rel_birth_frame"] = meta["first_frame"] / movie_max
    meta = meta.sort_values(["movie", "first_frame", "cell_id"]).reset_index(drop=True)
    return meta


def build_prior_occupancy_maps(
    footprints: Mapping[int, np.ndarray],
    track_meta: pd.DataFrame,
) -> dict[int, np.ndarray]:
    """
    For each track, cumulative occupancy from tracks that started earlier in the movie.

    Returns cell_id -> (H, W) uint32 prior occupancy grid.
    """
    prior: dict[int, np.ndarray] = {}
    if track_meta.empty:
        return prior

    h, w = next(iter(footprints.values())).shape
    cumulative = np.zeros((h, w), dtype=np.uint32)
    for row in track_meta.itertuples(index=False):
        cell_id = int(row.cell_id)
        prior[cell_id] = cumulative.copy()
        foot = footprints.get(cell_id)
        if foot is not None:
            cumulative[foot] += 1
    return prior


def _safe_normalize(grid: np.ndarray) -> np.ndarray:
    g = grid.astype(np.float64)
    mx = float(g.max())
    if mx <= 0:
        return g
    return g / mx


def score_track_prior_fit(
    footprint: np.ndarray,
    prior_map: np.ndarray,
    *,
    path_points: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Score how well a track aligns with spatial structure from earlier tracks.

    Metrics
    -------
    prior_overlap_fraction
        Share of track footprint pixels visited by any earlier track.
    prior_weighted_density
        Mean normalized prior occupancy on footprint pixels.
    birth_prior_density
        Prior occupancy at birth centroid (0 if no earlier tracks).
    path_prior_score
        Mean normalized prior along centroid path (NaN if no path).
    """
    foot = footprint.astype(bool)
    n_foot = int(foot.sum())
    if n_foot == 0:
        return {
            "prior_overlap_fraction": np.nan,
            "prior_weighted_density": np.nan,
            "birth_prior_density": np.nan,
            "path_prior_score": np.nan,
        }

    prior_pos = prior_map > 0
    norm_prior = _safe_normalize(prior_map)

    out = {
        "prior_overlap_fraction": float((foot & prior_pos).sum() / n_foot),
        "prior_weighted_density": float(norm_prior[foot].mean()) if prior_pos.any() else 0.0,
        "birth_prior_density": np.nan,
        "path_prior_score": np.nan,
    }

    if path_points is not None and len(path_points):
        h, w = prior_map.shape
        ys = np.clip(path_points[:, 1].astype(int), 0, h - 1)
        xs = np.clip(path_points[:, 0].astype(int), 0, w - 1)
        out["path_prior_score"] = float(norm_prior[ys, xs].mean())
        out["birth_prior_density"] = float(norm_prior[int(ys[0]), int(xs[0])])
    return out


def build_velocity_field(
    regions: pd.DataFrame,
    earlier_cell_ids: set[int],
    *,
    n_bins: int = 32,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Spatially binned mean (dx, dy) per frame from earlier tracks' centroid motion.

    Returns vx, vy (n_bins x n_bins), x_edges, y_edges.
    """
    h, w = shape
    x_edges = np.linspace(0, w, n_bins + 1)
    y_edges = np.linspace(0, h, n_bins + 1)
    vx = np.zeros((n_bins, n_bins), dtype=np.float64)
    vy = np.zeros((n_bins, n_bins), dtype=np.float64)
    counts = np.zeros((n_bins, n_bins), dtype=np.float64)

    sub = regions.loc[regions["cell_id"].isin(earlier_cell_ids)].sort_values(["cell_id", "frame"])
    for _, g in sub.groupby("cell_id", sort=False):
        g = g.sort_values("frame")
        if len(g) < 2:
            continue
        xs = g["x"].to_numpy(dtype=float)
        ys = g["y"].to_numpy(dtype=float)
        dx = np.diff(xs)
        dy = np.diff(ys)
        x_mid = xs[:-1]
        y_mid = ys[:-1]
        bx = np.clip(np.digitize(x_mid, x_edges) - 1, 0, n_bins - 1)
        by = np.clip(np.digitize(y_mid, y_edges) - 1, 0, n_bins - 1)
        for i in range(len(dx)):
            vx[by[i], bx[i]] += dx[i]
            vy[by[i], bx[i]] += dy[i]
            counts[by[i], bx[i]] += 1

    valid = counts > 0
    vx[valid] /= counts[valid]
    vy[valid] /= counts[valid]
    return vx, vy, x_edges, y_edges


def predict_centroid_path(
    start_xy: tuple[float, float],
    n_steps: int,
    vx: np.ndarray,
    vy: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
) -> np.ndarray:
    """Roll forward centroid positions using binned mean velocity field."""
    n_bins = vx.shape[0]
    path = np.zeros((n_steps, 2), dtype=np.float64)
    path[0] = start_xy
    for t in range(1, n_steps):
        x, y = path[t - 1]
        bx = int(np.clip(np.digitize(x, x_edges) - 1, 0, n_bins - 1))
        by = int(np.clip(np.digitize(y, y_edges) - 1, 0, n_bins - 1))
        path[t, 0] = x + vx[by, bx]
        path[t, 1] = y + vy[by, bx]
    return path


def score_predicted_trajectory(
    actual_path: np.ndarray,
    predicted_path: np.ndarray,
) -> dict[str, float]:
    """RMSE and Pearson correlation between actual and flow-predicted centroid paths."""
    n = min(len(actual_path), len(predicted_path))
    if n < 2:
        return {"trajectory_rmse": np.nan, "trajectory_r": np.nan, "trajectory_r2": np.nan}

    act = actual_path[:n].astype(np.float64)
    pred = predicted_path[:n].astype(np.float64)
    rmse = float(np.sqrt(np.mean((act - pred) ** 2)))
    r_vals = []
    for k in range(2):
        if np.std(act[:, k]) < 1e-9 or np.std(pred[:, k]) < 1e-9:
            r_vals.append(np.nan)
        else:
            r_vals.append(np.corrcoef(act[:, k], pred[:, k])[0, 1])
    r = float(np.nanmean(r_vals))
    return {"trajectory_rmse": rmse, "trajectory_r": r, "trajectory_r2": float(r**2) if np.isfinite(r) else np.nan}


def build_track_centroid_paths(regions: pd.DataFrame) -> dict[tuple[str, int], np.ndarray]:
    """(movie, cell_id) -> (T, 2) centroid path as [x, y]."""
    paths: dict[tuple[str, int], np.ndarray] = {}
    for (movie, cell_id), g in regions.groupby(["movie", "cell_id"], sort=False):
        g = g.sort_values("frame")
        paths[(str(movie), int(cell_id))] = np.column_stack([g["x"].to_numpy(), g["y"].to_numpy()])
    return paths


def build_prior_fit_table(
    regions: pd.DataFrame,
    grids_by_movie: dict[str, dict[str, Any]],
    track_meta: pd.DataFrame,
) -> pd.DataFrame:
    """Per-track scores for prior occupancy fit and flow-predicted trajectory."""
    paths = build_track_centroid_paths(regions)
    rows: list[dict[str, Any]] = []

    for movie, meta_m in track_meta.groupby("movie", sort=False):
        meta_m = meta_m.sort_values("first_frame")
        footprints = grids_by_movie[movie]["per_track_footprint"]
        prior_maps = build_prior_occupancy_maps(footprints, meta_m)
        shape = footprints[next(iter(footprints))].shape if footprints else (512, 512)
        earlier: set[int] = set()

        for row in meta_m.itertuples(index=False):
            cell_id = int(row.cell_id)
            foot = footprints.get(cell_id)
            if foot is None:
                continue
            path = paths.get((movie, cell_id))
            prior = prior_maps.get(cell_id, np.zeros(shape, dtype=np.uint32))
            scores = score_track_prior_fit(foot, prior, path_points=path)

            traj_scores = {"trajectory_rmse": np.nan, "trajectory_r": np.nan, "trajectory_r2": np.nan}
            if path is not None and len(path) >= 2 and earlier:
                vx, vy, xe, ye = build_velocity_field(regions.loc[regions["movie"] == movie], earlier, shape=shape)
                pred = predict_centroid_path((float(path[0, 0]), float(path[0, 1])), len(path), vx, vy, xe, ye)
                traj_scores = score_predicted_trajectory(path, pred)

            rows.append(
                {
                    "movie": movie,
                    "cell_id": cell_id,
                    "first_frame": int(row.first_frame),
                    "last_frame": int(row.last_frame),
                    "rel_birth_frame": float(row.rel_birth_frame),
                    "n_prior_tracks": len(earlier),
                    **scores,
                    **traj_scores,
                }
            )
            earlier.add(cell_id)

    return pd.DataFrame(rows)


def build_pairwise_spatial_correlation(
    track_meta: pd.DataFrame,
    grids_by_movie: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Pairwise footprint Jaccard and temporal lag between tracks in each movie."""
    rows: list[dict[str, Any]] = []
    for movie, meta_m in track_meta.groupby("movie", sort=False):
        footprints = grids_by_movie[movie]["per_track_footprint"]
        ids = [int(i) for i in meta_m["cell_id"] if int(i) in footprints]
        first_frame = dict(zip(meta_m["cell_id"].astype(int), meta_m["first_frame"].astype(int)))

        for i, ci in enumerate(ids):
            fi = footprints[ci]
            ai = int(fi.sum())
            if ai == 0:
                continue
            for cj in ids[i + 1 :]:
                fj = footprints[cj]
                aj = int(fj.sum())
                if aj == 0:
                    continue
                inter = int((fi & fj).sum())
                union = int((fi | fj).sum())
                jaccard = float(inter / union) if union else 0.0
                lag = int(first_frame[cj] - first_frame[ci])
                rows.append(
                    {
                        "movie": movie,
                        "cell_id_a": ci,
                        "cell_id_b": cj,
                        "first_frame_a": first_frame[ci],
                        "first_frame_b": first_frame[cj],
                        "temporal_lag_frames": lag,
                        "footprint_jaccard": jaccard,
                        "footprint_overlap_a": float(inter / ai),
                        "footprint_overlap_b": float(inter / aj),
                    }
                )
    return pd.DataFrame(rows)


def summarize_lag_correlation(pairs: pd.DataFrame, *, n_lag_bins: int = 10) -> pd.DataFrame:
    """Mean spatial Jaccard vs temporal lag bin."""
    if pairs.empty:
        return pd.DataFrame()
    lag_max = max(int(pairs["temporal_lag_frames"].max()), 1)
    bins = np.linspace(0, lag_max, n_lag_bins + 1)
    sub = pairs.copy()
    sub["lag_bin"] = pd.cut(sub["temporal_lag_frames"], bins=bins, include_lowest=True, labels=False)
    centers = (bins[:-1] + bins[1:]) / 2
    rows = []
    for b in range(n_lag_bins):
        g = sub.loc[sub["lag_bin"] == b]
        if g.empty:
            continue
        rows.append(
            {
                "lag_bin": b,
                "lag_center_frames": float(centers[b]),
                "n_pairs": int(len(g)),
                "mean_jaccard": float(g["footprint_jaccard"].mean()),
                "median_jaccard": float(g["footprint_jaccard"].median()),
            }
        )
    return pd.DataFrame(rows)


def permutation_null_prior_overlap(
    track_meta: pd.DataFrame,
    grids_by_movie: dict[str, dict[str, Any]],
    *,
    n_perm: int = 30,
    seed: int = 0,
) -> pd.DataFrame:
    """Null distribution: shuffle track birth order, recompute mean prior overlap."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for movie, meta_m in track_meta.groupby("movie", sort=False):
        footprints = grids_by_movie[movie]["per_track_footprint"]
        meta_m = meta_m.sort_values("first_frame").reset_index(drop=True)
        observed_prior = build_prior_occupancy_maps(footprints, meta_m)
        obs_scores = []
        for row in meta_m.itertuples(index=False):
            foot = footprints.get(int(row.cell_id))
            if foot is None:
                continue
            s = score_track_prior_fit(foot, observed_prior[int(row.cell_id)])
            if np.isfinite(s["prior_overlap_fraction"]):
                obs_scores.append(s["prior_overlap_fraction"])
        obs_mean = float(np.mean(obs_scores)) if obs_scores else np.nan

        null_means = []
        order = meta_m["cell_id"].to_numpy()
        for _ in range(n_perm):
            shuffled = meta_m.copy()
            shuffled["cell_id"] = rng.permutation(order)
            shuffled = shuffled.sort_values("first_frame").reset_index(drop=True)
            null_prior = build_prior_occupancy_maps(footprints, shuffled)
            perm_scores = []
            for row in shuffled.itertuples(index=False):
                foot = footprints.get(int(row.cell_id))
                if foot is None:
                    continue
                s = score_track_prior_fit(foot, null_prior[int(row.cell_id)])
                if np.isfinite(s["prior_overlap_fraction"]):
                    perm_scores.append(s["prior_overlap_fraction"])
            if perm_scores:
                null_means.append(float(np.mean(perm_scores)))

        rows.append(
            {
                "movie": movie,
                "observed_mean_prior_overlap": obs_mean,
                "null_mean_prior_overlap": float(np.mean(null_means)) if null_means else np.nan,
                "null_std_prior_overlap": float(np.std(null_means)) if null_means else np.nan,
                "z_score": float((obs_mean - np.mean(null_means)) / np.std(null_means))
                if null_means and np.std(null_means) > 0
                else np.nan,
                "n_perm": n_perm,
            }
        )
    return pd.DataFrame(rows)


def run_track_spatial_correlation_analysis(
    *,
    inference_root: Path,
    out_dir: Path,
    model_name: str = "",
    crop_run_root: Path | None = None,
    approach: str = "crop_otsu",
    movie_mask_paths: Mapping[str, str | Path] | None = None,
    movie_tif_paths: Mapping[str, str | Path] | None = None,
    yeast_data_dir: Path | None = None,
    n_perm: int = 30,
) -> dict[str, Any]:
    from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.track_spatial_correlation_plots import (
        plot_track_spatial_correlation,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    regions = load_full_cell_regions(inference_root)
    if regions.empty:
        return {"track_spatial_correlation": 0}

    movies = sorted(regions["movie"].unique())
    mask_paths = resolve_movie_mask_npz_paths(
        movies,
        movie_mask_paths=movie_mask_paths,
        crop_run_root=crop_run_root,
        approach=approach,
    )

    grids_by_movie: dict[str, dict[str, Any]] = {}
    for movie in movies:
        sub = regions.loc[regions["movie"] == movie]
        masks = _load_masks_silent(mask_paths[movie])
        grids_by_movie[movie] = build_movie_track_grids(sub, masks)

    track_meta = build_track_metadata(regions)
    prior_fit = build_prior_fit_table(regions, grids_by_movie, track_meta)
    pairs = build_pairwise_spatial_correlation(track_meta, grids_by_movie)
    lag_summary = summarize_lag_correlation(pairs)
    null_summary = permutation_null_prior_overlap(track_meta, grids_by_movie, n_perm=n_perm)

    track_meta.to_csv(out_dir / "track_metadata.csv", index=False)
    prior_fit.to_csv(out_dir / "track_prior_fit.csv", index=False)
    pairs.to_csv(out_dir / "track_pairwise_spatial_correlation.csv", index=False)
    lag_summary.to_csv(out_dir / "track_spatial_correlation_by_lag.csv", index=False)
    null_summary.to_csv(out_dir / "track_prior_overlap_null.csv", index=False)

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

    plot_track_spatial_correlation(
        prior_fit=prior_fit,
        pairs=pairs,
        lag_summary=lag_summary,
        null_summary=null_summary,
        grids_by_movie=grids_by_movie,
        track_meta=track_meta,
        regions=regions,
        backgrounds=backgrounds,
        model_name=model_name,
        out_dir=out_dir,
    )

    has_prior = prior_fit.loc[prior_fit["n_prior_tracks"] > 0]
    has_traj = prior_fit.dropna(subset=["trajectory_r"])
    return {
        "track_spatial_correlation_movies": movies,
        "n_tracks": int(len(track_meta)),
        "mean_prior_overlap_fraction": float(has_prior["prior_overlap_fraction"].mean())
        if not has_prior.empty
        else np.nan,
        "mean_path_prior_score": float(has_prior["path_prior_score"].mean())
        if not has_prior.empty
        else np.nan,
        "mean_trajectory_r": float(has_traj["trajectory_r"].mean()) if not has_traj.empty else np.nan,
        "mean_trajectory_rmse": float(has_traj["trajectory_rmse"].mean()) if not has_traj.empty else np.nan,
        "null_z_scores": null_summary.set_index("movie")["z_score"].to_dict() if not null_summary.empty else {},
    }
