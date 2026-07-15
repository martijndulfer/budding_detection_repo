"""Predict whether a new track continues a recently ended track (split-track repair)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.cell_track_spatial import (
    _crop_mask_for_row,
    _infer_canvas_shape,
    _load_masks_silent,
    build_movie_track_grids,
    load_full_cell_regions,
    resolve_movie_mask_npz_paths,
)

@dataclass
class SplitPredictionConfig:
    max_gap_frames: int = 5
    max_handoff_dist_px: float = 40.0
    area_continuation_lo: float = 0.45
    area_continuation_hi: float = 2.2
    weight_spatial: float = 0.25
    weight_footprint: float = 0.20
    weight_area: float = 0.20
    weight_shape: float = 0.20
    weight_flow: float = 0.15
    continuation_threshold: float = 0.55


def build_track_area_metadata(regions: pd.DataFrame) -> pd.DataFrame:
    """Per-track area lifecycle and endpoint detection ids."""
    rows: list[dict[str, Any]] = []
    for (movie, cell_id), g in regions.groupby(["movie", "cell_id"], sort=False):
        g = g.sort_values("frame")
        birth = g.iloc[0]
        death = g.iloc[-1]
        birth_area = float(birth["area"])
        death_area = float(death["area"])
        rows.append(
            {
                "movie": str(movie),
                "cell_id": int(cell_id),
                "first_frame": int(birth["frame"]),
                "last_frame": int(death["frame"]),
                "birth_area": birth_area,
                "death_area": death_area,
                "mean_area": float(g["area"].mean()),
                "max_area": float(g["area"].max()),
                "min_area": float(g["area"].min()),
                "area_growth_lifetime": float(death_area / max(birth_area, 1.0)),
                "birth_aspect": _bbox_aspect(birth),
                "death_aspect": _bbox_aspect(death),
                "birth_detection_id": str(birth["detection_id"]),
                "death_detection_id": str(death["detection_id"]),
                "birth_x": float(birth["x"]),
                "birth_y": float(birth["y"]),
                "death_x": float(death["x"]),
                "death_y": float(death["y"]),
                "birth_y0": int(birth["y0"]),
                "birth_y1": int(birth["y1"]),
                "birth_x0": int(birth["x0"]),
                "birth_x1": int(birth["x1"]),
                "death_y0": int(death["y0"]),
                "death_y1": int(death["y1"]),
                "death_x0": int(death["x0"]),
                "death_x1": int(death["x1"]),
                "birth_label": int(birth["label"]),
                "death_label": int(death["label"]),
                "birth_mask_key": str(birth["mask_key"]),
                "death_mask_key": str(death["mask_key"]),
            }
        )
    return pd.DataFrame(rows)


def _bbox_aspect(row: pd.Series) -> float:
    h = max(int(row["y1"]) - int(row["y0"]), 1)
    w = max(int(row["x1"]) - int(row["x0"]), 1)
    return float(max(h, w) / min(h, w))


def _distance_score(dist_px: float, max_dist: float) -> float:
    if dist_px > max_dist:
        return 0.0
    sigma = max(1e-6, max_dist / 2.0)
    return float(math.exp(-0.5 * (dist_px / sigma) ** 2))


def _area_continuation_score(ratio: float, cfg: SplitPredictionConfig) -> float:
    if ratio <= 0:
        return 0.0
    if cfg.area_continuation_lo <= ratio <= cfg.area_continuation_hi:
        return float(min(ratio, 1.0 / ratio))
    # gradual falloff outside band
    if ratio < cfg.area_continuation_lo:
        return float(max(0.0, ratio / cfg.area_continuation_lo))
    return float(max(0.0, cfg.area_continuation_hi / ratio))


def _resize_mask(mask: np.ndarray, size: int = 32) -> np.ndarray:
    """Resize boolean mask to fixed square via nearest-neighbor zoom."""
    if mask.size == 0:
        return np.zeros((size, size), dtype=bool)
    from scipy.ndimage import zoom

    h, w = mask.shape
    zy = size / max(h, 1)
    zx = size / max(w, 1)
    out = zoom(mask.astype(np.float32), (zy, zx), order=0) > 0.5
    if out.shape != (size, size):
        canvas = np.zeros((size, size), dtype=bool)
        canvas[: out.shape[0], : out.shape[1]] = out
        return canvas
    return out.astype(bool)


def mask_shape_dice(mask_a: np.ndarray, mask_b: np.ndarray, *, size: int = 32) -> float:
    """Dice similarity between size-normalized mask crops."""
    a = _resize_mask(mask_a.astype(bool), size=size)
    b = _resize_mask(mask_b.astype(bool), size=size)
    inter = int((a & b).sum())
    denom = int(a.sum() + b.sum())
    if denom == 0:
        return 0.0
    return float(2 * inter / denom)


def handoff_footprint_overlap(
    mask_a: np.ndarray,
    bbox_a: tuple[int, int, int, int],
    mask_b: np.ndarray,
    bbox_b: tuple[int, int, int, int],
    *,
    canvas_shape: tuple[int, int],
) -> float:
    """IoU of two masks placed at native bbox positions on a shared canvas."""
    h, w = canvas_shape
    canvas_a = np.zeros((h, w), dtype=bool)
    canvas_b = np.zeros((h, w), dtype=bool)
    y0, y1, x0, x1 = bbox_a
    y0b, y1b, x0b, x1b = bbox_b
    ph = min(mask_a.shape[0], y1 - y0, h - y0)
    pw = min(mask_a.shape[1], x1 - x0, w - x0)
    if ph > 0 and pw > 0:
        canvas_a[y0 : y0 + ph, x0 : x0 + pw] |= mask_a[:ph, :pw]
    phb = min(mask_b.shape[0], y1b - y0b, h - y0b)
    pwb = min(mask_b.shape[1], x1b - x0b, w - x0b)
    if phb > 0 and pwb > 0:
        canvas_b[y0b : y0b + phb, x0b : x0b + pwb] |= mask_b[:phb, :pwb]
    inter = int((canvas_a & canvas_b).sum())
    union = int((canvas_a | canvas_b).sum())
    return float(inter / union) if union else 0.0


def _endpoint_mask(
    row: pd.Series,
    masks: Mapping[str, np.ndarray],
    *,
    endpoint: str,
) -> np.ndarray | None:
    prefix = "birth" if endpoint == "birth" else "death"
    crop, _, _ = _crop_mask_for_row(
        int(row[f"{prefix}_y0"]),
        int(row[f"{prefix}_y1"]),
        int(row[f"{prefix}_x0"]),
        int(row[f"{prefix}_x1"]),
        int(row[f"{prefix}_label"]),
        str(row[f"{prefix}_mask_key"]),
        masks,
    )
    return crop


def build_split_candidate_pairs(
    track_area: pd.DataFrame,
    *,
    cfg: SplitPredictionConfig,
) -> pd.DataFrame:
    """Candidate predecessor→successor pairs with small temporal gap."""
    rows: list[dict[str, Any]] = []
    for movie, g in track_area.groupby("movie", sort=False):
        g = g.sort_values("first_frame").reset_index(drop=True)
        for i, a in g.iterrows():
            for j in range(i + 1, len(g)):
                b = g.iloc[j]
                gap = int(b["first_frame"]) - int(a["last_frame"])
                if gap < 0:
                    continue
                if gap > cfg.max_gap_frames:
                    break
                dist = float(
                    np.hypot(b["birth_x"] - a["death_x"], b["birth_y"] - a["death_y"])
                )
                if dist > cfg.max_handoff_dist_px:
                    continue
                rows.append(
                    {
                        "movie": movie,
                        "predecessor_cell_id": int(a["cell_id"]),
                        "successor_cell_id": int(b["cell_id"]),
                        "predecessor_last_frame": int(a["last_frame"]),
                        "successor_first_frame": int(b["first_frame"]),
                        "gap_frames": gap,
                        "handoff_dist_px": dist,
                        "predecessor_death_area": float(a["death_area"]),
                        "successor_birth_area": float(b["birth_area"]),
                        "predecessor_birth_area": float(a["birth_area"]),
                        "predecessor_area_growth": float(a["area_growth_lifetime"]),
                        "area_ratio_successor_to_predecessor_death": float(
                            b["birth_area"] / max(a["death_area"], 1.0)
                        ),
                        "area_ratio_successor_to_predecessor_birth": float(
                            b["birth_area"] / max(a["birth_area"], 1.0)
                        ),
                        "aspect_ratio_birth": float(b["birth_aspect"]),
                        "aspect_ratio_predecessor_death": float(a["death_aspect"]),
                    }
                )
    return pd.DataFrame(rows)


def score_split_candidates(
    candidates: pd.DataFrame,
    track_area: pd.DataFrame,
    regions: pd.DataFrame,
    grids_by_movie: dict[str, dict[str, Any]],
    masks_by_movie: dict[str, dict[str, np.ndarray]],
    *,
    cfg: SplitPredictionConfig | None = None,
) -> pd.DataFrame:
    """Score each candidate pair for split-track continuation."""
    cfg = cfg or SplitPredictionConfig()
    if candidates.empty:
        return pd.DataFrame()

    area_idx = track_area.set_index(["movie", "cell_id"])
    rows: list[dict[str, Any]] = []

    for movie, sub in candidates.groupby("movie", sort=False):
        masks = masks_by_movie[movie]
        footprints = grids_by_movie[movie]["per_track_footprint"]
        shape = grids_by_movie[movie]["occupancy_count"].shape
        movie_regions = regions.loc[regions["movie"] == movie]

        for row in sub.itertuples(index=False):
            pred_id = int(row.predecessor_cell_id)
            succ_id = int(row.successor_cell_id)
            try:
                pred_row = area_idx.loc[(movie, pred_id)]
                succ_row = area_idx.loc[(movie, succ_id)]
            except KeyError:
                continue

            if isinstance(pred_row, pd.DataFrame):
                pred_row = pred_row.iloc[0]
            if isinstance(succ_row, pd.DataFrame):
                succ_row = succ_row.iloc[0]

            pred_death_mask = _endpoint_mask(pred_row, masks, endpoint="death")
            succ_birth_mask = _endpoint_mask(succ_row, masks, endpoint="birth")

            spatial_s = _distance_score(float(row.handoff_dist_px), cfg.max_handoff_dist_px)
            area_ratio = float(row.area_ratio_successor_to_predecessor_death)
            area_s = _area_continuation_score(area_ratio, cfg)

            shape_s = 0.0
            footprint_s = 0.0
            if pred_death_mask is not None and succ_birth_mask is not None:
                shape_s = mask_shape_dice(pred_death_mask, succ_birth_mask)
                footprint_s = handoff_footprint_overlap(
                    pred_death_mask,
                    (
                        int(pred_row["death_y0"]),
                        int(pred_row["death_y1"]),
                        int(pred_row["death_x0"]),
                        int(pred_row["death_x1"]),
                    ),
                    succ_birth_mask,
                    (
                        int(succ_row["birth_y0"]),
                        int(succ_row["birth_y1"]),
                        int(succ_row["birth_x0"]),
                        int(succ_row["birth_x1"]),
                    ),
                    canvas_shape=shape,
                )

            # Flow continuation: extrapolate predecessor motion into successor birth.
            flow_s = 0.0
            pred_g = movie_regions.loc[movie_regions["cell_id"] == pred_id].sort_values("frame")
            if len(pred_g) >= 2:
                tail = pred_g.tail(2)
                vx = float(tail["x"].iloc[-1] - tail["x"].iloc[0])
                vy = float(tail["y"].iloc[-1] - tail["y"].iloc[0])
                gap = max(int(row.gap_frames), 1)
                pred_x = float(tail["x"].iloc[-1]) + vx * gap
                pred_y = float(tail["y"].iloc[-1]) + vy * gap
                err = float(
                    np.hypot(pred_x - float(succ_row["birth_x"]), pred_y - float(succ_row["birth_y"]))
                )
                flow_s = _distance_score(err, cfg.max_handoff_dist_px)

            pred_foot = footprints.get(pred_id)
            succ_foot = footprints.get(succ_id)
            footprint_jaccard = 0.0
            if pred_foot is not None and succ_foot is not None:
                inter = int((pred_foot & succ_foot).sum())
                union = int((pred_foot | succ_foot).sum())
                footprint_jaccard = float(inter / union) if union else 0.0

            per_frame_growth = float(pred_row["area_growth_lifetime"]) ** (
                1.0 / max(int(pred_row["last_frame"] - pred_row["first_frame"] + 1), 1)
            )
            expected_area = float(pred_row["death_area"]) * (per_frame_growth ** max(int(row.gap_frames), 0))
            growth_vs_expected = float(succ_row["birth_area"] / max(expected_area, 1.0))

            w_sum = (
                cfg.weight_spatial
                + cfg.weight_footprint
                + cfg.weight_area
                + cfg.weight_shape
                + cfg.weight_flow
            )
            continuation_prob = (
                cfg.weight_spatial * spatial_s
                + cfg.weight_footprint * max(footprint_s, footprint_jaccard)
                + cfg.weight_area * area_s
                + cfg.weight_shape * shape_s
                + cfg.weight_flow * flow_s
            ) / max(w_sum, 1e-6)

            classification = _classify_handoff(
                continuation_prob=continuation_prob,
                area_ratio=area_ratio,
                shape_dice=shape_s,
                gap_frames=int(row.gap_frames),
                cfg=cfg,
            )

            rows.append(
                {
                    "movie": movie,
                    "predecessor_cell_id": pred_id,
                    "successor_cell_id": succ_id,
                    "gap_frames": int(row.gap_frames),
                    "handoff_dist_px": float(row.handoff_dist_px),
                    "predecessor_death_area": float(row.predecessor_death_area),
                    "successor_birth_area": float(row.successor_birth_area),
                    "area_ratio_successor_to_predecessor_death": area_ratio,
                    "area_ratio_successor_to_predecessor_birth": float(
                        row.area_ratio_successor_to_predecessor_birth
                    ),
                    "predecessor_area_growth_lifetime": float(row.predecessor_area_growth),
                    "growth_vs_expected_at_handoff": growth_vs_expected,
                    "handoff_footprint_iou": footprint_s,
                    "lifetime_footprint_jaccard": footprint_jaccard,
                    "mask_shape_dice": shape_s,
                    "spatial_handoff_score": spatial_s,
                    "area_continuation_score": area_s,
                    "flow_continuation_score": flow_s,
                    "split_continuation_probability": float(continuation_prob),
                    "predicted_handoff_class": classification,
                    "likely_split_continuation": continuation_prob >= cfg.continuation_threshold,
                }
            )

    return pd.DataFrame(rows)


def _classify_handoff(
    *,
    continuation_prob: float,
    area_ratio: float,
    shape_dice: float,
    gap_frames: int,
    cfg: SplitPredictionConfig,
) -> str:
    if continuation_prob >= cfg.continuation_threshold and shape_dice >= 0.25:
        return "likely_same_cell_split"
    if area_ratio < 0.5 and shape_dice < 0.2:
        return "likely_daughter_or_new"
    if area_ratio > 1.8:
        return "likely_growth_or_merge_artifact"
    if gap_frames == 0 and continuation_prob >= 0.4:
        return "overlapping_identity_swap"
    if continuation_prob < 0.35:
        return "likely_independent_track"
    return "ambiguous_handoff"


def top_split_predictions_per_successor(
    scored: pd.DataFrame,
    *,
    min_probability: float = 0.35,
) -> pd.DataFrame:
    """Best predecessor candidate for each successor track."""
    if scored.empty:
        return pd.DataFrame()
    sub = scored.loc[scored["split_continuation_probability"] >= min_probability].copy()
    if sub.empty:
        return pd.DataFrame()
    idx = sub.groupby(["movie", "successor_cell_id"])["split_continuation_probability"].idxmax()
    return sub.loc[idx].sort_values(["movie", "successor_cell_id"]).reset_index(drop=True)


def run_track_split_prediction_analysis(
    *,
    inference_root: Path,
    out_dir: Path,
    model_name: str = "",
    crop_run_root: Path | None = None,
    approach: str = "crop_otsu",
    movie_mask_paths: Mapping[str, str | Path] | None = None,
    cfg: SplitPredictionConfig | None = None,
) -> dict[str, Any]:
    from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.track_split_prediction_plots import (
        plot_track_split_predictions,
    )

    cfg = cfg or SplitPredictionConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    regions = load_full_cell_regions(inference_root)
    if regions.empty:
        return {"track_split_prediction": 0}

    movies = sorted(regions["movie"].unique())
    mask_paths = resolve_movie_mask_npz_paths(
        movies,
        movie_mask_paths=movie_mask_paths,
        crop_run_root=crop_run_root,
        approach=approach,
    )

    grids_by_movie: dict[str, dict[str, Any]] = {}
    masks_by_movie: dict[str, dict[str, np.ndarray]] = {}
    for movie in movies:
        sub = regions.loc[regions["movie"] == movie]
        masks = _load_masks_silent(mask_paths[movie])
        masks_by_movie[movie] = masks
        grids_by_movie[movie] = build_movie_track_grids(sub, masks)

    track_area = build_track_area_metadata(regions)
    candidates = build_split_candidate_pairs(track_area, cfg=cfg)
    scored = score_split_candidates(
        candidates,
        track_area,
        regions,
        grids_by_movie,
        masks_by_movie,
        cfg=cfg,
    )
    top_preds = top_split_predictions_per_successor(scored)

    track_area.to_csv(out_dir / "track_area_metadata.csv", index=False)
    candidates.to_csv(out_dir / "track_split_candidates.csv", index=False)
    scored.to_csv(out_dir / "track_split_predictions.csv", index=False)
    top_preds.to_csv(out_dir / "track_split_top_predictions.csv", index=False)

    plot_track_split_predictions(
        scored=scored,
        top_preds=top_preds,
        track_area=track_area,
        regions=regions,
        masks_by_movie=masks_by_movie,
        model_name=model_name,
        out_dir=out_dir,
    )

    likely = scored.loc[scored["likely_split_continuation"]]
    return {
        "track_split_prediction_movies": movies,
        "n_split_candidates": int(len(candidates)),
        "n_scored_pairs": int(len(scored)),
        "n_likely_continuations": int(len(likely)),
        "mean_continuation_probability": float(scored["split_continuation_probability"].mean())
        if not scored.empty
        else np.nan,
        "mean_mask_shape_dice": float(scored["mask_shape_dice"].mean()) if not scored.empty else np.nan,
        "mean_area_ratio_at_handoff": float(scored["area_ratio_successor_to_predecessor_death"].mean())
        if not scored.empty
        else np.nan,
        "handoff_class_counts": scored["predicted_handoff_class"].value_counts().to_dict()
        if not scored.empty
        else {},
    }
