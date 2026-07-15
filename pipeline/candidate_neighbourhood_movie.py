"""MP4 + PNG: edge movie crop following a cell, showing top-K mother candidates and bud."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline.lineages.mother_assignment.features.interpretable_v2 import load_npz
from pipeline.visualize_budding_events_from_pipeline import _load_movie, _normalize_to_uint8
from pipeline.visualize_lineages import (
    apply_crop_overlay,
    build_crop_mask_cache,
    deterministic_color,
    normalize_detection_key,
    to_rgb_frame,
)

logger = logging.getLogger(__name__)

BUD_COLOR = (255, 255, 255)
BUD_ALPHA = 0.55
CELL_ALPHA = 0.40


@dataclass(frozen=True)
class NeighbourhoodPlan:
    movie: str
    event_id: int
    follow_cell_id: int
    candidate_cell_ids: list[int]
    frame_lo: int
    frame_hi: int
    t_birth: int


def _frame_to_index(frame: int, n_frames: int) -> int | None:
    frame = int(frame)
    if 0 <= frame < n_frames:
        return frame
    if 0 <= frame - 1 < n_frames:
        return frame - 1
    return None


def _centroid_for_cell(cell_regions: pd.DataFrame, cell_id: int, frame: int) -> tuple[float, float] | None:
    rows = cell_regions.loc[
        (cell_regions["cell_id"].astype(int) == int(cell_id))
        & (cell_regions["frame"].astype(int) == int(frame))
    ]
    if rows.empty:
        return None
    row = rows.iloc[0]
    return float(row["x"]), float(row["y"])


def _cell_track_extent(
    cell_regions: pd.DataFrame,
    cell_id: int,
    *,
    clip_lo: int | None = None,
    clip_hi: int | None = None,
) -> tuple[int, int] | None:
    rows = cell_regions.loc[cell_regions["cell_id"].astype(int) == int(cell_id)]
    if rows.empty:
        return None
    lo = int(rows["frame"].min())
    hi = int(rows["frame"].max())
    if clip_lo is not None:
        lo = max(lo, int(clip_lo))
    if clip_hi is not None:
        hi = min(hi, int(clip_hi))
    if lo > hi:
        return None
    return lo, hi


def select_competitive_event(
    eval_dir: str | Path,
    *,
    top_candidates: int = 4,
    max_bud_distance_px: float = 30.0,
) -> int:
    """Pick an event whose top-K candidates are all present and clustered near the bud."""
    eval_dir = Path(eval_dir)
    candidates_csv = eval_dir / "lineages" / "interpretable_candidates.csv"
    if not candidates_csv.is_file():
        candidates_csv = eval_dir / "lineages" / "interpretable_candidates_unlabelled.csv"
    candidates = pd.read_csv(candidates_csv)
    budding = pd.read_csv(eval_dir / "annotations" / "budding_annotations.csv")
    bud_regions = pd.read_csv(eval_dir / "annotations" / "regions.csv")
    cell_regions = pd.read_csv(eval_dir / "segmentation" / "regions.csv")

    best_event: int | None = None
    best_score = -1.0
    for event_id, grp in candidates.groupby("event_id"):
        grp = grp.sort_values("candidate_generation_rank")
        if len(grp) < int(top_candidates):
            continue
        event_row = budding.loc[budding["event_id"].astype(int) == int(event_id)]
        if event_row.empty:
            continue
        t_birth = int(event_row.iloc[0]["min_frame"])
        bud_rows = bud_regions.loc[
            (bud_regions["event_id"].astype(int) == int(event_id))
            & (bud_regions["frame"].astype(int) == t_birth)
        ]
        if bud_rows.empty:
            continue
        bud_x = float(bud_rows.iloc[0]["x"])
        bud_y = float(bud_rows.iloc[0]["y"])

        dists: list[float] = []
        for _, row in grp.head(int(top_candidates)).iterrows():
            cid = int(row["candidate_cell_id"])
            cell_row = cell_regions.loc[
                (cell_regions["cell_id"].astype(int) == cid)
                & (cell_regions["frame"].astype(int) == t_birth)
            ]
            if cell_row.empty:
                dists = []
                break
            cx = float(cell_row.iloc[0]["x"])
            cy = float(cell_row.iloc[0]["y"])
            dists.append(float(np.hypot(cx - bud_x, cy - bud_y)))

        if len(dists) < int(top_candidates):
            continue
        if max(dists) > float(max_bud_distance_px):
            continue
        spread_std = float(np.std(dists))
        score = float(len(dists)) * 100.0 - float(max(dists)) * 2.0 - spread_std
        if score > best_score:
            best_score = score
            best_event = int(event_id)

    if best_event is None:
        raise ValueError(f"No competitive event found in {eval_dir}")
    return best_event


def plan_candidate_neighbourhood(
    *,
    eval_dir: Path,
    event_id: int,
    follow_cell_id: int | None = None,
    top_candidates: int = 4,
    pad_before: int = 8,
    pad_after: int = 12,
) -> NeighbourhoodPlan:
    eval_dir = Path(eval_dir)
    candidates_csv = eval_dir / "lineages" / "interpretable_candidates.csv"
    if not candidates_csv.is_file():
        candidates_csv = eval_dir / "lineages" / "interpretable_candidates_unlabelled.csv"
    predictions_csv = eval_dir / "lineages" / "mother_assignment_predictions.csv"
    budding_csv = eval_dir / "annotations" / "budding_annotations.csv"
    cell_regions_csv = eval_dir / "segmentation" / "regions.csv"

    candidates = pd.read_csv(candidates_csv)
    budding = pd.read_csv(budding_csv)
    cell_regions = pd.read_csv(cell_regions_csv)

    event_id = int(event_id)
    event_row = budding.loc[budding["event_id"].astype(int) == event_id]
    if event_row.empty:
        raise ValueError(f"event_id {event_id} not found in {budding_csv}")
    event_lo = int(event_row.iloc[0]["min_frame"])
    event_hi = int(event_row.iloc[0]["max_frame"])
    t_birth = event_lo

    event_cands = candidates.loc[candidates["event_id"].astype(int) == event_id].copy()
    if event_cands.empty:
        raise ValueError(f"No candidates for event_id {event_id}")
    rank_col = "candidate_generation_rank" if "candidate_generation_rank" in event_cands.columns else None
    if rank_col:
        event_cands = event_cands.sort_values(rank_col)
    candidate_ids = (
        event_cands["candidate_cell_id"].astype(int).drop_duplicates().head(int(top_candidates)).tolist()
    )
    if not candidate_ids:
        raise ValueError(f"No candidate_cell_id rows for event_id {event_id}")

    if follow_cell_id is None and predictions_csv.is_file():
        pred = pd.read_csv(predictions_csv)
        prow = pred.loc[pred["event_id"].astype(int) == event_id]
        if not prow.empty and pd.notna(prow.iloc[0].get("predicted_mother_cell_id")):
            follow_cell_id = int(prow.iloc[0]["predicted_mother_cell_id"])
    if follow_cell_id is None:
        follow_cell_id = int(candidate_ids[0])

    window_lo = event_lo - int(pad_before)
    window_hi = event_hi + int(pad_after)

    cand_starts: list[int] = [event_lo]
    cand_ends: list[int] = [event_hi]
    for cid in candidate_ids:
        ext = _cell_track_extent(cell_regions, cid, clip_lo=window_lo, clip_hi=window_hi)
        if ext is not None:
            cand_starts.append(ext[0])
            cand_ends.append(ext[1])

    frame_lo = min(cand_starts)
    frame_hi = max(cand_ends)

    movie = str(event_cands.iloc[0].get("movie", eval_dir.name.replace("eval_", "mov")))
    if not movie.startswith("mov"):
        movie = eval_dir.name.replace("eval_", "")

    return NeighbourhoodPlan(
        movie=movie,
        event_id=event_id,
        follow_cell_id=int(follow_cell_id),
        candidate_cell_ids=[int(c) for c in candidate_ids],
        frame_lo=int(frame_lo),
        frame_hi=int(frame_hi),
        t_birth=int(t_birth),
    )


def _color_map(cell_ids: list[int]) -> dict[int, tuple[int, int, int]]:
    ordered = sorted({int(c) for c in cell_ids})
    return {cid: deterministic_color(i) for i, cid in enumerate(ordered)}


def _compute_crop_half(
    *,
    bud_regions: pd.DataFrame,
    cell_regions: pd.DataFrame,
    bud_masks: dict[str, np.ndarray],
    cell_masks: dict[str, np.ndarray],
    plan: NeighbourhoodPlan,
    pad: int = 48,
) -> int:
    points: list[tuple[float, float]] = []
    bud_sub = bud_regions.loc[bud_regions["event_id"].astype(int) == plan.event_id]
    for _, row in bud_sub.iterrows():
        points.append((float(row["x"]), float(row["y"])))
    show_ids = set(plan.candidate_cell_ids) | {plan.follow_cell_id}
    cell_sub = cell_regions.loc[
        (cell_regions["cell_id"].astype(int).isin(show_ids))
        & (cell_regions["frame"].astype(int) >= plan.frame_lo)
        & (cell_regions["frame"].astype(int) <= plan.frame_hi)
    ]
    for _, row in cell_sub.iterrows():
        points.append((float(row["x"]), float(row["y"])))
    if not points:
        return 96
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    half = int(max(max(xs) - min(xs), max(ys) - min(ys)) / 2.0) + pad
    return max(72, min(half, 180))


def _extract_fixed_crop(rgb: np.ndarray, cx: float, cy: float, crop_half: int) -> np.ndarray:
    """Return a fixed (2*crop_half, 2*crop_half) crop centered on (cx, cy), edge-padded."""
    h, w = rgb.shape[:2]
    size = 2 * int(crop_half)
    y0 = int(round(cy)) - crop_half
    x0 = int(round(cx)) - crop_half
    y1 = y0 + size
    x1 = x0 + size
    out = np.zeros((size, size, 3), dtype=rgb.dtype)
    sy0 = max(0, y0)
    sx0 = max(0, x0)
    sy1 = min(h, y1)
    sx1 = min(w, x1)
    if sy1 <= sy0 or sx1 <= sx0:
        return out
    dy0 = sy0 - y0
    dx0 = sx0 - x0
    out[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = rgb[sy0:sy1, sx0:sx1]
    return out


def _render_rgb_frame(
    *,
    frame: int,
    movie_stack: np.ndarray,
    plan: NeighbourhoodPlan,
    bud_regions: pd.DataFrame,
    cell_regions: pd.DataFrame,
    bud_cache: dict,
    cell_cache: dict,
    colors: dict[int, tuple[int, int, int]],
    crop_half: int,
    follow_xy: tuple[float, float] | None,
) -> np.ndarray:
    idx = _frame_to_index(frame, movie_stack.shape[0])
    if idx is None:
        raise ValueError(f"Frame {frame} out of movie range")

    rgb = to_rgb_frame(_normalize_to_uint8(movie_stack[idx]))
    h, w = rgb.shape[:2]
    frame_val = int(frame)

    for cid in plan.candidate_cell_ids:
        row = cell_regions.loc[
            (cell_regions["cell_id"].astype(int) == int(cid))
            & (cell_regions["frame"].astype(int) == frame_val)
        ]
        if row.empty:
            continue
        det = row.iloc[0]
        key = (int(det["frame"]), det["mask_key"])
        info = cell_cache.get(key)
        if info is not None:
            apply_crop_overlay(rgb, info, colors[int(cid)], alpha=CELL_ALPHA, outline_thickness=2)

    if plan.follow_cell_id not in plan.candidate_cell_ids:
        row = cell_regions.loc[
            (cell_regions["cell_id"].astype(int) == plan.follow_cell_id)
            & (cell_regions["frame"].astype(int) == frame_val)
        ]
        if not row.empty:
            det = row.iloc[0]
            key = (int(det["frame"]), det["mask_key"])
            info = cell_cache.get(key)
            if info is not None:
                color = colors.get(plan.follow_cell_id, deterministic_color(0))
                apply_crop_overlay(rgb, info, color, alpha=CELL_ALPHA, outline_thickness=2)

    bud_rows = bud_regions.loc[
        (bud_regions["event_id"].astype(int) == plan.event_id)
        & (bud_regions["frame"].astype(int) == frame_val)
    ]
    for _, det in bud_rows.iterrows():
        key = (int(det["frame"]), det["mask_key"])
        info = bud_cache.get(key)
        if info is not None:
            apply_crop_overlay(rgb, info, BUD_COLOR, alpha=BUD_ALPHA, outline_thickness=2)

    if follow_xy is None:
        cy, cx = h / 2.0, w / 2.0
    else:
        cx, cy = follow_xy

    crop = _extract_fixed_crop(rgb, cx, cy, crop_half)
    x0 = int(round(cx)) - crop_half
    y0 = int(round(cy)) - crop_half

    fig_h = max(1, crop.shape[0]) / 100.0
    fig_w = max(1, crop.shape[1]) / 100.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=100)
    ax.imshow(crop)
    ax.set_xticks([])
    ax.set_yticks([])
    for cid in plan.candidate_cell_ids:
        pt = _centroid_for_cell(cell_regions, cid, frame_val)
        if pt is None:
            continue
        lx, ly = pt[0] - x0, pt[1] - y0
        if 0 <= lx < crop.shape[1] and 0 <= ly < crop.shape[0]:
            c = tuple(v / 255.0 for v in colors[int(cid)])
            ax.text(
                lx + 4,
                ly - 4,
                str(cid),
                color=c,
                fontsize=9,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.5, edgecolor="none"),
            )
    fig.tight_layout(pad=0)
    fig.canvas.draw()
    out = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return out


def _write_mp4(path: Path, frames: list[np.ndarray], fps: float) -> None:
    import imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(path), fps=fps, format="FFMPEG", codec="libx264", macro_block_size=1
    )
    try:
        for frame in frames:
            writer.append_data(frame.astype(np.uint8))
    finally:
        writer.close()


def render_candidate_neighbourhood_movie(
    *,
    eval_dir: str | Path,
    edge_movie_path: str | Path,
    output_mp4: str | Path,
    output_png: str | Path | None = None,
    event_id: int,
    follow_cell_id: int | None = None,
    top_candidates: int = 4,
    fps: float = 6.0,
    pad_before: int = 8,
    pad_after: int = 12,
    crop_pad: int = 48,
    png_frame: int | None = None,
) -> dict[str, Any]:
    """Render edge-movie MP4 (+ PNG) for one event's local candidate neighbourhood."""
    eval_dir = Path(eval_dir)
    edge_movie_path = Path(edge_movie_path)
    output_mp4 = Path(output_mp4)
    if output_png is None:
        output_png = output_mp4.with_suffix(".png")
    else:
        output_png = Path(output_png)

    plan = plan_candidate_neighbourhood(
        eval_dir=eval_dir,
        event_id=event_id,
        follow_cell_id=follow_cell_id,
        top_candidates=top_candidates,
        pad_before=pad_before,
        pad_after=pad_after,
    )

    bud_regions = pd.read_csv(eval_dir / "annotations" / "regions.csv")
    cell_regions = pd.read_csv(eval_dir / "segmentation" / "regions.csv")
    bud_regions = bud_regions.copy()
    cell_regions = cell_regions.copy()
    bud_regions["mask_key"] = bud_regions["detection_id"].map(normalize_detection_key)
    cell_regions["mask_key"] = cell_regions["detection_id"].map(normalize_detection_key)

    bud_masks = load_npz(eval_dir / "budding_regions" / "budding_regions_detection_masks.npz")
    cell_masks = load_npz(eval_dir / "segmentation" / "cell_detection_masks.npz")

    bud_sub = bud_regions.loc[bud_regions["event_id"].astype(int) == plan.event_id]
    show_ids = set(plan.candidate_cell_ids) | {plan.follow_cell_id}
    cell_sub = cell_regions.loc[cell_regions["cell_id"].astype(int).isin(show_ids)]
    bud_cache = build_crop_mask_cache(bud_sub, bud_masks)
    cell_cache = build_crop_mask_cache(cell_sub, cell_masks)

    all_colors = _color_map([*plan.candidate_cell_ids, plan.follow_cell_id])
    movie_stack = _load_movie(edge_movie_path)
    crop_half = _compute_crop_half(
        bud_regions=bud_regions,
        cell_regions=cell_regions,
        bud_masks=bud_masks,
        cell_masks=cell_masks,
        plan=plan,
        pad=crop_pad,
    )

    frames_out: list[np.ndarray] = []
    last_follow: tuple[float, float] | None = None
    for frame in range(plan.frame_lo, plan.frame_hi + 1):
        follow = _centroid_for_cell(cell_regions, plan.follow_cell_id, frame)
        if follow is not None:
            last_follow = follow
        frames_out.append(
            _render_rgb_frame(
                frame=frame,
                movie_stack=movie_stack,
                plan=plan,
                bud_regions=bud_regions,
                cell_regions=cell_regions,
                bud_cache=bud_cache,
                cell_cache=cell_cache,
                colors=all_colors,
                crop_half=crop_half,
                follow_xy=last_follow,
            )
        )

    _write_mp4(output_mp4, frames_out, fps=fps)
    png_idx = png_frame if png_frame is not None else plan.t_birth
    png_idx = max(plan.frame_lo, min(plan.frame_hi, int(png_idx)))
    png_frame_rgb = frames_out[png_idx - plan.frame_lo]
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(output_png, png_frame_rgb)

    meta = {
        "eval_dir": str(eval_dir.resolve()),
        "edge_movie_path": str(edge_movie_path.resolve()),
        "output_mp4": str(output_mp4.resolve()),
        "output_png": str(output_png.resolve()),
        "plan": {
            "movie": plan.movie,
            "event_id": plan.event_id,
            "follow_cell_id": plan.follow_cell_id,
            "candidate_cell_ids": plan.candidate_cell_ids,
            "frame_lo": plan.frame_lo,
            "frame_hi": plan.frame_hi,
            "t_birth": plan.t_birth,
            "cell_colors": {str(k): v for k, v in all_colors.items()},
            "bud_color": BUD_COLOR,
        },
        "n_frames": len(frames_out),
        "fps": float(fps),
    }
    meta_path = output_mp4.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info(
        "Wrote candidate neighbourhood movie: %s (%d frames, follow cell %d)",
        output_mp4,
        len(frames_out),
        plan.follow_cell_id,
    )
    return meta
