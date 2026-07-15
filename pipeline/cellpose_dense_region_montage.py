"""3-panel PNG: brightfield, edge_2, and Cellpose track overlays in a dense region."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from pipeline.config import load_pipeline_config
from pipeline.lineages.mother_assignment.features.interpretable_v2 import load_npz
from pipeline.paths import expand_path
from pipeline.visualize_budding_events_from_pipeline import _load_movie, _normalize_to_uint8
from pipeline.visualize_lineages import (
    apply_crop_overlay,
    build_crop_mask_cache,
    deterministic_color,
    normalize_detection_key,
)

logger = logging.getLogger(__name__)

CELL_ALPHA = 0.42
PANEL_TITLES = ("Brightfield", "Edge (seg. input)", "Cellpose tracks")


@dataclass(frozen=True)
class DenseCropPlan:
    movie: str
    frame: int
    center_x: float
    center_y: float
    crop_half: int
    n_cells_in_crop: int
    n_cells_in_frame: int


def _frame_to_index(frame: int, n_frames: int) -> int | None:
    frame = int(frame)
    if 0 <= frame < n_frames:
        return frame
    if 0 <= frame - 1 < n_frames:
        return frame - 1
    return None


def _normalize_gray(frame: np.ndarray) -> np.ndarray:
    gray = np.asarray(frame, dtype=np.float32)
    p1, p99 = np.percentile(gray, [1, 99]) if gray.size else (0.0, 1.0)
    denom = max(1e-9, float(p99 - p1))
    return np.clip((gray - p1) / denom, 0.0, 1.0)


def _extract_fixed_crop(gray: np.ndarray, cx: float, cy: float, crop_half: int) -> np.ndarray:
    h, w = gray.shape[:2]
    size = 2 * int(crop_half)
    y0 = int(round(cy)) - crop_half
    x0 = int(round(cx)) - crop_half
    out = np.zeros((size, size), dtype=gray.dtype)
    sy0 = max(0, y0)
    sx0 = max(0, x0)
    sy1 = min(h, y0 + size)
    sx1 = min(w, x0 + size)
    if sy1 <= sy0 or sx1 <= sx0:
        return out
    dy0 = sy0 - y0
    dx0 = sx0 - x0
    out[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = gray[sy0:sy1, sx0:sx1]
    return out


def select_dense_crop(
    cell_regions: pd.DataFrame,
    *,
    frame: int | None = None,
    crop_half: int = 90,
    min_cells: int = 8,
) -> DenseCropPlan:
    """Pick a frame and crop center with many tracked cells in view."""
    counts = cell_regions.groupby("frame").size()
    candidate_frames = (
        [int(frame)]
        if frame is not None
        else [int(f) for f in counts.sort_values(ascending=False).head(12).index]
    )

    best_plan: DenseCropPlan | None = None
    for cand_frame in candidate_frames:
        sub = cell_regions.loc[cell_regions["frame"].astype(int) == cand_frame]
        if sub.empty:
            continue
        xs = sub["x"].to_numpy(dtype=float)
        ys = sub["y"].to_numpy(dtype=float)
        for half in (70, 80, int(crop_half), 100):
            for x, y in zip(xs, ys):
                n = int(
                    ((xs >= x - half) & (xs <= x + half) & (ys >= y - half) & (ys <= y + half)).sum()
                )
                if n < min_cells:
                    continue
                plan = DenseCropPlan(
                    movie="",
                    frame=int(cand_frame),
                    center_x=float(x),
                    center_y=float(y),
                    crop_half=int(half),
                    n_cells_in_crop=n,
                    n_cells_in_frame=int(len(sub)),
                )
                if best_plan is None or plan.n_cells_in_crop > best_plan.n_cells_in_crop:
                    best_plan = plan

    if best_plan is not None:
        return best_plan

    # Fallback: densest frame, median center
    f = int(frame if frame is not None else counts.idxmax())
    sub = cell_regions.loc[cell_regions["frame"].astype(int) == f]
    return DenseCropPlan(
        movie="",
        frame=f,
        center_x=float(sub["x"].median()),
        center_y=float(sub["y"].median()),
        crop_half=int(crop_half),
        n_cells_in_crop=int(len(sub)),
        n_cells_in_frame=int(len(sub)),
    )


def _resolve_movies(
    *,
    movie: str,
    config_dir: Path,
    delta_pattern: str,
) -> tuple[Path, Path]:
    config = load_pipeline_config(config_dir / f"pipeline_config_{delta_pattern}_{movie}.yaml")
    bf = expand_path(config.input_data)
    edge = expand_path(config.input_data_segmentation or config.lineage.mother_image_movie)
    if bf is None or not Path(bf).is_file():
        raise FileNotFoundError(f"Brightfield movie not found: {config.input_data}")
    if edge is None or not Path(edge).is_file():
        raise FileNotFoundError(f"Edge movie not found for {movie}")
    return Path(bf), Path(edge)


def _render_cell_overlay_rgb(
    *,
    background_gray: np.ndarray,
    frame_regions: pd.DataFrame,
    mask_cache: dict,
    cell_colors: dict[int, tuple[int, int, int]],
) -> np.ndarray:
    rgb = np.stack([background_gray, background_gray, background_gray], axis=-1)
    rgb = (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)
    for _, row in frame_regions.iterrows():
        cid = int(row["cell_id"])
        key = (int(row["frame"]), row["mask_key"])
        info = mask_cache.get(key)
        if info is None:
            continue
        color = cell_colors.get(cid, deterministic_color(cid))
        apply_crop_overlay(rgb, info, color, alpha=CELL_ALPHA, outline_thickness=2)
    return rgb


def _extract_fixed_crop_rgb(rgb: np.ndarray, cx: float, cy: float, crop_half: int) -> np.ndarray:
    ch = [ _extract_fixed_crop(rgb[..., i], cx, cy, crop_half) for i in range(3) ]
    return np.stack(ch, axis=-1)


def render_cellpose_dense_region_montage(
    *,
    eval_dir: str | Path,
    output_path: str | Path,
    movie: str = "mov1",
    config_dir: str | Path = "configs",
    delta_pattern: str = "delta_1",
    frame: int | None = None,
    crop_half: int = 100,
    dpi: int = 220,
    title: str = "Cellpose segmentation (dense region)",
) -> dict[str, Any]:
    """Write 3-panel BF / edge / Cellpose-tracks PNG for a dense crop."""
    eval_dir = Path(eval_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cell_regions = pd.read_csv(eval_dir / "segmentation" / "regions.csv").copy()
    cell_regions["mask_key"] = cell_regions["detection_id"].map(normalize_detection_key)
    cell_masks = load_npz(eval_dir / "segmentation" / "cell_detection_masks.npz")
    mask_cache = build_crop_mask_cache(cell_regions, cell_masks)

    plan = select_dense_crop(cell_regions, frame=frame, crop_half=crop_half)
    plan = DenseCropPlan(
        movie=movie,
        frame=plan.frame,
        center_x=plan.center_x,
        center_y=plan.center_y,
        crop_half=plan.crop_half,
        n_cells_in_crop=plan.n_cells_in_crop,
        n_cells_in_frame=plan.n_cells_in_frame,
    )

    bf_path, edge_path = _resolve_movies(
        movie=movie,
        config_dir=Path(config_dir),
        delta_pattern=delta_pattern,
    )
    bf_stack = _load_movie(bf_path)
    edge_stack = _load_movie(edge_path)
    idx = _frame_to_index(plan.frame, bf_stack.shape[0])
    if idx is None:
        raise ValueError(f"Frame {plan.frame} out of range for {bf_path}")

    bf_norm = _normalize_gray(_normalize_to_uint8(bf_stack[idx]).astype(np.float32))
    edge_norm = _normalize_gray(_normalize_to_uint8(edge_stack[idx]).astype(np.float32))

    frame_regions = cell_regions.loc[cell_regions["frame"].astype(int) == plan.frame]
    in_crop = frame_regions.loc[
        (frame_regions["x"] >= plan.center_x - plan.crop_half)
        & (frame_regions["x"] <= plan.center_x + plan.crop_half)
        & (frame_regions["y"] >= plan.center_y - plan.crop_half)
        & (frame_regions["y"] <= plan.center_y + plan.crop_half)
    ]
    cell_ids = sorted(int(c) for c in in_crop["cell_id"].unique())
    cell_colors = {cid: deterministic_color(i) for i, cid in enumerate(cell_ids)}

    overlay_rgb = _render_cell_overlay_rgb(
        background_gray=edge_norm,
        frame_regions=frame_regions,
        mask_cache=mask_cache,
        cell_colors=cell_colors,
    )

    bf_crop = _extract_fixed_crop(bf_norm, plan.center_x, plan.center_y, plan.crop_half)
    edge_crop = _extract_fixed_crop(edge_norm, plan.center_x, plan.center_y, plan.crop_half)
    overlay_crop = _extract_fixed_crop_rgb(overlay_rgb, plan.center_x, plan.center_y, plan.crop_half)

    x0 = int(round(plan.center_x)) - plan.crop_half
    y0 = int(round(plan.center_y)) - plan.crop_half

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
    for ax, img, panel_title, cmap in zip(
        axes,
        (bf_crop, edge_crop, overlay_crop),
        PANEL_TITLES,
        ("gray", "gray", None),
    ):
        if cmap:
            ax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0)
        else:
            ax.imshow(np.clip(img.astype(np.float32) / 255.0, 0.0, 1.0))
        ax.set_title(panel_title, fontsize=12, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])

    # Cell ID labels on tracks panel only (sparse: skip if >14 cells)
    ax_tracks = axes[2]
    if len(cell_ids) <= 14:
        for _, row in in_crop.iterrows():
            lx = float(row["x"]) - x0
            ly = float(row["y"]) - y0
            cid = int(row["cell_id"])
            c = tuple(v / 255.0 for v in cell_colors[cid])
            ax_tracks.text(
                lx + 3,
                ly - 3,
                str(cid),
                color="white",
                fontsize=7,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.65, edgecolor="none"),
            )

    fig.suptitle(
        f"{title} — {movie} frame {plan.frame} ({plan.n_cells_in_crop} cells in crop)",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    meta = {
        "eval_dir": str(eval_dir.resolve()),
        "output_path": str(output_path.resolve()),
        "brightfield_movie": str(bf_path),
        "edge_movie": str(edge_path),
        "plan": {
            "movie": plan.movie,
            "frame": plan.frame,
            "center_x": plan.center_x,
            "center_y": plan.center_y,
            "crop_half": plan.crop_half,
            "n_cells_in_crop": plan.n_cells_in_crop,
            "n_cells_in_frame": plan.n_cells_in_frame,
            "cell_ids_in_crop": cell_ids,
        },
    }
    meta_path = output_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Wrote Cellpose dense-region montage: %s", output_path)
    return meta
