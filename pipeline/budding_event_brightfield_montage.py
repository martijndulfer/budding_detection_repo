"""Brightfield time-lapse montage for one budding event (pre-birth → early growth)."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from matplotlib.patches import FancyArrowPatch

logger = logging.getLogger(__name__)

BUD_COLOR = (255, 255, 255)
CELL_SEG_COLOR = (180, 180, 180)
MANUAL_MOTHER_COLOR = (46, 204, 113)
PREDICTED_MOTHER_COLOR = (38, 101, 255)

MONTAGE_VARIANTS: dict[str, dict[str, str]] = {
    "01_raw_brightfield": {"overlay": "none", "title_suffix": "raw brightfield"},
    "02_overlay_bud_masks": {"overlay": "buds", "title_suffix": "bud masks"},
    "03_overlay_cell_segmentation": {"overlay": "cells", "title_suffix": "cell segmentation"},
    "04_overlay_manual_mother_annotation": {"overlay": "manual_mother", "title_suffix": "manual mother (annotation)"},
    "05_overlay_pipeline_predicted_mother": {"overlay": "predicted_mother", "title_suffix": "pipeline predicted mother"},
}


@dataclass
class OverlayContext:
    bud_regions: pd.DataFrame
    cell_regions: pd.DataFrame
    bud_cache: dict[tuple[int, str], dict[str, Any]]
    cell_cache: dict[tuple[int, str], dict[str, Any]]
    predicted_mother_cell_id: int
    manual_mother_cell_id: int
    prediction_correct: bool


@dataclass(frozen=True)
class BuddingMontagePlan:
    movie: str
    event_id: int
    t_birth: int
    frames: tuple[int, ...]
    frame_labels: tuple[str, ...]
    bud_xy_by_frame: dict[int, tuple[float, float]]
    crop_half: int
    center_x: float
    center_y: float


def _normalize_detection_key(x: Any) -> str:
    s = str(x)
    return s if s.startswith("d") else f"d{s}"


def _load_npz_masks(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {k: np.asarray(data[k]) for k in data.files}


def _crop_to_bool_mask(arr: np.ndarray, label: int | None = None) -> np.ndarray:
    vals = np.unique(arr)
    if set(vals.tolist()).issubset({0, 1}):
        return arr.astype(bool)
    if label is None:
        return arr > 0
    return arr == int(label)


def _build_crop_mask_cache(df: pd.DataFrame, masks_raw: dict[str, np.ndarray]) -> dict[tuple[int, str], dict[str, Any]]:
    cache: dict[tuple[int, str], dict[str, Any]] = {}
    for _, row in df.iterrows():
        key = str(row["mask_key"])
        if key not in masks_raw:
            continue
        crop_mask = _crop_to_bool_mask(masks_raw[key], label=int(row["label"]))
        if crop_mask.sum() == 0:
            continue
        y0, y1, x0, x1 = map(int, [row["y0"], row["y1"], row["x0"], row["x1"]])
        cache[(int(row["frame"]), key)] = {
            "mask": crop_mask.astype(bool),
            "y0": y0,
            "y1": y1,
            "x0": x0,
            "x1": x1,
        }
    return cache


def _alpha_blend_mask_inplace(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
    if not mask.any():
        return
    color_arr = np.array(color, dtype=np.float32)
    region = rgb[mask].astype(np.float32)
    rgb[mask] = ((1.0 - alpha) * region + alpha * color_arr).clip(0, 255).astype(np.uint8)


def _draw_mask_outline_inplace(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], thickness: int = 1) -> None:
    if not mask.any():
        return
    from scipy.ndimage import binary_dilation

    dil = binary_dilation(mask, iterations=max(1, int(thickness)))
    edge = dil ^ mask
    rgb[edge] = np.array(color, dtype=np.uint8)


def _apply_crop_overlay(
    rgb: np.ndarray,
    crop_info: dict[str, Any],
    color: tuple[int, int, int],
    alpha: float,
    outline_thickness: int,
) -> None:
    y0, x0 = int(crop_info["y0"]), int(crop_info["x0"])
    crop_mask = crop_info["mask"]
    yy1 = min(y0 + crop_mask.shape[0], rgb.shape[0])
    xx1 = min(x0 + crop_mask.shape[1], rgb.shape[1])
    crop_h = yy1 - y0
    crop_w = xx1 - x0
    if crop_h <= 0 or crop_w <= 0:
        return
    patch = rgb[y0:yy1, x0:xx1]
    mask = crop_mask[:crop_h, :crop_w]
    _alpha_blend_mask_inplace(patch, mask, color, alpha=alpha)
    _draw_mask_outline_inplace(patch, mask, color, thickness=outline_thickness)


def _to_rgb_frame(frame: np.ndarray) -> np.ndarray:
    frame = np.asarray(frame)
    if frame.ndim == 2:
        f = frame.astype(np.float32)
        if f.max() <= 1.0 and f.min() >= 0.0:
            rgb = np.stack([f, f, f], axis=-1)
            return (255 * rgb).clip(0, 255).astype(np.uint8)
        if f.max() > f.min():
            f = (f - f.min()) / (f.max() - f.min())
        else:
            f = np.zeros_like(f)
        rgb = np.stack([f, f, f], axis=-1)
        return (255 * rgb).astype(np.uint8)
    if frame.ndim == 3 and frame.shape[-1] == 3:
        if frame.dtype == np.uint8:
            return frame
        f = frame.astype(np.float32)
        if f.max() > f.min():
            f = (f - f.min()) / (f.max() - f.min())
        return (255 * f).astype(np.uint8)
    raise ValueError(f"Unsupported frame shape {frame.shape}")


def _extract_fixed_crop_rgb(rgb: np.ndarray, cx: float, cy: float, crop_half: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    size = 2 * int(crop_half)
    y0 = int(round(cy)) - crop_half
    x0 = int(round(cx)) - crop_half
    out = np.zeros((size, size, 3), dtype=rgb.dtype)
    sy0 = max(0, y0)
    sx0 = max(0, x0)
    sy1 = min(h, y0 + size)
    sx1 = min(w, x0 + size)
    if sy1 <= sy0 or sx1 <= sx0:
        return out
    dy0 = sy0 - y0
    dx0 = sx0 - x0
    out[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = rgb[sy0:sy1, sx0:sx1]
    return out


def _resolve_mother_ids(eval_dir: Path, event_id: int) -> tuple[int, int, bool]:
    pred = pd.read_csv(eval_dir / "lineages" / "mother_assignment_predictions.csv")
    pred_row = pred.loc[pred["event_id"].astype(int) == int(event_id)]
    if pred_row.empty or pd.isna(pred_row.iloc[0].get("predicted_mother_cell_id")):
        raise ValueError(f"No predicted mother for event_id={event_id}")
    predicted = int(pred_row.iloc[0]["predicted_mother_cell_id"])

    manual = predicted
    candidates_paths = [
        eval_dir / "lineages" / "interpretable_candidates.csv",
        eval_dir / "lineages" / "interpretable_candidates_unlabelled.csv",
    ]
    for path in candidates_paths:
        if not path.is_file():
            continue
        cands = pd.read_csv(path)
        rows = cands.loc[cands["event_id"].astype(int) == int(event_id)]
        manual_rows = rows.loc[pd.to_numeric(rows.get("is_manual_mother", 0), errors="coerce").fillna(0).astype(int) == 1]
        if not manual_rows.empty:
            manual = int(manual_rows.iloc[0]["candidate_cell_id"])
            break

    if manual == predicted:
        bp_path = eval_dir / "lineages" / "bud_parent_assignments.csv"
        if bp_path.is_file():
            bp = pd.read_csv(bp_path)
            brow = bp.loc[bp["event_id"].astype(int) == int(event_id)]
            if not brow.empty and pd.notna(brow.iloc[0].get("manual_mother_cell_id")):
                val = int(brow.iloc[0]["manual_mother_cell_id"])
                if val > 0:
                    manual = val

    return predicted, manual, bool(predicted == manual)


def load_overlay_context(eval_dir: str | Path, event_id: int) -> OverlayContext:
    eval_dir = Path(eval_dir)
    event_id = int(event_id)
    bud_regions = pd.read_csv(eval_dir / "annotations" / "regions.csv")
    cell_regions = pd.read_csv(eval_dir / "segmentation" / "regions.csv")
    bud_regions = bud_regions.copy()
    cell_regions = cell_regions.copy()
    bud_regions["mask_key"] = bud_regions["detection_id"].map(_normalize_detection_key)
    cell_regions["mask_key"] = cell_regions["detection_id"].map(_normalize_detection_key)

    bud_masks = _load_npz_masks(eval_dir / "budding_regions" / "budding_regions_detection_masks.npz")
    cell_masks = _load_npz_masks(eval_dir / "segmentation" / "cell_detection_masks.npz")
    predicted, manual, correct = _resolve_mother_ids(eval_dir, event_id)
    return OverlayContext(
        bud_regions=bud_regions,
        cell_regions=cell_regions,
        bud_cache=_build_crop_mask_cache(bud_regions, bud_masks),
        cell_cache=_build_crop_mask_cache(cell_regions, cell_masks),
        predicted_mother_cell_id=predicted,
        manual_mother_cell_id=manual,
        prediction_correct=correct,
    )


def _render_overlay_frame(
    *,
    gray_norm: np.ndarray,
    frame: int,
    event_id: int,
    overlay: str,
    ctx: OverlayContext | None,
) -> np.ndarray:
    rgb = _to_rgb_frame(gray_norm)
    if ctx is None or overlay == "none":
        return rgb

    frame_val = int(frame)
    if overlay == "buds":
        bud_rows = ctx.bud_regions.loc[
            (ctx.bud_regions["event_id"].astype(int) == int(event_id))
            & (ctx.bud_regions["frame"].astype(int) == frame_val)
        ]
        for _, det in bud_rows.iterrows():
            key = (frame_val, str(det["mask_key"]))
            info = ctx.bud_cache.get(key)
            if info is not None:
                _apply_crop_overlay(rgb, info, BUD_COLOR, alpha=0.55, outline_thickness=2)

    elif overlay == "cells":
        cell_rows = ctx.cell_regions.loc[ctx.cell_regions["frame"].astype(int) == frame_val]
        for _, det in cell_rows.iterrows():
            key = (frame_val, str(det["mask_key"]))
            info = ctx.cell_cache.get(key)
            if info is not None:
                _apply_crop_overlay(rgb, info, CELL_SEG_COLOR, alpha=0.28, outline_thickness=1)

    elif overlay == "manual_mother":
        cell_rows = ctx.cell_regions.loc[
            (ctx.cell_regions["cell_id"].astype(int) == int(ctx.manual_mother_cell_id))
            & (ctx.cell_regions["frame"].astype(int) == frame_val)
        ]
        for _, det in cell_rows.iterrows():
            key = (frame_val, str(det["mask_key"]))
            info = ctx.cell_cache.get(key)
            if info is not None:
                _apply_crop_overlay(rgb, info, MANUAL_MOTHER_COLOR, alpha=0.45, outline_thickness=2)

    elif overlay == "predicted_mother":
        cell_rows = ctx.cell_regions.loc[
            (ctx.cell_regions["cell_id"].astype(int) == int(ctx.predicted_mother_cell_id))
            & (ctx.cell_regions["frame"].astype(int) == frame_val)
        ]
        for _, det in cell_rows.iterrows():
            key = (frame_val, str(det["mask_key"]))
            info = ctx.cell_cache.get(key)
            if info is not None:
                _apply_crop_overlay(rgb, info, PREDICTED_MOTHER_COLOR, alpha=0.45, outline_thickness=2)
    else:
        raise ValueError(f"Unknown overlay mode: {overlay}")

    return rgb


def _frame_to_index(frame: int, n_frames: int, *, frame_base: int = 1) -> int | None:
    frame = int(frame)
    if frame_base == 1:
        idx = frame - 1
    else:
        idx = frame
    if 0 <= idx < n_frames:
        return idx
    return None


def _coerce_movie_to_timepoints(arr: np.ndarray, *, channel_index: int = 0) -> np.ndarray:
    """Return ``(T, H, W)`` from common TIFF layouts (including interleaved pages)."""
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return arr[np.newaxis, ...]
    if arr.ndim == 3:
        return arr
    if arr.ndim == 4:
        if arr.shape[1] <= 8:
            return arr[:, int(channel_index), :, :]
        if arr.shape[0] <= 8:
            return arr[int(channel_index), :, :, :]
        if arr.shape[-1] <= 8:
            return arr[..., int(channel_index)]
        raise ValueError(f"Cannot infer channel axis for image shape {arr.shape}")
    raise ValueError(f"Unsupported movie shape {arr.shape}")


def _load_brightfield_stack(movie_path: Path, *, channel_index: int = 0) -> np.ndarray:
    arr = tifffile.imread(str(movie_path))
    return _coerce_movie_to_timepoints(arr, channel_index=channel_index)


def _normalize_gray(frame: np.ndarray, *, p_low: float | None = None, p_high: float | None = None) -> np.ndarray:
    gray = np.asarray(frame, dtype=np.float32)
    if gray.size == 0:
        return gray
    if p_low is None or p_high is None:
        p1, p99 = np.percentile(gray, [1, 99])
    else:
        p1, p99 = float(p_low), float(p_high)
    denom = max(1e-9, float(p99 - p1))
    return np.clip((gray - p1) / denom, 0.0, 1.0)


def _read_movie_frame(
    stack: np.ndarray,
    frame: int,
    *,
    frame_base: int = 1,
) -> np.ndarray:
    idx = _frame_to_index(frame, int(stack.shape[0]), frame_base=frame_base)
    if idx is None:
        raise ValueError(f"Frame {frame} out of range for movie stack (n={stack.shape[0]})")
    return np.asarray(stack[idx])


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


def _default_frame_plan(t_birth: int, *, n_frames: int = 5) -> tuple[tuple[int, ...], tuple[str, ...]]:
    if n_frames == 5:
        frames = (t_birth - 2, t_birth - 1, t_birth, t_birth + 2, t_birth + 4)
        labels = ("pre-birth (−2)", "pre-birth (−1)", "birth", "early (+2)", "early (+4)")
    elif n_frames == 4:
        frames = (t_birth - 2, t_birth, t_birth + 2, t_birth + 4)
        labels = ("pre-birth (−2)", "birth", "early (+2)", "early (+4)")
    else:
        frames = (t_birth - 2, t_birth, t_birth + 2)
        labels = ("pre-birth (−2)", "birth", "early (+2)")
    return frames, labels


def plan_budding_event_montage(
    *,
    eval_dir: str | Path,
    event_id: int,
    frames: Sequence[int] | None = None,
    frame_labels: Sequence[str] | None = None,
    crop_half: int = 72,
    frame_base: int = 1,
) -> BuddingMontagePlan:
    eval_dir = Path(eval_dir)
    event_id = int(event_id)
    budding = pd.read_csv(eval_dir / "annotations" / "budding_annotations.csv")
    regions = pd.read_csv(eval_dir / "annotations" / "regions.csv")
    event_row = budding.loc[budding["event_id"].astype(int) == event_id]
    if event_row.empty:
        raise ValueError(f"event_id {event_id} not found in {eval_dir}")
    t_birth = int(event_row.iloc[0]["min_frame"])

    if frames is None:
        frames, default_labels = _default_frame_plan(t_birth, n_frames=5)
    else:
        frames = tuple(int(f) for f in frames)
        default_labels = tuple(f"frame {f}" for f in frames)
    labels = tuple(frame_labels) if frame_labels is not None else default_labels
    if len(labels) != len(frames):
        raise ValueError("frame_labels length must match frames")

    bud_rows = regions.loc[regions["event_id"].astype(int) == event_id].copy()
    bud_xy: dict[int, tuple[float, float]] = {}
    for frame in frames:
        rows = bud_rows.loc[bud_rows["frame"].astype(int) == int(frame)]
        if not rows.empty:
            row = rows.iloc[0]
            bud_xy[int(frame)] = (float(row["x"]), float(row["y"]))

    if t_birth not in bud_xy:
        birth_rows = bud_rows.loc[bud_rows["frame"].astype(int) == t_birth]
        if birth_rows.empty:
            raise ValueError(f"No bud detection at birth frame {t_birth} for event {event_id}")
        row = birth_rows.iloc[0]
        bud_xy[t_birth] = (float(row["x"]), float(row["y"]))

    center_x, center_y = bud_xy.get(t_birth, next(iter(bud_xy.values())))
    fallback_xy = (center_x, center_y)
    for frame in frames:
        if int(frame) not in bud_xy:
            bud_xy[int(frame)] = fallback_xy

    movie = str(eval_dir.name.replace("eval_", ""))

    return BuddingMontagePlan(
        movie=movie,
        event_id=event_id,
        t_birth=t_birth,
        frames=tuple(int(f) for f in frames),
        frame_labels=tuple(str(l) for l in labels),
        bud_xy_by_frame=bud_xy,
        crop_half=int(crop_half),
        center_x=float(center_x),
        center_y=float(center_y),
    )


def _crop_coords(plan: BuddingMontagePlan, x: float, y: float) -> tuple[float, float]:
    x0 = int(round(plan.center_x)) - plan.crop_half
    y0 = int(round(plan.center_y)) - plan.crop_half
    return float(x - x0), float(y - y0)


def _draw_bud_arrow(ax: plt.Axes, x: float, y: float, *, color: str = "#e63946") -> None:
    length = 22.0
    start = (x - length * 0.75, y - length * 0.75)
    end = (x, y)
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.8,
        color=color,
        alpha=0.95,
        zorder=5,
    )
    ax.add_patch(arrow)
    ax.plot([x], [y], marker="o", markersize=4.5, color=color, zorder=6)


def render_budding_event_brightfield_montage(
    *,
    eval_dir: str | Path,
    brightfield_movie: str | Path,
    output_path: str | Path,
    event_id: int,
    frames: Sequence[int] | None = None,
    frame_labels: Sequence[str] | None = None,
    crop_half: int = 72,
    frame_base: int = 1,
    show_arrows: bool = True,
    overlay: str = "none",
    overlay_ctx: OverlayContext | None = None,
    title_suffix: str | None = None,
    dpi: int = 200,
) -> dict[str, Any]:
    """Render a horizontal brightfield montage for one budding event."""
    eval_dir = Path(eval_dir)
    brightfield_movie = Path(os.path.expanduser(os.path.expandvars(str(brightfield_movie))))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plan = plan_budding_event_montage(
        eval_dir=eval_dir,
        event_id=event_id,
        frames=frames,
        frame_labels=frame_labels,
        crop_half=crop_half,
        frame_base=frame_base,
    )
    if overlay != "none" and overlay_ctx is None:
        overlay_ctx = load_overlay_context(eval_dir, event_id)
    bf_stack = _load_brightfield_stack(brightfield_movie, channel_index=0)
    n_movie_frames = int(bf_stack.shape[0])

    raw_frames = [
        _read_movie_frame(bf_stack, int(frame), frame_base=frame_base) for frame in plan.frames
    ]
    if raw_frames:
        sample = np.concatenate([f.ravel() for f in raw_frames]).astype(np.float32)
        p_low, p_high = np.percentile(sample, [1, 99])
    else:
        p_low, p_high = 0.0, 1.0

    panels: list[np.ndarray] = []
    for frame, raw in zip(plan.frames, raw_frames):
        idx = _frame_to_index(int(frame), n_movie_frames, frame_base=frame_base)
        if idx is None:
            raise ValueError(f"Frame {frame} outside movie range (n={n_movie_frames})")
        norm = _normalize_gray(raw, p_low=p_low, p_high=p_high)
        rgb = _render_overlay_frame(
            gray_norm=norm,
            frame=int(frame),
            event_id=plan.event_id,
            overlay=overlay,
            ctx=overlay_ctx,
        )
        crop = _extract_fixed_crop_rgb(rgb, plan.center_x, plan.center_y, plan.crop_half)
        panels.append(crop)

    ncols = len(panels)
    fig_w = max(2.2 * ncols, 8.0)
    fig, axes = plt.subplots(1, ncols, figsize=(fig_w, 2.8), dpi=dpi)
    axes_arr = np.atleast_1d(axes).ravel()

    for ax, frame, label, img in zip(axes_arr, plan.frames, plan.frame_labels, panels):
        ax.imshow(img)
        ax.set_title(f"{label}\nframe {frame}", fontsize=9)
        ax.axis("off")
        if show_arrows and int(frame) in plan.bud_xy_by_frame:
            bx, by = plan.bud_xy_by_frame[int(frame)]
            lx, ly = _crop_coords(plan, bx, by)
            if 0 <= lx < img.shape[1] and 0 <= ly < img.shape[0]:
                _draw_bud_arrow(ax, lx, ly)

    suffix = f" · {title_suffix}" if title_suffix else ""
    fig.suptitle(
        f"{plan.movie} · budding event {plan.event_id} · t_birth={plan.t_birth}{suffix}",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)

    meta = {
        "eval_dir": str(eval_dir),
        "brightfield_movie": str(brightfield_movie),
        "output_png": str(output_path),
        "overlay": overlay,
        "plan": {
            "movie": plan.movie,
            "event_id": plan.event_id,
            "t_birth": plan.t_birth,
            "frames": list(plan.frames),
            "frame_labels": list(plan.frame_labels),
            "center_x": plan.center_x,
            "center_y": plan.center_y,
            "crop_half": plan.crop_half,
            "bud_xy_by_frame": {str(k): [v[0], v[1]] for k, v in plan.bud_xy_by_frame.items()},
            "show_arrows": bool(show_arrows),
            "title_suffix": title_suffix,
        },
    }
    if overlay_ctx is not None:
        meta["mothers"] = {
            "predicted_mother_cell_id": int(overlay_ctx.predicted_mother_cell_id),
            "manual_mother_cell_id": int(overlay_ctx.manual_mother_cell_id),
            "prediction_correct": bool(overlay_ctx.prediction_correct),
        }
    meta_path = output_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2))
    logger.info("Wrote brightfield montage: %s", output_path)
    return meta


def select_example_event_with_correct_mother(
    eval_dir: str | Path,
    *,
    labelled_candidates_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Pick one event where pipeline prediction matches the annotated mother."""
    eval_dir = Path(eval_dir)
    pred = pd.read_csv(eval_dir / "lineages" / "mother_assignment_predictions.csv")
    manual_by_event: dict[int, int] = {}
    if labelled_candidates_csv is not None and Path(labelled_candidates_csv).is_file():
        labelled = pd.read_csv(labelled_candidates_csv)
        for event_id, grp in labelled.loc[labelled["is_manual_mother"] == 1].groupby("event_id"):
            manual_by_event[int(event_id)] = int(grp.iloc[0]["candidate_cell_id"])
    else:
        for path in (
            eval_dir / "lineages" / "interpretable_candidates.csv",
            eval_dir / "lineages" / "mother_candidate_features.csv",
        ):
            if not path.is_file():
                continue
            labelled = pd.read_csv(path)
            if "is_manual_mother" not in labelled.columns:
                continue
            for event_id, grp in labelled.loc[labelled["is_manual_mother"] == 1].groupby("event_id"):
                manual_by_event[int(event_id)] = int(grp.iloc[0]["candidate_cell_id"])

    bp = pd.read_csv(eval_dir / "lineages" / "bud_parent_assignments.csv")
    for _, row in pred.iterrows():
        event_id = int(row["event_id"])
        predicted = row.get("predicted_mother_cell_id")
        if pd.isna(predicted):
            continue
        predicted = int(predicted)
        manual = manual_by_event.get(event_id)
        if manual is None:
            brow = bp.loc[bp["event_id"].astype(int) == event_id]
            if not brow.empty and pd.notna(brow.iloc[0].get("manual_mother_cell_id")):
                manual = int(brow.iloc[0]["manual_mother_cell_id"])
            elif not brow.empty:
                manual = int(brow.iloc[0]["parent_cell_id"])
            else:
                continue
        if predicted == manual:
            return {
                "event_id": event_id,
                "predicted_mother_cell_id": predicted,
                "manual_mother_cell_id": manual,
                "t_birth": int(bp.loc[bp["event_id"].astype(int) == event_id].iloc[0]["t_birth"]),
            }
    raise ValueError(f"No event with matching predicted/manual mother found in {eval_dir}")


def render_budding_event_montage_suite(
    *,
    eval_dir: str | Path,
    brightfield_movie: str | Path,
    output_dir: str | Path,
    event_id: int | None = None,
    labelled_candidates_csv: str | Path | None = None,
    crop_half: int = 72,
    show_arrows: bool = True,
    dpi: int = 200,
) -> dict[str, Any]:
    """Render raw + four overlay montage variants with clear filenames."""
    eval_dir = Path(eval_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if event_id is None:
        picked = select_example_event_with_correct_mother(
            eval_dir,
            labelled_candidates_csv=labelled_candidates_csv,
        )
        event_id = int(picked["event_id"])
    else:
        event_id = int(event_id)
        overlay_tmp = load_overlay_context(eval_dir, event_id)
        plan = plan_budding_event_montage(eval_dir=eval_dir, event_id=event_id)
        picked = {
            "event_id": event_id,
            "t_birth": plan.t_birth,
            "predicted_mother_cell_id": overlay_tmp.predicted_mother_cell_id,
            "manual_mother_cell_id": overlay_tmp.manual_mother_cell_id,
            "prediction_correct": overlay_tmp.prediction_correct,
        }

    overlay_ctx = load_overlay_context(eval_dir, event_id)
    movie = str(eval_dir.name.replace("eval_", ""))
    stem = f"{movie}_event_{int(event_id):04d}_mother{overlay_ctx.predicted_mother_cell_id:03d}"

    outputs: dict[str, Any] = {}
    for variant_name, spec in MONTAGE_VARIANTS.items():
        out_png = output_dir / f"{stem}_{variant_name}.png"
        meta = render_budding_event_brightfield_montage(
            eval_dir=eval_dir,
            brightfield_movie=brightfield_movie,
            output_path=out_png,
            event_id=int(event_id),
            crop_half=crop_half,
            show_arrows=show_arrows,
            overlay=str(spec["overlay"]),
            overlay_ctx=overlay_ctx,
            title_suffix=str(spec["title_suffix"]),
            dpi=dpi,
        )
        outputs[variant_name] = meta

    suite = {
        "eval_dir": str(eval_dir),
        "brightfield_movie": str(brightfield_movie),
        "output_dir": str(output_dir),
        "event_id": int(event_id),
        "movie": movie,
        "t_birth": int(picked["t_birth"]),
        "predicted_mother_cell_id": int(overlay_ctx.predicted_mother_cell_id),
        "manual_mother_cell_id": int(overlay_ctx.manual_mother_cell_id),
        "prediction_correct": bool(overlay_ctx.prediction_correct),
        "variants": outputs,
    }
    suite_path = output_dir / f"{stem}_montage_suite.json"
    suite_path.write_text(json.dumps(suite, indent=2))
    logger.info("Wrote montage suite for event %s to %s", event_id, output_dir)
    return suite
