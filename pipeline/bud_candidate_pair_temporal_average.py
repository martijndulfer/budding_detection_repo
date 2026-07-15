"""Temporal mean intensity crops for bud–candidate mother-assignment pairs."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline.candidate_neighbourhood_movie import plan_candidate_neighbourhood
from pipeline.lineages.mother_assignment.features import interpretable_v2 as iv2

logger = logging.getLogger(__name__)

COLOR_BUD = "#e63946"
COLOR_FOCAL = "#00b4d8"
COLOR_OTHER = "#b0b0b0"


@dataclass(frozen=True)
class PairTemporalAverage:
    movie: str
    event_id: int
    candidate_cell_id: int
    candidate_generation_rank: int
    frame_lo: int
    frame_hi: int
    t_birth: int
    n_frames_averaged: int
    crop_y0: int
    crop_y1: int
    crop_x0: int
    crop_x1: int
    mean_path: str
    png_path: str
    is_manual_mother: bool


def _frame_to_index(frame: int, n_frames: int) -> int | None:
    frame = int(frame)
    if 0 <= frame < n_frames:
        return frame
    if 0 <= frame - 1 < n_frames:
        return frame - 1
    return None


def _crop_box_from_masks(
    masks: Sequence[np.ndarray | None],
    h: int,
    w: int,
    pad: int,
) -> tuple[slice, slice]:
    union = np.zeros((h, w), dtype=bool)
    for mask in masks:
        if mask is not None:
            union |= mask.astype(bool)
    ys, xs = np.nonzero(union)
    if ys.size == 0:
        cy, cx = h // 2, w // 2
        r = min(h, w) // 6
        return slice(max(0, cy - r), min(h, cy + r)), slice(max(0, cx - r), min(w, cx + r))
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    return slice(y0, y1), slice(x0, x1)


def _normalize_for_display(crop: np.ndarray) -> np.ndarray:
    if crop.size == 0:
        return np.zeros((1, 1), dtype=float)
    p1, p99 = np.percentile(crop, [1, 99])
    den = max(1e-9, float(p99 - p1))
    return np.clip((crop - p1) / den, 0.0, 1.0)


def _temporal_mask_union(
    data: iv2.MovieData,
    *,
    frame_lo: int,
    frame_hi: int,
    mask_at_frame: Any,
) -> np.ndarray | None:
    h, w = data.image_shape_hw
    union = np.zeros((h, w), dtype=bool)
    for frame in range(int(frame_lo), int(frame_hi) + 1):
        mask = mask_at_frame(int(frame))
        if mask is not None:
            union |= mask.astype(bool)
    return union if union.any() else None


def _event_mask_unions(
    data: iv2.MovieData,
    *,
    event_id: int,
    candidate_cell_ids: Sequence[int],
    frame_lo: int,
    frame_hi: int,
) -> tuple[np.ndarray | None, dict[int, np.ndarray]]:
    bud_by_frame = {inst.frame: inst for inst in iv2.event_bud_instances(data, event_id)}
    cell_by_key = iv2.build_instances_by_frame_and_id(data.cell_regions, data.cell_masks, "cell_id")

    bud_union = _temporal_mask_union(
        data,
        frame_lo=frame_lo,
        frame_hi=frame_hi,
        mask_at_frame=lambda frame: iv2.get_bud_mask_at(data, bud_by_frame, frame),
    )
    candidate_unions: dict[int, np.ndarray] = {}
    for cid in candidate_cell_ids:
        union = _temporal_mask_union(
            data,
            frame_lo=frame_lo,
            frame_hi=frame_hi,
            mask_at_frame=lambda frame, cell_id=int(cid): iv2.get_cell_mask_at(
                data, cell_by_key, frame, cell_id
            ),
        )
        if union is not None:
            candidate_unions[int(cid)] = union
    return bud_union, candidate_unions


def _mask_centroid_yx(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return float(ys.mean()), float(xs.mean())


def _draw_mask_contour(ax: plt.Axes, mask: np.ndarray, color: str, *, linewidth: float, alpha: float = 1.0) -> None:
    if not np.any(mask):
        return
    ax.contour(
        np.where(mask, 1.0, 0.0),
        levels=[0.5],
        colors=[color],
        linewidths=linewidth,
        alpha=alpha,
    )


def _annotate_cell_id(ax: plt.Axes, mask: np.ndarray, cell_id: int, color: str) -> None:
    centroid = _mask_centroid_yx(mask)
    if centroid is None:
        return
    cy, cx = centroid
    ax.text(
        cx,
        cy,
        str(int(cell_id)),
        color="white",
        fontsize=8,
        ha="center",
        va="center",
        bbox=dict(facecolor=color, alpha=0.85, pad=1.5, edgecolor="none"),
    )


def _render_pair_axes(
    ax: plt.Axes,
    display: np.ndarray,
    *,
    bud_mask: np.ndarray | None,
    focal_mask: np.ndarray | None,
    other_masks: Sequence[tuple[int, np.ndarray]] | None,
    title: str,
    focal_cell_id: int,
) -> None:
    ax.imshow(display, cmap="gray", vmin=0.0, vmax=1.0)
    for cell_id, mask in other_masks or []:
        _draw_mask_contour(ax, mask, COLOR_OTHER, linewidth=0.9, alpha=0.75)
        _annotate_cell_id(ax, mask, cell_id, COLOR_OTHER)
    if focal_mask is not None:
        _draw_mask_contour(ax, focal_mask, COLOR_FOCAL, linewidth=2.0)
        _annotate_cell_id(ax, focal_mask, focal_cell_id, COLOR_FOCAL)
    if bud_mask is not None:
        _draw_mask_contour(ax, bud_mask, COLOR_BUD, linewidth=1.8)
        centroid = _mask_centroid_yx(bud_mask)
        if centroid is not None:
            cy, cx = centroid
            ax.text(
                cx,
                cy,
                "bud",
                color="white",
                fontsize=7,
                ha="center",
                va="center",
                bbox=dict(facecolor=COLOR_BUD, alpha=0.85, pad=1.2, edgecolor="none"),
            )
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def _pair_crop_slices(
    data: iv2.MovieData,
    *,
    bud_by_frame: dict[int, iv2.MaskInstance],
    cell_by_key: dict[tuple[int, int], iv2.MaskInstance],
    candidate_cell_id: int,
    frame_lo: int,
    frame_hi: int,
    crop_pad: int,
) -> tuple[slice, slice]:
    h, w = data.image_shape_hw
    masks: list[np.ndarray | None] = []
    for frame in range(int(frame_lo), int(frame_hi) + 1):
        masks.append(iv2.get_bud_mask_at(data, bud_by_frame, frame))
        masks.append(iv2.get_cell_mask_at(data, cell_by_key, frame, candidate_cell_id))
    return _crop_box_from_masks(masks, h, w, crop_pad)


def compute_pair_temporal_average(
    data: iv2.MovieData,
    *,
    event_id: int,
    candidate_cell_id: int,
    frame_lo: int,
    frame_hi: int,
    t_birth: int,
    crop_pad: int = 28,
) -> tuple[np.ndarray, int, slice, slice]:
    """Return temporal-mean crop, frame count, and crop slices for one bud–candidate pair."""
    if data.image is None:
        raise ValueError(f"No image stack loaded for movie={data.movie!r}")

    bud_by_frame = {inst.frame: inst for inst in iv2.event_bud_instances(data, event_id)}
    if not bud_by_frame:
        raise ValueError(f"No bud instances for event_id={event_id}")

    cell_by_key = iv2.build_instances_by_frame_and_id(data.cell_regions, data.cell_masks, "cell_id")
    crop_ys, crop_xs = _pair_crop_slices(
        data,
        bud_by_frame=bud_by_frame,
        cell_by_key=cell_by_key,
        candidate_cell_id=int(candidate_cell_id),
        frame_lo=int(frame_lo),
        frame_hi=int(frame_hi),
        crop_pad=int(crop_pad),
    )

    stack = np.asarray(data.image)
    n_movie_frames = int(stack.shape[0])
    accum: np.ndarray | None = None
    count = 0
    for frame in range(int(frame_lo), int(frame_hi) + 1):
        idx = _frame_to_index(frame, n_movie_frames)
        if idx is None:
            continue
        crop = np.asarray(stack[idx], dtype=np.float32)[crop_ys, crop_xs]
        if accum is None:
            accum = np.zeros_like(crop, dtype=np.float64)
        accum += crop
        count += 1

    if accum is None or count == 0:
        raise ValueError(
            f"No valid movie frames in [{frame_lo}, {frame_hi}] for "
            f"event_id={event_id}, candidate_cell_id={candidate_cell_id}"
        )
    return (accum / float(count)).astype(np.float32), count, crop_ys, crop_xs


def _save_pair_outputs(
    mean_crop: np.ndarray,
    *,
    out_dir: Path,
    movie: str,
    event_id: int,
    candidate_cell_id: int,
    rank: int,
    is_manual_mother: bool,
    bud_mask_crop: np.ndarray | None,
    focal_mask_crop: np.ndarray | None,
    other_masks_crop: Sequence[tuple[int, np.ndarray]],
) -> tuple[Path, Path, np.ndarray]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{movie}_event_{int(event_id):04d}_rank{int(rank):02d}_cell{int(candidate_cell_id):03d}"
    npy_path = out_dir / f"{stem}_temporal_mean.npy"
    png_path = out_dir / f"{stem}_temporal_mean.png"
    np.save(npy_path, mean_crop)

    display = _normalize_for_display(mean_crop)
    title = f"event {event_id} · cell {candidate_cell_id} · rank {rank}"
    if is_manual_mother:
        title += " *"
    fig, ax = plt.subplots(figsize=(4, 4), dpi=150)
    _render_pair_axes(
        ax,
        display,
        bud_mask=bud_mask_crop,
        focal_mask=focal_mask_crop,
        other_masks=other_masks_crop,
        title=title,
        focal_cell_id=int(candidate_cell_id),
    )
    fig.tight_layout(pad=0.2)
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.05)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    preview = rgba[..., :3].copy()
    plt.close(fig)
    return npy_path, png_path, preview


def render_events_pair_temporal_averages(
    *,
    eval_dir: str | Path,
    event_ids: Sequence[int],
    movie_cfg: Mapping[str, str],
    output_dir: str | Path,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    eval_dir = Path(eval_dir)
    output_dir = Path(output_dir)
    manifests: list[dict[str, Any]] = []

    # Reuse one loaded movie stack when all events share the same eval movie.
    shared_data: iv2.MovieData | None = None
    channel_index = int(kwargs.get("channel_index", 0))

    for event_id in event_ids:
        plan = plan_candidate_neighbourhood(
            eval_dir=eval_dir,
            event_id=int(event_id),
            top_candidates=int(kwargs.get("top_candidates", 4)),
            pad_before=int(kwargs.get("pad_before", 8)),
            pad_after=int(kwargs.get("pad_after", 12)),
        )
        if shared_data is None or shared_data.movie != plan.movie:
            global_cfg = {"image_channel_index": channel_index, "interpretable_features": {}}
            shared_data = iv2.load_movie_data(plan.movie, movie_cfg, global_cfg)

        manifests.append(
            _render_event_with_data(
                eval_dir=eval_dir,
                data=shared_data,
                plan=plan,
                output_dir=output_dir,
                top_candidates=int(kwargs.get("top_candidates", 4)),
                crop_pad=int(kwargs.get("crop_pad", 28)),
            )
        )
    return manifests


def _render_event_with_data(
    *,
    eval_dir: Path,
    data: iv2.MovieData,
    plan: Any,
    output_dir: Path,
    top_candidates: int,
    crop_pad: int,
) -> dict[str, Any]:
    event_id = int(plan.event_id)
    candidates_csv = eval_dir / "lineages" / "interpretable_candidates.csv"
    if not candidates_csv.is_file():
        candidates_csv = eval_dir / "lineages" / "interpretable_candidates_unlabelled.csv"
    candidates = pd.read_csv(candidates_csv)
    event_rows = candidates.loc[candidates["event_id"].astype(int) == event_id].copy()
    if "candidate_generation_rank" in event_rows.columns:
        event_rows = event_rows.sort_values("candidate_generation_rank")
    event_rows = event_rows.drop_duplicates(subset=["candidate_cell_id"]).head(int(top_candidates))
    if event_rows.empty:
        raise ValueError(f"No candidate rows for event_id={event_id}")

    event_out = output_dir / f"{plan.movie}_event_{event_id:04d}"
    pair_results: list[PairTemporalAverage] = []
    pair_images: list[tuple[str, np.ndarray, int, int]] = []
    all_candidate_ids = [int(c) for c in event_rows["candidate_cell_id"].tolist()]
    bud_union, candidate_unions = _event_mask_unions(
        data,
        event_id=event_id,
        candidate_cell_ids=all_candidate_ids,
        frame_lo=plan.frame_lo,
        frame_hi=plan.frame_hi,
    )

    for _, row in event_rows.iterrows():
        cid = int(row["candidate_cell_id"])
        rank = int(row.get("candidate_generation_rank", len(pair_results) + 1))
        is_manual = bool(int(row.get("is_manual_mother", 0) or 0))
        mean_crop, n_frames, crop_ys, crop_xs = compute_pair_temporal_average(
            data,
            event_id=event_id,
            candidate_cell_id=cid,
            frame_lo=plan.frame_lo,
            frame_hi=plan.frame_hi,
            t_birth=plan.t_birth,
            crop_pad=int(crop_pad),
        )
        bud_mask_crop = bud_union[crop_ys, crop_xs] if bud_union is not None else None
        focal_union = candidate_unions.get(cid)
        focal_mask_crop = focal_union[crop_ys, crop_xs] if focal_union is not None else None
        other_masks_crop = [
            (other_cid, other_union[crop_ys, crop_xs])
            for other_cid, other_union in candidate_unions.items()
            if other_cid != cid
        ]
        npy_path, png_path, preview = _save_pair_outputs(
            mean_crop,
            out_dir=event_out,
            movie=plan.movie,
            event_id=event_id,
            candidate_cell_id=cid,
            rank=rank,
            is_manual_mother=is_manual,
            bud_mask_crop=bud_mask_crop,
            focal_mask_crop=focal_mask_crop,
            other_masks_crop=other_masks_crop,
        )
        pair_results.append(
            PairTemporalAverage(
                movie=plan.movie,
                event_id=event_id,
                candidate_cell_id=cid,
                candidate_generation_rank=rank,
                frame_lo=int(plan.frame_lo),
                frame_hi=int(plan.frame_hi),
                t_birth=int(plan.t_birth),
                n_frames_averaged=n_frames,
                crop_y0=int(crop_ys.start or 0),
                crop_y1=int(crop_ys.stop or 0),
                crop_x0=int(crop_xs.start or 0),
                crop_x1=int(crop_xs.stop or 0),
                mean_path=str(npy_path),
                png_path=str(png_path),
                is_manual_mother=is_manual,
            )
        )
        label = f"cell {cid}" + (" *" if is_manual else "")
        pair_images.append((label, preview, rank, cid))
        logger.info(
            "event=%d candidate=%d rank=%d frames=%d crop=(%d:%d,%d:%d)",
            event_id,
            cid,
            rank,
            n_frames,
            crop_ys.start,
            crop_ys.stop,
            crop_xs.start,
            crop_xs.stop,
        )

    montage_path = _save_event_montage(
        pair_images,
        out_path=event_out / f"{plan.movie}_event_{event_id:04d}_pair_temporal_means.png",
        event_id=event_id,
        t_birth=plan.t_birth,
        frame_lo=plan.frame_lo,
        frame_hi=plan.frame_hi,
    )

    manifest = {
        "eval_dir": str(eval_dir),
        "movie": plan.movie,
        "event_id": event_id,
        "t_birth": int(plan.t_birth),
        "frame_lo": int(plan.frame_lo),
        "frame_hi": int(plan.frame_hi),
        "candidate_cell_ids": [int(c) for c in plan.candidate_cell_ids],
        "montage_path": str(montage_path),
        "pairs": [asdict(p) for p in pair_results],
    }
    manifest_path = event_out / f"{plan.movie}_event_{event_id:04d}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def _save_event_montage(
    pair_images: Sequence[tuple[str, np.ndarray, int, int]],
    *,
    out_path: Path,
    event_id: int,
    t_birth: int,
    frame_lo: int,
    frame_hi: int,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(pair_images)
    if n == 0:
        raise ValueError("No pair images to montage")
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows), dpi=150)
    axes_arr = np.atleast_1d(axes).ravel()
    for ax, (label, img, rank, cid) in zip(axes_arr, pair_images):
        ax.imshow(img)
        ax.set_title(f"rank {rank}: {label}", fontsize=9)
        ax.axis("off")
    for ax in axes_arr[len(pair_images) :]:
        ax.axis("off")
    fig.suptitle(
        f"event {event_id} · t_birth={t_birth} · frames {frame_lo}-{frame_hi}",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return out_path


def render_event_pair_temporal_averages(
    *,
    eval_dir: str | Path,
    event_id: int,
    movie_cfg: Mapping[str, str],
    output_dir: str | Path,
    top_candidates: int = 4,
    crop_pad: int = 28,
    pad_before: int = 8,
    pad_after: int = 12,
    channel_index: int = 0,
) -> dict[str, Any]:
    """Compute and save temporal-mean crops for each bud–candidate pair around one event."""
    manifests = render_events_pair_temporal_averages(
        eval_dir=eval_dir,
        event_ids=[int(event_id)],
        movie_cfg=movie_cfg,
        output_dir=output_dir,
        top_candidates=top_candidates,
        crop_pad=crop_pad,
        pad_before=pad_before,
        pad_after=pad_after,
        channel_index=channel_index,
    )
    return manifests[0]
