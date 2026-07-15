#!/usr/bin/env python3
"""Generate short MP4 clips with feature-family overlays for budding events.

This module is visualization-only. It reuses feature extraction helpers from
``mother_assignment.features.interpretable_v2`` and does not modify training or
inference artifacts.
"""

from __future__ import annotations

import argparse
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Wedge

from mother_assignment.features import interpretable_v2 as iv2

FeatureFamily = str

FAMILY_CHOICES: Tuple[FeatureFamily, ...] = (
    "contact",
    "motion",
    "neck",
    "deformation",
    "overview",
)

FAMILY_TITLES: Dict[FeatureFamily, str] = {
    "contact": "Contact / geometry: is the bud born at this candidate boundary?",
    "motion": "Motion: bud displacement relative to candidate outward normal",
    "neck": "Neck/corridor: easier candidate-to-bud membrane crossing?",
    "deformation": "Deformation: local shape change at future bud site",
    "overview": "Feature families overview",
}

FAMILY_FEATURES: Dict[FeatureFamily, List[str]] = {
    "contact": [
        "birth_band_overlap",
        "early_band_overlap_mean",
        "birth_boundary_distance_norm",
        "early_boundary_distance_min_norm",
        "contact_support",
    ],
    "motion": [
        "motion_validity",
        "relative_outward_motion_support",
        "relative_inward_motion_contradiction",
        "relative_tangential_motion_norm",
        "bud_motion_magnitude_norm",
        "candidate_motion_magnitude_norm",
        "relative_motion_magnitude_norm",
    ],
    "neck": [
        "neck_corridor_ease_mean",
        "neck_corridor_ease_max",
        "neck_corridor_persistent_fraction",
        "neck_corridor_occluded_fraction_mean",
        "line_of_sight_clear_fraction",
    ],
    "deformation": [
        "deform_local_birth",
        "deform_local_pre_mean",
        "deform_local_roughness_birth",
        "deform_local_roughness_pre_to_early_delta",
        "shape_axis_ratio_pre_to_early_delta",
        "shape_circularity_drop_pre_to_early",
    ],
}

OVERVIEW_FAMILIES: Tuple[FeatureFamily, ...] = ("contact", "motion", "neck", "deformation")


@dataclass
class EventContext:
    movie: str
    event_id: int
    data: iv2.MovieData
    interp_cfg: Mapping[str, Any]
    bud_by_frame: Dict[int, iv2.MaskInstance]
    cell_by_key: Dict[Tuple[int, int], iv2.MaskInstance]
    t_birth: int
    frames: List[int]
    crop_ys: slice
    crop_xs: slice


@dataclass
class CandidateContext:
    candidate_cell_id: int
    label: str
    features: Dict[str, float]
    bud_site_angle: Optional[float] = None
    deformation_series: Dict[str, List[float]] = field(default_factory=dict)
    deformation_frames: List[int] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render thesis-ready animated feature overlays for one budding event.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", required=True, type=Path, help="Feature/config JSON or YAML")
    parser.add_argument("--movie", required=True, help="Movie key in config raw_movies")
    parser.add_argument("--event-id", required=True, type=int, help="Budding event id")
    parser.add_argument("--candidate-cell-id", required=True, type=int, help="Primary candidate cell id")
    parser.add_argument(
        "--compare-candidate-cell-id",
        type=int,
        default=None,
        help="Optional second candidate for side-by-side comparison",
    )
    parser.add_argument("--family", required=True, choices=FAMILY_CHOICES, help="Feature family to visualize")
    parser.add_argument("--frame-pad-before", type=int, default=4)
    parser.add_argument("--frame-pad-after", type=int, default=8)
    parser.add_argument("--out", required=True, type=Path, help="Output MP4 path")
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--image-mode", choices=("raw", "edge", "auto"), default="auto")
    parser.add_argument("--crop-pad", type=int, default=24, help="Pixel padding around event crop")
    parser.add_argument("--dpi", type=int, default=120, help="Figure DPI for rasterization")
    return parser.parse_args()


def _safe_float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


def _fmt_feature(value: Any) -> str:
    val = _safe_float(value)
    if not np.isfinite(val):
        return "n/a"
    return f"{val:.4f}"


def _frame_to_index(frame: int, n_frames: int) -> Optional[int]:
    if n_frames <= 0:
        return None
    if 0 <= frame < n_frames:
        return frame
    if 0 <= frame - 1 < n_frames:
        return frame - 1
    return None


def _crop_box_many(masks: Sequence[Optional[np.ndarray]], h: int, w: int, pad: int) -> Tuple[slice, slice]:
    union = np.zeros((h, w), dtype=bool)
    for mask in masks:
        if mask is not None:
            union |= mask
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


def _normalize_crop(img: np.ndarray, ys: slice, xs: slice) -> np.ndarray:
    crop = img[ys, xs]
    if crop.size == 0:
        return np.zeros((max(1, ys.stop - ys.start), max(1, xs.stop - xs.start)), dtype=float)
    p1, p99 = np.percentile(crop, [1, 99])
    den = max(1e-9, float(p99 - p1))
    return np.clip((crop - p1) / den, 0.0, 1.0)


def _blank_frame(h: int, w: int) -> np.ndarray:
    return np.zeros((h, w), dtype=float)


def _background_frame(
    ctx: EventContext,
    frame: int,
    *,
    image_mode: str,
) -> np.ndarray:
    h, w = ctx.data.image_shape_hw
    image = ctx.data.image
    if image_mode == "auto":
        use_image = image is not None
    else:
        use_image = image is not None
    if not use_image or image is None:
        return _blank_frame(h, w)
    idx = _frame_to_index(frame, int(image.shape[0]))
    if idx is None:
        return _blank_frame(h, w)
    return np.asarray(image[idx], dtype=float)


def _figure_to_rgb(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return rgba[..., :3].copy()


def _write_mp4(frames: Sequence[np.ndarray], out_path: Path, fps: int) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise RuntimeError("No frames were rendered.")
    uint_frames = [np.ascontiguousarray(frame.astype(np.uint8)) for frame in frames]
    height, width = uint_frames[0].shape[:2]

    def _write_with_opencv() -> None:
        import cv2

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
        if not writer.isOpened():
            raise RuntimeError("OpenCV VideoWriter could not open output path.")
        try:
            for frame in uint_frames:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()

    imageio_ffmpeg_available = False
    try:
        import imageio.plugins.ffmpeg  # noqa: F401

        imageio_ffmpeg_available = True
    except Exception:
        imageio_ffmpeg_available = False

    if imageio_ffmpeg_available:
        try:
            import imageio

            with imageio.get_writer(
                str(out_path),
                fps=int(fps),
                codec="libx264",
                macro_block_size=1,
                format="FFMPEG",
            ) as writer:
                for frame in uint_frames:
                    writer.append_data(frame)
            return
        except Exception as exc:
            warnings.warn(f"imageio MP4 write failed ({exc}); trying OpenCV VideoWriter.")

    try:
        _write_with_opencv()
        return
    except Exception as exc:
        warnings.warn(f"OpenCV MP4 write failed ({exc}); falling back to matplotlib FFMpegWriter.")

    from matplotlib.animation import FFMpegWriter

    fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
    ax.axis("off")
    im = ax.imshow(uint_frames[0])
    writer = FFMpegWriter(fps=int(fps))
    with writer.saving(fig, str(out_path), dpi=100):
        for frame in uint_frames:
            im.set_data(frame)
            writer.grab_frame()
    plt.close(fig)


def _load_event_context(
    cfg: Mapping[str, Any],
    movie: str,
    event_id: int,
    candidate_cell_ids: Sequence[int],
    *,
    frame_pad_before: int,
    frame_pad_after: int,
    crop_pad: int,
) -> EventContext:
    raw_movies = cfg.get("raw_movies", {})
    if movie not in raw_movies:
        raise KeyError(f"Movie {movie!r} not found in config raw_movies.")
    interp_cfg = iv2.merged_interpretable_config(cfg)
    data = iv2.load_movie_data(movie, raw_movies[movie], cfg)
    bud_insts = iv2.event_bud_instances(data, event_id)
    if not bud_insts:
        raise RuntimeError(f"No bud instances found for event_id={event_id} in movie={movie!r}.")
    bud_by_frame = {inst.frame: inst for inst in bud_insts}
    cell_by_key = iv2.build_instances_by_frame_and_id(data.cell_regions, data.cell_masks, "cell_id")
    t_birth = min(bud_by_frame)
    t_end = max(bud_by_frame)
    frame_start = max(0, t_birth - int(frame_pad_before))
    frame_end = max(t_end, t_birth + int(frame_pad_after))
    frames = list(range(frame_start, frame_end + 1))
    h, w = data.image_shape_hw
    crop_masks: List[Optional[np.ndarray]] = []
    for frame in frames:
        crop_masks.append(iv2.get_bud_mask_at(data, bud_by_frame, frame))
    for cell_id in candidate_cell_ids:
        for frame in frames:
            crop_masks.append(iv2.get_cell_mask_at(data, cell_by_key, frame, int(cell_id)))
    crop_ys, crop_xs = _crop_box_many(crop_masks, h, w, crop_pad)
    return EventContext(
        movie=movie,
        event_id=int(event_id),
        data=data,
        interp_cfg=interp_cfg,
        bud_by_frame=bud_by_frame,
        cell_by_key=cell_by_key,
        t_birth=t_birth,
        frames=frames,
        crop_ys=crop_ys,
        crop_xs=crop_xs,
    )


def _compute_bud_site_angle(
    ctx: EventContext,
    candidate_cell_id: int,
) -> Optional[float]:
    bmask = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, ctx.t_birth)
    cmask = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, ctx.t_birth, candidate_cell_id)
    if bmask is None or cmask is None:
        return None
    bcent = iv2.mask_centroid(bmask)
    if bcent is None:
        return None
    _, normal = iv2.local_boundary_normal_toward_bud(cmask, bcent)
    if float(np.linalg.norm(normal)) <= iv2.EPS:
        return None
    return float(math.atan2(float(normal[0]), float(normal[1])))


def _compute_deformation_series(
    ctx: EventContext,
    candidate_cell_id: int,
    bud_site_angle: Optional[float],
) -> Tuple[List[int], Dict[str, List[float]]]:
    pre_n = int(ctx.interp_cfg.get("deformation_pre_frames", 4))
    post_n = int(ctx.interp_cfg.get("deformation_post_frames", 4))
    frame_start = max(0, ctx.t_birth - pre_n)
    frame_end = ctx.t_birth + post_n
    frames = list(range(frame_start, frame_end + 1))
    series = {
        "deform_local": [],
        "roughness_local": [],
        "bud_area": [],
    }
    sector_half = float(ctx.interp_cfg.get("deformation_sector_half_angle_deg", 45.0))
    min_sector = int(ctx.interp_cfg.get("deformation_min_sector_boundary_pixels", 5))
    min_ref = int(ctx.interp_cfg.get("deformation_min_reference_boundary_pixels", 12))
    for frame in frames:
        cmask = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, frame, candidate_cell_id)
        bmask = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, frame)
        deform_val = float("nan")
        rough_val = float("nan")
        bud_area = float(bmask.sum()) if bmask is not None else 0.0
        if cmask is not None and bud_site_angle is not None:
            radial = iv2.boundary_radial_deformation_stats(
                cmask,
                bud_site_angle_rad=bud_site_angle,
                sector_half_angle_deg=sector_half,
                min_sector_pixels=min_sector,
                min_reference_pixels=min_ref,
            )
            deform_val = float(radial.get("deform_local", float("nan")))
            rough_val = float(radial.get("roughness_local", float("nan")))
        series["deform_local"].append(deform_val)
        series["roughness_local"].append(rough_val)
        series["bud_area"].append(bud_area)
    return frames, series


def _build_candidate_context(
    ctx: EventContext,
    candidate_cell_id: int,
    *,
    label: str,
) -> CandidateContext:
    features = iv2.extract_features_for_event_candidate(
        ctx.data,
        ctx.event_id,
        int(candidate_cell_id),
        ctx.interp_cfg,
    )
    bud_site_angle = _compute_bud_site_angle(ctx, candidate_cell_id)
    deform_frames, deform_series = _compute_deformation_series(ctx, candidate_cell_id, bud_site_angle)
    return CandidateContext(
        candidate_cell_id=int(candidate_cell_id),
        label=label,
        features=features,
        bud_site_angle=bud_site_angle,
        deformation_series=deform_series,
        deformation_frames=deform_frames,
    )


def _draw_base_overlay(
    ax: plt.Axes,
    background: np.ndarray,
    ys: slice,
    xs: slice,
    *,
    bud_mask: Optional[np.ndarray],
    cand_mask: Optional[np.ndarray],
    dim_factor: float = 0.55,
) -> None:
    base = _normalize_crop(background, ys, xs) * float(dim_factor)
    ax.imshow(base, cmap="gray", vmin=0.0, vmax=1.0)
    if cand_mask is not None:
        cm = cand_mask[ys, xs]
        ax.imshow(np.where(cm, 1.0, np.nan), cmap="Blues", alpha=0.16, vmin=0, vmax=1)
        if np.any(cm):
            ax.contour(np.where(cm, 1.0, 0.0), levels=[0.5], colors=["cyan"], linewidths=1.4)
    if bud_mask is not None:
        bm = bud_mask[ys, xs]
        ax.imshow(np.where(bm, 1.0, np.nan), cmap="magma", alpha=0.22, vmin=0, vmax=1)
        if np.any(bm):
            ax.contour(np.where(bm, 1.0, 0.0), levels=[0.5], colors=["magenta"], linewidths=1.6)


def _local_coords(point_yx: np.ndarray, ys: slice, xs: slice) -> Tuple[float, float]:
    return float(point_yx[1] - xs.start), float(point_yx[0] - ys.start)


def _draw_contact_overlays(
    ax: plt.Axes,
    ctx: EventContext,
    cand: CandidateContext,
    frame: int,
    background: np.ndarray,
) -> None:
    ys, xs = ctx.crop_ys, ctx.crop_xs
    bmask = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, frame)
    cmask = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, frame, cand.candidate_cell_id)
    _draw_base_overlay(ax, background, ys, xs, bud_mask=bmask, cand_mask=cmask)
    if cmask is None:
        return
    band = iv2.boundary_band(
        cmask,
        inner_iters=int(ctx.interp_cfg.get("boundary_band_inner_iters", 1)),
        outer_iters=int(ctx.interp_cfg.get("boundary_band_outer_iters", 3)),
    )
    ax.imshow(np.where(band[ys, xs], 1.0, np.nan), cmap="Greens", alpha=0.18, vmin=0, vmax=1)
    if bmask is None:
        return
    bcent = iv2.mask_centroid(bmask)
    if bcent is None:
        return
    ax.scatter([_local_coords(bcent, ys, xs)[0]], [_local_coords(bcent, ys, xs)[1]], c="yellow", s=22, zorder=5)
    nearest = iv2.nearest_boundary_point(bcent, cmask)
    if nearest is not None:
        x0, y0 = _local_coords(bcent, ys, xs)
        x1, y1 = _local_coords(nearest, ys, xs)
        ax.plot([x0, x1], [y0, y1], color="yellow", lw=1.8, zorder=5)


def _draw_motion_overlays(
    ax: plt.Axes,
    ctx: EventContext,
    cand: CandidateContext,
    frame: int,
    background: np.ndarray,
) -> None:
    ys, xs = ctx.crop_ys, ctx.crop_xs
    motion_future = int(ctx.interp_cfg.get("motion_future_frames", 3))
    b_birth = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, ctx.t_birth)
    c_birth = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, ctx.t_birth, cand.candidate_cell_id)
    bmask = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, frame)
    cmask = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, frame, cand.candidate_cell_id)
    _draw_base_overlay(ax, background, ys, xs, bud_mask=bmask, cand_mask=cmask)
    if b_birth is None or c_birth is None:
        return
    motion_frames = list(range(ctx.t_birth, ctx.t_birth + motion_future + 1))
    bcentroids = iv2.centroid_series_for_masks(
        [iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, f) for f in motion_frames]
    )
    ccentroids = iv2.centroid_series_for_masks(
        [iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, f, cand.candidate_cell_id) for f in motion_frames]
    )
    vb, vb_ok = iv2.motion_vector_from_centroids(bcentroids)
    vc, vc_ok = iv2.motion_vector_from_centroids(ccentroids)
    if not (vb_ok and vc_ok):
        return
    b0 = iv2.mask_centroid(b_birth)
    c0 = iv2.mask_centroid(c_birth)
    if b0 is None or c0 is None:
        return
    vr = vb - vc
    _, normal = iv2.local_boundary_normal_toward_bud(c_birth, b0)
    if float(np.linalg.norm(normal)) <= iv2.EPS:
        normal = iv2.unit_vector(b0 - c0)
    bx, by = _local_coords(b0, ys, xs)
    cx, cy = _local_coords(c0, ys, xs)
    ax.scatter([bx], [by], c="yellow", s=24, zorder=6)
    ax.scatter([cx], [cy], c="cyan", s=24, zorder=6)
    ax.arrow(bx, by, float(vb[1]), float(vb[0]), color="magenta", width=0.25, length_includes_head=True, zorder=6)
    ax.arrow(cx, cy, float(vc[1]), float(vc[0]), color="cyan", width=0.25, length_includes_head=True, zorder=6)
    ax.arrow(bx, by, float(vr[1]), float(vr[0]), color="yellow", width=0.28, length_includes_head=True, zorder=7)
    normal_len = 14.0
    ax.arrow(
        bx,
        by,
        float(normal[1]) * normal_len,
        float(normal[0]) * normal_len,
        color="lime",
        width=0.25,
        length_includes_head=True,
        zorder=7,
    )
    if float(np.linalg.norm(normal)) > iv2.EPS:
        proj = float(np.dot(vr, normal)) * normal
        color = "lime" if float(np.dot(vr, normal)) >= 0 else "red"
        ax.arrow(
            bx,
            by,
            float(proj[1]),
            float(proj[0]),
            color=color,
            width=0.35,
            length_includes_head=True,
            zorder=8,
        )
    b_end = b0 + vb
    c_end = c0 + vc
    ax.scatter([_local_coords(b_end, ys, xs)[0]], [_local_coords(b_end, ys, xs)[1]], facecolors="none", edgecolors="magenta", s=40)
    ax.scatter([_local_coords(c_end, ys, xs)[0]], [_local_coords(c_end, ys, xs)[1]], facecolors="none", edgecolors="cyan", s=40)


def _corridor_segment(
    boundary_yx: np.ndarray,
    normal_yx: np.ndarray,
    interp_cfg: Mapping[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    normal = iv2.unit_vector(normal_yx)
    inner_px = float(interp_cfg.get("neck_corridor_inner_px", 5.0))
    outer_px = float(interp_cfg.get("neck_corridor_outer_px", 8.0))
    start = boundary_yx - inner_px * normal
    end = boundary_yx + outer_px * normal
    return start, end


def _draw_neck_overlays(
    ax: plt.Axes,
    ctx: EventContext,
    cand: CandidateContext,
    frame: int,
    background: np.ndarray,
) -> None:
    ys, xs = ctx.crop_ys, ctx.crop_xs
    bmask = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, frame)
    cmask = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, frame, cand.candidate_cell_id)
    _draw_base_overlay(ax, background, ys, xs, bud_mask=bmask, cand_mask=cmask, dim_factor=0.75)
    if cmask is None:
        return
    bcent = iv2.mask_centroid(bmask) if bmask is not None else None
    if bcent is None:
        birth_bmask = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, ctx.t_birth)
        bcent = iv2.mask_centroid(birth_bmask) if birth_bmask is not None else None
    if bcent is None:
        return
    center = iv2.mask_centroid(cmask)
    if center is None:
        return
    boundary, normal = iv2.local_boundary_normal_toward_bud(cmask, bcent)
    if boundary is not None and float(np.linalg.norm(normal)) > iv2.EPS:
        start, end = _corridor_segment(boundary, normal, ctx.interp_cfg)
        ax.plot(
            [_local_coords(start, ys, xs)[0], _local_coords(end, ys, xs)[0]],
            [_local_coords(start, ys, xs)[1], _local_coords(end, ys, xs)[1]],
            color="yellow",
            lw=2.4,
            zorder=6,
        )
        bud_angle = math.atan2(float(normal[0]), float(normal[1]))
        for delta_deg in ctx.interp_cfg.get("neck_reference_angles_deg", [-120, -90, -60, 60, 90, 120, 180]):
            angle = bud_angle + math.radians(float(delta_deg))
            ref_dir = np.array([math.sin(angle), math.cos(angle)], dtype=float)
            ref_boundary = iv2.ray_boundary_point(cmask, center, ref_dir)
            if ref_boundary is None:
                continue
            ref_start, ref_end = _corridor_segment(ref_boundary, ref_dir, ctx.interp_cfg)
            ax.plot(
                [_local_coords(ref_start, ys, xs)[0], _local_coords(ref_end, ys, xs)[0]],
                [_local_coords(ref_start, ys, xs)[1], _local_coords(ref_end, ys, xs)[1]],
                color="white",
                alpha=0.25,
                lw=1.0,
                zorder=5,
            )
        blockers = iv2.union_other_cell_masks(
            ctx.data,
            ctx.cell_by_key,
            frame,
            exclude_cell_ids=[cand.candidate_cell_id],
        )
        if bmask is not None:
            blockers = blockers & ~bmask
        ax.imshow(np.where(blockers[ys, xs], 1.0, np.nan), cmap="Reds", alpha=0.22, vmin=0, vmax=1)


def _highlight_boundary_sector(
    ax: plt.Axes,
    cmask: np.ndarray,
    ys: slice,
    xs: slice,
    *,
    bud_site_angle: float,
    sector_half_angle_deg: float,
    sector_color: str = "yellow",
    reference_color: str = "white",
) -> None:
    center = iv2.mask_centroid(cmask)
    if center is None:
        return
    bnd = iv2.boundary_mask(cmask)
    by, bx = np.nonzero(bnd)
    if by.size == 0:
        return
    dy = by.astype(float) - float(center[0])
    dx = bx.astype(float) - float(center[1])
    angles = np.arctan2(dy, dx)
    diff = np.asarray(iv2.angle_wrap_rad(angles - float(bud_site_angle)))
    sector = np.abs(diff) <= math.radians(float(sector_half_angle_deg))
    for yy, xx, is_sector in zip(by, bx, sector):
        color = sector_color if is_sector else reference_color
        alpha = 0.95 if is_sector else 0.35
        ax.scatter(
            [float(xx - xs.start)],
            [float(yy - ys.start)],
            c=color,
            s=4.0,
            alpha=alpha,
            linewidths=0,
            zorder=6,
        )
    wedge = Wedge(
        (float(center[1] - xs.start), float(center[0] - ys.start)),
        24.0,
        math.degrees(bud_site_angle) - float(sector_half_angle_deg),
        math.degrees(bud_site_angle) + float(sector_half_angle_deg),
        facecolor=sector_color,
        alpha=0.10,
        edgecolor=sector_color,
        lw=1.0,
        zorder=4,
    )
    ax.add_patch(wedge)


def _draw_deformation_overlays(
    ax: plt.Axes,
    ctx: EventContext,
    cand: CandidateContext,
    frame: int,
    background: np.ndarray,
) -> None:
    ys, xs = ctx.crop_ys, ctx.crop_xs
    bmask = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, frame)
    cmask = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, frame, cand.candidate_cell_id)
    _draw_base_overlay(ax, background, ys, xs, bud_mask=bmask, cand_mask=cmask)
    if cmask is None or cand.bud_site_angle is None:
        return
    _highlight_boundary_sector(
        ax,
        cmask,
        ys,
        xs,
        bud_site_angle=cand.bud_site_angle,
        sector_half_angle_deg=float(ctx.interp_cfg.get("deformation_sector_half_angle_deg", 45.0)),
    )


def _family_drawer(family: FeatureFamily) -> Callable[..., None]:
    mapping: Dict[FeatureFamily, Callable[..., None]] = {
        "contact": _draw_contact_overlays,
        "motion": _draw_motion_overlays,
        "neck": _draw_neck_overlays,
        "deformation": _draw_deformation_overlays,
    }
    return mapping[family]


def _render_feature_text(ax: plt.Axes, family: FeatureFamily, cand: CandidateContext) -> None:
    ax.axis("off")
    lines = [FAMILY_TITLES[family], "", f"candidate {cand.candidate_cell_id} ({cand.label})", ""]
    for key in FAMILY_FEATURES[family]:
        lines.append(f"{key}: {_fmt_feature(cand.features.get(key))}")
    ax.text(
        0.02,
        0.98,
        "\n".join(lines),
        va="top",
        ha="left",
        fontsize=8.5,
        family="monospace",
        transform=ax.transAxes,
    )


def _render_timeseries(
    ax: plt.Axes,
    family: FeatureFamily,
    ctx: EventContext,
    cand: CandidateContext,
    frame: int,
) -> None:
    ax.clear()
    ax.set_title("Time series", fontsize=8)
    ax.grid(True, alpha=0.25)
    if family == "deformation" and cand.deformation_frames:
        frames = cand.deformation_frames
        ax.plot(frames, cand.deformation_series.get("deform_local", []), color="yellow", label="deform_local")
        ax.plot(frames, cand.deformation_series.get("roughness_local", []), color="red", label="roughness_local")
        bud_area = np.asarray(cand.deformation_series.get("bud_area", []), dtype=float)
        if np.any(np.isfinite(bud_area)):
            norm = bud_area / max(1e-9, float(np.nanmax(bud_area)))
            ax.plot(frames, norm.tolist(), color="magenta", label="bud_area_norm")
        ax.axvline(ctx.t_birth, color="white", ls="--", lw=1.0, alpha=0.8)
        ax.legend(loc="best", fontsize=7)
    elif family == "contact":
        dists: List[float] = []
        frames: List[int] = []
        for f in ctx.frames:
            bmask = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, f)
            cmask = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, f, cand.candidate_cell_id)
            if bmask is None or cmask is None:
                continue
            bc = iv2.mask_centroid(bmask)
            if bc is None:
                continue
            frames.append(f)
            dists.append(iv2.distance_to_mask_boundary(bc, cmask))
        if frames:
            ax.plot(frames, dists, color="yellow", label="boundary_distance")
            ax.axvline(ctx.t_birth, color="white", ls="--", lw=1.0, alpha=0.8)
            ax.legend(loc="best", fontsize=7)
    elif family == "neck":
        ease_vals: List[float] = []
        frames: List[int] = []
        if ctx.data.image is None:
            ax.text(0.5, 0.5, "image movie unavailable", ha="center", va="center", transform=ax.transAxes)
            return
        for f in ctx.frames:
            if f < 0 or f >= ctx.data.image.shape[0]:
                continue
            cmask = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, f, cand.candidate_cell_id)
            bmask = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, f)
            if cmask is None:
                continue
            bc = iv2.mask_centroid(bmask) if bmask is not None else None
            if bc is None:
                birth_bmask = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, ctx.t_birth)
                bc = iv2.mask_centroid(birth_bmask) if birth_bmask is not None else None
            if bc is None:
                continue
            blockers = iv2.union_other_cell_masks(
                ctx.data,
                ctx.cell_by_key,
                f,
                exclude_cell_ids=[cand.candidate_cell_id],
            )
            if bmask is not None:
                blockers = blockers & ~bmask
            nf = iv2.corridor_neck_features_for_frame(
                ctx.data.image[f],
                cmask,
                bc,
                blockers,
                ctx.interp_cfg,
            )
            frames.append(f)
            ease_vals.append(float(nf.get("ease", 0.0)))
        if frames:
            ax.plot(frames, ease_vals, color="yellow", label="neck_corridor_ease")
            ax.axvline(ctx.t_birth, color="white", ls="--", lw=1.0, alpha=0.8)
            ax.legend(loc="best", fontsize=7)
    elif family == "motion":
        motion_future = int(ctx.interp_cfg.get("motion_future_frames", 3))
        ax.axvspan(ctx.t_birth, ctx.t_birth + motion_future, color="lime", alpha=0.12, label="motion window")
        ax.axvline(ctx.t_birth, color="white", ls="--", lw=1.0, alpha=0.8)
        ax.text(
            0.02,
            0.95,
            "Vectors shown on birth frame\n(relative bud vs candidate motion).",
            transform=ax.transAxes,
            fontsize=7,
            va="top",
        )
        ax.legend(loc="best", fontsize=7)
    else:
        ax.text(0.5, 0.5, "overview panel", ha="center", va="center", transform=ax.transAxes)
    ax.axvline(frame, color="cyan", lw=1.2, alpha=0.9)
    ax.set_xlabel("frame", fontsize=7)
    ax.tick_params(labelsize=7)


def _render_single_candidate_frame(
    fig: plt.Figure,
    ctx: EventContext,
    cand: CandidateContext,
    family: FeatureFamily,
    frame: int,
    *,
    image_mode: str,
) -> None:
    fig.clf()
    gs = GridSpec(2, 2, figure=fig, width_ratios=[2.4, 1.0], height_ratios=[1.0, 0.8])
    ax_movie = fig.add_subplot(gs[:, 0])
    ax_text = fig.add_subplot(gs[0, 1])
    ax_trace = fig.add_subplot(gs[1, 1])
    background = _background_frame(ctx, frame, image_mode=image_mode)
    _family_drawer(family)(ax_movie, ctx, cand, frame, background)
    ax_movie.set_title(
        f"{ctx.movie} event={ctx.event_id} cand={cand.candidate_cell_id} frame={frame} t_birth={ctx.t_birth}",
        fontsize=9,
    )
    ax_movie.set_xticks([])
    ax_movie.set_yticks([])
    _render_feature_text(ax_text, family, cand)
    _render_timeseries(ax_trace, family, ctx, cand, frame)
    fig.suptitle(FAMILY_TITLES[family], fontsize=10, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])


def _render_compare_frame(
    fig: plt.Figure,
    ctx: EventContext,
    left: CandidateContext,
    right: CandidateContext,
    family: FeatureFamily,
    frame: int,
    *,
    image_mode: str,
) -> None:
    fig.clf()
    gs = GridSpec(3, 2, figure=fig, width_ratios=[1.0, 1.0], height_ratios=[2.0, 1.0, 0.8])
    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 1])
    ax_left_text = fig.add_subplot(gs[1, 0])
    ax_right_text = fig.add_subplot(gs[1, 1])
    ax_trace = fig.add_subplot(gs[2, :])
    background = _background_frame(ctx, frame, image_mode=image_mode)
    _family_drawer(family)(ax_left, ctx, left, frame, background)
    _family_drawer(family)(ax_right, ctx, right, frame, background)
    ax_left.set_title(f"{left.label}: cand={left.candidate_cell_id}", fontsize=9)
    ax_right.set_title(f"{right.label}: cand={right.candidate_cell_id}", fontsize=9)
    for ax in (ax_left, ax_right):
        ax.set_xticks([])
        ax.set_yticks([])
    _render_feature_text(ax_left_text, family, left)
    _render_feature_text(ax_right_text, family, right)
    _render_timeseries(ax_trace, family, ctx, left, frame)
    fig.suptitle(
        f"{ctx.movie} event={ctx.event_id} frame={frame} t_birth={ctx.t_birth} | {FAMILY_TITLES[family]}",
        fontsize=10,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])


def _render_overview_frame(
    fig: plt.Figure,
    ctx: EventContext,
    cand: CandidateContext,
    frame: int,
    *,
    image_mode: str,
) -> None:
    fig.clf()
    gs = GridSpec(2, 2, figure=fig)
    background = _background_frame(ctx, frame, image_mode=image_mode)
    for i, family in enumerate(OVERVIEW_FAMILIES):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        _family_drawer(family)(ax, ctx, cand, frame, background)
        ax.set_title(FAMILY_TITLES[family], fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        f"{ctx.movie} event={ctx.event_id} cand={cand.candidate_cell_id} frame={frame} t_birth={ctx.t_birth}",
        fontsize=10,
    )
    fig.tight_layout()


def render_event_feature_movie(
    *,
    config_path: Path | str,
    movie: str,
    event_id: int,
    candidate_cell_id: int,
    family: FeatureFamily,
    out_path: Path | str,
    compare_candidate_cell_id: Optional[int] = None,
    frame_pad_before: int = 4,
    frame_pad_after: int = 8,
    fps: int = 4,
    image_mode: str = "auto",
    crop_pad: int = 24,
    dpi: int = 120,
) -> Path:
    """Render one event clip and return the output path."""
    cfg = iv2.load_config(config_path)
    candidate_ids = [int(candidate_cell_id)]
    if compare_candidate_cell_id is not None:
        candidate_ids.append(int(compare_candidate_cell_id))
    ctx = _load_event_context(
        cfg,
        movie,
        event_id,
        candidate_ids,
        frame_pad_before=frame_pad_before,
        frame_pad_after=frame_pad_after,
        crop_pad=crop_pad,
    )
    primary = _build_candidate_context(ctx, candidate_cell_id, label="primary")
    compare = (
        _build_candidate_context(ctx, int(compare_candidate_cell_id), label="compare")
        if compare_candidate_cell_id is not None
        else None
    )
    out_path = Path(out_path)
    if family == "overview" and compare is not None:
        warnings.warn("Overview mode ignores compare-candidate-cell-id; rendering primary candidate only.")

    if family == "overview":
        figsize = (11.0, 8.0)
    elif compare is not None:
        figsize = (12.0, 8.0)
    else:
        figsize = (10.0, 6.0)

    fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="black")
    rgb_frames: List[np.ndarray] = []
    for frame in ctx.frames:
        if family == "overview":
            _render_overview_frame(fig, ctx, primary, frame, image_mode=image_mode)
        elif compare is not None:
            _render_compare_frame(fig, ctx, primary, compare, family, frame, image_mode=image_mode)
        else:
            _render_single_candidate_frame(fig, ctx, primary, family, frame, image_mode=image_mode)
        rgb_frames.append(_figure_to_rgb(fig))
    plt.close(fig)
    _write_mp4(rgb_frames, out_path, fps=fps)
    return out_path


def main() -> None:
    args = parse_args()
    out = render_event_feature_movie(
        config_path=args.config,
        movie=args.movie,
        event_id=args.event_id,
        candidate_cell_id=args.candidate_cell_id,
        compare_candidate_cell_id=args.compare_candidate_cell_id,
        family=args.family,
        out_path=args.out,
        frame_pad_before=args.frame_pad_before,
        frame_pad_after=args.frame_pad_after,
        fps=args.fps,
        image_mode=args.image_mode,
        crop_pad=args.crop_pad,
        dpi=args.dpi,
    )
    print(out)


if __name__ == "__main__":
    main()
