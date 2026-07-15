"""Polar annular band extraction around TAP-derived bud sites."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mother_assignment.features.interpretable_v2 import MovieData

from .config import SectorExperimentConfig


def normalize_frame(frame: np.ndarray, cfg: SectorExperimentConfig) -> np.ndarray:
    arr = frame.astype(np.float32, copy=False)
    lo = float(np.percentile(arr, cfg.sector_get("image_percentile_low", 1.0)))
    hi = float(np.percentile(arr, cfg.sector_get("image_percentile_high", 99.0)))
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _sample_bilinear(image: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    h, w = image.shape
    ys = np.clip(ys, 0, h - 1)
    xs = np.clip(xs, 0, w - 1)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0).astype(np.float32)
    wx = (xs - x0).astype(np.float32)
    v00 = image[y0, x0]
    v01 = image[y0, x1]
    v10 = image[y1, x0]
    v11 = image[y1, x1]
    return (
        v00 * (1 - wy) * (1 - wx)
        + v01 * (1 - wy) * wx
        + v10 * wy * (1 - wx)
        + v11 * wy * wx
    ).astype(np.float32)


def polar_band_grid(cfg: SectorExperimentConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return radial distances, theta radians, and theta bin centers."""
    n_radial = int(cfg.sector_get("n_radial", 16))
    n_theta = int(cfg.sector_get("n_theta", 128))
    r_inner = float(cfg.sector_get("r_inner_px", 4.0))
    r_outer = float(cfg.sector_get("r_outer_px", 40.0))
    radii = np.linspace(r_inner, r_outer, n_radial, dtype=np.float32)
    theta_bins = np.arange(n_theta, dtype=np.float32)
    theta = (2.0 * math.pi * theta_bins) / float(n_theta)
    return radii, theta, theta_bins


def extract_polar_raw_band(
    data: MovieData,
    *,
    origin_yx: Tuple[float, float],
    frames: Sequence[int],
    cfg: SectorExperimentConfig,
) -> np.ndarray:
    """Extract raw normalized polar band ``T x R x Theta``."""
    if data.image is None:
        raise ValueError("image_movie_tif required for polar band extraction")

    radii, theta, _ = polar_band_grid(cfg)
    n_radial = len(radii)
    n_theta = len(theta)
    cy, cx = origin_yx

    sin_t = np.sin(theta)[None, :]
    cos_t = np.cos(theta)[None, :]
    yy = cy + radii[:, None] * sin_t
    xx = cx + radii[:, None] * cos_t

    out = np.zeros((len(frames), n_radial, n_theta), dtype=np.float32)
    for ti, frame in enumerate(frames):
        idx = int(frame) - 1
        if idx < 0 or idx >= data.image.shape[0]:
            continue
        frame_img = normalize_frame(data.image[idx], cfg)
        out[ti] = _sample_bilinear(frame_img, yy, xx)
    return out


def build_polar_channels(
    raw_band: np.ndarray,
    frames: Sequence[int],
    t_birth: int,
    cfg: SectorExperimentConfig,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build ``T x C x R x Theta`` channel stack from raw polar band."""
    channel_names = list(cfg.sector_get("input_channels", ["raw", "prebirth_sub", "temporal_diff"]))
    taus = np.asarray([int(f) - int(t_birth) for f in frames], dtype=int)
    pre_mask = taus < 0

    if pre_mask.any():
        prebirth_ref = np.median(raw_band[pre_mask], axis=0)
    else:
        prebirth_ref = raw_band[0]

    channels: List[np.ndarray] = []
    for name in channel_names:
        if name == "raw":
            channels.append(raw_band)
        elif name in {"prebirth_sub", "prebirth_subtracted"}:
            channels.append(raw_band - prebirth_ref[None, ...])
        elif name in {"temporal_diff", "temporal_derivative"}:
            diff = np.zeros_like(raw_band)
            diff[1:] = raw_band[1:] - raw_band[:-1]
            channels.append(diff)
        else:
            raise ValueError(f"Unknown polar channel: {name}")

    stacked = np.stack(channels, axis=1).astype(np.float32)
    meta = {
        "frames": tuple(int(f) for f in frames),
        "taus": tuple(int(t) for t in taus),
        "channel_names": channel_names,
        "prebirth_ref": prebirth_ref,
    }
    return stacked, meta


def extract_event_polar_band(
    data: MovieData,
    *,
    origin_yx: Tuple[float, float],
    frames: Sequence[int],
    t_birth: int,
    cfg: SectorExperimentConfig,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Return polar tensor ``T x C x R x Theta`` and metadata."""
    raw = extract_polar_raw_band(data, origin_yx=origin_yx, frames=frames, cfg=cfg)
    stacked, meta = build_polar_channels(raw, frames, t_birth, cfg)
    meta["origin_yx"] = origin_yx
    meta["t_birth"] = int(t_birth)
    return stacked, meta


def sector_slice_from_theta(
    polar: np.ndarray,
    theta_center_bin: int,
    cfg: SectorExperimentConfig,
) -> np.ndarray:
    """Crop ``T x C x R x Wtheta`` sector from full polar tensor ``T x C x R x Theta``."""
    width = int(cfg.sector_get("sector_width_bins", 16))
    n_theta = polar.shape[-1]
    half = width // 2
    indices = [(int(theta_center_bin) + i) % n_theta for i in range(-half, -half + width)]
    return polar[..., indices].astype(np.float32, copy=False)


def angular_event_change_map(raw_band: np.ndarray, taus: Sequence[int]) -> np.ndarray:
    """Non-neural baseline: mean |post - pre| per theta bin, shape ``Theta``."""
    taus_arr = np.asarray(taus, dtype=int)
    pre = taus_arr < 0
    post = taus_arr > 0
    if not pre.any() or not post.any():
        return np.zeros(raw_band.shape[-1], dtype=np.float32)
    pre_mean = raw_band[pre].mean(axis=0)
    post_mean = raw_band[post].mean(axis=0)
    change = np.abs(post_mean - pre_mean).mean(axis=0)
    return change.astype(np.float32)


def theta_bin_from_angle(angle_rad: float, n_theta: int) -> int:
    """Map angle in radians to theta bin index."""
    angle = float(angle_rad) % (2.0 * math.pi)
    return int(round(angle / (2.0 * math.pi) * n_theta)) % n_theta


def candidate_angle_rad(
    data: MovieData,
    record,
    candidate_cell_id: int,
    cfg: SectorExperimentConfig,
) -> Optional[float]:
    """Angle from bud site to candidate centroid at birth frame."""
    from mother_assignment.features.interpretable_v2 import mask_centroid

    from .data import candidate_mask_at_frame

    bud_y, bud_x = record.bud_site_yx
    mask = candidate_mask_at_frame(data, record.t_birth, int(candidate_cell_id))
    c = mask_centroid(mask)
    if c is None:
        return None
    dy = float(c[0] - bud_y)
    dx = float(c[1] - bud_x)
    if abs(dy) < 1e-6 and abs(dx) < 1e-6:
        return None
    return math.atan2(dy, dx)


def score_at_theta(score_map: np.ndarray, theta_bin: int, half_width: int) -> float:
    """Mean score over angular neighborhood."""
    n = len(score_map)
    idx = [(int(theta_bin) + i) % n for i in range(-half_width, half_width + 1)]
    return float(np.mean(score_map[idx]))
