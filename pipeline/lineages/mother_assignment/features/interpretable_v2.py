#!/usr/bin/env python3
"""
Reusable interpretable mother-candidate feature extractor, version 2.

This module is factored out of `interpretable_feature_experiment.py` and keeps
only the reusable data loading, candidate generation, and feature extraction
logic. Model training/evaluation lives outside this module.

Main public API
---------------
- load_config(path)
- load_movie_data(movie, movie_cfg, global_cfg)
- candidate_cells_for_event(data, event_id, cfg, interp_cfg)
- extract_features_for_event_candidate(data, event_id, candidate_cell_id, interp_cfg)
- build_candidate_feature_table(data, cfg, interp_cfg)
- build_feature_tables_from_config(cfg)
- write_feature_metadata(out_dir)

Expected project layout
-----------------------
mother_assignment/
    features/
        __init__.py
        interpretable_v2.py
        feature_config.yaml
        feature_specification.md
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .derivative_coupling_constants import (
    DEFAULT_DERIV_COUPLING,
    DERIV_COUPLING_FEATURE_COLUMNS,
)

try:
    import tifffile
except Exception:  # pragma: no cover
    tifffile = None

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None

# -----------------------------------------------------------------------------
# Configuration constants
# -----------------------------------------------------------------------------

EPS = 1e-9

DEFAULT_INTERPRETABLE = {
    "early_window_frames": 4,
    "motion_future_frames": 3,
    "boundary_band_inner_iters": 1,
    "boundary_band_outer_iters": 3,
    "boundary_distance_reference_px": 12.0,
    "mature_age_reference_frames": 20.0,
    "area_reference_px": 700.0,
    "area_min_plausible_px": 150.0,
    "area_max_plausible_px": 3000.0,
    "line_of_sight_samples_per_px": 1.5,
    "neck_sector_half_angle_deg": 45.0,
    "neck_reference_half_angle_deg": 60.0,
    "neck_window_post_frames": 4,
    "neck_min_ring_pixels": 8,
    "image_neck_enabled": True,
    # Local-boundary-normal motion.
    "motion_min_bud_displacement_px": 1.0,
    "motion_max_candidate_area_cv": 0.35,
    # Neck corridor feature. The corridor is a narrow tube crossing the candidate
    # membrane in the bud-facing direction; cost is compared to reference
    # membrane crossings elsewhere on the same candidate.
    "neck_corridor_half_width_px": 2,
    "neck_corridor_inner_px": 5.0,
    "neck_corridor_outer_px": 8.0,
    "neck_corridor_samples_per_px": 1.5,
    "neck_corridor_cost_percentile": 90.0,
    "neck_corridor_persistence_threshold": 0.10,
    "neck_corridor_max_occluded_fraction": 0.35,
    "neck_reference_angles_deg": [-120, -90, -60, 60, 90, 120, 180],
    # Candidate boundary deformation features.
    "deformation_enabled": True,
    "deformation_pre_frames": 4,
    "deformation_post_frames": 4,
    "deformation_sector_half_angle_deg": 45.0,
    "deformation_min_sector_boundary_pixels": 5,
    "deformation_min_reference_boundary_pixels": 12,
    "deformation_min_valid_frames": 2,
    "deformation_corr_min_frames": 3,
    # Never inject manual mothers during candidate generation; labels belong in train/eval only.
    "force_include_manual_mother": False,
    "min_fallback_candidates": 3,
}


FEATURE_FAMILIES: Dict[str, List[str]] = {
    "contact_geometry": [
        "early_bud_overlap_mean",
        "early_bud_overlap_max",
        "early_bud_overlap_positive_fraction",
        "lifetime_bud_overlap_mean",
        "lifetime_bud_overlap_max",
        "lifetime_bud_overlap_positive_fraction",
        "birth_band_overlap",
        "early_band_overlap_mean",
        "birth_boundary_distance_norm",
        "early_boundary_distance_mean_norm",
        "early_boundary_distance_min_norm",
        "boundary_distance_slope_norm",
        "early_close_then_separating",
        "centroid_proximity_norm",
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
        "motion_boundary_normal_y",
        "motion_boundary_normal_x",
    ],
    "mother_plausibility": [
        "mother_age_norm",
        "mother_age_track_confidence",
        "candidate_too_young_penalty",
        "candidate_area_birth_norm",
        "candidate_area_plausibility",
    ],
    "image_neck": [
        "neck_corridor_ease_mean",
        "neck_corridor_ease_max",
        "neck_corridor_persistent_fraction",
        "neck_corridor_occluded_fraction_mean",
        "neck_corridor_valid_frame_fraction",
        "early_neck_corridor_ease_mean",
        "post_birth_neck_corridor_ease_mean",
        "neck_corridor_cost_mean",
        "neck_reference_cost_mean",
        "neck_reference_n_valid_mean",
        "line_of_sight_blocked_fraction",
        "line_of_sight_clear_fraction",
    ],
    "candidate_deformation": [
        "candidate_deformation_valid_fraction",
        "deform_local_birth",
        "deform_local_pre_mean",
        "deform_local_early_mean",
        "deform_local_pre_to_birth_delta",
        "deform_local_pre_to_early_delta",
        "deform_local_max",
        "deform_local_slope",
        "deform_local_roughness_birth",
        "deform_local_roughness_pre_to_early_delta",
        "shape_circularity_birth",
        "shape_circularity_drop_pre_to_early",
        "shape_axis_ratio_birth",
        "shape_axis_ratio_pre_to_early_delta",
        "shape_major_axis_bud_alignment_birth",
        "shape_major_axis_bud_alignment_early_mean",
        "shape_major_axis_bud_alignment_pre_to_early_delta",
        "deform_local_bud_area_corr",
        "deform_local_bud_area_corr_valid",
    ],
    "derivative_coupling": list(DERIV_COUPLING_FEATURE_COLUMNS),
}

ALL_FEATURE_COLUMNS = [c for cols in FEATURE_FAMILIES.values() for c in cols]


# -----------------------------------------------------------------------------
# Data containers
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class MaskInstance:
    """Single object instance metadata and cropped binary mask for one frame."""

    frame: int
    object_id: int
    detection_id: int
    y0: int
    y1: int
    x0: int
    x1: int
    crop_mask: np.ndarray


@dataclass
class MovieData:
    """Per-movie inputs and derived shape used for candidate feature extraction."""

    movie: str
    bud_regions: pd.DataFrame
    cell_regions: pd.DataFrame
    bud_masks: Mapping[str, np.ndarray]
    cell_masks: Mapping[str, np.ndarray]
    manual: pd.DataFrame
    image: Optional[np.ndarray]
    image_shape_hw: Tuple[int, int]


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------

def load_json(path: Path) -> Dict[str, Any]:
    """Load a JSON file from ``path`` and return its top-level dictionary."""

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: Path) -> None:
    """Create ``path`` (including parents) when it does not already exist."""

    path.mkdir(parents=True, exist_ok=True)


def as_int_or_none(x: Any) -> Optional[int]:
    """Convert ``x`` to ``int`` when possible, otherwise return ``None``."""

    if pd.isna(x):
        return None
    try:
        return int(x)
    except Exception:
        return None


def clip01(x: float) -> float:
    """Clamp finite ``x`` to ``[0, 1]`` and map non-finite values to ``0``."""

    if not np.isfinite(x):
        return 0.0
    return float(np.clip(x, 0.0, 1.0))


def safe_mean(xs: Sequence[float], default: float = 0.0) -> float:
    """Return mean of finite values in ``xs`` or ``default`` if none exist."""

    arr = np.asarray([x for x in xs if np.isfinite(x)], dtype=float)
    if arr.size == 0:
        return float(default)
    return float(arr.mean())


def safe_max(xs: Sequence[float], default: float = 0.0) -> float:
    """Return max of finite values in ``xs`` or ``default`` if none exist."""

    arr = np.asarray([x for x in xs if np.isfinite(x)], dtype=float)
    if arr.size == 0:
        return float(default)
    return float(arr.max())


def positive_fraction(xs: Sequence[float], eps: float = 0.0) -> float:
    """Return fraction of finite values in ``xs`` strictly greater than ``eps``."""

    arr = np.asarray([x for x in xs if np.isfinite(x)], dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr > eps))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between vectors ``a`` and ``b`` with zero guards."""

    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= EPS or nb <= EPS:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def bbox_shape(inst: MaskInstance) -> Tuple[int, int]:
    """Return ``(height, width)`` implied by a ``MaskInstance`` bounding box."""

    return int(inst.y1 - inst.y0), int(inst.x1 - inst.x0)


def paste_crop(inst: MaskInstance, shape_hw: Tuple[int, int]) -> np.ndarray:
    """Paste a cropped NPZ mask into a full-frame boolean mask."""
    H, W = shape_hw
    out = np.zeros((H, W), dtype=bool)
    y0, y1, x0, x1 = int(inst.y0), int(inst.y1), int(inst.x0), int(inst.x1)
    if y1 <= y0 or x1 <= x0:
        return out

    crop = np.asarray(inst.crop_mask).astype(bool)
    target_h, target_w = y1 - y0, x1 - x0

    # Some historical exports store masks with shape exactly bbox; this handles
    # small inconsistencies by clipping both source and destination.
    hh = min(target_h, crop.shape[0], H - y0)
    ww = min(target_w, crop.shape[1], W - x0)
    if hh <= 0 or ww <= 0:
        return out
    out[y0 : y0 + hh, x0 : x0 + ww] = crop[:hh, :ww]
    return out


def mask_centroid(mask: np.ndarray) -> Optional[np.ndarray]:
    """Return mask centroid as ``[y, x]`` floats, or ``None`` for empty masks."""

    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return np.array([float(ys.mean()), float(xs.mean())], dtype=float)


def equivalent_radius(mask: np.ndarray) -> float:
    """Return radius of a circle with the same area as ``mask`` in pixels."""

    area = float(mask.sum())
    if area <= 0:
        return 1.0
    return float(math.sqrt(area / math.pi))


def boundary_mask(mask: np.ndarray) -> np.ndarray:
    """Return a one-pixel boundary mask derived from binary ``mask``."""

    if mask.sum() == 0:
        return np.zeros_like(mask, dtype=bool)
    eroded = ndi.binary_erosion(mask, iterations=1)
    return mask & ~eroded


def boundary_band(mask: np.ndarray, inner_iters: int = 1, outer_iters: int = 3) -> np.ndarray:
    """Return a ring-like band around ``mask`` using dilation and erosion iters."""

    if mask.sum() == 0:
        return np.zeros_like(mask, dtype=bool)
    outer = ndi.binary_dilation(mask, iterations=max(1, int(outer_iters)))
    if int(inner_iters) <= 0:
        inner = mask
    else:
        inner = ndi.binary_erosion(mask, iterations=int(inner_iters))
    return outer & ~inner


def distance_to_mask_boundary(point_yx: np.ndarray, candidate_mask: np.ndarray) -> float:
    """Return Euclidean distance from ``point_yx`` to nearest candidate boundary pixel."""

    bnd = boundary_mask(candidate_mask)
    ys, xs = np.nonzero(bnd)
    if ys.size == 0:
        return float("inf")
    dy = ys.astype(float) - float(point_yx[0])
    dx = xs.astype(float) - float(point_yx[1])
    return float(np.sqrt(dy * dy + dx * dx).min())


def nearest_boundary_point(point_yx: np.ndarray, candidate_mask: np.ndarray) -> Optional[np.ndarray]:
    """Return nearest boundary point ``[y, x]`` to ``point_yx`` or ``None``."""

    bnd = boundary_mask(candidate_mask)
    ys, xs = np.nonzero(bnd)
    if ys.size == 0:
        return None
    pts = np.column_stack([ys.astype(float), xs.astype(float)])
    d2 = np.sum((pts - point_yx[None, :]) ** 2, axis=1)
    return pts[int(np.argmin(d2))]


def linear_slope(values: Sequence[float]) -> float:
    """Fit and return least-squares slope over finite entries in ``values``."""

    arr = np.asarray([v if np.isfinite(v) else np.nan for v in values], dtype=float)
    ok = np.isfinite(arr)
    if ok.sum() < 2:
        return 0.0
    x = np.arange(arr.size, dtype=float)[ok]
    y = arr[ok]
    x = x - x.mean()
    denom = float(np.sum(x * x))
    if denom <= EPS:
        return 0.0
    return float(np.sum(x * (y - y.mean())) / denom)

def angle_wrap_rad(x: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) to [-pi, pi]."""
    return np.angle(np.exp(1j * x))


def safe_corr(xs: Sequence[float], ys: Sequence[float], min_n: int = 3) -> Tuple[float, float]:
    """Return Pearson correlation and validity flag."""
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < int(min_n):
        return 0.0, 0.0
    x = x[ok]
    y = y[ok]
    if float(np.std(x)) <= EPS or float(np.std(y)) <= EPS:
        return 0.0, 0.0
    return float(np.corrcoef(x, y)[0, 1]), 1.0


def mask_perimeter_px(mask: np.ndarray) -> float:
    """Simple pixel-boundary perimeter proxy."""
    return float(boundary_mask(mask).sum())


def mask_circularity(mask: np.ndarray) -> float:
    """Circularity = 4*pi*area/perimeter^2.

    A perfect circle approaches 1. More elongated/irregular masks approach 0.
    """
    area = float(mask.sum())
    if area <= 0:
        return 0.0
    perim = mask_perimeter_px(mask)
    if perim <= EPS:
        return 0.0
    return clip01(float(4.0 * math.pi * area / (perim * perim + EPS)))


def mask_axis_properties(mask: np.ndarray) -> Dict[str, float]:
    """Compute axis ratio, eccentricity, and major-axis angle from mask moments.

    This avoids a hard dependency on skimage.measure.regionprops.

    Returns
    -------
    axis_ratio:
        sqrt(lambda_major / lambda_minor), clipped to a reasonable finite value.
    eccentricity:
        sqrt(1 - lambda_minor/lambda_major), in [0, 1].
    orientation_rad:
        Angle of the major eigenvector in image coordinates, atan2(v_y, v_x).
        This angle is NOT exported directly as a feature; only relative alignment
        to the bud-site direction should be used.
    valid:
        1 if the shape estimate is usable.
    """
    ys, xs = np.nonzero(mask)
    if ys.size < 3:
        return {
            "axis_ratio": 1.0,
            "eccentricity": 0.0,
            "orientation_rad": 0.0,
            "valid": 0.0,
        }

    coords = np.column_stack([ys.astype(float), xs.astype(float)])
    coords -= coords.mean(axis=0, keepdims=True)
    cov = np.cov(coords, rowvar=False)

    if not np.all(np.isfinite(cov)):
        return {
            "axis_ratio": 1.0,
            "eccentricity": 0.0,
            "orientation_rad": 0.0,
            "valid": 0.0,
        }

    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals.astype(float), EPS)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]

    major = float(vals[0])
    minor = float(vals[1])
    axis_ratio = float(np.sqrt(major / max(minor, EPS)))
    axis_ratio = float(np.clip(axis_ratio, 1.0, 10.0))

    eccentricity = float(np.sqrt(max(0.0, 1.0 - minor / max(major, EPS))))
    eccentricity = clip01(eccentricity)

    major_vec_yx = vecs[:, 0]
    orientation_rad = float(math.atan2(float(major_vec_yx[0]), float(major_vec_yx[1])))

    return {
        "axis_ratio": axis_ratio,
        "eccentricity": eccentricity,
        "orientation_rad": orientation_rad,
        "valid": 1.0,
    }


def major_axis_alignment_to_bud(orientation_rad: float, bud_site_angle_rad: float) -> float:
    """180-degree invariant alignment between major axis and bud-site direction.

    1 = major axis parallel to bud-site direction.
    0 = major axis perpendicular to bud-site direction.

    Uses cos(2*delta), because an ellipse has no arrow direction.
    """
    delta = float(angle_wrap_rad(float(orientation_rad) - float(bud_site_angle_rad)))
    return clip01(0.5 * (1.0 + math.cos(2.0 * delta)))


def boundary_radial_deformation_stats(
    candidate_mask: np.ndarray,
    *,
    bud_site_angle_rad: float,
    sector_half_angle_deg: float,
    min_sector_pixels: int,
    min_reference_pixels: int,
) -> Dict[str, float]:
    """Measure local bud-facing boundary deformation.

    The candidate boundary is expressed in polar coordinates around the current
    candidate centroid. The bud-facing sector is centered on the birth-frame
    bud-site angle. Local deformation is the relative protrusion of that sector
    compared with the rest of the candidate boundary.

    deform_local > 0:
        bud-facing boundary sector protrudes outward relative to reference.
    deform_local < 0:
        bud-facing sector is flatter/indented relative to reference.
    """
    result = {
        "deform_local": 0.0,
        "roughness_local": 0.0,
        "sector_n": 0.0,
        "reference_n": 0.0,
        "valid": 0.0,
    }

    if candidate_mask.sum() <= 0:
        return result

    center = mask_centroid(candidate_mask)
    if center is None:
        return result

    bnd = boundary_mask(candidate_mask)
    ys, xs = np.nonzero(bnd)
    if ys.size == 0:
        return result

    dy = ys.astype(float) - float(center[0])
    dx = xs.astype(float) - float(center[1])
    radii = np.sqrt(dy * dy + dx * dx)
    angles = np.arctan2(dy, dx)

    diff = np.asarray(angle_wrap_rad(angles - float(bud_site_angle_rad)))
    sector = np.abs(diff) <= math.radians(float(sector_half_angle_deg))
    reference = ~sector

    sector_n = int(np.sum(sector))
    reference_n = int(np.sum(reference))
    result["sector_n"] = float(sector_n)
    result["reference_n"] = float(reference_n)

    if sector_n < int(min_sector_pixels) or reference_n < int(min_reference_pixels):
        return result

    r_sector = radii[sector]
    r_ref = radii[reference]

    sector_med = float(np.median(r_sector))
    ref_med = float(np.median(r_ref))
    if ref_med <= EPS:
        return result

    deform_local = float((sector_med - ref_med) / (ref_med + EPS))

    rough_sector = float(np.std(r_sector) / (sector_med + EPS))
    rough_ref = float(np.std(r_ref) / (ref_med + EPS))
    roughness_local = float(rough_sector - rough_ref)

    result.update(
        {
            "deform_local": deform_local,
            "roughness_local": roughness_local,
            "valid": 1.0,
        }
    )
    return result

def get_npz_mask(npz: Mapping[str, np.ndarray], detection_id: int) -> np.ndarray:
    """Fetch one mask array from NPZ mapping using common detection-id key formats."""

    candidates = [f"d{int(detection_id)}", str(int(detection_id)), int(detection_id)]
    for key in candidates:
        try:
            if key in npz:  # type: ignore[operator]
                return np.asarray(npz[key])
        except TypeError:
            pass
    raise KeyError(f"Could not find mask for detection_id={detection_id}. Tried keys {candidates}")


def load_npz(path: Path) -> Mapping[str, np.ndarray]:
    """Load an NPZ file from ``path`` into an in-memory ``dict`` of arrays."""

    # np.load returns an NpzFile, which is a mapping-like object. We materialize
    # into a dict so the file can close safely.
    with np.load(path, allow_pickle=False) as data:
        return {k: np.asarray(data[k]) for k in data.files}


def infer_image_shape(
    bud_regions: pd.DataFrame,
    cell_regions: pd.DataFrame,
    image: Optional[np.ndarray],
) -> Tuple[int, int]:
    """Infer ``(H, W)`` from image data or region bounding boxes when image is missing."""

    if image is not None:
        if image.ndim == 2:
            return int(image.shape[0]), int(image.shape[1])
        if image.ndim == 3:
            return int(image.shape[-2]), int(image.shape[-1])
        if image.ndim == 4:
            return int(image.shape[-2]), int(image.shape[-1])
    max_y = int(max(bud_regions["y1"].max(), cell_regions["y1"].max()))
    max_x = int(max(bud_regions["x1"].max(), cell_regions["x1"].max()))
    return max_y, max_x


def load_image_movie(path: Optional[str], image_channel_index: int) -> Optional[np.ndarray]:
    """Load image movie array from TIFF path and return ``T x H x W`` float32 data."""

    if not path:
        return None
    if tifffile is None:
        warnings.warn("tifffile not installed; image-neck features will be zero.")
        return None
    p = Path(path)
    if not p.exists():
        warnings.warn(f"Image movie not found: {p}; image-neck features will be zero.")
        return None
    arr = tifffile.imread(str(p))
    arr = np.asarray(arr)

    # Accept common shapes: T,H,W or T,C,H,W or C,T,H,W.
    if arr.ndim == 4:
        # Your movies are usually T,C,H,W. If the second dimension is small,
        # assume channel axis = 1. Otherwise assume C,T,H,W.
        if arr.shape[1] <= 8:
            arr = arr[:, int(image_channel_index), :, :]
        elif arr.shape[0] <= 8:
            arr = arr[int(image_channel_index), :, :, :]
        else:
            raise ValueError(f"Cannot infer channel axis for image shape {arr.shape}")
    elif arr.ndim == 3:
        pass
    elif arr.ndim == 2:
        arr = arr[None, :, :]
    else:
        raise ValueError(f"Unsupported image movie shape: {arr.shape}")

    return arr.astype(np.float32, copy=False)


# -----------------------------------------------------------------------------
# Movie loading and indexing
# -----------------------------------------------------------------------------

def parse_detection_id_value(value: Any) -> Optional[int]:
    """Parse detection IDs exported either as integers or strings like 'd123'."""
    if pd.isna(value):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, float) and np.isfinite(value):
        return int(value)
    text = str(value).strip()
    if text == "":
        return None
    # Common exported format is d0, d1, ... matching NPZ keys.
    if text.lower().startswith("d"):
        text = text[1:]
    try:
        return int(float(text))
    except Exception:
        import re

        match = re.search(r"([0-9]+)", str(value))
        return int(match.group(1)) if match else None


def normalize_region_columns(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    """Validate, coerce, and normalize region CSV columns into integer schema."""

    df = df.copy()
    required = ["detection_id", "frame", id_col, "y0", "y1", "x0", "x1"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Region CSV missing columns {missing}. Found {list(df.columns)}")

    df["detection_id"] = df["detection_id"].map(parse_detection_id_value)
    numeric_required = ["frame", id_col, "y0", "y1", "x0", "x1"]
    for c in numeric_required:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=required)
    for c in required:
        df[c] = df[c].astype(int)
    return df


def load_movie_data(movie: str, movie_cfg: Mapping[str, Any], global_cfg: Mapping[str, Any]) -> MovieData:
    """Load one movie's regions, masks, optional legacy manual labels, and image stack.

    Training labels are normally applied after feature extraction via propagated ROI
    anchors (``label_candidates_from_centroid_anchors``). ``manual_csv`` is optional
    legacy input for scripts that still supply event-level ``manual_mother_cell_id``.
    """

    bud_regions = normalize_region_columns(pd.read_csv(movie_cfg["bud_regions_csv"]), "event_id")
    cell_regions = normalize_region_columns(pd.read_csv(movie_cfg["cell_regions_csv"]), "cell_id")
    bud_masks = load_npz(Path(movie_cfg["bud_masks_npz"]))
    cell_masks = load_npz(Path(movie_cfg["cell_masks_npz"]))

    manual_csv = movie_cfg.get("manual_csv")
    if manual_csv and Path(manual_csv).exists():
        manual = pd.read_csv(manual_csv)
    else:
        manual = pd.DataFrame()

    image = load_image_movie(movie_cfg.get("image_movie_tif"), int(global_cfg.get("image_channel_index", 0)))
    shape_hw = infer_image_shape(bud_regions, cell_regions, image)
    return MovieData(movie, bud_regions, cell_regions, bud_masks, cell_masks, manual, image, shape_hw)


def row_to_instance(row: pd.Series, masks: Mapping[str, np.ndarray], object_id_col: str) -> MaskInstance:
    """Convert one regions-table row plus NPZ masks into a ``MaskInstance``."""

    detection_id = int(row["detection_id"])
    return MaskInstance(
        frame=int(row["frame"]),
        object_id=int(row[object_id_col]),
        detection_id=detection_id,
        y0=int(row["y0"]),
        y1=int(row["y1"]),
        x0=int(row["x0"]),
        x1=int(row["x1"]),
        crop_mask=get_npz_mask(masks, detection_id),
    )


def build_instances_by_frame_and_id(
    regions: pd.DataFrame,
    masks: Mapping[str, np.ndarray],
    object_id_col: str,
) -> Dict[Tuple[int, int], MaskInstance]:
    """Index instances by ``(frame, object_id)`` for fast framewise lookup."""

    out: Dict[Tuple[int, int], MaskInstance] = {}
    for _, row in regions.iterrows():
        inst = row_to_instance(row, masks, object_id_col)
        out[(inst.frame, inst.object_id)] = inst
    return out


def first_frame_by_cell(cell_regions: pd.DataFrame) -> Dict[int, int]:
    """Return earliest observed frame index for each ``cell_id``."""

    return cell_regions.groupby("cell_id")["frame"].min().astype(int).to_dict()


def mother_track_confidence_up_to_frame(
    cell_regions: pd.DataFrame,
    candidate_cell_id: int,
    up_to_frame: int,
) -> float:
    """Minimum per-link confidence on the candidate track up to ``up_to_frame``."""
    if "link_confidence" not in cell_regions.columns:
        return 1.0
    sub = cell_regions.loc[
        (cell_regions["cell_id"] == int(candidate_cell_id))
        & (cell_regions["frame"] <= int(up_to_frame))
    ]
    vals = sub["link_confidence"].dropna()
    if vals.empty:
        return 1.0
    return float(vals.min())


def clean_manual_annotations(manual: pd.DataFrame, cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Normalize manual labels to ``event_id -> manual_mother_cell_id`` mapping table."""

    event_col = cfg.get("manual_event_col", "event_id")
    mother_col = cfg.get("manual_mother_col", "manual_mother_cell_id")
    status_col = cfg.get("annotation_status_col", "annotation_status")
    include = cfg.get("annotation_status_include", None)
    keep = cfg.get("manual_duplicate_keep", "last")

    if manual.empty:
        return pd.DataFrame(columns=[event_col, mother_col])
    if event_col not in manual.columns or mother_col not in manual.columns:
        raise ValueError(f"Manual CSV must contain {event_col!r} and {mother_col!r}")

    df = manual.copy()
    if include and status_col in df.columns:
        df = df[df[status_col].isin(include)]

    df[event_col] = pd.to_numeric(df[event_col], errors="coerce")
    df[mother_col] = pd.to_numeric(df[mother_col], errors="coerce")
    df = df.dropna(subset=[event_col, mother_col])
    df[event_col] = df[event_col].astype(int)
    df[mother_col] = df[mother_col].astype(int)

    if keep not in {"first", "last"}:
        keep = "last"
    df = df.drop_duplicates(subset=[event_col], keep=keep)
    return df[[event_col, mother_col]].rename(
        columns={event_col: "event_id", mother_col: "manual_mother_cell_id"}
    )


# -----------------------------------------------------------------------------
# Candidate generation
# -----------------------------------------------------------------------------

def event_bud_instances(data: MovieData, event_id: int) -> List[MaskInstance]:
    """Return all bud instances for ``event_id`` sorted by frame."""

    rows = data.bud_regions[data.bud_regions["event_id"] == int(event_id)].sort_values("frame")
    return [row_to_instance(row, data.bud_masks, "event_id") for _, row in rows.iterrows()]


def full_mask_for_instance(data: MovieData, inst: MaskInstance) -> np.ndarray:
    """Expand one cropped ``MaskInstance`` to full-frame boolean mask."""

    return paste_crop(inst, data.image_shape_hw)


# -----------------------------------------------------------------------------
# Feature extraction helpers
# -----------------------------------------------------------------------------

def get_bud_mask_at(data: MovieData, bud_by_frame: Dict[int, MaskInstance], frame: int) -> Optional[np.ndarray]:
    """Return full-frame bud mask at ``frame`` or ``None`` when unavailable/empty."""

    inst = bud_by_frame.get(int(frame))
    if inst is None:
        return None
    m = full_mask_for_instance(data, inst)
    return m if m.sum() > 0 else None


def get_cell_mask_at(
    data: MovieData,
    cell_by_key: Dict[Tuple[int, int], MaskInstance],
    frame: int,
    cell_id: int,
) -> Optional[np.ndarray]:
    """Return full-frame candidate cell mask for ``(frame, cell_id)``, else ``None``."""

    inst = cell_by_key.get((int(frame), int(cell_id)))
    if inst is None:
        return None
    m = full_mask_for_instance(data, inst)
    return m if m.sum() > 0 else None


def centroid_series_for_masks(masks: Sequence[Optional[np.ndarray]]) -> List[Optional[np.ndarray]]:
    """Convert a mask sequence to centroid sequence with ``None`` for missing masks."""

    return [mask_centroid(m) if m is not None else None for m in masks]


def motion_vector_from_centroids(centroids: Sequence[Optional[np.ndarray]]) -> Tuple[np.ndarray, bool]:
    """Return displacement from first to last valid centroid and a validity flag."""

    valid = [c for c in centroids if c is not None]
    if len(valid) < 2:
        return np.zeros(2, dtype=float), False
    return np.asarray(valid[-1], dtype=float) - np.asarray(valid[0], dtype=float), True


def line_of_sight_blocked_fraction(
    start_yx: np.ndarray,
    end_yx: np.ndarray,
    blocking_mask: np.ndarray,
    samples_per_px: float,
) -> float:
    """Sample a segment and return fraction of in-bounds samples blocked by mask."""

    dyx = end_yx - start_yx
    dist = float(np.linalg.norm(dyx))
    if dist <= EPS:
        return 0.0
    n = max(2, int(math.ceil(dist * samples_per_px)))
    hits = 0
    total = 0
    H, W = blocking_mask.shape
    for frac in np.linspace(0.0, 1.0, n):
        p = start_yx + frac * dyx
        y = int(round(float(p[0])))
        x = int(round(float(p[1])))
        if 0 <= y < H and 0 <= x < W:
            total += 1
            if blocking_mask[y, x]:
                hits += 1
    return float(hits / max(1, total))


def angular_sector_mask(
    shape_hw: Tuple[int, int],
    center_yx: np.ndarray,
    direction_yx: np.ndarray,
    half_angle_deg: float,
) -> np.ndarray:
    """Return boolean sector mask centered at ``center_yx`` and pointing ``direction_yx``."""

    H, W = shape_hw
    yy, xx = np.indices((H, W))
    vec_y = yy.astype(float) - float(center_yx[0])
    vec_x = xx.astype(float) - float(center_yx[1])
    base_angle = math.atan2(float(direction_yx[0]), float(direction_yx[1]))
    pix_angle = np.arctan2(vec_y, vec_x)
    diff = np.angle(np.exp(1j * (pix_angle - base_angle)))
    return np.abs(diff) <= math.radians(float(half_angle_deg))


def unit_vector(vec: np.ndarray) -> np.ndarray:
    """Return normalized copy of ``vec`` or zeros when norm is invalid/too small."""

    norm = float(np.linalg.norm(vec))
    if norm <= EPS or not np.isfinite(norm):
        return np.zeros(2, dtype=float)
    return np.asarray(vec, dtype=float) / norm


def point_inside_image(point_yx: np.ndarray, shape_hw: Tuple[int, int]) -> bool:
    """Check whether floating-point ``[y, x]`` lies inside image bounds."""

    y, x = float(point_yx[0]), float(point_yx[1])
    H, W = shape_hw
    return 0.0 <= y < H and 0.0 <= x < W


def nearest_inside_point(mask: np.ndarray, target_yx: np.ndarray) -> Optional[np.ndarray]:
    """Return nearest ``True`` pixel in ``mask`` to ``target_yx`` or ``None``."""

    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    pts = np.column_stack([ys.astype(float), xs.astype(float)])
    d2 = np.sum((pts - target_yx[None, :]) ** 2, axis=1)
    return pts[int(np.argmin(d2))]


def ray_boundary_point(mask: np.ndarray, center_yx: np.ndarray, direction_yx: np.ndarray) -> Optional[np.ndarray]:
    """Approximate the last inside-mask pixel along a ray from center."""
    direction = unit_vector(direction_yx)
    if np.linalg.norm(direction) <= EPS:
        return None
    H, W = mask.shape
    max_dist = float(np.hypot(H, W))
    last_inside: Optional[np.ndarray] = None
    for step in np.linspace(0.0, max_dist, int(max_dist) + 1):
        p = center_yx + step * direction
        y = int(round(float(p[0])))
        x = int(round(float(p[1])))
        if not (0 <= y < H and 0 <= x < W):
            break
        if mask[y, x]:
            last_inside = np.array([float(y), float(x)], dtype=float)
        elif last_inside is not None:
            break
    return last_inside


def local_boundary_normal_toward_bud(candidate_mask: np.ndarray, bud_centroid: np.ndarray) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Return bud-facing boundary point and outward normal.

    The normal is estimated as the vector from the candidate centroid to the
    boundary point. If that is degenerate, fall back to boundary-to-bud.
    """
    center = mask_centroid(candidate_mask)
    if center is None:
        return None, np.zeros(2, dtype=float)
    boundary = nearest_boundary_point(bud_centroid, candidate_mask)
    if boundary is None:
        return None, np.zeros(2, dtype=float)
    normal = unit_vector(boundary - center)
    if np.linalg.norm(normal) <= EPS:
        normal = unit_vector(bud_centroid - boundary)
    return boundary, normal


def sample_tube_values(
    image_frame: np.ndarray,
    start_yx: np.ndarray,
    end_yx: np.ndarray,
    *,
    half_width_px: int,
    samples_per_px: float,
    occlusion_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Sample image values in a narrow tube around a line segment.

    Returns sampled values and fraction of samples intersecting occlusion_mask.
    Nearest-neighbour sampling is used deliberately; these features are robust
    aggregate diagnostics, not subpixel image measurements.
    """
    vec = np.asarray(end_yx, dtype=float) - np.asarray(start_yx, dtype=float)
    dist = float(np.linalg.norm(vec))
    if dist <= EPS:
        return np.asarray([], dtype=float), 0.0
    direction = vec / dist
    perp = np.array([-direction[1], direction[0]], dtype=float)
    n_steps = max(2, int(math.ceil(dist * float(samples_per_px))))
    offsets = range(-int(half_width_px), int(half_width_px) + 1)
    H, W = image_frame.shape
    values: List[float] = []
    occ = 0
    total = 0
    for frac in np.linspace(0.0, 1.0, n_steps):
        base = start_yx + frac * vec
        for off in offsets:
            p = base + float(off) * perp
            y = int(round(float(p[0])))
            x = int(round(float(p[1])))
            if 0 <= y < H and 0 <= x < W:
                total += 1
                values.append(float(image_frame[y, x]))
                if occlusion_mask is not None and occlusion_mask[y, x]:
                    occ += 1
    occ_frac = float(occ / max(1, total))
    return np.asarray(values, dtype=float), occ_frac


def corridor_crossing_cost(
    image_frame: np.ndarray,
    boundary_yx: np.ndarray,
    normal_yx: np.ndarray,
    occlusion_mask: np.ndarray,
    interp_cfg: Mapping[str, Any],
) -> Tuple[float, float, bool]:
    """Robust cost of crossing a membrane along a local normal."""
    normal = unit_vector(normal_yx)
    if np.linalg.norm(normal) <= EPS:
        return 0.0, 1.0, False
    inner_px = float(interp_cfg.get("neck_corridor_inner_px", 5.0))
    outer_px = float(interp_cfg.get("neck_corridor_outer_px", 8.0))
    start = boundary_yx - inner_px * normal
    end = boundary_yx + outer_px * normal
    if not point_inside_image(start, image_frame.shape) or not point_inside_image(end, image_frame.shape):
        return 0.0, 1.0, False
    values, occ_frac = sample_tube_values(
        image_frame,
        start,
        end,
        half_width_px=int(interp_cfg.get("neck_corridor_half_width_px", 2)),
        samples_per_px=float(interp_cfg.get("neck_corridor_samples_per_px", 1.5)),
        occlusion_mask=occlusion_mask,
    )
    if values.size < int(interp_cfg.get("neck_min_ring_pixels", 8)):
        return 0.0, occ_frac, False
    percentile = float(interp_cfg.get("neck_corridor_cost_percentile", 90.0))
    cost = float(np.percentile(values, percentile))
    return cost, occ_frac, True


def corridor_neck_features_for_frame(
    image_frame: np.ndarray,
    candidate_mask: np.ndarray,
    bud_centroid: np.ndarray,
    occlusion_mask: np.ndarray,
    interp_cfg: Mapping[str, Any],
) -> Dict[str, float]:
    """Occlusion-corrected candidate-to-bud neck corridor feature.

    Biological question:
        Is the membrane crossing from candidate interior toward the bud easier
        than equivalent membrane crossings elsewhere on the same candidate?

    Measurement:
        1. Compute a robust edge-image cost along a narrow tube crossing the
           candidate membrane toward the bud.
        2. Compute reference crossing costs at non-bud-facing angles.
        3. Score ease = 1 - bud_facing_cost / reference_cost.
        4. Discount/mark invalid when the bud-facing corridor is occluded by
           unrelated cell masks.
    """
    result = {
        "ease": 0.0,
        "cost": 0.0,
        "reference_cost": 0.0,
        "occluded_fraction": 1.0,
        "valid": 0.0,
        "reference_n_valid": 0.0,
    }
    if candidate_mask.sum() == 0:
        return result
    center = mask_centroid(candidate_mask)
    if center is None:
        return result

    boundary, normal = local_boundary_normal_toward_bud(candidate_mask, bud_centroid)
    if boundary is None or np.linalg.norm(normal) <= EPS:
        return result

    bud_cost, bud_occ, bud_ok = corridor_crossing_cost(
        image_frame, boundary, normal, occlusion_mask, interp_cfg
    )
    result["cost"] = float(bud_cost)
    result["occluded_fraction"] = float(bud_occ)
    if not bud_ok:
        return result

    # Reference crossings on the same candidate. This corrects for frame-level
    # brightness, candidate-specific edge strength, and cell size.
    bud_angle = math.atan2(float(normal[0]), float(normal[1]))
    ref_costs: List[float] = []
    for delta_deg in interp_cfg.get("neck_reference_angles_deg", [-120, -90, -60, 60, 90, 120, 180]):
        angle = bud_angle + math.radians(float(delta_deg))
        ref_dir = np.array([math.sin(angle), math.cos(angle)], dtype=float)
        ref_boundary = ray_boundary_point(candidate_mask, center, ref_dir)
        if ref_boundary is None:
            continue
        # For reference sectors, heavy unrelated-cell occlusion should make that
        # control crossing unusable rather than inflate the reference cost.
        ref_cost, ref_occ, ref_ok = corridor_crossing_cost(
            image_frame, ref_boundary, ref_dir, occlusion_mask, interp_cfg
        )
        if ref_ok and ref_occ <= float(interp_cfg.get("neck_corridor_max_occluded_fraction", 0.35)):
            ref_costs.append(float(ref_cost))

    result["reference_n_valid"] = float(len(ref_costs))
    if len(ref_costs) < 2:
        return result

    reference_cost = float(np.median(ref_costs))
    result["reference_cost"] = reference_cost
    if not np.isfinite(reference_cost) or abs(reference_cost) <= EPS:
        return result

    raw_ease = clip01(1.0 - bud_cost / (reference_cost + EPS))
    occ_limit = float(interp_cfg.get("neck_corridor_max_occluded_fraction", 0.35))
    occ_discount = clip01(1.0 - bud_occ / max(EPS, occ_limit))
    result["ease"] = clip01(raw_ease * occ_discount)
    result["valid"] = float(bud_occ <= occ_limit)
    return result


def union_other_cell_masks(
    data: MovieData,
    cell_by_key: Dict[Tuple[int, int], MaskInstance],
    frame: int,
    exclude_cell_ids: Iterable[int],
) -> np.ndarray:
    """Union all cell masks in ``frame`` except IDs listed in ``exclude_cell_ids``."""

    exclude = set(int(x) for x in exclude_cell_ids)
    rows = data.cell_regions[data.cell_regions["frame"] == int(frame)]
    out = np.zeros(data.image_shape_hw, dtype=bool)
    for _, row in rows.iterrows():
        cell_id = int(row["cell_id"])
        if cell_id in exclude:
            continue
        inst = cell_by_key.get((int(frame), cell_id))
        if inst is not None:
            out |= full_mask_for_instance(data, inst)
    return out


# -----------------------------------------------------------------------------
# Main feature extraction
# -----------------------------------------------------------------------------

def candidate_deformation_features(
    data: MovieData,
    event_id: int,
    candidate_cell_id: int,
    bud_by_frame: Dict[int, MaskInstance],
    cell_by_key: Dict[Tuple[int, int], MaskInstance],
    interp_cfg: Mapping[str, Any],
    columns: Sequence[str] | None = None,
) -> Dict[str, float]:
    """Temporal candidate-boundary deformation features.

    Biological question:
        Does this candidate change shape near the future bud site before and
        during budding?

    This feature family is intentionally relative to the bud-facing sector, not
    absolute image orientation. It measures:
      - local radial protrusion at the bud-facing boundary sector;
      - local roughness / irregularity near that sector;
      - global circularity changes;
      - global axis-ratio changes;
      - major-axis alignment relative to the bud-site direction;
      - correlation between local deformation and bud growth.
    """
    feature_names = FEATURE_FAMILIES["candidate_deformation"]
    want = set(columns) if columns is not None else set(feature_names)
    zero = {c: 0.0 for c in want}

    if not bool(interp_cfg.get("deformation_enabled", True)):
        return zero

    if not bud_by_frame:
        return zero

    t_birth = min(bud_by_frame)
    birth_bmask = get_bud_mask_at(data, bud_by_frame, t_birth)
    birth_cmask = get_cell_mask_at(data, cell_by_key, t_birth, candidate_cell_id)
    if birth_bmask is None or birth_cmask is None:
        return zero

    birth_bud_centroid = mask_centroid(birth_bmask)
    birth_candidate_centroid = mask_centroid(birth_cmask)
    if birth_bud_centroid is None or birth_candidate_centroid is None:
        return zero

    birth_boundary, birth_normal = local_boundary_normal_toward_bud(
        birth_cmask,
        birth_bud_centroid,
    )
    if birth_boundary is None or float(np.linalg.norm(birth_normal)) <= EPS:
        return zero

    # The bud-site angle is fixed from the birth frame. We do NOT export this
    # absolute angle; it is only used internally to define a relative sector.
    bud_site_angle = float(math.atan2(float(birth_normal[0]), float(birth_normal[1])))

    pre_n = int(interp_cfg.get("deformation_pre_frames", 4))
    post_n = int(interp_cfg.get("deformation_post_frames", 4))
    early_frames = list(range(t_birth, t_birth + post_n + 1))
    pre_frames = list(range(max(0, t_birth - pre_n), t_birth))
    all_frames = pre_frames + early_frames

    sector_half_angle = float(interp_cfg.get("deformation_sector_half_angle_deg", 45.0))
    min_sector_px = int(interp_cfg.get("deformation_min_sector_boundary_pixels", 5))
    min_ref_px = int(interp_cfg.get("deformation_min_reference_boundary_pixels", 12))

    records: List[Dict[str, float]] = []

    for frame in all_frames:
        cmask = get_cell_mask_at(data, cell_by_key, frame, candidate_cell_id)
        if cmask is None or cmask.sum() <= 0:
            records.append(
                {
                    "frame": float(frame),
                    "is_pre": float(frame < t_birth),
                    "is_birth": float(frame == t_birth),
                    "is_early": float(frame >= t_birth),
                    "valid": 0.0,
                    "deform_local": 0.0,
                    "roughness_local": 0.0,
                    "circularity": 0.0,
                    "axis_ratio": 1.0,
                    "axis_alignment": 0.0,
                    "bud_area": 0.0,
                    "bud_present": 0.0,
                }
            )
            continue

        radial = boundary_radial_deformation_stats(
            cmask,
            bud_site_angle_rad=bud_site_angle,
            sector_half_angle_deg=sector_half_angle,
            min_sector_pixels=min_sector_px,
            min_reference_pixels=min_ref_px,
        )

        circularity = mask_circularity(cmask)
        axis = mask_axis_properties(cmask)
        axis_alignment = (
            major_axis_alignment_to_bud(axis["orientation_rad"], bud_site_angle)
            if axis["valid"] > 0
            else 0.0
        )

        bmask = get_bud_mask_at(data, bud_by_frame, frame)
        bud_area = float(bmask.sum()) if bmask is not None else 0.0
        bud_present = float(bmask is not None and bmask.sum() > 0)

        records.append(
            {
                "frame": float(frame),
                "is_pre": float(frame < t_birth),
                "is_birth": float(frame == t_birth),
                "is_early": float(frame >= t_birth),
                "valid": float(radial["valid"]),
                "deform_local": float(radial["deform_local"]),
                "roughness_local": float(radial["roughness_local"]),
                "circularity": float(circularity),
                "axis_ratio": float(axis["axis_ratio"]),
                "axis_alignment": float(axis_alignment),
                "bud_area": float(bud_area),
                "bud_present": bud_present,
            }
        )

    if not records:
        return zero

    rec = pd.DataFrame(records)

    valid = rec["valid"].to_numpy(dtype=float) > 0
    valid_fraction = float(np.mean(valid)) if len(valid) else 0.0

    min_valid = int(interp_cfg.get("deformation_min_valid_frames", 2))
    if int(valid.sum()) < min_valid:
        if "candidate_deformation_valid_fraction" in want:
            zero["candidate_deformation_valid_fraction"] = valid_fraction
        return zero

    def values(col: str, mask: np.ndarray | pd.Series) -> List[float]:
        """Return finite values from ``col`` on rows selected by ``mask`` and validity."""

        m = np.asarray(mask, dtype=bool) & valid
        return rec.loc[m, col].astype(float).tolist()

    birth_mask = rec["is_birth"].to_numpy(dtype=float) > 0
    pre_mask = rec["is_pre"].to_numpy(dtype=float) > 0
    early_mask = rec["is_early"].to_numpy(dtype=float) > 0

    deform_birth = safe_mean(values("deform_local", birth_mask))
    deform_pre_mean = safe_mean(values("deform_local", pre_mask))
    deform_early_mean = safe_mean(values("deform_local", early_mask))
    deform_all = values("deform_local", np.ones(len(rec), dtype=bool))

    rough_birth = safe_mean(values("roughness_local", birth_mask))
    rough_pre_mean = safe_mean(values("roughness_local", pre_mask))
    rough_early_mean = safe_mean(values("roughness_local", early_mask))

    circ_birth = safe_mean(values("circularity", birth_mask))
    circ_pre_mean = safe_mean(values("circularity", pre_mask))
    circ_early_mean = safe_mean(values("circularity", early_mask))

    axis_ratio_birth = safe_mean(values("axis_ratio", birth_mask), default=1.0)
    axis_ratio_pre_mean = safe_mean(values("axis_ratio", pre_mask), default=1.0)
    axis_ratio_early_mean = safe_mean(values("axis_ratio", early_mask), default=1.0)

    align_birth = safe_mean(values("axis_alignment", birth_mask))
    align_pre_mean = safe_mean(values("axis_alignment", pre_mask))
    align_early_mean = safe_mean(values("axis_alignment", early_mask))

    # Correlate bud area and local deformation only on frames where bud is present
    # and the candidate deformation measurement is valid.
    corr_mask = (
        valid
        & (rec["bud_present"].to_numpy(dtype=float) > 0)
        & np.isfinite(rec["bud_area"].to_numpy(dtype=float))
        & np.isfinite(rec["deform_local"].to_numpy(dtype=float))
    )
    corr, corr_valid = safe_corr(
        rec.loc[corr_mask, "bud_area"].astype(float).tolist(),
        rec.loc[corr_mask, "deform_local"].astype(float).tolist(),
        min_n=int(interp_cfg.get("deformation_corr_min_frames", 3)),
    )

    full = {
        "candidate_deformation_valid_fraction": clip01(valid_fraction),

        "deform_local_birth": float(deform_birth),
        "deform_local_pre_mean": float(deform_pre_mean),
        "deform_local_early_mean": float(deform_early_mean),
        "deform_local_pre_to_birth_delta": float(deform_birth - deform_pre_mean),
        "deform_local_pre_to_early_delta": float(deform_early_mean - deform_pre_mean),
        "deform_local_max": safe_max(deform_all),
        "deform_local_slope": linear_slope(deform_all),

        "deform_local_roughness_birth": float(rough_birth),
        "deform_local_roughness_pre_to_early_delta": float(rough_early_mean - rough_pre_mean),

        "shape_circularity_birth": clip01(circ_birth),
        # Higher means the candidate became less circular during early budding.
        "shape_circularity_drop_pre_to_early": float(circ_pre_mean - circ_early_mean),

        "shape_axis_ratio_birth": float(axis_ratio_birth),
        "shape_axis_ratio_pre_to_early_delta": float(axis_ratio_early_mean - axis_ratio_pre_mean),

        "shape_major_axis_bud_alignment_birth": clip01(align_birth),
        "shape_major_axis_bud_alignment_early_mean": clip01(align_early_mean),
        "shape_major_axis_bud_alignment_pre_to_early_delta": float(align_early_mean - align_pre_mean),

        "deform_local_bud_area_corr": float(corr),
        "deform_local_bud_area_corr_valid": float(corr_valid),
    }
    return {k: full.get(k, 0.0) for k in want}

def extract_features_for_event_candidate(
    data: MovieData,
    event_id: int,
    candidate_cell_id: int,
    interp_cfg: Mapping[str, Any],
) -> Dict[str, float]:
    """Extract all interpretable features for one ``(event_id, candidate_cell_id)`` pair."""

    bud_insts = event_bud_instances(data, event_id)
    if not bud_insts:
        return {c: 0.0 for c in ALL_FEATURE_COLUMNS}

    bud_by_frame = {inst.frame: inst for inst in bud_insts}
    cell_by_key = build_instances_by_frame_and_id(data.cell_regions, data.cell_masks, "cell_id")

    deformation_features = candidate_deformation_features(
        data,
        event_id,
        candidate_cell_id,
        bud_by_frame,
        cell_by_key,
        interp_cfg,
    )

    first_frames = first_frame_by_cell(data.cell_regions)

    t_birth = min(bud_by_frame)
    t_end = max(bud_by_frame)
    early_n = int(interp_cfg.get("early_window_frames", 4))
    motion_future = int(interp_cfg.get("motion_future_frames", 3))
    boundary_ref = float(interp_cfg.get("boundary_distance_reference_px", 12.0))
    age_ref = float(interp_cfg.get("mature_age_reference_frames", 20.0))
    area_ref = float(interp_cfg.get("area_reference_px", 700.0))
    area_min = float(interp_cfg.get("area_min_plausible_px", 150.0))
    area_max = float(interp_cfg.get("area_max_plausible_px", 3000.0))

    all_frames = sorted(bud_by_frame.keys())
    early_frames = all_frames[:early_n]

    overlap_fracs: List[float] = []
    band_fracs: List[float] = []
    boundary_dists: List[float] = []
    bud_centroids: List[Optional[np.ndarray]] = []
    candidate_centroids: List[Optional[np.ndarray]] = []

    for frame in all_frames:
        bmask = get_bud_mask_at(data, bud_by_frame, frame)
        cmask = get_cell_mask_at(data, cell_by_key, frame, candidate_cell_id)
        if bmask is None or cmask is None:
            overlap_fracs.append(0.0)
            band_fracs.append(0.0)
            boundary_dists.append(float("nan"))
            bud_centroids.append(mask_centroid(bmask) if bmask is not None else None)
            candidate_centroids.append(mask_centroid(cmask) if cmask is not None else None)
            continue

        b_area = float(max(1, bmask.sum()))
        overlap_fracs.append(float((bmask & cmask).sum()) / b_area)

        band = boundary_band(
            cmask,
            inner_iters=int(interp_cfg.get("boundary_band_inner_iters", 1)),
            outer_iters=int(interp_cfg.get("boundary_band_outer_iters", 3)),
        )
        band_fracs.append(float((bmask & band).sum()) / b_area)

        bc = mask_centroid(bmask)
        cc = mask_centroid(cmask)
        bud_centroids.append(bc)
        candidate_centroids.append(cc)
        if bc is not None:
            boundary_dists.append(distance_to_mask_boundary(bc, cmask))
        else:
            boundary_dists.append(float("nan"))

    early_overlap = [overlap_fracs[all_frames.index(f)] for f in early_frames if f in all_frames]
    early_band = [band_fracs[all_frames.index(f)] for f in early_frames if f in all_frames]
    early_dists = [boundary_dists[all_frames.index(f)] for f in early_frames if f in all_frames]

    birth_idx = all_frames.index(t_birth)
    birth_bmask = get_bud_mask_at(data, bud_by_frame, t_birth)
    birth_cmask = get_cell_mask_at(data, cell_by_key, t_birth, candidate_cell_id)
    birth_bud_centroid = mask_centroid(birth_bmask) if birth_bmask is not None else None
    birth_candidate_centroid = mask_centroid(birth_cmask) if birth_cmask is not None else None

    birth_boundary_dist = boundary_dists[birth_idx] if birth_idx < len(boundary_dists) else float("nan")
    birth_band_overlap = band_fracs[birth_idx] if birth_idx < len(band_fracs) else 0.0
    early_boundary_mean = safe_mean(early_dists, default=boundary_ref)
    early_boundary_min = float(np.nanmin(early_dists)) if np.isfinite(early_dists).any() else boundary_ref
    boundary_slope = linear_slope(boundary_dists)

    # Motion windows use first to last valid centroid within a short future window.
    # The biological question is not merely "does the bud move?", but:
    # "does the bud move/grow outward through this candidate's local boundary?"
    motion_frames = list(range(t_birth, t_birth + motion_future + 1))
    bud_motion_masks = [get_bud_mask_at(data, bud_by_frame, f) for f in motion_frames]
    cand_motion_masks = [get_cell_mask_at(data, cell_by_key, f, candidate_cell_id) for f in motion_frames]
    bud_motion_vec, bud_motion_has_frames = motion_vector_from_centroids(centroid_series_for_masks(bud_motion_masks))
    candidate_motion_vec, candidate_motion_has_frames = motion_vector_from_centroids(centroid_series_for_masks(cand_motion_masks))
    relative_motion_vec = bud_motion_vec - candidate_motion_vec

    if birth_bud_centroid is not None and birth_candidate_centroid is not None:
        candidate_to_bud = birth_bud_centroid - birth_candidate_centroid
        centroid_dist = float(np.linalg.norm(candidate_to_bud))
    else:
        candidate_to_bud = np.zeros(2, dtype=float)
        centroid_dist = boundary_ref

    if birth_bmask is not None and birth_cmask is not None and birth_bud_centroid is not None:
        _, boundary_normal = local_boundary_normal_toward_bud(birth_cmask, birth_bud_centroid)
        if np.linalg.norm(boundary_normal) <= EPS:
            boundary_normal = unit_vector(candidate_to_bud)
    else:
        boundary_normal = unit_vector(candidate_to_bud)

    rel_dot = cosine_similarity(relative_motion_vec, boundary_normal)
    relative_motion_mag = float(np.linalg.norm(relative_motion_vec))
    normal_component = float(np.dot(relative_motion_vec, boundary_normal)) if np.linalg.norm(boundary_normal) > EPS else 0.0
    tangential_mag = float(max(0.0, relative_motion_mag * relative_motion_mag - normal_component * normal_component) ** 0.5)

    # Explicit validity: tiny bud centroid jitter should not become biological evidence.
    bud_displacement = float(np.linalg.norm(bud_motion_vec))
    cand_areas = np.asarray([float(m.sum()) for m in cand_motion_masks if m is not None and m.sum() > 0], dtype=float)
    cand_area_cv = float(cand_areas.std() / (cand_areas.mean() + EPS)) if cand_areas.size >= 2 else 0.0
    motion_validity = float(
        bud_motion_has_frames
        and candidate_motion_has_frames
        and bud_displacement >= float(interp_cfg.get("motion_min_bud_displacement_px", 1.0))
        and cand_area_cv <= float(interp_cfg.get("motion_max_candidate_area_cv", 0.35))
        and np.linalg.norm(boundary_normal) > EPS
    )

    candidate_area_birth = float(birth_cmask.sum()) if birth_cmask is not None else 0.0
    age_frames = float(t_birth - int(first_frames.get(int(candidate_cell_id), t_birth)))
    mother_age_track_confidence = mother_track_confidence_up_to_frame(
        data.cell_regions, int(candidate_cell_id), int(t_birth)
    )

    # Occlusion/line of sight at birth.
    blocked_fraction = 0.0
    if birth_bmask is not None and birth_cmask is not None and birth_bud_centroid is not None:
        start = nearest_boundary_point(birth_bud_centroid, birth_cmask)
        if start is not None:
            blockers = union_other_cell_masks(
                data,
                cell_by_key,
                t_birth,
                exclude_cell_ids=[candidate_cell_id],
            )
            # Do not let the bud itself count as an occluder.
            blockers = blockers & ~birth_bmask
            blocked_fraction = line_of_sight_blocked_fraction(
                start,
                birth_bud_centroid,
                blockers,
                samples_per_px=float(interp_cfg.get("line_of_sight_samples_per_px", 1.5)),
            )

    # Neck corridor features. These replace the earlier simple "dim ring sector"
    # proxy with the biological question: is there a lower-cost corridor through
    # the candidate-facing membrane toward the bud, corrected for occlusion?
    neck_ease_values: List[float] = []
    neck_cost_values: List[float] = []
    neck_ref_cost_values: List[float] = []
    neck_occ_values: List[float] = []
    neck_valid_values: List[float] = []
    neck_ref_n_values: List[float] = []
    early_neck_ease_values: List[float] = []
    post_neck_ease_values: List[float] = []
    image_enabled = bool(interp_cfg.get("image_neck_enabled", True)) and data.image is not None
    if image_enabled and birth_bud_centroid is not None:
        post_frames = list(range(t_birth, t_end + int(interp_cfg.get("neck_window_post_frames", 4)) + 1))
        for frame in post_frames:
            if frame < 0 or frame >= data.image.shape[0]:
                continue
            cmask = get_cell_mask_at(data, cell_by_key, frame, candidate_cell_id)
            if cmask is None:
                continue
            bmask = get_bud_mask_at(data, bud_by_frame, frame)
            bc = mask_centroid(bmask) if bmask is not None else birth_bud_centroid
            if bc is None:
                continue
            blockers = union_other_cell_masks(
                data,
                cell_by_key,
                frame,
                exclude_cell_ids=[candidate_cell_id],
            )
            # Do not let the bud itself count as an occluder. If a known daughter
            # mask is available later, it can also be excluded here.
            if bmask is not None:
                blockers = blockers & ~bmask
            nf = corridor_neck_features_for_frame(
                data.image[frame],
                cmask,
                bc,
                blockers,
                interp_cfg,
            )
            neck_ease_values.append(float(nf["ease"]))
            neck_cost_values.append(float(nf["cost"]))
            neck_ref_cost_values.append(float(nf["reference_cost"]))
            neck_occ_values.append(float(nf["occluded_fraction"]))
            neck_valid_values.append(float(nf["valid"]))
            neck_ref_n_values.append(float(nf["reference_n_valid"]))
            if frame in early_frames:
                early_neck_ease_values.append(float(nf["ease"]))
            if frame > t_end:
                post_neck_ease_values.append(float(nf["ease"]))

    birth_boundary_distance_norm = clip01(1.0 - birth_boundary_dist / boundary_ref)
    early_boundary_mean_norm = clip01(1.0 - early_boundary_mean / boundary_ref)
    early_boundary_min_norm = clip01(1.0 - early_boundary_min / boundary_ref)
    positive_slope_norm = clip01(boundary_slope / boundary_ref)

    # Area plausibility as a triangular-ish prior: full score in plausible range,
    # taper outside using the reference area.
    if area_min <= candidate_area_birth <= area_max:
        area_plaus = 1.0
    elif candidate_area_birth < area_min:
        area_plaus = clip01(candidate_area_birth / max(EPS, area_min))
    else:
        area_plaus = clip01(1.0 - (candidate_area_birth - area_max) / max(EPS, area_ref))

    contact_support = clip01(
        0.35 * safe_max(early_overlap)
        + 0.25 * safe_mean(early_overlap)
        + 0.20 * safe_mean(early_band)
        + 0.20 * early_boundary_min_norm
    )

    features = {
        # Contact / geometry
        "early_bud_overlap_mean": safe_mean(early_overlap),
        "early_bud_overlap_max": safe_max(early_overlap),
        "early_bud_overlap_positive_fraction": positive_fraction(early_overlap),
        "lifetime_bud_overlap_mean": safe_mean(overlap_fracs),
        "lifetime_bud_overlap_max": safe_max(overlap_fracs),
        "lifetime_bud_overlap_positive_fraction": positive_fraction(overlap_fracs),
        "birth_band_overlap": birth_band_overlap,
        "early_band_overlap_mean": safe_mean(early_band),
        "birth_boundary_distance_norm": birth_boundary_distance_norm,
        "early_boundary_distance_mean_norm": early_boundary_mean_norm,
        "early_boundary_distance_min_norm": early_boundary_min_norm,
        "boundary_distance_slope_norm": positive_slope_norm,
        "early_close_then_separating": clip01(early_boundary_min_norm * positive_slope_norm),
        "centroid_proximity_norm": clip01(1.0 - centroid_dist / (4.0 * boundary_ref)),
        "contact_support": contact_support,
        # Motion
        "motion_validity": motion_validity,
        "relative_outward_motion_support": motion_validity * clip01(max(rel_dot, 0.0)),
        "relative_inward_motion_contradiction": motion_validity * clip01(max(-rel_dot, 0.0)),
        "relative_tangential_motion_norm": motion_validity * clip01(tangential_mag / boundary_ref),
        "bud_motion_magnitude_norm": clip01(float(np.linalg.norm(bud_motion_vec)) / boundary_ref),
        "candidate_motion_magnitude_norm": clip01(float(np.linalg.norm(candidate_motion_vec)) / boundary_ref),
        "relative_motion_magnitude_norm": clip01(float(np.linalg.norm(relative_motion_vec)) / boundary_ref),
        "motion_boundary_normal_y": float(boundary_normal[0]) if np.linalg.norm(boundary_normal) > EPS else 0.0,
        "motion_boundary_normal_x": float(boundary_normal[1]) if np.linalg.norm(boundary_normal) > EPS else 0.0,
        # Mother plausibility
        "mother_age_norm": clip01(age_frames / max(EPS, age_ref)),
        "mother_age_track_confidence": float(mother_age_track_confidence),
        "candidate_too_young_penalty": clip01(1.0 - age_frames / max(EPS, age_ref)),
        "candidate_area_birth_norm": clip01(candidate_area_birth / max(EPS, area_ref)),
        "candidate_area_plausibility": area_plaus,
        # Image / neck
        "neck_corridor_ease_mean": safe_mean(neck_ease_values),
        "neck_corridor_ease_max": safe_max(neck_ease_values),
        "neck_corridor_persistent_fraction": positive_fraction(
            neck_ease_values,
            eps=float(interp_cfg.get("neck_corridor_persistence_threshold", 0.10)),
        ),
        "neck_corridor_occluded_fraction_mean": safe_mean(neck_occ_values, default=1.0),
        "neck_corridor_valid_frame_fraction": safe_mean(neck_valid_values),
        "early_neck_corridor_ease_mean": safe_mean(early_neck_ease_values),
        "post_birth_neck_corridor_ease_mean": safe_mean(post_neck_ease_values),
        "neck_corridor_cost_mean": safe_mean(neck_cost_values),
        "neck_reference_cost_mean": safe_mean(neck_ref_cost_values),
        "neck_reference_n_valid_mean": safe_mean(neck_ref_n_values),
        "line_of_sight_blocked_fraction": clip01(blocked_fraction),
        "line_of_sight_clear_fraction": clip01(1.0 - blocked_fraction),
    }

    features.update(deformation_features)

    from pipeline.derivative_coupling_temporal import extract_derivative_coupling_temporal_features

    features.update(
        extract_derivative_coupling_temporal_features(
            data,
            event_id=int(event_id),
            candidate_cell_id=int(candidate_cell_id),
            t_birth=int(t_birth),
            cfg=interp_cfg,
        )
    )

    # Ensure stable schema.
    return {c: float(features.get(c, 0.0)) for c in ALL_FEATURE_COLUMNS}


from .candidate_generation import candidate_cells_for_event  # noqa: E402


def build_candidate_feature_table(
    data: MovieData,
    cfg: Mapping[str, Any],
    interp_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Build per-event candidate feature rows with labels and shortlist metadata."""
    from .candidate_table_build import (
        collect_candidate_row_tasks,
        extract_candidate_rows,
        log_candidate_build_stats,
    )

    tasks, stats = collect_candidate_row_tasks(data, cfg, interp_cfg)
    rows = extract_candidate_rows(data, cfg, interp_cfg, tasks)
    log_candidate_build_stats(data.movie, stats)
    return pd.DataFrame(rows)



# -----------------------------------------------------------------------------
# Public feature-extraction API
# -----------------------------------------------------------------------------

def load_config(path: Path | str) -> Dict[str, Any]:
    """Load a JSON or YAML config file.

    JSON is always supported. YAML requires PyYAML. The returned object is a
    mutable dictionary so callers can merge/override values before extraction.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        if yaml is None:
            raise RuntimeError("YAML config requested but PyYAML is not installed. Install with: pip install pyyaml")
        with p.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return dict(data or {})
    return load_json(p)


def merged_interpretable_config(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Return DEFAULT_INTERPRETABLE updated with interpretable + derivative settings."""
    interp_cfg = dict(DEFAULT_INTERPRETABLE)
    interp_cfg.update(cfg.get("interpretable_features", {}))
    deriv_cfg = dict(DEFAULT_DERIV_COUPLING)
    deriv_cfg.update(cfg.get("derivative_coupling", {}))
    interp_cfg.update(deriv_cfg)
    return interp_cfg


def build_feature_tables_from_config(
    cfg: Mapping[str, Any],
    *,
    movies: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Build an interpretable candidate-feature table for all configured movies.

    Parameters
    ----------
    cfg:
        Experiment/config dictionary containing at least ``raw_movies`` and the
        annotation-column settings used by ``clean_manual_annotations``.
    movies:
        Optional subset of movie names to process. If omitted, all entries under
        ``cfg['raw_movies']`` are processed.

    Returns
    -------
    pandas.DataFrame
        One row per event-candidate pair, with metadata columns plus all
        feature columns listed in ``ALL_FEATURE_COLUMNS``.
    """
    interp_cfg = merged_interpretable_config(cfg)
    raw_movies = cfg.get("raw_movies", {})
    if not raw_movies:
        raise ValueError("Config contains no raw_movies")

    selected = list(movies) if movies is not None else list(raw_movies.keys())
    tables: List[pd.DataFrame] = []
    for movie in selected:
        if movie not in raw_movies:
            raise KeyError(f"Movie {movie!r} not found in cfg['raw_movies']")
        data = load_movie_data(movie, raw_movies[movie], cfg)
        table = build_candidate_feature_table(data, cfg, interp_cfg)
        tables.append(table)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def write_feature_metadata(out_dir: Path | str) -> None:
    """Write feature family metadata to ``feature_columns.json``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "version": "interpretable_v2",
        "feature_families": FEATURE_FAMILIES,
        "all_feature_columns": ALL_FEATURE_COLUMNS,
        "notes": {
            "higher_is_better_or_supportive": [
                c for c in ALL_FEATURE_COLUMNS
                if not c.endswith("penalty") and "contradiction" not in c and "blocked" not in c
            ],
            "lower_or_negative_evidence": [
                c for c in ALL_FEATURE_COLUMNS
                if c.endswith("penalty") or "contradiction" in c or "blocked" in c
            ],
            "context_or_validity_features": [
                "motion_validity",
                "relative_tangential_motion_norm",
                "bud_motion_magnitude_norm",
                "candidate_motion_magnitude_norm",
                "relative_motion_magnitude_norm",
                "motion_boundary_normal_y",
                "motion_boundary_normal_x",
                "candidate_area_birth_norm",
                "neck_corridor_valid_frame_fraction",
                "neck_reference_cost_mean",
                "neck_reference_n_valid_mean",
            ],
        },
    }
    with (out / "feature_columns.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def write_candidate_features_from_config(
    config_path: Path | str,
    out_dir: Path | str,
    *,
    movies: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Load config, build candidate features, and write CSV + metadata.

    Returns the DataFrame after writing:
    - ``interpretable_candidates.csv``
    - ``feature_columns.json``
    """
    cfg = load_config(config_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = build_feature_tables_from_config(cfg, movies=movies)
    if table.empty:
        raise RuntimeError("No candidate rows were produced. Check input paths and candidate generation settings.")
    table.to_csv(out / "interpretable_candidates.csv", index=False)
    write_feature_metadata(out)
    return table


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for config path, output directory, and movie subset."""

    parser = argparse.ArgumentParser(description="Build interpretable_v2 mother-candidate features.")
    parser.add_argument("--config", required=True, type=Path, help="JSON/YAML config containing raw_movies")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument("--movies", nargs="*", default=None, help="Optional movie subset, e.g. mov1 mov2")
    return parser.parse_args()


def main() -> None:
    """CLI entry point that writes candidate-feature CSV and metadata artifacts."""

    args = parse_args()
    table = write_candidate_features_from_config(args.config, args.out, movies=args.movies)
    print(f"Wrote {len(table)} candidate rows to {args.out / 'interpretable_candidates.csv'}")
    print(f"Wrote feature metadata to {args.out / 'feature_columns.json'}")


if __name__ == "__main__":
    main()
