"""Post-TrackPy crop-based TAP residual mask refinement.

Production budding masks (heavy Gaussian blur) keep reliable centroids but shrink
over time and look circular. After TrackPy linking, re-threshold the TAP residual
inside a centroid-centered crop around each detection, seeded by the production
mask component, so masks can follow growing bud shape without changing event IDs.
"""

from __future__ import annotations

import logging
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from skimage import measure, morphology
from skimage.filters import threshold_otsu, threshold_sauvola

from .config import BudExtractionConfig, FeaturePreprocessConfig
from .step3_preprocess_features import (
    _detail_shape_config,
    _resolve_tap_threshold_settings,
    filter_binary_mask_by_shape,
)
from .tap_residual_bud_extraction import (
    blur_residual_stack,
    compute_tap_residual,
    select_detail_components_by_seed,
    threshold_blurred_stack,
)

logger = logging.getLogger(__name__)

from .crop_detail_approaches import POST_TRACK_DETAIL_MODES

DETAIL_CROP_THRESHOLD_MODES = tuple(
    mode for mode in POST_TRACK_DETAIL_MODES if mode not in ("none", "disabled")
)


def _equivalent_radius(area: float) -> float:
    area = max(float(area), 1.0)
    return math.sqrt(area / math.pi)


def _event_max_areas(regions: pd.DataFrame) -> dict[int, float]:
    if regions.empty or "event_id" not in regions.columns:
        return {}
    areas = pd.to_numeric(regions["area"], errors="coerce").fillna(0.0)
    grouped = regions.assign(_area=areas).groupby("event_id")["_area"].max()
    return {int(k): float(v) for k, v in grouped.items()}


def _crop_half_size_px(
    row: pd.Series,
    *,
    event_max_areas: dict[int, float],
    config: BudExtractionConfig | FeaturePreprocessConfig,
) -> int:
    """Centroid-centered square half-width from track area and detail max area."""
    area = float(row.get("area", 0) or 0)
    event_id = int(row["event_id"]) if "event_id" in row and pd.notna(row["event_id"]) else -1
    track_max = float(event_max_areas.get(event_id, area))
    detail_max = float(
        getattr(config, "tap_residual_detail_max_region_area", None)
        or config.max_region_area
        or 500
    )
    r_track = _equivalent_radius(max(track_max, area, 1.0))
    r_detail = _equivalent_radius(detail_max)
    margin = int(getattr(config, "tap_residual_detail_crop_margin_px", 10))
    half_min = int(getattr(config, "tap_residual_detail_crop_half_min_px", 24))
    half_max = int(getattr(config, "tap_residual_detail_crop_half_max_px", 32))
    half = int(round(max(2.0 * r_track, 1.5 * r_detail) + margin))
    return int(np.clip(half, half_min, half_max))


def _centroid_square_crop_bounds(
    cx: float,
    cy: float,
    *,
    half: int,
    height: int,
    width: int,
) -> tuple[int, int, int, int]:
    """Square crop centered on production centroid, clipped to image bounds."""
    icx = int(round(float(cx)))
    icy = int(round(float(cy)))
    cy0 = max(0, icy - half)
    cy1 = min(height, icy + half)
    cx0 = max(0, icx - half)
    cx1 = min(width, icx + half)
    return cy0, cy1, cx0, cx1


def _padded_crop_bounds(
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    *,
    height: int,
    width: int,
    pad_px: int,
    pad_fraction: float,
) -> tuple[int, int, int, int]:
    """Legacy bbox padding (used when centroid crop disabled)."""
    bh = max(1, y1 - y0)
    bw = max(1, x1 - x0)
    pad_y = max(int(pad_px), int(round(bh * pad_fraction)))
    pad_x = max(int(pad_px), int(round(bw * pad_fraction)))
    return (
        max(0, y0 - pad_y),
        min(height, y1 + pad_y),
        max(0, x0 - pad_x),
        min(width, x1 + pad_x),
    )


def threshold_detail_crop(
    residual_crop: np.ndarray,
    config: BudExtractionConfig | FeaturePreprocessConfig,
) -> np.ndarray:
    """
    Threshold a TAP residual crop using a local/adaptive method.

    Modes
    -----
    crop_percentile
        Brightest ``tap_residual_detail_threshold_percentile`` % of crop pixels.
    crop_otsu
        Otsu on bright residual ``max(residual, 0)``.
    sauvola
        Per-pixel Sauvola threshold on bright residual.
    local_mean
        ``residual - local_mean > k * local_std`` (local TAP-style).
    blur_percentile
        Legacy light Gaussian blur + frame/stack percentile threshold.
    """
    residual_crop = np.asarray(residual_crop, dtype=np.float32)
    mode = str(
        getattr(config, "tap_residual_detail_crop_threshold_mode", None)
        or getattr(config, "tap_residual_detail_threshold_mode", None)
        or "crop_percentile"
    )
    bright = np.clip(residual_crop, 0.0, None)

    if mode == "crop_percentile":
        _, pct = _resolve_tap_threshold_settings(config, role="detail")
        survival = float(pct)
        if not (0.0 < survival < 100.0):
            raise ValueError(f"detail survival percentile must be in (0, 100), got {survival}")
        cutoff = 100.0 - survival
        threshold = float(np.percentile(bright, cutoff))
        return bright > threshold

    if mode == "crop_otsu":
        values = bright[bright > 0]
        if values.size < 16:
            return bright > float(bright.mean())
        threshold = float(threshold_otsu(values))
        return bright > threshold

    if mode == "sauvola":
        window = int(getattr(config, "tap_residual_detail_sauvola_window", 19))
        k = float(getattr(config, "tap_residual_detail_sauvola_k", 0.15))
        window = max(3, window | 1)
        thresh_map = threshold_sauvola(bright, window_size=window, k=k)
        return bright > thresh_map

    if mode == "local_mean":
        window = int(getattr(config, "tap_residual_detail_local_mean_window", 19))
        k = float(getattr(config, "tap_residual_detail_local_mean_k", 1.5))
        window = max(3, window)
        local_mean = uniform_filter(bright, size=window, mode="nearest")
        local_sq = uniform_filter(bright * bright, size=window, mode="nearest")
        local_var = np.clip(local_sq - local_mean * local_mean, 0.0, None)
        local_std = np.sqrt(local_var)
        adaptive = bright - local_mean
        return adaptive > (k * local_std)

    if mode == "blur_percentile":
        detail_mode, detail_pct = _resolve_tap_threshold_settings(config, role="detail")
        sigma = float(config.tap_residual_detail_blur_sigma)
        blurred = blur_residual_stack(residual_crop[None, ...], blur_sigma=sigma)[0]
        detail_raw = threshold_blurred_stack(
            blurred,
            threshold_mode=detail_mode,
            threshold_percentile=detail_pct,
        )
        if detail_raw.ndim == 3:
            detail_raw = detail_raw[0]
        return np.asarray(detail_raw, dtype=bool)

    raise ValueError(
        f"Unknown tap_residual_detail_crop_threshold_mode={mode!r}. "
        f"Use one of {DETAIL_CROP_THRESHOLD_MODES}."
    )


def refine_mask_crop(
    residual_crop: np.ndarray,
    seed_crop: np.ndarray,
    config: BudExtractionConfig | FeaturePreprocessConfig,
    *,
    closing_selem: np.ndarray | None = None,
) -> np.ndarray:
    """Refine one detection crop; fall back to production seed when detail is empty."""
    seed_crop = np.asarray(seed_crop, dtype=bool)
    if not seed_crop.any():
        return seed_crop

    detail_cfg = _detail_shape_config(config)
    detail_raw = threshold_detail_crop(residual_crop, config)
    seeded_detail = select_detail_components_by_seed(
        detail_raw,
        seed_crop,
        min_overlap_px=int(config.tap_residual_seed_min_overlap_px),
        min_overlap_fraction=float(config.tap_residual_seed_min_overlap_fraction),
    )
    filtered_mask, _props = filter_binary_mask_by_shape(
        seeded_detail,
        detail_cfg,
        closing_selem=closing_selem,
    )
    if not filtered_mask.any():
        return seed_crop
    return filtered_mask


def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any():
        return 0, 0, 0, 0
    y0, y1 = int(np.argmax(rows)), int(len(rows) - np.argmax(rows[::-1]))
    x0, x1 = int(np.argmax(cols)), int(len(cols) - np.argmax(cols[::-1]))
    return y0, y1, x0, x1


def refine_tracked_bud_masks(
    *,
    feature_channel_stack: np.ndarray,
    production_masks: np.ndarray,
    regions: pd.DataFrame,
    config: BudExtractionConfig | FeaturePreprocessConfig,
    detection_masks_npz: str | Path | None = None,
    frame_base: int = 1,
    use_centroid_crop: bool = True,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, np.ndarray]]:
    """Refine production masks per tracked detection without changing centroids."""
    stack = np.asarray(feature_channel_stack, dtype=np.float32)
    production = np.asarray(production_masks, dtype=bool)
    if stack.ndim != 3 or production.ndim != 3:
        raise ValueError(
            f"Expected (T,H,W) stacks, got feature {stack.shape} production {production.shape}"
        )
    if stack.shape != production.shape:
        raise ValueError(f"Feature stack {stack.shape} != production masks {production.shape}")

    if regions.empty:
        return np.zeros_like(production, dtype=bool), regions.copy(), {}

    residual = compute_tap_residual(stack)
    height, width = stack.shape[1], stack.shape[2]
    pad_px = int(getattr(config, "tap_residual_detail_crop_pad_px", 16))
    pad_fraction = float(getattr(config, "tap_residual_detail_crop_pad_fraction", 0.75))
    closing_selem = morphology.disk(1) if config.fill_holes else None
    event_max_areas = _event_max_areas(regions)

    npz_crops: dict[str, np.ndarray] = {}
    if detection_masks_npz is not None:
        with np.load(detection_masks_npz) as archive:
            npz_crops = {key: archive[key] for key in archive.files}

    detailed_masks = np.zeros_like(production, dtype=bool)
    updated_regions = regions.copy()

    for idx, row in regions.iterrows():
        det_id = str(row["detection_id"])
        frame = int(row["frame"])
        t = frame - int(frame_base)
        if t < 0 or t >= production.shape[0]:
            continue

        y0, y1, x0, x1 = int(row["y0"]), int(row["y1"]), int(row["x0"]), int(row["x1"])
        if use_centroid_crop:
            half = _crop_half_size_px(row, event_max_areas=event_max_areas, config=config)
            cy0, cy1, cx0, cx1 = _centroid_square_crop_bounds(
                float(row["x"]),
                float(row["y"]),
                half=half,
                height=height,
                width=width,
            )
        else:
            cy0, cy1, cx0, cx1 = _padded_crop_bounds(
                y0, y1, x0, x1,
                height=height, width=width, pad_px=pad_px, pad_fraction=pad_fraction,
            )

        prod_frame = production[t]
        if det_id in npz_crops:
            seed_full = np.zeros((height, width), dtype=bool)
            seed_full[y0:y1, x0:x1] = np.asarray(npz_crops[det_id], dtype=bool)
        else:
            labels = measure.label(prod_frame)
            yi = int(np.clip(round(float(row["y"])), 0, height - 1))
            xi = int(np.clip(round(float(row["x"])), 0, width - 1))
            seed_label = labels[yi, xi]
            if seed_label > 0:
                seed_full = labels == seed_label
            else:
                seed_full = np.zeros((height, width), dtype=bool)
                seed_full[y0:y1, x0:x1] = prod_frame[y0:y1, x0:x1]

        seed_crop = seed_full[cy0:cy1, cx0:cx1]
        residual_crop = residual[t, cy0:cy1, cx0:cx1]
        refined_crop = refine_mask_crop(
            residual_crop,
            seed_crop,
            config,
            closing_selem=closing_selem,
        )

        ry0, ry1, rx0, rx1 = _bbox_from_mask(refined_crop)
        tight_mask = refined_crop[ry0:ry1, rx0:rx1]
        gy0, gy1 = cy0 + ry0, cy0 + ry1
        gx0, gx1 = cx0 + rx0, cx0 + rx1
        detailed_masks[t, gy0:gy1, gx0:gx1] |= tight_mask

        updated_regions.at[idx, "area"] = int(tight_mask.sum())
        updated_regions.at[idx, "y0"] = gy0
        updated_regions.at[idx, "y1"] = gy1
        updated_regions.at[idx, "x0"] = gx0
        updated_regions.at[idx, "x1"] = gx1
        ys, xs = np.nonzero(tight_mask)
        if ys.size:
            updated_regions.at[idx, "y"] = float(gy0) + float(ys.mean())
            updated_regions.at[idx, "x"] = float(gx0) + float(xs.mean())
        npz_crops[det_id] = tight_mask.astype(np.uint8)

    return detailed_masks, updated_regions, npz_crops


def write_budding_visualization_tif(
    *,
    annotation_dir: str | Path,
    budding_dir: str | Path,
    input_movie: str | Path,
    alpha: float = 0.45,
) -> Path:
    """Regenerate ``budding_visualization.tif`` from current regions + detection masks."""
    from tifffile import imwrite

    from .visualize_budding_events_from_pipeline import event_visualisation

    annotation_dir = Path(annotation_dir)
    budding_dir = Path(budding_dir)
    regions_csv = annotation_dir / "regions.csv"
    masks_npz = budding_dir / "budding_regions_detection_masks.npz"
    out_path = annotation_dir / "budding_visualization.tif"
    visualization = event_visualisation(
        regions_csv=str(regions_csv),
        masks_npz=str(masks_npz),
        movie_tif=str(input_movie),
        out_path=str(out_path),
        alpha=alpha,
    )
    imwrite(out_path, visualization)
    return out_path


def apply_post_track_detail_to_movie_dir(
    *,
    movie_dir: str | Path,
    features_npz: str | Path,
    feature_channel: int,
    config: BudExtractionConfig | FeaturePreprocessConfig,
    input_movie: str | Path | None = None,
    frame_base: int = 1,
    regenerate_visualization: bool = True,
    visualization_alpha: float = 0.45,
) -> Path:
    """Refine masks in a trial movie dir and optionally rewrite budding visualization."""
    movie_dir = Path(movie_dir)
    budding_dir = movie_dir / "budding_regions"
    annotation_dir = movie_dir / "annotations"
    budding_npy = budding_dir / "budding_regions.npy"
    regions_csv = annotation_dir / "regions.csv"
    masks_npz = budding_dir / "budding_regions_detection_masks.npz"

    if not budding_npy.is_file() or not regions_csv.is_file():
        raise FileNotFoundError(f"Missing budding outputs under {movie_dir}")

    pre_detail_regions = annotation_dir / "pre_detail_regions.csv"
    pre_detail_masks = budding_dir / "pre_detail_detection_masks.npz"
    if not pre_detail_regions.is_file():
        shutil.copy2(regions_csv, pre_detail_regions)
    if masks_npz.is_file() and not pre_detail_masks.is_file():
        shutil.copy2(masks_npz, pre_detail_masks)

    features = np.load(features_npz)["features"]
    channel_idx = int(feature_channel) - 1
    feature_stack = np.asarray(features[:, channel_idx, :, :], dtype=np.float32)

    production_masks = np.load(budding_npy) > 0
    production_backup = budding_dir / "production_budding_regions.npy"
    if not production_backup.is_file():
        np.save(production_backup, production_masks)

    regions = pd.read_csv(regions_csv)
    detailed_masks, updated_regions, refined_crops = refine_tracked_bud_masks(
        feature_channel_stack=feature_stack,
        production_masks=production_masks,
        regions=regions,
        config=config,
        detection_masks_npz=masks_npz if masks_npz.is_file() else None,
        frame_base=frame_base,
    )

    np.save(budding_npy, detailed_masks)
    updated_regions.to_csv(regions_csv, index=False)
    if refined_crops:
        np.savez_compressed(masks_npz, **refined_crops)

    logger.info(
        "Post-track detail (%s): %d detections, production area=%d detailed area=%d",
        getattr(config, "tap_residual_detail_crop_threshold_mode", "detail"),
        len(updated_regions),
        int(production_masks.sum()),
        int(detailed_masks.sum()),
    )

    if regenerate_visualization and input_movie is not None:
        write_budding_visualization_tif(
            annotation_dir=annotation_dir,
            budding_dir=budding_dir,
            input_movie=input_movie,
            alpha=visualization_alpha,
        )
        logger.info("Wrote %s", annotation_dir / "budding_visualization.tif")

    return budding_npy
