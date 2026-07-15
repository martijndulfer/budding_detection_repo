"""TAP residual bright-bud mask extraction (ImageJ macro port)."""

from __future__ import annotations

import logging

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage import measure, morphology

logger = logging.getLogger(__name__)


def compute_tap_residual(channel_stack: np.ndarray) -> np.ndarray:
    """Return temporal residual stack ``stack - mean(stack, axis=0)`` as ``(T, H, W)``."""
    stack = np.asarray(channel_stack, dtype=np.float32)
    if stack.ndim == 2:
        stack = stack[None, :, :]
    if stack.ndim != 3:
        raise ValueError(f"Expected channel stack (T, H, W), got {stack.shape}")
    average_projection = stack.mean(axis=0)
    return stack - average_projection[None, :, :]


def blur_residual_stack(residual_stack: np.ndarray, *, blur_sigma: float) -> np.ndarray:
    """Gaussian-blur each frame of a residual stack."""
    residual = np.asarray(residual_stack, dtype=np.float32)
    if residual.ndim == 2:
        residual = residual[None, :, :]
    blurred = np.empty_like(residual, dtype=np.float32)
    sigma = float(blur_sigma)
    for t in range(residual.shape[0]):
        if sigma <= 0.0:
            blurred[t] = residual[t]
        else:
            blurred[t] = gaussian_filter(residual[t], sigma=sigma)
    return blurred


def select_detail_components_by_seed(
    detail_raw_mask: np.ndarray,
    seed_mask: np.ndarray,
    *,
    min_overlap_px: int = 1,
    min_overlap_fraction: float = 0.0,
) -> np.ndarray:
    """Keep detail connected components that overlap the detection seed mask."""
    detail_raw_mask = np.asarray(detail_raw_mask, dtype=bool)
    seed_mask = np.asarray(seed_mask, dtype=bool)
    if detail_raw_mask.shape != seed_mask.shape:
        raise ValueError(
            f"detail_raw_mask shape {detail_raw_mask.shape} != seed_mask shape {seed_mask.shape}"
        )
    if not detail_raw_mask.any():
        return np.zeros_like(detail_raw_mask, dtype=bool)

    labeled = measure.label(detail_raw_mask)
    kept = np.zeros_like(detail_raw_mask, dtype=bool)
    min_px = max(0, int(min_overlap_px))
    min_frac = max(0.0, float(min_overlap_fraction))

    for region in measure.regionprops(labeled):
        component = labeled == region.label
        overlap_px = int((component & seed_mask).sum())
        if overlap_px < min_px:
            continue
        if min_frac > 0.0 and region.area > 0:
            if overlap_px / float(region.area) < min_frac:
                continue
        kept[component] = True
    return kept


def tophat_residual_stack(
    residual_stack: np.ndarray,
    *,
    tophat_size: int,
    tophat_selem: np.ndarray | None = None,
) -> np.ndarray:
    """White top-hat each frame of a residual stack (Gaussian-blur alternative)."""
    residual = np.asarray(residual_stack, dtype=np.float32)
    if residual.ndim == 2:
        residual = residual[None, :, :]
    selem = tophat_selem if tophat_selem is not None else morphology.disk(int(tophat_size))
    filtered = np.empty_like(residual, dtype=np.float32)
    for t in range(residual.shape[0]):
        filtered[t] = morphology.white_tophat(residual[t], selem)
    return filtered


def compute_tap_residual_blurred(
    channel_stack: np.ndarray,
    *,
    blur_sigma: float,
) -> np.ndarray:
    """Return Gaussian-blurred temporal residual stack ``(T, H, W)``."""
    stack = np.asarray(channel_stack, dtype=np.float32)
    if stack.ndim == 2:
        stack = stack[None, :, :]
    if stack.ndim != 3:
        raise ValueError(f"Expected channel stack (T, H, W), got {stack.shape}")

    residual = compute_tap_residual(stack)
    return blur_residual_stack(residual, blur_sigma=blur_sigma)


def compute_tap_residual_tophat(
    channel_stack: np.ndarray,
    *,
    tophat_size: int,
    tophat_selem: np.ndarray | None = None,
) -> np.ndarray:
    """Return white top-hat filtered temporal residual stack ``(T, H, W)``."""
    stack = np.asarray(channel_stack, dtype=np.float32)
    if stack.ndim == 2:
        stack = stack[None, :, :]
    if stack.ndim != 3:
        raise ValueError(f"Expected channel stack (T, H, W), got {stack.shape}")

    residual = compute_tap_residual(stack)
    return tophat_residual_stack(residual, tophat_size=tophat_size, tophat_selem=tophat_selem)


def _bright_threshold_from_survival_fraction(
    blurred: np.ndarray,
    survival_fraction_percent: float,
) -> float | np.ndarray:
    """
    Cutoff so the brightest ``survival_fraction_percent`` of values survive.

    Example: ``0.07`` keeps the top 0.07% brightest pixels (99.93rd percentile).
    """
    survival = float(survival_fraction_percent)
    if not (0.0 < survival < 100.0):
        raise ValueError(
            f"tap_residual_threshold_percentile must be in (0, 100), got {survival}"
        )
    cutoff_percentile = 100.0 - survival
    return np.percentile(blurred, cutoff_percentile)


def threshold_blurred_stack(
    blurred: np.ndarray,
    *,
    threshold_mode: str,
    threshold_percentile: float = 0.07,
) -> np.ndarray:
    """
    Threshold a blurred residual stack into a boolean mask.

    Bright pixels (above threshold) are foreground, matching ImageJ TAP workflow.

    Modes:
    - ``stack_mean`` / ``frame_mean``: ``blurred > mean``
    - ``stack_percentile`` / ``frame_percentile``: keep brightest
      ``threshold_percentile`` % of the histogram (e.g. 0.07 = top 0.07%)
    """
    blurred = np.asarray(blurred, dtype=np.float32)
    if blurred.ndim == 2:
        blurred = blurred[None, :, :]

    mode = str(threshold_mode)
    survival_pct = float(threshold_percentile)

    if mode == "stack_mean":
        threshold = float(blurred.mean())
        mask = blurred > threshold
        logger.info("TAP residual stack_mean bright threshold: %.6g", threshold)
    elif mode == "frame_mean":
        threshold = blurred.mean(axis=(1, 2))
        mask = blurred > threshold[:, None, None]
        logger.info(
            "TAP residual frame_mean bright threshold range: %.6g to %.6g",
            float(threshold.min()),
            float(threshold.max()),
        )
    elif mode == "stack_percentile":
        threshold = float(_bright_threshold_from_survival_fraction(blurred, survival_pct))
        mask = blurred > threshold
        logger.info(
            "TAP residual stack_percentile brightest %.4f%% threshold: %.6g",
            survival_pct,
            threshold,
        )
    elif mode == "frame_percentile":
        cutoff = 100.0 - survival_pct
        threshold = np.percentile(blurred, cutoff, axis=(1, 2))
        mask = blurred > threshold[:, None, None]
        logger.info(
            "TAP residual frame_percentile brightest %.4f%% threshold range: %.6g to %.6g",
            survival_pct,
            float(threshold.min()),
            float(threshold.max()),
        )
    else:
        raise ValueError(
            f"Unknown tap_residual_threshold_mode={mode!r}. "
            "Use stack_mean, frame_mean, stack_percentile, or frame_percentile."
        )

    logger.info("TAP residual mask foreground fraction: %.6f", float(mask.mean()))
    return mask


def compute_tap_residual_binary_masks(
    channel_stack: np.ndarray,
    *,
    blur_sigma: float,
    threshold_mode: str,
    threshold_percentile: float = 0.07,
) -> np.ndarray:
    """Full TAP residual path: temporal mean subtract → blur → bright threshold."""
    blurred = compute_tap_residual_blurred(channel_stack, blur_sigma=blur_sigma)
    return threshold_blurred_stack(
        blurred,
        threshold_mode=threshold_mode,
        threshold_percentile=threshold_percentile,
    )
