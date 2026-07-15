"""Bud mask extraction from a TArrow feature channel (step 3).

Reads TArrow embeddings ``(T, C, H, W)`` from :mod:`pipeline.step2_extract_features`,
selects one channel (YAML ``bud_extraction.feature_channel`` is **1-based**).

Production path (``extraction_mode: tap_residual_mean_dark``) — same as
:mod:`pipeline.tap_residual_bud_extraction` / TAP v2 joint sweep:

1. Subtract the temporal mean projection from each frame
2. Gaussian-blur each residual frame
3. Bright-threshold the blurred stack
4. Per-frame morphology cleanup and connected-component shape gates

``extraction_mode: tap_residual_seeded_detail`` is a legacy pre-track experiment
path (see :func:`extract_tap_seeded_detail_bud_masks`). Prefer
:mod:`pipeline.tap_residual_post_track_detail` after production extraction and TrackPy.

Legacy ``extraction_mode: tophat`` (percentile norm → white top-hat → threshold) remains
for older sweeps only.

Outputs ``budding_regions.npy`` / ``.tif`` for :mod:`pipeline.step5_annotate_budding_tracks`
and Cellpose ROIs in step 4.

**Frame indices** in ``region_stats.txt`` are **zero-based** ``t=0…T-1``; CSV detection
tables use **1-based** ``frame`` after :mod:`pipeline.bud_region_extraction`.
"""

import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from skimage import morphology, measure
from tifffile import imwrite
import matplotlib.pyplot as plt
import matplotlib

from dataclasses import replace

from .config import BudExtractionConfig, FeaturePreprocessConfig, set_random_seeds
from .step3_multistage_rescue import apply_multistage_rescue_if_enabled
from .tap_residual_bud_extraction import (
    blur_residual_stack,
    compute_tap_residual,
    compute_tap_residual_blurred,
    compute_tap_residual_tophat,
    select_detail_components_by_seed,
    threshold_blurred_stack,
)

logger = logging.getLogger(__name__)

_DEFAULT_EXTRACTION_MODE = BudExtractionConfig().extraction_mode

# Use non-interactive backend for matplotlib
matplotlib.use('Agg')


def extract_bud_regions_from_frame(
    feature_map: np.ndarray,
    config: BudExtractionConfig | FeaturePreprocessConfig,
    *,
    tophat_selem: np.ndarray | None = None,
    closing_selem: np.ndarray | None = None,
) -> tuple[np.ndarray, list]:
    """
    Extracts bud regions from a single feature map using normalization, tophat, and thresholding.

    Standard white top-hat budding-region extraction on one feature map.

    Args:
        feature_map: Single feature map (H, W)
        config: FeaturePreprocessConfig with preprocessing parameters
        tophat_selem: Optional pre-built ``morphology.disk(config.tophat_size)`` for reuse across frames
        closing_selem: Optional pre-built ``morphology.disk(1)`` when ``fill_holes`` is True

    Returns:
        ``(filtered_binary_mask, kept_regionprops)`` where ``kept_regionprops`` are
        ``skimage`` region objects for components that pass shape gates (same pixels as
        in the returned mask; avoids a second ``label``/``regionprops`` on the mask).
    """
    # Step 1: Normalize feature map using percentiles (single pass per percentile)
    lo = np.percentile(feature_map, config.pmin)
    hi = np.percentile(feature_map, config.pmax)
    normalized_map = (feature_map - lo) / (hi - lo)
    normalized_map = np.clip(normalized_map, 0, 1)

    # Step 2: Apply white tophat transform
    selem = tophat_selem if tophat_selem is not None else morphology.disk(config.tophat_size)
    tophat_map = morphology.white_tophat(normalized_map, selem)

    # Step 3: Thresholding
    binary_mask = tophat_map > config.threshold_value

    return filter_binary_mask_by_shape(
        binary_mask,
        config,
        closing_selem=closing_selem,
    )


def filter_binary_mask_by_shape(
    binary_mask: np.ndarray,
    config: BudExtractionConfig | FeaturePreprocessConfig,
    *,
    closing_selem: np.ndarray | None = None,
) -> tuple[np.ndarray, list]:
    """Apply morphology cleanup and connected-component shape gates to a binary mask."""
    binary_mask = morphology.remove_small_objects(binary_mask, min_size=config.min_object_size)

    if config.fill_holes:
        cselem = closing_selem if closing_selem is not None else morphology.disk(1)
        binary_mask = morphology.binary_closing(binary_mask, cselem)
        binary_mask = morphology.remove_small_holes(binary_mask, area_threshold=config.max_hole_size)

    labeled_mask = measure.label(binary_mask)
    regions = measure.regionprops(labeled_mask)

    filtered_regions_mask = np.zeros_like(binary_mask, dtype=bool)
    kept_regionprops: list = []

    for region in regions:
        area = region.area
        perimeter = region.perimeter

        circularity = 0
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter ** 2)

        aspect_ratio = 1.0
        if region.minor_axis_length > 0:
            aspect_ratio = region.major_axis_length / region.minor_axis_length

        if (config.min_region_area < area < config.max_region_area and
            circularity >= config.min_circularity and
            region.eccentricity <= config.max_eccentricity and
            aspect_ratio <= config.max_aspect_ratio):
            filtered_regions_mask[labeled_mask == region.label] = True
            kept_regionprops.append(region)

    return filtered_regions_mask, kept_regionprops


def extract_tap_bud_masks(
    feature_channel_stack: np.ndarray,
    config: BudExtractionConfig | FeaturePreprocessConfig,
    *,
    closing_selem: np.ndarray | None = None,
) -> tuple[np.ndarray, list[list]]:
    """
    TAP bud extraction on a ``(T, H, W)`` feature channel stack.

    Algorithm (delegates to :mod:`pipeline.tap_residual_bud_extraction`):

    1. ``residual[t] = stack[t] - mean(stack, axis=0)``
    2. ``blurred[t] = gaussian_filter(residual[t], sigma)``
    3. ``mask = blurred > threshold`` (bright survival per ``tap_residual_threshold_mode``)
    4. Per-frame :func:`filter_binary_mask_by_shape`
    """
    stack = np.asarray(feature_channel_stack, dtype=np.float32)
    if stack.ndim != 3:
        raise ValueError(f"Expected feature channel stack (T, H, W), got {stack.shape}")

    blurred = compute_tap_residual_blurred(
        stack,
        blur_sigma=float(config.tap_residual_blur_sigma),
    )
    raw_masks = threshold_blurred_stack(
        blurred,
        threshold_mode=str(config.tap_residual_threshold_mode),
        threshold_percentile=float(config.tap_residual_threshold_percentile),
    )

    binary_masks: list[np.ndarray] = []
    all_region_props: list[list] = []
    for t in range(raw_masks.shape[0]):
        filtered_mask, props = filter_binary_mask_by_shape(
            raw_masks[t],
            config,
            closing_selem=closing_selem,
        )
        binary_masks.append(filtered_mask)
        all_region_props.append(props)

    return np.stack(binary_masks, axis=0), all_region_props


def extract_tap_tophat_bud_masks(
    feature_channel_stack: np.ndarray,
    config: BudExtractionConfig | FeaturePreprocessConfig,
    *,
    closing_selem: np.ndarray | None = None,
    tophat_selem: np.ndarray | None = None,
) -> tuple[np.ndarray, list[list]]:
    """
    TAP bud extraction with top-hat filtering instead of Gaussian blur.

    Same as :func:`extract_tap_bud_masks` except step 2 uses
    ``white_tophat(residual, disk(tophat_size))`` instead of Gaussian blur.
    """
    stack = np.asarray(feature_channel_stack, dtype=np.float32)
    if stack.ndim != 3:
        raise ValueError(f"Expected feature channel stack (T, H, W), got {stack.shape}")

    selem = tophat_selem if tophat_selem is not None else morphology.disk(config.tophat_size)
    filtered = compute_tap_residual_tophat(
        stack,
        tophat_size=int(config.tophat_size),
        tophat_selem=selem,
    )
    raw_masks = threshold_blurred_stack(
        filtered,
        threshold_mode=str(config.tap_residual_threshold_mode),
        threshold_percentile=float(config.tap_residual_threshold_percentile),
    )

    binary_masks: list[np.ndarray] = []
    all_region_props: list[list] = []
    for t in range(raw_masks.shape[0]):
        filtered_mask, props = filter_binary_mask_by_shape(
            raw_masks[t],
            config,
            closing_selem=closing_selem,
        )
        binary_masks.append(filtered_mask)
        all_region_props.append(props)

    return np.stack(binary_masks, axis=0), all_region_props


def _resolve_tap_threshold_settings(
    config: BudExtractionConfig | FeaturePreprocessConfig,
    *,
    role: str,
) -> tuple[str, float]:
    """Resolve threshold mode/percentile for default, detection, or detail paths."""
    if role == "detection":
        mode = config.tap_residual_detection_threshold_mode or config.tap_residual_threshold_mode
        percentile = config.tap_residual_detection_threshold_percentile
        if percentile is None:
            percentile = config.tap_residual_threshold_percentile
    elif role == "detail":
        mode = config.tap_residual_detail_threshold_mode or config.tap_residual_threshold_mode
        percentile = config.tap_residual_detail_threshold_percentile
        if percentile is None:
            percentile = config.tap_residual_threshold_percentile
    else:
        mode = config.tap_residual_threshold_mode
        percentile = config.tap_residual_threshold_percentile
    return str(mode), float(percentile)


def _detail_shape_config(
    config: BudExtractionConfig | FeaturePreprocessConfig,
) -> BudExtractionConfig | FeaturePreprocessConfig:
    """Optional detail-specific shape gates; fall back to shared BudExtractionConfig fields."""
    overrides: dict[str, object] = {}
    for target, source in (
        ("min_region_area", "tap_residual_detail_min_region_area"),
        ("max_region_area", "tap_residual_detail_max_region_area"),
        ("min_circularity", "tap_residual_detail_min_circularity"),
        ("max_eccentricity", "tap_residual_detail_max_eccentricity"),
        ("max_aspect_ratio", "tap_residual_detail_max_aspect_ratio"),
    ):
        value = getattr(config, source, None)
        if value is not None:
            overrides[target] = value
    return replace(config, **overrides) if overrides else config


def extract_tap_seeded_detail_bud_masks(
    feature_channel_stack: np.ndarray,
    config: BudExtractionConfig | FeaturePreprocessConfig,
    *,
    closing_selem: np.ndarray | None = None,
    save_detection_seeds_path: str | Path | None = None,
) -> tuple[np.ndarray, list[list]]:
    """
    TAP seeded-detail extraction on a ``(T, H, W)`` feature channel stack.

    1. ``residual = stack - temporal mean``
    2. detection branch: blur(detection sigma) → threshold → seed shape filter
    3. detail branch: blur(detail sigma) → threshold
    4. keep detail components overlapping seeds (px + optional fraction)
    5. detail-preserving shape filter
    """
    stack = np.asarray(feature_channel_stack, dtype=np.float32)
    if stack.ndim != 3:
        raise ValueError(f"Expected feature channel stack (T, H, W), got {stack.shape}")

    residual = compute_tap_residual(stack)
    det_mode, det_pct = _resolve_tap_threshold_settings(config, role="detection")
    detail_mode, detail_pct = _resolve_tap_threshold_settings(config, role="detail")
    detail_cfg = _detail_shape_config(config)

    binary_masks: list[np.ndarray] = []
    seed_masks: list[np.ndarray] = []
    all_region_props: list[list] = []
    for t in range(residual.shape[0]):
        detection_blurred = blur_residual_stack(
            residual[t : t + 1],
            blur_sigma=float(config.tap_residual_detection_blur_sigma),
        )
        detection_raw = threshold_blurred_stack(
            detection_blurred,
            threshold_mode=det_mode,
            threshold_percentile=det_pct,
        )[0]
        detection_seed, _seed_props = filter_binary_mask_by_shape(
            detection_raw,
            config,
            closing_selem=closing_selem,
        )
        seed_masks.append(detection_seed)

        detail_blurred = blur_residual_stack(
            residual[t : t + 1],
            blur_sigma=float(config.tap_residual_detail_blur_sigma),
        )
        detail_raw = threshold_blurred_stack(
            detail_blurred,
            threshold_mode=detail_mode,
            threshold_percentile=detail_pct,
        )[0]
        seeded_detail = select_detail_components_by_seed(
            detail_raw,
            detection_seed,
            min_overlap_px=int(config.tap_residual_seed_min_overlap_px),
            min_overlap_fraction=float(config.tap_residual_seed_min_overlap_fraction),
        )
        filtered_mask, props = filter_binary_mask_by_shape(
            seeded_detail,
            detail_cfg,
            closing_selem=closing_selem,
        )
        binary_masks.append(filtered_mask)
        all_region_props.append(props)

    if save_detection_seeds_path is not None:
        np.save(Path(save_detection_seeds_path), np.stack(seed_masks, axis=0))

    return np.stack(binary_masks, axis=0), all_region_props


def visualize_bud_extraction_steps(
    feature_map: np.ndarray,
    config: BudExtractionConfig | FeaturePreprocessConfig,
    output_path: Path,
    frame_idx: int,
    *,
    tophat_selem: np.ndarray | None = None,
    closing_selem: np.ndarray | None = None,
) -> None:
    """
    Visualize each step of the budding region extraction for debugging.

    Args:
        feature_map: Single feature map (H, W)
        config: FeaturePreprocessConfig with preprocessing parameters
        output_path: Directory to save visualization
        frame_idx: Frame number for filename
        tophat_selem: Optional cached top-hat structuring element (matches ``preprocess_budding_features``)
        closing_selem: Optional cached closing disk when ``fill_holes`` is True
    """
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    axes = axes.ravel()

    # Step 0: Original feature map
    im0 = axes[0].imshow(feature_map, cmap='gray')
    axes[0].set_title(f'0. Original Feature Map\nMin: {feature_map.min():.3f}, Max: {feature_map.max():.3f}')
    axes[0].axis('off')
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    # Step 1: Normalized feature map
    pmin_val = np.percentile(feature_map, config.pmin)
    pmax_val = np.percentile(feature_map, config.pmax)
    normalized_map = (feature_map - pmin_val) / (pmax_val - pmin_val + 1e-10)
    normalized_map = np.clip(normalized_map, 0, 1)

    im1 = axes[1].imshow(normalized_map, cmap='gray', vmin=0, vmax=1)
    axes[1].set_title(f'1. Normalized (percentiles {config.pmin}-{config.pmax})\n'
                     f'P{config.pmin}={pmin_val:.3f}, P{config.pmax}={pmax_val:.3f}')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    # Step 2: White tophat transform
    selem = morphology.disk(config.tophat_size)
    tophat_map = morphology.white_tophat(normalized_map, selem)

    im2 = axes[2].imshow(tophat_map, cmap='hot')
    axes[2].set_title(f'2. White Tophat (disk={config.tophat_size})\n'
                     f'Min: {tophat_map.min():.3f}, Max: {tophat_map.max():.3f}')
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    # Step 3: Thresholding
    binary_mask = tophat_map > config.threshold_value

    axes[3].imshow(binary_mask, cmap='gray')
    axes[3].set_title(f'3. Threshold (>{config.threshold_value})\n'
                     f'Pixels detected: {binary_mask.sum()}')
    axes[3].axis('off')

    # Step 4: Remove small objects
    binary_mask_cleaned = morphology.remove_small_objects(binary_mask, min_size=config.min_object_size)

    axes[4].imshow(binary_mask_cleaned, cmap='gray')
    axes[4].set_title(f'4. Remove Small Objects (min_size={config.min_object_size})\n'
                     f'Pixels remaining: {binary_mask_cleaned.sum()}')
    axes[4].axis('off')

    # Step 5: Fill holes and binary closing
    if config.fill_holes:
        cselem = closing_selem if closing_selem is not None else morphology.disk(1)
        binary_mask_filled = morphology.binary_closing(binary_mask_cleaned, cselem)
        binary_mask_filled = morphology.remove_small_holes(binary_mask_filled, area_threshold=config.max_hole_size)
        axes[5].imshow(binary_mask_filled, cmap='gray')
        axes[5].set_title(f'5. Fill Holes & Close (max_hole={config.max_hole_size})\n'
                         f'Pixels: {binary_mask_filled.sum()}')
    else:
        binary_mask_filled = binary_mask_cleaned
        axes[5].imshow(binary_mask_filled, cmap='gray')
        axes[5].set_title('5. No hole filling')
    axes[5].axis('off')

    # Step 6: Filter by shape properties
    labeled_mask = measure.label(binary_mask_filled)
    regions = measure.regionprops(labeled_mask)

    filtered_regions_mask = np.zeros_like(binary_mask, dtype=bool)
    filter_stats = {'total': len(regions), 'kept': 0, 'filtered': 0}

    for region in regions:
        area = region.area
        perimeter = region.perimeter
        circularity = 0
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter ** 2)
        aspect_ratio = 1.0
        if region.minor_axis_length > 0:
            aspect_ratio = region.major_axis_length / region.minor_axis_length

        if (config.min_region_area < area < config.max_region_area and
            circularity >= config.min_circularity and
            region.eccentricity <= config.max_eccentricity and
            aspect_ratio <= config.max_aspect_ratio):
            filtered_regions_mask[labeled_mask == region.label] = True
            filter_stats['kept'] += 1
        else:
            filter_stats['filtered'] += 1

    axes[6].imshow(filtered_regions_mask, cmap='gray')
    axes[6].set_title(f'6. Filter by Shape\n'
                     f'Kept: {filter_stats["kept"]}/{filter_stats["total"]} regions')
    axes[6].axis('off')

    # Step 7: Overlay on original
    overlay = np.stack([normalized_map, normalized_map, normalized_map], axis=-1)
    overlay[filtered_regions_mask > 0, 1] = 1.0  # Green
    overlay[filtered_regions_mask > 0, 0] = 0.0
    overlay[filtered_regions_mask > 0, 2] = 0.0

    axes[7].imshow(overlay)
    axes[7].set_title('7. Overlay on Normalized Map')
    axes[7].axis('off')

    # Step 8: Overlay on tophat (to see if detection aligns with bright spots)
    tophat_normalized = (tophat_map - tophat_map.min()) / (tophat_map.max() - tophat_map.min() + 1e-10)
    overlay_tophat = np.stack([tophat_normalized, tophat_normalized, tophat_normalized], axis=-1)
    overlay_tophat[filtered_regions_mask > 0, 1] = 1.0  # Green
    overlay_tophat[filtered_regions_mask > 0, 0] = 0.0
    overlay_tophat[filtered_regions_mask > 0, 2] = 0.0

    axes[8].imshow(overlay_tophat)
    axes[8].set_title('8. Overlay on Tophat (Bright Spots)')
    axes[8].axis('off')

    plt.suptitle(f'Frame {frame_idx}: Budding Region Extraction Steps', fontsize=16, y=0.995)
    plt.tight_layout()

    # Save figure (mkdir here: debug_dir may be created long before this on parallel runs)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    output_file = output_path / f"debug_frame_{frame_idx:04d}.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close(fig)

    logger.info(f"Saved debug visualization to {output_file}")


def _init_parallel_worker() -> None:
    """Limit BLAS/thread pools inside worker processes to avoid CPU oversubscription."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def _extract_frame_worker(
    task: tuple[int, np.ndarray, FeaturePreprocessConfig],
) -> tuple[int, np.ndarray, list]:
    """Extract budding regions for one frame (ProcessPool worker)."""
    frame_idx, feature_map, config = task
    tophat_selem = morphology.disk(config.tophat_size)
    closing_selem = morphology.disk(1) if config.fill_holes else None
    binary_mask, props = extract_bud_regions_from_frame(
        feature_map,
        config,
        tophat_selem=tophat_selem,
        closing_selem=closing_selem,
    )
    return frame_idx, binary_mask, props


def _extract_frames_parallel(
    feature_channel_data: np.ndarray,
    config: BudExtractionConfig | FeaturePreprocessConfig,
) -> tuple[list[np.ndarray], list[list]]:
    """Run per-frame extraction across all frames (parallel or sequential)."""
    n_frames = feature_channel_data.shape[0]
    workers = max(1, int(getattr(config, "stage1_parallel_workers", 1) or 1))

    if workers == 1:
        binary_masks: list[np.ndarray] = []
        all_region_props: list[list] = []
        tophat_selem = morphology.disk(config.tophat_size)
        closing_selem = morphology.disk(1) if config.fill_holes else None
        for t in range(n_frames):
            binary_mask, props = extract_bud_regions_from_frame(
                feature_channel_data[t],
                config,
                tophat_selem=tophat_selem,
                closing_selem=closing_selem,
            )
            binary_masks.append(binary_mask)
            all_region_props.append(props)
        return binary_masks, all_region_props

    logger.info(
        "Parallel frame extraction with %d workers (stage1_parallel_workers)",
        workers,
    )
    tasks = [(t, feature_channel_data[t], config) for t in range(n_frames)]
    results: dict[int, tuple[np.ndarray, list]] = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_parallel_worker) as pool:
        futures = [pool.submit(_extract_frame_worker, task) for task in tasks]
        for future in as_completed(futures):
            frame_idx, binary_mask, props = future.result()
            results[frame_idx] = (binary_mask, props)

    binary_masks = [results[t][0] for t in range(n_frames)]
    all_region_props = [results[t][1] for t in range(n_frames)]
    return binary_masks, all_region_props


def preprocess_budding_features(
    input_features: str | Path,
    feature_channel: int,
    output_path: str | Path | None = None,
    config: BudExtractionConfig | FeaturePreprocessConfig | None = None,
    save_visualizations: bool = True,
    save_preprocess_tiff: bool = True,
    screen_frame_stride: int = 1,
    seed: int = 42,
) -> tuple[np.ndarray, list]:
    """Build a binary budding-region movie from one embedding channel.

    Parameters
    ----------
    input_features:
        Path to ``extracted_features.npz`` containing array ``features`` shaped
        ``(T, C, H, W)``.
    feature_channel:
        **1-based** channel index as in pipeline YAML (converted internally to
        zero-based slicing).
    output_path:
        If set, writes:

        - ``budding_regions.npy`` — bool stack ``(T, H, W)``
        - ``budding_regions.tif`` — uint8 ImageJ stack
        - ``region_stats.txt`` — tab-separated counts per frame (frame column is **0-based** ``t``)
        - ``debug_visualizations/`` — PNG panels per sample frame when ``save_visualizations``
        - ``budding_regions_overlay.tif`` — RGB overlay when ``save_visualizations``

    config:
        :class:`~pipeline.config.FeaturePreprocessConfig`; defaults used if omitted.
    save_visualizations:
        Whether to emit ``debug_visualizations/`` PNGs and ``budding_regions_overlay.tif``.
    save_preprocess_tiff:
        Whether to write ``budding_regions.tif`` (sweep trials can skip this).
    screen_frame_stride:
        Process every Nth frame (``>= 1``) for approximate screening during sweeps.
    seed:
        Passed to :func:`pipeline.config.set_random_seeds`.

    Returns
    -------
    binary_masks : numpy.ndarray
        Shape ``(T, H, W)``, dtype bool.
    all_region_properties : list of list
        Per-frame lists of ``skimage.measure.RegionProperties`` for components that
        passed shape gates (same ordering as :func:`extract_bud_regions_from_frame`).
    """

    # Set random seeds
    set_random_seeds(seed)

    # Use default config if not provided
    if config is None:
        config = BudExtractionConfig()

    # Load features
    input_path = Path(input_features)
    logger.info(f"Loading features from {input_path}")

    if input_path.suffix.lower() != '.npz':
        raise ValueError(f"Expected .npz file, got {input_path.suffix}")

    features = np.load(input_path)['features']

    # Check shape
    if features.ndim != 4:
        raise ValueError(f"Expected features with shape (T, C, H, W), got {features.shape}")

    logger.info(f"Processing features with shape: {features.shape}")
    logger.info(f"Using feature channel: {feature_channel} (1-indexed from config)")

    # Convert from 1-indexed (config) to 0-indexed (array access)
    feature_channel_idx = feature_channel - 1

    # Validate feature channel index (0-indexed)
    if feature_channel_idx < 0 or feature_channel_idx >= features.shape[1]:
        raise ValueError(f"Feature channel {feature_channel} (1-indexed) out of valid range [1, {features.shape[1]}]")

    feature_channel_data = features[:, feature_channel_idx, :, :]  # (T, H, W)

    stride = max(1, int(screen_frame_stride))
    if stride > 1:
        feature_channel_data = feature_channel_data[::stride]
        logger.info(
            "Screening stride=%d: using %d/%d frames",
            stride,
            feature_channel_data.shape[0],
            features.shape[0],
        )

    # NOTE: Per-frame percentile normalization is done inside extract_bud_regions_from_frame()
    # using pmin/pmax from config. No pre-normalization needed here!
    logger.info(f"Raw feature stats: min={feature_channel_data.min():.3f}, max={feature_channel_data.max():.3f}")

    tophat_selem = morphology.disk(config.tophat_size)
    closing_selem = morphology.disk(1) if config.fill_holes else None

    debug_dir = (
        Path(output_path) / "debug_visualizations"
        if output_path is not None and save_visualizations
        else None
    )
    if debug_dir is not None:
        logger.info(f"Debug visualizations will be saved to {debug_dir}")

    extraction_mode = str(
        getattr(config, "extraction_mode", _DEFAULT_EXTRACTION_MODE) or _DEFAULT_EXTRACTION_MODE
    )
    logger.info(f"Extracting budding regions from {len(feature_channel_data)} frames...")
    logger.info("Bud extraction mode: %s", extraction_mode)

    if extraction_mode == "tap_residual_mean_dark":
        binary_masks, all_region_props = extract_tap_bud_masks(
            feature_channel_data,
            config,
            closing_selem=closing_selem,
        )
    elif extraction_mode == "tap_residual_tophat":
        binary_masks, all_region_props = extract_tap_tophat_bud_masks(
            feature_channel_data,
            config,
            closing_selem=closing_selem,
            tophat_selem=tophat_selem,
        )
    elif extraction_mode == "tap_residual_seeded_detail":
        seed_path = (
            Path(output_path) / "detection_seed_masks.npy"
            if output_path is not None
            else None
        )
        binary_masks, all_region_props = extract_tap_seeded_detail_bud_masks(
            feature_channel_data,
            config,
            closing_selem=closing_selem,
            save_detection_seeds_path=seed_path,
        )
    else:
        if extraction_mode != "tophat":
            raise ValueError(
                f"Unknown bud_extraction.extraction_mode={extraction_mode!r}. "
                "Use 'tophat', 'tap_residual_mean_dark', 'tap_residual_tophat', "
                "or 'tap_residual_seeded_detail'."
            )
        binary_masks, all_region_props = _extract_frames_parallel(feature_channel_data, config)
        binary_masks = np.stack(binary_masks, axis=0)
        binary_masks, all_region_props, _rescue_stats = apply_multistage_rescue_if_enabled(
            stage1_masks=binary_masks,
            feature_channel_data=feature_channel_data,
            config=config,
            tophat_selem=tophat_selem,
            closing_selem=closing_selem,
            stage1_region_props=all_region_props,
        )

    if debug_dir is not None and extraction_mode == "tophat":
        debug_dir.mkdir(parents=True, exist_ok=True)
        for t in range(len(feature_channel_data)):
            if t < 10 or t % 20 == 0:
                visualize_bud_extraction_steps(
                    feature_channel_data[t],
                    config,
                    debug_dir,
                    t,
                    tophat_selem=tophat_selem,
                    closing_selem=closing_selem,
                )

    for t, props in enumerate(all_region_props):
        if len(props) > 0:
            logger.debug(f"Frame {t}: Found {len(props)} potential budding regions")

    logger.info(f"Processed {len(feature_channel_data)} frames, found budding regions in "
                f"{np.sum([len(p) > 0 for p in all_region_props])} frames")

    # Save results if output path provided
    if output_path is not None:
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save binary masks
        logger.info(f"Saving binary masks to {output_path}")
        np.save(output_path / "budding_regions.npy", binary_masks)

        if save_preprocess_tiff:
            masks_uint8 = (binary_masks * 255).astype(np.uint8)
            imwrite(output_path / "budding_regions.tif", masks_uint8, imagej=True)

        # Save region properties summary
        with open(output_path / "region_stats.txt", 'w') as f:
            f.write("Frame\tNum_Regions\tTotal_Area\tMean_Area\n")
            for t, props in enumerate(all_region_props):
                if len(props) > 0:
                    total_area = sum(p.area for p in props)
                    mean_area = total_area / len(props)
                    f.write(f"{t}\t{len(props)}\t{total_area}\t{mean_area:.1f}\n")
                else:
                    f.write(f"{t}\t0\t0\t0\n")

        # Create visualizations if requested
        if save_visualizations:
            logger.info("Creating visualizations...")

            # Overlay features with detected regions
            overlays = []
            for t in range(len(feature_channel_data)):
                # Normalize feature for visualization
                feat = feature_channel_data[t]
                feat_norm = (feat - feat.min()) / (feat.max() - feat.min() + 1e-8)
                feat_vis = (feat_norm * 255).astype(np.uint8)

                # Create RGB image
                overlay = np.stack([feat_vis, feat_vis, feat_vis], axis=-1)

                # Overlay detected regions in green
                overlay[binary_masks[t] > 0, 1] = 255
                overlay[binary_masks[t] > 0, 0] = 0   # Remove red
                overlay[binary_masks[t] > 0, 2] = 0   # Remove blue

                overlays.append(overlay)

            overlays = np.stack(overlays, axis=0)
            imwrite(output_path / "budding_regions_overlay.tif", overlays, imagej=True)

    return binary_masks, all_region_props
