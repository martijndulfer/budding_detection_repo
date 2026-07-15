"""Optional capture/rescue multistage post-processing for Step 3.

Enabled only when ``FeaturePreprocessConfig.multistage_enabled`` is True.
Single-pass behavior is unchanged when the flag is False.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

import numpy as np
from skimage import measure, morphology

from .config import FeaturePreprocessConfig

logger = logging.getLogger(__name__)


def _dilate_disk(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Dilate boolean mask by disk radius; no-op for empty mask/radius<=0."""
    if radius_px <= 0 or not mask.any():
        return mask.astype(bool, copy=False)
    return morphology.binary_dilation(mask, morphology.disk(radius_px))


def label_stage1_seed_events(
    stage1_masks: np.ndarray,
    *,
    spatial_dilation_px: int,
    temporal_gap: int,
) -> tuple[np.ndarray, int]:
    """
    Group Stage-1 detections into spatiotemporal seed events.

    Returns per-frame int labels (0 = background) and the number of events.
    """
    if stage1_masks.ndim != 3:
        raise ValueError(f"Expected (T, H, W) masks, got {stage1_masks.shape}")

    t_count, height, width = stage1_masks.shape
    gap = max(int(temporal_gap), 0)
    dilate_px = max(int(spatial_dilation_px), 0)
    selem = morphology.disk(max(dilate_px, 1)) if dilate_px > 0 else None

    event_labels = np.zeros((t_count, height, width), dtype=np.int32)
    component_event: dict[tuple[int, int], int] = {}
    frame_labeled: list[np.ndarray] = []
    for t in range(t_count):
        frame_labeled.append(measure.label(stage1_masks[t].astype(bool)))

    next_event_id = 1

    for t in range(t_count):
        labeled = frame_labeled[t]
        if not labeled.any():
            continue
        for prop in measure.regionprops(labeled):
            local_label = int(prop.label)
            component = labeled == local_label
            comp_dilated = (
                morphology.binary_dilation(component, selem) if selem is not None else component
            )

            matched_event: int | None = None
            for tp in range(max(0, t - gap), t):
                for (t_prev, loc_prev), event_id in component_event.items():
                    if t_prev != tp:
                        continue
                    prev_component = frame_labeled[t_prev] == loc_prev
                    prev_dilated = (
                        morphology.binary_dilation(prev_component, selem)
                        if selem is not None
                        else prev_component
                    )
                    if np.any(comp_dilated & prev_dilated):
                        matched_event = event_id
                        break
                if matched_event is not None:
                    break

            if matched_event is None:
                matched_event = next_event_id
                next_event_id += 1

            component_event[(t, local_label)] = matched_event
            event_labels[t][component] = matched_event

    n_events = next_event_id - 1
    return event_labels, n_events


def seed_event_summary(event_labels: np.ndarray) -> list[dict[str, Any]]:
    """Summarize each seed event's frame span, pixel count, and bounding box."""
    summaries: list[dict[str, Any]] = []
    event_ids = sorted(int(x) for x in np.unique(event_labels) if x > 0)
    for event_id in event_ids:
        frames = [t for t in range(event_labels.shape[0]) if np.any(event_labels[t] == event_id)]
        if not frames:
            continue
        union = np.zeros(event_labels.shape[1:], dtype=bool)
        for t in frames:
            union |= event_labels[t] == event_id
        ys, xs = np.where(union)
        summaries.append(
            {
                "event_id": event_id,
                "min_frame": int(min(frames)),
                "max_frame": int(max(frames)),
                "n_frames": int(len(frames)),
                "total_pixels": int(union.sum()),
                "bbox_y0": int(ys.min()),
                "bbox_y1": int(ys.max() + 1),
                "bbox_x0": int(xs.min()),
                "bbox_x1": int(xs.max() + 1),
            }
        )
    return summaries


def _stage2_config(config: FeaturePreprocessConfig) -> FeaturePreprocessConfig:
    """Return permissive Stage-2 rescue config derived from base preprocess config."""
    tophat_size = config.stage2_tophat_size if config.stage2_tophat_size is not None else config.tophat_size
    return replace(
        config,
        threshold_value=float(config.stage2_threshold_value),
        min_region_area=int(config.stage2_min_region_area),
        min_circularity=float(config.stage2_min_circularity),
        tophat_size=int(tophat_size),
    )


def run_local_temporal_rescue_pass(
    *,
    stage1_masks: np.ndarray,
    feature_channel_data: np.ndarray,
    config: FeaturePreprocessConfig,
    tophat_selem: np.ndarray,
    closing_selem: np.ndarray | None,
    stage2_tophat_selem: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run permissive local rescue around linked Stage-1 seed events."""
    event_labels, n_seed_events = label_stage1_seed_events(
        stage1_masks,
        spatial_dilation_px=config.stage1_link_spatial_dilation_px,
        temporal_gap=config.stage1_link_temporal_gap,
    )
    summaries = seed_event_summary(event_labels)
    rescue_cfg = _stage2_config(config)
    s2_tophat = stage2_tophat_selem if stage2_tophat_selem is not None else tophat_selem

    final_masks = stage1_masks.copy()
    height, width = stage1_masks.shape[1:]
    stats = {
        "n_seed_events": int(n_seed_events),
        "events_processed": 0,
        "events_skipped": 0,
        "frames_with_rescue": 0,
        "pixels_added": 0,
        "components_added": 0,
    }

    for event in summaries:
        if event["n_frames"] < config.stage2_min_seed_frames:
            stats["events_skipped"] += 1
            continue
        if event["total_pixels"] < config.stage2_min_seed_pixels:
            stats["events_skipped"] += 1
            continue

        stats["events_processed"] += 1
        t_start = max(0, event["min_frame"] - int(config.stage2_temporal_before))
        t_end = min(stage1_masks.shape[0] - 1, event["max_frame"] + int(config.stage2_temporal_after))
        pad = int(config.stage2_spatial_pad_px)
        y0 = max(0, event["bbox_y0"] - pad)
        y1 = min(height, event["bbox_y1"] + pad)
        x0 = max(0, event["bbox_x0"] - pad)
        x1 = min(width, event["bbox_x1"] + pad)

        spatial_roi = np.zeros((height, width), dtype=bool)
        spatial_roi[y0:y1, x0:x1] = True
        if config.stage2_roi_dilation_px > 0:
            spatial_roi = morphology.binary_dilation(
                spatial_roi,
                morphology.disk(int(config.stage2_roi_dilation_px)),
            )

        for t in range(t_start, t_end + 1):
            from .step3_preprocess_features import extract_bud_regions_from_frame

            rescue_mask, _ = extract_bud_regions_from_frame(
                feature_channel_data[t],
                rescue_cfg,
                tophat_selem=s2_tophat,
                closing_selem=closing_selem,
            )
            rescue_mask &= spatial_roi
            additions = rescue_mask & ~final_masks[t]
            if not additions.any():
                continue

            labeled_add = measure.label(additions)
            props = measure.regionprops(labeled_add)
            if len(props) > config.stage2_max_added_components_per_event_frame:
                areas = sorted(((p.area, p.label) for p in props), reverse=True)
                keep_labels = {label for _, label in areas[: config.stage2_max_added_components_per_event_frame]}
                additions = np.isin(labeled_add, list(keep_labels))

            n_added = int(additions.sum())
            if n_added <= 0:
                continue
            stats["frames_with_rescue"] += 1
            stats["pixels_added"] += n_added
            stats["components_added"] += len(measure.regionprops(measure.label(additions)))
            final_masks[t] |= additions

    return final_masks, stats


def regionprops_from_mask_stack(masks: np.ndarray) -> list[list]:
    """Per-frame regionprops for all connected components (no shape filter)."""
    all_props: list[list] = []
    for t in range(masks.shape[0]):
        labeled = measure.label(masks[t])
        all_props.append(measure.regionprops(labeled))
    return all_props


def apply_multistage_rescue_if_enabled(
    *,
    stage1_masks: np.ndarray,
    feature_channel_data: np.ndarray,
    config: FeaturePreprocessConfig,
    tophat_selem: np.ndarray,
    closing_selem: np.ndarray | None,
    stage1_region_props: list[list] | None = None,
) -> tuple[np.ndarray, list[list], dict[str, Any] | None]:
    """
    Apply capture/rescue when enabled; otherwise return Stage-1 outputs unchanged.
    """
    if not config.multistage_enabled:
        props = stage1_region_props if stage1_region_props is not None else regionprops_from_mask_stack(stage1_masks)
        return stage1_masks, props, None

    stage2_tophat_selem = None
    if config.stage2_tophat_size is not None and config.stage2_tophat_size != config.tophat_size:
        stage2_tophat_selem = morphology.disk(int(config.stage2_tophat_size))

    logger.info(
        "Multistage rescue enabled: link_dilation=%d link_gap=%d rescue_window=[-%d,+%d]",
        config.stage1_link_spatial_dilation_px,
        config.stage1_link_temporal_gap,
        config.stage2_temporal_before,
        config.stage2_temporal_after,
    )
    final_masks, rescue_stats = run_local_temporal_rescue_pass(
        stage1_masks=stage1_masks,
        feature_channel_data=feature_channel_data,
        config=config,
        tophat_selem=tophat_selem,
        closing_selem=closing_selem,
        stage2_tophat_selem=stage2_tophat_selem,
    )
    logger.info(
        "Multistage rescue: seed_events=%d processed=%d skipped=%d pixels_added=%d",
        rescue_stats["n_seed_events"],
        rescue_stats["events_processed"],
        rescue_stats["events_skipped"],
        rescue_stats["pixels_added"],
    )
    return final_masks, regionprops_from_mask_stack(final_masks), rescue_stats
