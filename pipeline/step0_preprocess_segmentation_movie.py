"""
Phase 0: build edge-enhanced segmentation movies from raw input.

Ports the ImageJ preprocessing chain used before Cellpose:

1. Per-frame CLAHE (blocksize=127, histogram=256, maximum=3)
2. Per-frame median filter (radius=2), then CLAHE (blocksize=63, maximum=3)

Outputs ``movN_edge_2.tif`` for ``input_data_segmentation`` / mother-cue images.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy.ndimage import median_filter
from skimage.exposure import equalize_adapthist
from tifffile import TiffWriter, imread

from .config import PipelineConfig, SegmentationPreprocessConfig
from .paths import expand_path
from .pipeline_cascade import STEP_SEGMENTATION_PREPROCESS
from .step_cache import save_step_run_config, step_cache_is_valid
from .timing import StepTimer

logger = logging.getLogger(__name__)


def _odd_kernel_size(block_size: int) -> int:
    size = int(block_size)
    if size < 3:
        raise ValueError(f"CLAHE block size must be >= 3, got {block_size}")
    return size if size % 2 == 1 else size + 1


def clahe_uint16(
    image: np.ndarray,
    *,
    block_size: int,
    clip_max: float,
    histogram_bins: int = 256,
) -> np.ndarray:
    """Apply CLAHE and return uint16, matching ImageJ macro parameters."""
    del histogram_bins  # ImageJ uses 256 bins; skimage uses adaptive histograms.
    kernel = _odd_kernel_size(block_size)
    clip_limit = float(clip_max) / 256.0
    normalized = image.astype(np.float32) / 65535.0
    enhanced = equalize_adapthist(
        normalized,
        kernel_size=kernel,
        clip_limit=clip_limit,
    )
    return np.clip(enhanced * 65535.0, 0, 65535).astype(np.uint16)


def median_uint16(image: np.ndarray, *, radius: int) -> np.ndarray:
    """Median filter with ImageJ-style radius (diameter = 2 * radius + 1)."""
    if radius < 0:
        raise ValueError(f"median radius must be >= 0, got {radius}")
    size = 2 * int(radius) + 1
    filtered = median_filter(image.astype(np.float32), size=size)
    return np.clip(filtered, 0, 65535).astype(np.uint16)


def _channel_indices(num_channels: int, configured: Sequence[int] | None) -> list[int]:
    if configured is None:
        return list(range(num_channels))
    indices = [int(c) for c in configured]
    for channel in indices:
        if channel < 0 or channel >= num_channels:
            raise ValueError(
                f"channel index {channel} out of range for {num_channels} channels"
            )
    return indices


def _iter_movie_frames(stack: np.ndarray) -> tuple[int, int, bool, np.ndarray]:
    """Normalize layout to ``(T, C, H, W)`` and return metadata plus the array."""
    arr = np.asarray(stack)
    squeeze_channels = False
    if arr.ndim == 2:
        arr = arr[np.newaxis, np.newaxis, ...]
        squeeze_channels = True
    elif arr.ndim == 3:
        arr = arr[:, np.newaxis, ...]
        squeeze_channels = True
    elif arr.ndim == 4:
        if arr.shape[1] > 4 and arr.shape[0] <= 4:
            arr = np.moveaxis(arr, 0, 1)
    else:
        raise ValueError(f"Expected 2D/3D/4D stack, got shape {arr.shape}")
    return arr.shape[0], arr.shape[1], squeeze_channels, arr


def preprocess_segmentation_frame(
    frame: np.ndarray,
    cfg: SegmentationPreprocessConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Run both preprocessing stages on one movie frame."""
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
        squeeze_channels = True
    elif arr.ndim == 3:
        squeeze_channels = False
    else:
        raise ValueError(f"Expected frame shape (H,W) or (C,H,W), got {arr.shape}")

    channels = _channel_indices(arr.shape[0], cfg.channel_indices)
    edge = np.array(arr, copy=True)
    for c in channels:
        edge[c] = clahe_uint16(
            arr[c],
            block_size=cfg.stage1_clahe_block,
            clip_max=cfg.stage1_clahe_max,
            histogram_bins=cfg.histogram_bins,
        )

    edge2 = np.array(edge, copy=True)
    for c in channels:
        smoothed = median_uint16(edge[c], radius=cfg.stage2_median_radius)
        edge2[c] = clahe_uint16(
            smoothed,
            block_size=cfg.stage2_clahe_block,
            clip_max=cfg.stage2_clahe_max,
            histogram_bins=cfg.histogram_bins,
        )

    if squeeze_channels:
        return edge[0], edge2[0]
    return edge, edge2


def preprocess_segmentation_stack(
    stack: np.ndarray,
    cfg: SegmentationPreprocessConfig,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run stage-1 and stage-2 preprocessing on a movie stack.

    Accepts ``(T, H, W)``, ``(T, C, H, W)``, or ``(H, W)`` uint16/float arrays.
    Returns ``(edge_2_stack, edge_stack_or_none)``.
    """
    t_count, _, squeeze_channels, arr = _iter_movie_frames(stack)
    edge2 = np.empty_like(arr)
    edge = np.empty_like(arr) if cfg.write_intermediate else None
    for t in range(t_count):
        frame_edge, frame_edge2 = preprocess_segmentation_frame(arr[t], cfg)
        if squeeze_channels:
            if edge is not None:
                edge[t, 0] = frame_edge
            edge2[t, 0] = frame_edge2
        else:
            if edge is not None:
                edge[t] = frame_edge
            edge2[t] = frame_edge2

    if squeeze_channels:
        edge2 = edge2[:, 0, ...]
        if edge is not None:
            edge = edge[:, 0, ...]

    return edge2, edge if cfg.write_intermediate else None


def resolve_segmentation_image_movie(
    config: PipelineConfig,
    *,
    experiment_dir: str | Path | None = None,
) -> str:
    """Return the brightfield movie used for Cellpose and mother image-neck features."""
    if config.input_data_segmentation:
        return str(expand_path(config.input_data_segmentation))
    if config.lineage.mother_image_movie:
        return str(expand_path(config.lineage.mother_image_movie))
    if config.segmentation_preprocess.enabled:
        exp_dir = experiment_dir or config.tarrow.experiment_dir
        if not exp_dir:
            raise ValueError(
                "experiment_dir required when segmentation_preprocess.enabled "
                "and input_data_segmentation is unset"
            )
        source = expand_path(config.segmentation_preprocess.source or config.input_data)
        edge2_path, _ = resolve_segmentation_preprocess_paths(
            source_path=source,
            experiment_dir=exp_dir,
            cfg=config.segmentation_preprocess,
        )
        return str(edge2_path)
    if not config.input_data:
        raise ValueError("input_data is required when no segmentation movie path is configured")
    return str(expand_path(config.input_data))


def resolve_segmentation_preprocess_paths(
    *,
    source_path: str | Path,
    experiment_dir: str | Path,
    cfg: SegmentationPreprocessConfig,
) -> tuple[Path, Path | None]:
    """Return ``(edge_2_path, optional_edge_path)``."""
    source = Path(expand_path(source_path))
    stem = source.stem
    if cfg.output_dir:
        out_dir = Path(expand_path(cfg.output_dir))
    else:
        out_dir = Path(expand_path(experiment_dir)) / "preprocessed"
    edge2_path = out_dir / f"{stem}{cfg.output_suffix}.tif"
    edge_path = out_dir / f"{stem}{cfg.intermediate_suffix}.tif"
    if cfg.write_intermediate:
        return edge2_path, edge_path
    return edge2_path, None


def preprocess_segmentation_movie(
    *,
    source_path: str | Path,
    output_path: str | Path,
    cfg: SegmentationPreprocessConfig,
    intermediate_path: str | Path | None = None,
) -> dict[str, str]:
    """Load ``source_path``, preprocess frame-by-frame, and write outputs."""
    source = Path(expand_path(source_path))
    output = Path(expand_path(output_path))
    logger.info("Segmentation preprocess: %s -> %s", source, output)

    stack = imread(source)
    t_count, _, squeeze_channels, arr = _iter_movie_frames(stack)
    output.parent.mkdir(parents=True, exist_ok=True)
    intermediate = Path(expand_path(intermediate_path)) if intermediate_path else None
    if cfg.write_intermediate:
        if intermediate is None:
            raise ValueError("intermediate_path required when write_intermediate=true")
        intermediate.parent.mkdir(parents=True, exist_ok=True)

    with TiffWriter(output, imagej=True) as edge2_writer:
        edge_writer = (
            TiffWriter(intermediate, imagej=True) if cfg.write_intermediate else None
        )
        try:
            for t in range(t_count):
                frame_edge, frame_edge2 = preprocess_segmentation_frame(arr[t], cfg)
                if squeeze_channels:
                    edge2_writer.write(frame_edge2, contiguous=True)
                    if edge_writer is not None:
                        edge_writer.write(frame_edge, contiguous=True)
                else:
                    edge2_writer.write(frame_edge2, contiguous=True)
                    if edge_writer is not None:
                        edge_writer.write(frame_edge, contiguous=True)
        finally:
            if edge_writer is not None:
                edge_writer.close()

    results = {"segmentation_movie": str(output), "segmentation_source": str(source)}
    if intermediate is not None:
        results["segmentation_intermediate"] = str(intermediate)
    return results


def segmentation_preprocess_run_config(
    *,
    source_path: str | Path,
    output_path: str | Path,
    cfg: SegmentationPreprocessConfig,
    intermediate_path: str | Path | None = None,
) -> dict[str, object]:
    return {
        "step": STEP_SEGMENTATION_PREPROCESS,
        "source_path": str(expand_path(source_path)),
        "output_path": str(expand_path(output_path)),
        "intermediate_path": str(expand_path(intermediate_path)) if intermediate_path else None,
        "segmentation_preprocess": asdict(cfg),
    }


def run_segmentation_preprocess_phase(
    *,
    config: SegmentationPreprocessConfig,
    source_path: str | Path,
    experiment_dir: str | Path,
    cascade,
    timer: StepTimer | None = None,
) -> Path:
    """Run phase 0 when needed and return the edge_2 movie path."""
    source = Path(expand_path(source_path))
    edge2_path, edge_path = resolve_segmentation_preprocess_paths(
        source_path=source,
        experiment_dir=experiment_dir,
        cfg=config,
    )
    run_cfg = segmentation_preprocess_run_config(
        source_path=source,
        output_path=edge2_path,
        cfg=config,
        intermediate_path=edge_path,
    )
    cache_path = edge2_path.parent / "run_config.yaml"
    outputs: list[Path] = [edge2_path]
    if edge_path is not None:
        outputs.append(edge_path)

    cache_valid = step_cache_is_valid(
        outputs=outputs,
        config_path=cache_path,
        current_payload=run_cfg,
    )
    if cascade.should_skip(STEP_SEGMENTATION_PREPROCESS, cache_valid):
        if timer is not None:
            timer.skip("Phase 0 (segmentation_preprocess): edge movie", log=logger)
        logger.info("Segmentation preprocess cache hit: %s", edge2_path)
        return edge2_path

    if timer is not None:
        with timer.step("Phase 0 (segmentation_preprocess): edge movie", log=logger):
            preprocess_segmentation_movie(
                source_path=source,
                output_path=edge2_path,
                cfg=config,
                intermediate_path=edge_path,
            )
    else:
        preprocess_segmentation_movie(
            source_path=source,
            output_path=edge2_path,
            cfg=config,
            intermediate_path=edge_path,
        )
    save_step_run_config(cache_path, run_cfg)
    cascade.note_step_ran(STEP_SEGMENTATION_PREPROCESS)
    return edge2_path


def compare_with_reference(
    predicted: np.ndarray,
    reference: np.ndarray,
    *,
    max_frames: int | None = None,
) -> dict[str, float]:
    """Return simple similarity metrics between two stacks."""
    pred = np.asarray(predicted)
    ref = np.asarray(reference)
    if pred.shape != ref.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {ref.shape}")
    if pred.ndim >= 3 and max_frames is not None:
        pred = pred[:max_frames]
        ref = ref[:max_frames]
    pred_f = pred.astype(np.float64)
    ref_f = ref.astype(np.float64)
    diff = pred_f - ref_f
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    if pred.size == 0:
        corr = float("nan")
    else:
        corr = float(np.corrcoef(pred_f.ravel(), ref_f.ravel())[0, 1])
    return {"mae": mae, "rmse": rmse, "correlation": corr}


def compare_with_reference_files(
    predicted_path: str | Path,
    reference_path: str | Path,
    *,
    sample_frames: int = 12,
) -> dict[str, float]:
    """Compare movies frame-by-frame without loading full stacks."""
    pred_path = Path(expand_path(predicted_path))
    ref_path = Path(expand_path(reference_path))
    pred_stack = imread(pred_path, key=slice(0, sample_frames))
    ref_stack = imread(ref_path, key=slice(0, sample_frames))
    return compare_with_reference(pred_stack, ref_stack)


def main(argv: Iterable[str] | None = None) -> dict[str, str]:
    """CLI for standalone segmentation preprocessing."""
    parser = argparse.ArgumentParser(
        description="Build movN_edge_2.tif from raw microscopy input",
    )
    parser.add_argument("--input", required=True, help="Source movie (movN.tif)")
    parser.add_argument("--output", required=True, help="Output edge_2 movie path")
    parser.add_argument(
        "--intermediate",
        default=None,
        help="Optional stage-1 edge movie path (sets write_intermediate)",
    )
    parser.add_argument("--reference", default=None, help="Optional reference edge_2 TIFF")
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = SegmentationPreprocessConfig(
        enabled=True,
        write_intermediate=args.intermediate is not None,
    )
    results = preprocess_segmentation_movie(
        source_path=args.input,
        output_path=args.output,
        cfg=cfg,
        intermediate_path=args.intermediate,
    )
    if args.reference:
        metrics = compare_with_reference_files(args.output, args.reference)
        logger.info("Reference comparison: %s", metrics)
        results.update({f"reference_{k}": str(v) for k, v in metrics.items()})
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
