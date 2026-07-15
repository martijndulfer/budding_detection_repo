"""
Cellpose instance segmentation and TrackPy-based ``cell_id`` tracking.

Pipeline role
-------------
Consumes the raw microscopy movie (same path as TAP input), runs a **global**
Cellpose pass per frame, optionally refines masks near budding regions (mother
halo ROI, then bud ROI), then builds per-detection rows and calls
:func:`pipeline.annotation_pipeline.annotation_pipeline_cells` so TrackPy links
centroids across time into persistent ``cell_id`` trajectories.

Per-frame processing order
--------------------------
1. Global Cellpose ``eval`` → relabel sequentially → area gates.
2. Optional **mother halo** crop (dilated bud minus tight bud): add mother-sized
   instances around the bud (:func:`_merge_mother_halo_roi_into_global`).
3. Optional **bud ROI** crop: add small instances on the bud (:func:`_merge_roi_instances_into_global`).

Frame indexing
--------------
Detection tables use **1-based** ``frame`` labels (first slice of the movie is
``frame == 1``), aligned with ``bud_region_extraction.frame_base``.

Outputs (when ``output_path`` is set)
-------------------------------------
``detections.csv``, ``instance_segmentation.tif``, ``masks.npy``,
``extracted_cells.csv``, ``regions.csv``, ``cell_detection_masks.npz``. TrackPy
hyperparameters come from :class:`pipeline.config.CellTrackingConfig` (YAML
``cell_tracking``).
"""

import logging
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import zoom
from skimage import morphology as skmorph
from tifffile import imread, imwrite
from cellpose import models
from skimage.exposure import rescale_intensity
from .bud_region_extraction import extract_regions_from_uint16_instances
from .annotation_pipeline import annotation_pipeline_cells
from .config import CellTrackingConfig, set_random_seeds

logger = logging.getLogger(__name__)


def _load_movie(
    input_images: str | Path | np.ndarray,
    channel_index: int = 0,
) -> np.ndarray:
    """Load a time-lapse and return float32 ``(T, H, W)``.

    Accepts a multipage TIFF, a directory of TIFF slices, or an in-memory array.
    For 4D arrays, picks ``channel_index`` using simple heuristics:
    ``(T,C,H,W)`` if ``C<=4``, else ``(C,T,H,W)`` if the first dim is small,
    else ``(T,H,W,C)`` if the last dim is channel-like.
    """
    if isinstance(input_images, (str, Path)):
        input_path = Path(input_images)
        logger.info(f"Loading images from {input_path}")

        if input_path.is_file():
            arr = imread(input_path)
        else:
            tiff_files = sorted(input_path.glob("*.tif")) + sorted(input_path.glob("*.tiff"))
            if not tiff_files:
                raise ValueError(f"No TIFF files found in {input_path}")
            arr = np.stack([imread(f) for f in tiff_files], axis=0)
    else:
        arr = np.asarray(input_images)

    logger.info(f"Raw input shape: {arr.shape}")

    if arr.ndim == 2:
        # Single image -> single-frame movie
        arr = arr[np.newaxis, ...]

    elif arr.ndim == 3:
        # Already (T,H,W)
        pass

    elif arr.ndim == 4:
        # Accept:
        # (T,C,H,W)
        # (C,T,H,W)
        # (T,H,W,C)
        if arr.shape[1] <= 4:
            # likely (T,C,H,W)
            arr = arr[:, channel_index, :, :]
        elif arr.shape[0] <= 4:
            # likely (C,T,H,W)
            arr = arr[channel_index, :, :, :]
        elif arr.shape[-1] <= 4:
            # likely (T,H,W,C)
            arr = arr[..., channel_index]
        else:
            raise ValueError(f"Cannot infer axes from shape {arr.shape}")

    else:
        raise ValueError(f"Expected 2D, 3D, or 4D input, got shape {arr.shape}")

    return arr.astype(np.float32)


def _normalize_img(img: np.ndarray) -> np.ndarray:
    """Percentile normalize image to [0, 1]."""
    p1, p99 = np.percentile(img, (1, 99))
    if p99 <= p1:
        return img.astype(np.float32)
    img = rescale_intensity(img, in_range=(p1, p99), out_range=(0, 1))
    return img.astype(np.float32)


def _relabel_sequential(mask: np.ndarray) -> np.ndarray:
    """Relabel instance mask labels to 1..N."""
    out = np.zeros_like(mask, dtype=np.uint16)
    new_label = 1
    for old_label in np.unique(mask):
        if old_label == 0:
            continue
        out[mask == old_label] = new_label
        new_label += 1
    return out


def _filter_masks_max_area(mask: np.ndarray, max_size: int) -> np.ndarray:
    """Keep only instances with area <= max_size, then relabel sequentially."""
    out = np.zeros_like(mask, dtype=np.uint16)
    new_label = 1

    for label in np.unique(mask):
        if label == 0:
            continue

        area = np.sum(mask == label)
        if area <= max_size:
            out[mask == label] = new_label
            new_label += 1

    return out


def _filter_masks_min_area(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Keep only instances with area >= min_size, then relabel sequentially."""
    out = np.zeros_like(mask, dtype=np.uint16)
    new_label = 1

    for label in np.unique(mask):
        if label == 0:
            continue

        area = np.sum(mask == label)
        if area >= min_size:
            out[mask == label] = new_label
            new_label += 1

    return out


def _resize_bud_stack_to_movie(bud: np.ndarray, movie_shape: tuple[int, int, int]) -> np.ndarray:
    """
    Resize budding boolean stack (T, Hb, Wb) to (T, Hm, Wm) to match the segmentation movie.

    Raises:
        ValueError: if time dimension does not match.
    """
    T, Hm, Wm = movie_shape
    if bud.shape == (T, Hm, Wm):
        return bud.astype(bool)
    if bud.shape[0] != T:
        raise ValueError(
            f"Budding mask T={bud.shape[0]} does not match movie T={T}; "
            "cannot run bud ROI re-segmentation."
        )
    Hb, Wb = bud.shape[1], bud.shape[2]
    if Hb == Hm and Wb == Wm:
        return bud.astype(bool)
    zy, zx = Hm / Hb, Wm / Wb
    out = np.zeros((T, Hm, Wm), dtype=bool)
    for t in range(T):
        sl = zoom(bud[t].astype(np.float32), (zy, zx), order=0)
        out[t] = sl > 0.5
    return out


def _bbox_from_binary_mask(
    mask: np.ndarray, pad: int, height: int, width: int
) -> tuple[int, int, int, int] | None:
    """Axis-aligned bounding box of ``mask``, padded and clipped to ``[0,H)``, ``[0,W)``."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(height, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(width, int(xs.max()) + pad + 1)
    if y1 <= y0 or x1 <= x0:
        return None
    return y0, y1, x0, x1


def _merge_roi_instances_into_global(
    global_lbl: np.ndarray,
    roi_lbl: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    bud_tight: np.ndarray,
    max_new_area: int,
    require_centroid_in_bud: bool,
) -> np.ndarray:
    """
    Paint small instances from a Cellpose ROI crop onto the global label image.

    Each accepted ROI component gets a new label id; pixels are overwritten on the
    global map (carving into an existing mother when the bud sits on her rim).
    """
    out = global_lbl.copy().astype(np.uint16)
    hh, ww = roi_lbl.shape
    H, W = out.shape
    for L in np.unique(roi_lbl):
        if L == 0:
            continue
        local = roi_lbl == L
        area = int(local.sum())
        if area > max_new_area:
            continue
        cy_i, cx_i = np.where(local)
        gcy = y0 + float(np.mean(cy_i))
        gcx = x0 + float(np.mean(cx_i))
        gi = int(np.clip(int(round(gcy)), 0, H - 1))
        gj = int(np.clip(int(round(gcx)), 0, W - 1))
        if require_centroid_in_bud and not bud_tight[gi, gj]:
            continue
        region = np.zeros((H, W), dtype=bool)
        region[y0 : y0 + hh, x0 : x0 + ww] = local
        new_id = int(out.max()) + 1
        out[region] = np.uint16(new_id)
    return _relabel_sequential(out)


def _merge_mother_halo_roi_into_global(
    global_lbl: np.ndarray,
    roi_lbl: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    bud_tight: np.ndarray,
    halo: np.ndarray,
    min_area: int,
    max_area: int,
    min_halo_overlap: int,
    max_existing_label_fraction: float,
) -> np.ndarray:
    """
    Add mother-scale instances from a Cellpose ROI that lie **around** the bud.

    ``halo`` is typically ``dilated_bud & ~tight_bud``. Each accepted ROI component
    must overlap the halo by at least ``min_halo_overlap`` pixels, have area in
    ``[min_area, max_area]``, have its centroid **off** the tight bud (daughter
    pass owns the bud interior), and not be mostly already present in ``global_lbl``.
    """
    out = global_lbl.copy().astype(np.uint16)
    hh, ww = roi_lbl.shape
    H, W = out.shape
    halo_crop = halo[y0 : y0 + hh, x0 : x0 + ww]
    tight_crop = bud_tight[y0 : y0 + hh, x0 : x0 + ww]
    merged_crop = out[y0 : y0 + hh, x0 : x0 + ww]

    for L in np.unique(roi_lbl):
        if L == 0:
            continue
        local = roi_lbl == L
        area = int(local.sum())
        if area < min_area or area > max_area:
            continue
        if int(np.logical_and(local, halo_crop).sum()) < min_halo_overlap:
            continue
        cy_i, cx_i = np.where(local)
        gcy = y0 + float(np.mean(cy_i))
        gcx = x0 + float(np.mean(cx_i))
        gi = int(np.clip(int(round(gcy)), 0, H - 1))
        gj = int(np.clip(int(round(gcx)), 0, W - 1))
        if bud_tight[gi, gj]:
            continue
        existing = int(np.logical_and(local, merged_crop > 0).sum())
        if area > 0 and (existing / float(area)) > max_existing_label_fraction:
            continue
        region = np.zeros((H, W), dtype=bool)
        region[y0 : y0 + hh, x0 : x0 + ww] = local
        new_id = int(out.max()) + 1
        out[region] = np.uint16(new_id)
        merged_crop = out[y0 : y0 + hh, x0 : x0 + ww]

    return _relabel_sequential(out)


def _mask_to_dataframe_and_instances(
    masks_per_frame: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Flatten Cellpose label images into centroid rows and stacked binary crops.

    Parameters
    ----------
    masks_per_frame
        ``uint16`` label stack ``(T, H, W)``, background ``0``.

    Returns
    -------
    dataframe
        Columns ``frame`` (**1-based**, ``slice_index + 1``), ``x``, ``y``, integer
        ``mask`` column indexing into the stacked crops, ``segmentation_score``
        (unused; NaN).
    instance_masks
        ``uint8`` stack ``(N, H, W)`` of per-instance binary masks in row order.
    """
    rows = []
    instance_masks = []

    for frame_idx in range(masks_per_frame.shape[0]):
        frame_mask = masks_per_frame[frame_idx]
        labels = np.unique(frame_mask)
        labels = labels[labels > 0]

        for label in labels:
            binary = frame_mask == label
            ys, xs = np.nonzero(binary)

            if len(xs) == 0:
                continue

            x_centroid = float(xs.mean())
            y_centroid = float(ys.mean())

            mask_idx = len(instance_masks)
            instance_masks.append(binary.astype(np.uint8))

            rows.append(
                {
                    # Match regions.csv / TIFF slice f: frame = f + 1 (first frame is 1).
                    "frame": frame_idx + 1,
                    "x": x_centroid,
                    "y": y_centroid,
                    "mask": mask_idx,
                    "segmentation_score": np.nan,  # Cellpose does not expose per-instance score here
                }
            )

    df = pd.DataFrame(rows, columns=["frame", "x", "y", "mask", "segmentation_score"])

    if instance_masks:
        masks = np.stack(instance_masks, axis=0)
    else:
        masks = np.zeros((0, masks_per_frame.shape[1], masks_per_frame.shape[2]), dtype=np.uint8)

    return df, masks


def _build_cellpose_model(
    *,
    model_path: str | Path | None,
    model_type: str | None,
    use_gpu: bool,
) -> models.CellposeModel:
    """Construct a Cellpose model instance for segmentation passes."""
    if model_path is not None:
        logger.info(f"Loading custom Cellpose model from {model_path}")
        return models.CellposeModel(
            gpu=use_gpu,
            pretrained_model=str(model_path),
            model_type=model_type,
        )
    logger.info(f"Loading Cellpose model_type={model_type}")
    return models.CellposeModel(
        gpu=use_gpu,
        model_type=model_type,
    )


def _segment_single_frame(
    *,
    model: models.CellposeModel,
    img: np.ndarray,
    frame_idx: int,
    n_frames: int,
    diameter: float,
    segment_min_size: int,
    keep_max_size: int,
    cellprob_threshold: float,
    flow_threshold: float,
    bud_roi_resegment: bool,
    bud_roi_dilation: int,
    bud_roi_padding: int,
    bud_roi_diameter: float | None,
    bud_roi_min_size: int,
    bud_roi_max_new_area: int,
    bud_roi_require_centroid_in_bud: bool,
    mother_roi_resegment: bool,
    mother_roi_padding: int,
    mother_roi_bud_dilation: int | None,
    mother_roi_diameter: float | None,
    mother_roi_min_size: int,
    mother_roi_min_area: int,
    mother_roi_max_area: int,
    mother_roi_min_halo_overlap: int,
    mother_roi_max_existing_overlap: float,
    bud_frame: np.ndarray | None,
) -> np.ndarray:
    """Run full-frame + optional ROI segmentation for one frame."""
    masks, _, _ = model.eval(
        img,
        diameter=diameter,
        channels=[0, 0],  # grayscale
        cellprob_threshold=cellprob_threshold,
        flow_threshold=flow_threshold,
        min_size=segment_min_size,
        do_3D=False,
    )

    masks_all = _relabel_sequential(masks)
    masks_filtered = _filter_masks_max_area(masks_all, keep_max_size)
    masks_filtered = _filter_masks_min_area(masks_filtered, segment_min_size)

    merged = masks_filtered.astype(np.uint16)
    H, W = merged.shape

    if mother_roi_resegment and bud_frame is not None and bud_frame.any():
        bud_tight_m = bud_frame
        dil_m = mother_roi_bud_dilation if mother_roi_bud_dilation is not None else bud_roi_dilation
        foot_m = skmorph.disk(max(1, int(dil_m)))
        bud_dil_m = skmorph.binary_dilation(bud_tight_m, foot_m)
        halo_m = np.logical_and(bud_dil_m, np.logical_not(bud_tight_m))
        bbox_m = _bbox_from_binary_mask(bud_dil_m, mother_roi_padding, H, W)
        if bbox_m is not None and np.any(halo_m):
            y0m, y1m, x0m, x1m = bbox_m
            if (y1m - y0m) >= 4 and (x1m - x0m) >= 4:
                crop_m = img[y0m:y1m, x0m:x1m]
                d_m = float(mother_roi_diameter) if mother_roi_diameter is not None else float(diameter)
                masks_m, _, _ = model.eval(
                    crop_m,
                    diameter=d_m,
                    channels=[0, 0],
                    cellprob_threshold=cellprob_threshold,
                    flow_threshold=flow_threshold,
                    min_size=mother_roi_min_size,
                    do_3D=False,
                )
                masks_m_u = np.asarray(masks_m, dtype=np.uint16)
                masks_m_u = _relabel_sequential(masks_m_u)
                masks_m_u = _filter_masks_max_area(masks_m_u, keep_max_size)
                masks_m_u = _filter_masks_min_area(masks_m_u, mother_roi_min_size)
                merged = _merge_mother_halo_roi_into_global(
                    merged,
                    masks_m_u,
                    y0m,
                    y1m,
                    x0m,
                    x1m,
                    bud_tight_m,
                    halo_m,
                    mother_roi_min_area,
                    mother_roi_max_area,
                    mother_roi_min_halo_overlap,
                    mother_roi_max_existing_overlap,
                )
                if frame_idx % 25 == 0 or frame_idx == n_frames - 1:
                    logger.info(
                        "Frame %d: mother halo ROI Cellpose on %dx%d crop (diameter=%.1f)",
                        frame_idx,
                        y1m - y0m,
                        x1m - x0m,
                        d_m,
                    )

    if bud_roi_resegment and bud_frame is not None and bud_frame.any():
        bud_tight = bud_frame
        foot = skmorph.disk(max(1, int(bud_roi_dilation)))
        bud_dil = skmorph.binary_dilation(bud_tight, foot)
        bbox = _bbox_from_binary_mask(bud_dil, bud_roi_padding, H, W)
        if bbox is not None:
            y0, y1, x0, x1 = bbox
            if (y1 - y0) >= 4 and (x1 - x0) >= 4:
                crop = img[y0:y1, x0:x1]
                roi_diam = bud_roi_diameter if bud_roi_diameter is not None else max(6.0, float(diameter) * 0.55)
                masks_roi, _, _ = model.eval(
                    crop,
                    diameter=roi_diam,
                    channels=[0, 0],
                    cellprob_threshold=cellprob_threshold,
                    flow_threshold=flow_threshold,
                    min_size=bud_roi_min_size,
                    do_3D=False,
                )
                masks_roi_u = np.asarray(masks_roi, dtype=np.uint16)
                masks_roi_u = _relabel_sequential(masks_roi_u)
                masks_roi_u = _filter_masks_max_area(masks_roi_u, keep_max_size)
                masks_roi_u = _filter_masks_min_area(masks_roi_u, bud_roi_min_size)
                merged = _merge_roi_instances_into_global(
                    merged,
                    masks_roi_u,
                    y0,
                    y1,
                    x0,
                    x1,
                    bud_tight,
                    bud_roi_max_new_area,
                    bud_roi_require_centroid_in_bud,
                )
                if frame_idx % 25 == 0 or frame_idx == n_frames - 1:
                    logger.info(
                        "Frame %d: bud ROI Cellpose on %dx%d crop (diameter=%.1f)",
                        frame_idx,
                        y1 - y0,
                        x1 - x0,
                        roi_diam,
                    )

    if (frame_idx + 1) % 10 == 0 or frame_idx == n_frames - 1:
        logger.info(f"Done frame {frame_idx + 1}/{n_frames}")
    return merged


def _segment_frame_chunk(payload: dict[str, Any]) -> tuple[int, np.ndarray]:
    """Process one contiguous frame chunk in a worker process."""
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(key, "1")

    chunk_movie = payload["movie_chunk"]
    chunk_bud = payload.get("bud_chunk")
    start_idx = int(payload["start_idx"])
    n_frames = int(payload["n_frames"])
    model = _build_cellpose_model(
        model_path=payload.get("model_path"),
        model_type=payload.get("model_type"),
        use_gpu=bool(payload.get("use_gpu", False)),
    )

    out = np.zeros(chunk_movie.shape, dtype=np.uint16)
    for local_idx in range(chunk_movie.shape[0]):
        frame_idx = start_idx + local_idx
        bud_frame = None if chunk_bud is None else chunk_bud[local_idx]
        out[local_idx] = _segment_single_frame(
            model=model,
            img=_normalize_img(chunk_movie[local_idx]),
            frame_idx=frame_idx,
            n_frames=n_frames,
            diameter=float(payload["diameter"]),
            segment_min_size=int(payload["segment_min_size"]),
            keep_max_size=int(payload["keep_max_size"]),
            cellprob_threshold=float(payload["cellprob_threshold"]),
            flow_threshold=float(payload["flow_threshold"]),
            bud_roi_resegment=bool(payload["bud_roi_resegment"]),
            bud_roi_dilation=int(payload["bud_roi_dilation"]),
            bud_roi_padding=int(payload["bud_roi_padding"]),
            bud_roi_diameter=payload.get("bud_roi_diameter"),
            bud_roi_min_size=int(payload["bud_roi_min_size"]),
            bud_roi_max_new_area=int(payload["bud_roi_max_new_area"]),
            bud_roi_require_centroid_in_bud=bool(payload["bud_roi_require_centroid_in_bud"]),
            mother_roi_resegment=bool(payload["mother_roi_resegment"]),
            mother_roi_padding=int(payload["mother_roi_padding"]),
            mother_roi_bud_dilation=payload.get("mother_roi_bud_dilation"),
            mother_roi_diameter=payload.get("mother_roi_diameter"),
            mother_roi_min_size=int(payload["mother_roi_min_size"]),
            mother_roi_min_area=int(payload["mother_roi_min_area"]),
            mother_roi_max_area=int(payload["mother_roi_max_area"]),
            mother_roi_min_halo_overlap=int(payload["mother_roi_min_halo_overlap"]),
            mother_roi_max_existing_overlap=float(payload["mother_roi_max_existing_overlap"]),
            bud_frame=bud_frame,
        )
    return start_idx, out


def segment_cells_cellpose(
    input_images: str | Path | np.ndarray,
    output_path: str | Path | None = None,
    model_path: str | Path | None = None,
    model_type: str | None = None,
    use_gpu: bool = True,
    diameter: float = 20,
    channel_index: int = 0,
    segment_min_size: int = 40,
    keep_max_size: int = 1700,
    cellprob_threshold: float = 0.0,
    flow_threshold: float = 0.4,
    save_masks: bool = True,
    save_dataframe: bool = True,
    seed: int = 42,
    frame_parallel_workers: int = 1,
    cell_tracking: CellTrackingConfig | None = None,
    budding_regions: np.ndarray | None = None,
    bud_roi_resegment: bool = False,
    bud_roi_dilation: int = 12,
    bud_roi_padding: int = 10,
    bud_roi_diameter: float | None = None,
    bud_roi_min_size: int = 8,
    bud_roi_max_new_area: int = 2000,
    bud_roi_require_centroid_in_bud: bool = True,
    mother_roi_resegment: bool = False,
    mother_roi_padding: int = 16,
    mother_roi_bud_dilation: int | None = None,
    mother_roi_diameter: float | None = None,
    mother_roi_min_size: int = 30,
    mother_roi_min_area: int = 200,
    mother_roi_max_area: int = 4000,
    mother_roi_min_halo_overlap: int = 20,
    mother_roi_max_existing_overlap: float = 0.55,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Segment every frame with Cellpose, optionally refine near buds, then track cells.

    Global parameters apply to the full-frame ``model.eval`` call. ROI passes reuse
    the same Cellpose model with spatial crops defined by dilated budding masks.

    Parameters
    ----------
    input_images :
        TIFF path, directory of frames, or ``(T,H,W)`` array (see :func:`_load_movie`).
    output_path :
        If set, writes NPZ/TIFF/CSVs (see module docstring). Otherwise only returns arrays.
    model_path, model_type, use_gpu :
        Cellpose ``CellposeModel`` construction (custom weights vs built-in ``model_type``).
    diameter, segment_min_size, keep_max_size, cellprob_threshold, flow_threshold :
        Passed through to Cellpose and post-filters (:func:`_filter_masks_max_area`, etc.).
    channel_index :
        Which channel to take when ``input_images`` is 4D.
    save_masks, save_dataframe :
        Toggle disk writes under ``output_path``.
    seed :
        :func:`pipeline.config.set_random_seeds`.
    frame_parallel_workers :
        Number of per-frame worker processes for CPU runs (``1`` keeps sequential behavior).
    cell_tracking :
        :class:`~pipeline.config.CellTrackingConfig`: TrackPy ``max_dist``,
        ``max_frame_gap``, optional ``max_duration``, area ratio / shrink splits, and
        ``region_min_area`` for :func:`extract_regions_from_uint16_instances`. Shrinking
        tracks uses :func:`pipeline.trackPY_clustering.track_events_trackpy`.
    budding_regions :
        Optional ``(T,H,W)`` boolean stack (e.g. TAP budding channel). Resized to the
        movie when spatial sizes differ; required shape agreement on ``T``.
    bud_roi_* :
        Daughter-scale second pass on crops around the dilated tight bud mask.
    mother_roi_* :
        Mother halo pass **before** the bud ROI pass; instances must overlap the halo,
        satisfy area bounds, and avoid duplicating already-covered global labels.

    Returns
    -------
    tuple[pandas.DataFrame, numpy.ndarray]
        **df** — centroid detection table from :func:`_mask_to_dataframe_and_instances`
        (``frame`` is **1-based**). **instance_masks** — stacked binary crops ``(N,H,W)``.

    Notes
    -----
    When ``output_path`` is set, per-detection crops and TrackPy IDs are merged into
    ``regions.csv`` / ``cell_detection_masks.npz`` via
    :func:`pipeline.annotation_pipeline.annotation_pipeline_cells`.
    """
    set_random_seeds(seed)

    ct = cell_tracking if cell_tracking is not None else CellTrackingConfig()
    region_min_area = (
        ct.region_min_area if ct.region_min_area is not None else segment_min_size
    )

    movie = _load_movie(input_images=input_images, channel_index=channel_index)
    logger.info(f"Movie shape for Cellpose: {movie.shape}")

    bud_stack: np.ndarray | None = None
    if (bud_roi_resegment or mother_roi_resegment) and budding_regions is not None:
        try:
            bud_stack = _resize_bud_stack_to_movie(
                np.asarray(budding_regions).astype(bool), movie.shape
            )
            if bud_roi_resegment:
                logger.info(
                    "Bud ROI enabled (dilation=%d, max_new_area=%d)",
                    bud_roi_dilation,
                    bud_roi_max_new_area,
                )
            if mother_roi_resegment:
                logger.info(
                    "Mother halo ROI enabled (padding=%d, min_area=%d, max_area=%d)",
                    mother_roi_padding,
                    mother_roi_min_area,
                    mother_roi_max_area,
                )
        except ValueError as exc:
            logger.warning("Bud/mother ROI re-segmentation disabled: %s", exc)
            bud_stack = None

    masks_per_frame = np.zeros(movie.shape, dtype=np.uint16)
    n_frames = int(movie.shape[0])
    workers = max(1, int(frame_parallel_workers))
    if workers > 1 and use_gpu:
        logger.warning(
            "frame_parallel_workers=%d requested with use_gpu=True; "
            "forcing sequential frame processing to avoid GPU contention.",
            workers,
        )
        workers = 1
    workers = min(workers, n_frames)

    logger.info(
        "Segmenting %d frames (frame_parallel_workers=%d)...",
        n_frames,
        workers,
    )

    if workers == 1:
        model = _build_cellpose_model(
            model_path=model_path,
            model_type=model_type,
            use_gpu=use_gpu,
        )
        for t in range(n_frames):
            bud_frame = None if bud_stack is None else bud_stack[t]
            masks_per_frame[t] = _segment_single_frame(
                model=model,
                img=_normalize_img(movie[t]),
                frame_idx=t,
                n_frames=n_frames,
                diameter=diameter,
                segment_min_size=segment_min_size,
                keep_max_size=keep_max_size,
                cellprob_threshold=cellprob_threshold,
                flow_threshold=flow_threshold,
                bud_roi_resegment=bud_roi_resegment,
                bud_roi_dilation=bud_roi_dilation,
                bud_roi_padding=bud_roi_padding,
                bud_roi_diameter=bud_roi_diameter,
                bud_roi_min_size=bud_roi_min_size,
                bud_roi_max_new_area=bud_roi_max_new_area,
                bud_roi_require_centroid_in_bud=bud_roi_require_centroid_in_bud,
                mother_roi_resegment=mother_roi_resegment,
                mother_roi_padding=mother_roi_padding,
                mother_roi_bud_dilation=mother_roi_bud_dilation,
                mother_roi_diameter=mother_roi_diameter,
                mother_roi_min_size=mother_roi_min_size,
                mother_roi_min_area=mother_roi_min_area,
                mother_roi_max_area=mother_roi_max_area,
                mother_roi_min_halo_overlap=mother_roi_min_halo_overlap,
                mother_roi_max_existing_overlap=mother_roi_max_existing_overlap,
                bud_frame=bud_frame,
            )
    else:
        step = (n_frames + workers - 1) // workers
        futures = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for start_idx in range(0, n_frames, step):
                end_idx = min(start_idx + step, n_frames)
                payload: dict[str, Any] = {
                    "start_idx": start_idx,
                    "n_frames": n_frames,
                    "movie_chunk": movie[start_idx:end_idx],
                    "bud_chunk": None if bud_stack is None else bud_stack[start_idx:end_idx],
                    "model_path": str(model_path) if model_path is not None else None,
                    "model_type": model_type,
                    "use_gpu": bool(use_gpu),
                    "diameter": float(diameter),
                    "segment_min_size": int(segment_min_size),
                    "keep_max_size": int(keep_max_size),
                    "cellprob_threshold": float(cellprob_threshold),
                    "flow_threshold": float(flow_threshold),
                    "bud_roi_resegment": bool(bud_roi_resegment),
                    "bud_roi_dilation": int(bud_roi_dilation),
                    "bud_roi_padding": int(bud_roi_padding),
                    "bud_roi_diameter": bud_roi_diameter,
                    "bud_roi_min_size": int(bud_roi_min_size),
                    "bud_roi_max_new_area": int(bud_roi_max_new_area),
                    "bud_roi_require_centroid_in_bud": bool(bud_roi_require_centroid_in_bud),
                    "mother_roi_resegment": bool(mother_roi_resegment),
                    "mother_roi_padding": int(mother_roi_padding),
                    "mother_roi_bud_dilation": mother_roi_bud_dilation,
                    "mother_roi_diameter": mother_roi_diameter,
                    "mother_roi_min_size": int(mother_roi_min_size),
                    "mother_roi_min_area": int(mother_roi_min_area),
                    "mother_roi_max_area": int(mother_roi_max_area),
                    "mother_roi_min_halo_overlap": int(mother_roi_min_halo_overlap),
                    "mother_roi_max_existing_overlap": float(mother_roi_max_existing_overlap),
                }
                futures.append(pool.submit(_segment_frame_chunk, payload))

            for fut in as_completed(futures):
                start_idx, chunk_masks = fut.result()
                end_idx = start_idx + chunk_masks.shape[0]
                masks_per_frame[start_idx:end_idx] = chunk_masks

    df, instance_masks = _mask_to_dataframe_and_instances(masks_per_frame)

    logger.info(f"Detected {len(df)} cells across {movie.shape[0]} frames")
    logger.info(f"Instance masks shape: {instance_masks.shape}")

    if output_path is not None:
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        instance_seg_tif = output_path / "instance_segmentation.tif"
        masks_npy = output_path / "masks.npy"
        detections_csv = output_path / "detections.csv"
        extracted_cells_csv = output_path / "extracted_cells.csv"
        cell_regions_csv = output_path / "regions.csv"
        cell_masks_npz = output_path / "cell_detection_masks.npz"

        if save_dataframe:
            logger.info(f"Saving detection dataframe to {detections_csv}")
            df.to_csv(detections_csv, index=False)

        if save_masks:
            logger.info(f"Saving per-frame instance segmentation to {instance_seg_tif}")
            # #region agent log
            _dbg_log = Path("/home6/p324228/budding_detection/.cursor/debug-12bd68.log")
            try:
                import json
                import os
                import resource
                import shutil
                import time

                _rp = Path(instance_seg_tif).resolve()
                _par = _rp.parent
                _du = shutil.disk_usage(_par)
                _stv = os.statvfs(_par)
                _avail = int(_stv.f_bavail * _stv.f_frsize)
                _rlim = resource.getrlimit(resource.RLIMIT_FSIZE)
                _nb = int(masks_per_frame.nbytes)
                _pre = {
                    "sessionId": "12bd68",
                    "runId": "pre-fix",
                    "hypothesisId": "A-D",
                    "location": "step4_segment_cells.py:before_imwrite",
                    "message": "pre imwrite disk/array/limits",
                    "data": {
                        "out_resolved": str(_rp),
                        "disk_free_bytes": _du.free,
                        "statvfs_avail_bytes": _avail,
                        "masks_nbytes": _nb,
                        "free_lt_data": bool(_du.free < _nb),
                        "avail_lt_data": bool(_avail < _nb),
                        "masks_shape": list(masks_per_frame.shape),
                        "c_contiguous": bool(masks_per_frame.flags.c_contiguous),
                        "writeable": bool(masks_per_frame.flags.writeable),
                        "rlimit_fsize": [_rlim[0], _rlim[1]],
                        "pre_existing_bytes": _rp.stat().st_size if _rp.exists() else 0,
                    },
                    "timestamp": int(time.time() * 1000),
                }
                with open(_dbg_log, "a", encoding="utf-8") as _df:
                    _df.write(json.dumps(_pre) + "\n")
            except Exception as _e_pre:
                try:
                    import json
                    import time

                    with open(_dbg_log, "a", encoding="utf-8") as _df:
                        _df.write(
                            json.dumps(
                                {
                                    "sessionId": "12bd68",
                                    "runId": "pre-fix",
                                    "hypothesisId": "instrument",
                                    "location": "step4_segment_cells.py:before_imwrite",
                                    "message": "pre-write log failed",
                                    "data": {"err": str(_e_pre)},
                                    "timestamp": int(time.time() * 1000),
                                }
                            )
                            + "\n"
                        )
                except Exception:
                    pass
            # #endregion
            try:
                imwrite(instance_seg_tif, masks_per_frame)
            except OSError as _ioe:
                # #region agent log
                try:
                    import json
                    import time

                    with open(_dbg_log, "a", encoding="utf-8") as _df:
                        _df.write(
                            json.dumps(
                                {
                                    "sessionId": "12bd68",
                                    "runId": "pre-fix",
                                    "hypothesisId": "C",
                                    "location": "step4_segment_cells.py:imwrite_OSError",
                                    "message": "imwrite OSError",
                                    "data": {
                                        "errno": getattr(_ioe, "errno", None),
                                        "strerror": getattr(_ioe, "strerror", None),
                                        "args_repr": [repr(x) for x in _ioe.args],
                                    },
                                    "timestamp": int(time.time() * 1000),
                                }
                            )
                            + "\n"
                        )
                except Exception:
                    pass
                # #endregion
                raise

            logger.info(f"Saving stacked binary masks to {masks_npy}")
            np.save(masks_npy, instance_masks)

            # Build detection_id-keyed mask crops from the uint16 instance TIFF
            logger.info("Extracting cell mask crops from instance segmentation TIFF")
            cell_regions_raw = extract_regions_from_uint16_instances(
                tap_masks=str(instance_seg_tif),
                min_area=region_min_area,
                frame_base=1,
                save_masks_npz=str(cell_masks_npz),
            )

            # Run package-native cell tracking to assign persistent cell_id
            logger.info("Running annotation_pipeline_cells to assign tracked cell_id values")
            cells_df, cell_regions_tracked = annotation_pipeline_cells(
                str(instance_seg_tif),
                max_dist=ct.max_dist,
                max_frame_gap=ct.max_frame_gap,
                max_duration=ct.max_duration,
                max_area_ratio=ct.max_area_ratio,
                max_area_shrink_ratio=ct.max_area_shrink_ratio,
                min_area=region_min_area,
                regions=cell_regions_raw,
            )

            logger.info(f"Saving tracked cell table to {extracted_cells_csv}")
            cells_df.to_csv(extracted_cells_csv, index=False)

            # Merge tracked cell_id into the raw regions table that matches the NPZ masks
            merge_cols = ["frame", "label", "x", "y", "area"]
            tracked_cols = [c for c in ["frame", "label", "x", "y", "area", "cell_id"] if c in cell_regions_tracked.columns]

            if "cell_id" not in tracked_cols:
                raise ValueError("annotation_pipeline_cells output is missing required column 'cell_id'")

            logger.info("Merging tracked cell_id values into cell regions table")
            cell_regions = cell_regions_raw.merge(
                cell_regions_tracked[tracked_cols].drop_duplicates(),
                on=[c for c in merge_cols if c in cell_regions_raw.columns and c in cell_regions_tracked.columns],
                how="left",
            )

            missing_cell_ids = cell_regions["cell_id"].isna().sum()
            if missing_cell_ids > 0:
                logger.warning(
                    f"{missing_cell_ids} segmented cell regions could not be matched to tracked cell_id values"
                )

            logger.info(f"Saving tracked cell regions to {cell_regions_csv}")
            cell_regions.to_csv(cell_regions_csv, index=False)
    return df, instance_masks