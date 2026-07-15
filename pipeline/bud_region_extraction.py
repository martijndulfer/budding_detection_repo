"""Turn stacked segmentation masks into per-detection tables for TrackPy linking.

Typical pipeline inputs:

- **Binary budding movies** (``extract_regions_from_masks``): thresholded TAP /
  feature-derived stacks where any foreground pixel may belong to a bud candidate.
  Connected components per frame yield detections with bounding boxes and crops.

- **Cellpose instance TIFF** (``extract_regions_from_uint16_instances``): one
  uint16 label per cell per frame; each label becomes a detection row.

``frame`` in the returned DataFrame uses **1-based** time indices when
``frame_base=1`` (first slice of the stack is ``frame == 1``), consistent with
the rest of the budding pipeline.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import tifffile as tiff

_REGION_COLUMNS = (
    "detection_id",
    "frame",
    "label",
    "area",
    "x",
    "y",
    "y0",
    "y1",
    "x0",
    "x1",
)


def _detections_to_dataframe(detections: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(detections)
    if df.empty:
        df = pd.DataFrame(columns=list(_REGION_COLUMNS))
    return df


def extract_regions_from_masks(
    tap_masks: str | Path | np.ndarray,
    min_area: int = 20,
    frame_base: int = 1,
    save_masks_npz: str | Path | None = None,
) -> pd.DataFrame:
    """Extract one row per connected component per frame from a binary mask stack.

    Parameters
    ----------
    tap_masks
        Path to a TIFF/NPY stack, or an array of shape ``(T, H, W)`` or ``(H, W)``.
        Nonzero voxels are treated as foreground for labeling.
    min_area
        Discard components with area below this threshold (pixels).
    frame_base
        Added to the zero-based stack index ``f`` so ``frame = f + frame_base``.
        Default ``1`` matches pipeline CSVs (first frame is ``1``).
    save_masks_npz
        If set, write a compressed NPZ whose keys are ``detection_id`` strings and
        values are ``uint8`` crops of each component.

    Returns
    -------
    pandas.DataFrame
        Columns: ``detection_id``, ``frame``, ``label``, ``area``, ``x``, ``y``,
        ``y0``, ``y1``, ``x0``, ``x1`` (centroid and axis-aligned bounding box).
    """
    if isinstance(tap_masks, (str, Path)):
        tap_masks = Path(tap_masks)
        if tap_masks.suffix.lower() == ".npy":
            stack = np.load(tap_masks)
        else:
            stack = tiff.imread(tap_masks)
    else:
        stack = np.asarray(tap_masks)

    if stack.ndim == 2:
        stack = stack[None, ...]

    detections: list[dict[str, object]] = []
    mask_store: dict[str, np.ndarray] = {}
    det_id = 0

    for f in range(stack.shape[0]):
        mask = stack[f] > 0

        labels, n = ndi.label(mask)
        if n == 0:
            continue

        obj_slices = ndi.find_objects(labels)
        label_ids = np.arange(1, n + 1)
        areas = ndi.sum(mask, labels, index=label_ids)
        centroids = ndi.center_of_mass(mask, labels, index=label_ids)

        for lab, area, (cy, cx), slc in zip(label_ids, areas, centroids, obj_slices):
            if slc is None:
                continue

            area = int(area)
            if area < min_area:
                continue

            ys, xs = slc
            y0, y1 = int(ys.start), int(ys.stop)
            x0, x1 = int(xs.start), int(xs.stop)

            det_key = f"d{det_id}"
            det_id += 1

            crop = (labels[ys, xs] == lab).astype(np.uint8)

            detections.append(
                {
                    "detection_id": det_key,
                    "frame": int(f + frame_base),
                    "label": int(lab),
                    "area": area,
                    "x": float(cx),
                    "y": float(cy),
                    "y0": y0,
                    "y1": y1,
                    "x0": x0,
                    "x1": x1,
                }
            )

            if save_masks_npz is not None:
                mask_store[det_key] = crop

    df = _detections_to_dataframe(detections)

    if save_masks_npz is not None:
        np.savez_compressed(save_masks_npz, **mask_store)

    return df


def extract_regions_from_uint16_instances(
    tap_masks: str | Path,
    min_area: int = 20,
    frame_base: int = 1,
    save_masks_npz: str | Path | None = None,
) -> pd.DataFrame:
    """Extract one row per instance label per frame from a Cellpose-style TIFF.

    Each frame is a label image: background ``0``, each cell has a distinct
    nonzero value. Unlike ``extract_regions_from_masks``, components are not
    merged across frames; labels need not be consistent over time (TrackPy
    assigns persistent ``cell_id`` later).

    Parameters
    ----------
    tap_masks
        Path to a ``(T, H, W)`` uint16 TIFF (or ``(H, W)`` single-frame).
    min_area
        Ignore instances with pixel area below this value.
    frame_base
        Same convention as ``extract_regions_from_masks``: ``frame = f + frame_base``.
    save_masks_npz
        Optional NPZ of per-detection binary crops, keyed by ``detection_id``.

    Returns
    -------
    pandas.DataFrame
        Columns: ``detection_id``, ``frame``, ``label``, ``intensity`` (same as
        instance id), ``area``, ``x``, ``y``, ``y0``, ``y1``, ``x0``, ``x1``.

    Notes
    -----
    ``find_objects`` is indexed by label value minus one; pathological label gaps
    are handled by skipping missing slices.
    """
    stack = tiff.imread(tap_masks)

    if stack.ndim == 2:
        stack = stack[None, ...]

    detections: list[dict[str, object]] = []
    mask_store: dict[str, np.ndarray] = {}
    det_id = 0

    for f in range(stack.shape[0]):
        labels = stack[f]

        label_ids = np.unique(labels)
        label_ids = label_ids[label_ids != 0]

        if len(label_ids) == 0:
            continue

        counts = np.bincount(labels.ravel())
        obj_slices = ndi.find_objects(labels)

        for val in label_ids:
            area = int(counts[val])
            if area < min_area:
                continue

            slc = obj_slices[val - 1] if val - 1 < len(obj_slices) else None
            if slc is None:
                continue

            ys, xs = slc
            y0, y1 = int(ys.start), int(ys.stop)
            x0, x1 = int(xs.start), int(xs.stop)

            obj_mask = labels[ys, xs] == val
            cy, cx = ndi.center_of_mass(labels == val)

            det_key = f"d{det_id}"
            det_id += 1

            crop = obj_mask.astype(np.uint8)

            detections.append(
                {
                    "detection_id": det_key,
                    "frame": int(f + frame_base),
                    "label": int(val),
                    "intensity": int(val),
                    "area": area,
                    "x": float(cx),
                    "y": float(cy),
                    "y0": y0,
                    "y1": y1,
                    "x0": x0,
                    "x1": x1,
                }
            )

            if save_masks_npz is not None:
                mask_store[det_key] = crop

    df = _detections_to_dataframe(detections)

    if save_masks_npz is not None:
        np.savez_compressed(save_masks_npz, **mask_store)

    return df
