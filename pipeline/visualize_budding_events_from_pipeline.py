"""
Visualize budding-event detections as a colored overlay movie.

This helper is primarily used by pipeline Step 5 (TrackPy clustering / event
annotation) to produce an RGB overlay for quick qualitative inspection.

Inputs
------
- ``regions_csv``: a regions table (typically TAP ``regions.csv``) containing one
  row per bud detection with an ``event_id`` (TrackPy cluster id) and a
  1-based ``frame`` column.
- ``masks_npz``: cropped boolean masks keyed by ``detection_id``.
- ``movie_tif``: the raw microscopy movie (stack) to overlay.

Frame indexing
--------------
Movies are indexed 0..T-1 in arrays. Pipeline region tables use **1-based**
frames by convention. ``frame_base_in_regions`` controls this mapping:

- if regions use frame==1 for the first movie frame, set ``frame_base_in_regions=1`` (default)
- if regions use frame==0 for the first movie frame, set ``frame_base_in_regions=0``

Output
------
Writes an RGB TIFF stack (``photometric="rgb"``). The returned array is the RGB
stack with shape ``(T, H, W, 3)`` and dtype ``uint8``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import tifffile as tiff



def _load_movie(
    input_images: str | Path | np.ndarray,
    channel_index: int = 0,
) -> np.ndarray:
    """Load movie and coerce to shape (T, H, W)."""
    if isinstance(input_images, (str, Path)):
        input_path = Path(input_images)

        if input_path.is_file():
            arr = tiff.imread(input_path)
        else:
            tiff_files = sorted(input_path.glob("*.tif")) + sorted(input_path.glob("*.tiff"))
            if not tiff_files:
                raise ValueError(f"No TIFF files found in {input_path}")
            arr = np.stack([tiff.imread(f) for f in tiff_files], axis=0)
    else:
        arr = np.asarray(input_images)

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

def _stable_color_from_id(eid: int) -> np.ndarray:
    """
    Deterministic bright-ish RGB color for an integer id.
    Returns uint8 RGB (3,).
    """
    # Simple hash -> 0..1
    x = (eid * 2654435761) & 0xFFFFFFFF
    r = (x & 0xFF) / 255.0
    g = ((x >> 8) & 0xFF) / 255.0
    b = ((x >> 16) & 0xFF) / 255.0
    # push away from very dark colors
    v = np.array([r, g, b], dtype=np.float32)
    v = 0.25 + 0.75 * v
    return (255 * np.clip(v, 0, 1)).astype(np.uint8)

def _normalize_to_uint8(frame: np.ndarray) -> np.ndarray:
    """Percentile-normalize grayscale frame and cast to uint8."""
    f = frame.astype(np.float32)
    lo, hi = np.percentile(f, (1, 99))
    if hi <= lo:
        hi = lo + 1.0
    f = (f - lo) / (hi - lo)
    return (255 * np.clip(f, 0, 1)).astype(np.uint8)

def _draw_disk(mask: np.ndarray, cy: float, cx: float, r: float) -> None:
    """
    Draw filled disk into boolean mask (in-place).
    """
    H, W = mask.shape
    if r <= 0:
        return
    y0 = int(max(0, np.floor(cy - r)))
    y1 = int(min(H - 1, np.ceil(cy + r)))
    x0 = int(max(0, np.floor(cx - r)))
    x1 = int(min(W - 1, np.ceil(cx + r)))
    if y1 < y0 or x1 < x0:
        return

    yy = np.arange(y0, y1 + 1)[:, None]
    xx = np.arange(x0, x1 + 1)[None, :]
    disk = (yy - cy) ** 2 + (xx - cx) ** 2 <= (r ** 2)
    mask[y0:y1 + 1, x0:x1 + 1] |= disk

def event_visualisation(
    regions_csv: str,
    masks_npz: str,
    movie_tif: str,
    out_path: str | None = None,
    alpha: float = 0.0,
    min_event_id: int = 0,
    frame_base_in_regions: int = 1,
):
    """
    Render an RGB overlay movie tinted by ``event_id``.

    Each detected bud mask is blended into the grayscale movie frame using a
    deterministic per-``event_id`` color.

    Parameters
    ----------
    regions_csv, masks_npz, movie_tif:
        See module docstring.
    out_path:
        Where to write the RGB TIFF. If omitted, ``<movie_tif>_event_overlay_masks.tif``.
    alpha:
        Blend factor in [0, 1]. 0 means no overlay, 1 means pure color in mask pixels.
    min_event_id:
        Skip event ids below this threshold.
    frame_base_in_regions:
        Base for the regions table frame index (see module docstring).

    Returns
    -------
    out:
        RGB stack, shape (T,H,W,3), dtype uint8.
    """
    # movie
    stack = _load_movie(movie_tif)
    T, H, W = stack.shape
    # regions + mask crops
    regions = pd.read_csv(regions_csv)
    crops = np.load(masks_npz, allow_pickle=False)

    required = {"detection_id", "frame", "y0", "y1", "x0", "x1", "event_id"}
    missing = required - set(regions.columns)
    if missing:
        raise ValueError(f"regions is missing required columns for mask overlay: {missing}")

    regions = regions[regions["event_id"].astype(int) >= min_event_id].copy()

    # consistent colors per event
    unique_eids = np.sort(regions["event_id"].astype(int).unique())
    color_map = {int(eid): _stable_color_from_id(int(eid)) for eid in unique_eids}

    out = np.zeros((T, H, W, 3), dtype=np.uint8)

    for t in range(T):
        base = _normalize_to_uint8(stack[t])
        rgb = np.repeat(base[:, :, None], 3, axis=2).astype(np.float32)

        # map 0-based movie frame -> frame value in regions.csv
        frame_val = t + frame_base_in_regions
        curr = regions[regions["frame"].astype(int) == frame_val]
        if curr.empty:
            out[t] = rgb.astype(np.uint8)
            continue

        overlay = np.zeros((H, W, 3), dtype=np.float32)
        overlay_mask_any = np.zeros((H, W), dtype=bool)

        for _, row in curr.iterrows():
            det_id = str(row["detection_id"])
            if det_id not in crops:
                continue

            y0, y1 = int(row["y0"]), int(row["y1"])
            x0, x1 = int(row["x0"]), int(row["x1"])
            crop = crops[det_id].astype(bool)

            # safety if something is off by one
            hh = min(y1 - y0, crop.shape[0])
            ww = min(x1 - x0, crop.shape[1])
            if hh <= 0 or ww <= 0:
                continue

            eid = int(row["event_id"])
            col = color_map.get(eid, np.array([255, 0, 0], dtype=np.uint8)).astype(np.float32)

            sub = crop[:hh, :ww]
            overlay[y0:y0+hh, x0:x0+ww][sub] = col
            overlay_mask_any[y0:y0+hh, x0:x0+ww] |= sub

        a = float(alpha)
        rgb[overlay_mask_any] = (1 - a) * rgb[overlay_mask_any] + a * overlay[overlay_mask_any]
        out[t] = np.clip(rgb, 0, 255).astype(np.uint8)

    if out_path is None:
        out_path = movie_tif.replace(".tif", "_event_overlay_masks.tif")

    tiff.imwrite(out_path, out, photometric="rgb")
    return out
if __name__ == "__main__":
    for i in range(1, 2):
        movie = f"manual annotation/mov{i}/mov{i}.tif"
        regions_csv = f"TAP/mov{i}/regions.csv"
        masks_npz = f"TAP/mov{i}/bud_detection_masks.npz"
        out_path = f"manual annotation/mov{i}/mov{i}_event_overlay_masks.tif"

        event_visualisation(
            regions_csv=regions_csv,
            masks_npz=masks_npz,
            movie_tif=movie,
            out_path=out_path,
            alpha=0.9,
            min_event_id=0,
            frame_base_in_regions=1,  # because your regions frames start at 1
        )