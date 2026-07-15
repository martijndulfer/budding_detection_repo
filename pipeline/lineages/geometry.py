"""Low-level mask and bbox geometry (no table / lineage orchestration)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt


def bbox_min_distance(bbox_a, bbox_b):
    """Return Euclidean minimum distance between two axis-aligned bounding boxes."""
    ay0, ay1, ax0, ax1 = map(int, bbox_a)
    by0, by1, bx0, bx1 = map(int, bbox_b)

    dx = max(0, max(ax0 - bx1, bx0 - ax1))
    dy = max(0, max(ay0 - by1, by0 - ay1))
    return float(np.hypot(dx, dy))


def bbox_centroid(bbox):
    """Return ``(y, x)`` center coordinates of a bounding box."""
    y0, y1, x0, x1 = map(float, bbox)
    return ((y0 + y1) / 2.0, (x0 + x1) / 2.0)


def compute_centroid(mask, bbox):
    """Compute global-image centroid of a local mask crop using its bounding box."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return bbox_centroid(bbox)

    y0, y1, x0, x1 = map(float, bbox)
    cy = y0 + ys.mean()
    cx = x0 + xs.mean()
    return (float(cy), float(cx))


def mask_to_boundary(mask):
    """Extract one-pixel boundary ring from a boolean mask."""
    if mask.sum() == 0:
        return mask.copy()
    eroded = binary_erosion(mask)
    return np.logical_and(mask, ~eroded)


def place_on_local_canvas(mask_a, bbox_a, mask_b, bbox_b, pad=3):
    """Paste two crop masks into a shared local canvas for overlap/distance operations."""
    ay0, ay1, ax0, ax1 = map(int, bbox_a)
    by0, by1, bx0, bx1 = map(int, bbox_b)

    y0 = min(ay0, by0) - pad
    y1 = max(ay1, by1) + pad
    x0 = min(ax0, bx0) - pad
    x1 = max(ax1, bx1) + pad

    H = y1 - y0
    W = x1 - x0

    a_canvas = np.zeros((H, W), dtype=bool)
    b_canvas = np.zeros((H, W), dtype=bool)

    a_canvas[ay0 - y0 : ay1 - y0, ax0 - x0 : ax1 - x0] = mask_a
    b_canvas[by0 - y0 : by1 - y0, bx0 - x0 : bx1 - x0] = mask_b

    return a_canvas, b_canvas


def bud_fully_encapsulated_by_cell(
    bud_mask: np.ndarray,
    bud_bbox: tuple[int, int, int, int],
    cell_mask: np.ndarray,
    cell_bbox: tuple[int, int, int, int],
    *,
    min_fraction: float = 0.98,
    canvas_pad: int = 1,
) -> bool:
    """
    Return True when at least ``min_fraction`` of bud pixels lie inside cell mask.

    This indicates the bud is almost entirely covered by the candidate cell label.
    """
    a_canvas, b_canvas = place_on_local_canvas(
        np.asarray(bud_mask, dtype=bool),
        bud_bbox,
        np.asarray(cell_mask, dtype=bool),
        cell_bbox,
        pad=int(canvas_pad),
    )
    bud_pixels = int(np.sum(a_canvas))
    if bud_pixels == 0:
        return False
    frac = float(np.sum(a_canvas & b_canvas) / bud_pixels)
    return frac >= float(min_fraction)


def boundary_distance_from_crops(boundary_a, bbox_a, boundary_b, bbox_b, pad=3):
    """Return minimum boundary-to-boundary distance after aligning both crops."""
    if boundary_a.sum() == 0 or boundary_b.sum() == 0:
        return np.inf

    a_canvas, b_canvas = place_on_local_canvas(boundary_a, bbox_a, boundary_b, bbox_b, pad=pad)

    if np.any(a_canvas & b_canvas):
        return 0.0

    dist = distance_transform_edt(~b_canvas)
    vals = dist[a_canvas]
    if vals.size == 0:
        return np.inf
    return float(vals.min())


def contact_pixels_from_crops(mask_a, bbox_a, mask_b, bbox_b, dilation_iters=2):
    """Count contact pixels between mask A (dilated) and mask B on a shared canvas."""
    if mask_a.sum() == 0 or mask_b.sum() == 0:
        return 0

    pad = dilation_iters + 1
    a_canvas, b_canvas = place_on_local_canvas(mask_a, bbox_a, mask_b, bbox_b, pad=pad)
    a_dil = binary_dilation(a_canvas, iterations=dilation_iters)
    return int(np.logical_and(a_dil, b_canvas).sum())


def boundary_contact_from_crops(boundary_a, bbox_a, boundary_b, bbox_b, dilation_iters=2):
    """Count contact pixels between dilated boundary A and boundary B."""
    if boundary_a.sum() == 0 or boundary_b.sum() == 0:
        return 0

    pad = dilation_iters + 1
    a_canvas, b_canvas = place_on_local_canvas(boundary_a, bbox_a, boundary_b, bbox_b, pad=pad)
    a_dil = binary_dilation(a_canvas, iterations=dilation_iters)
    return int(np.logical_and(a_dil, b_canvas).sum())


def mask_iou_from_crops(mask_a, bbox_a, mask_b, bbox_b, pad=3):
    """Compute intersection-over-union of two masks after local-canvas alignment."""
    if mask_a.sum() == 0 or mask_b.sum() == 0:
        return 0.0

    a_canvas, b_canvas = place_on_local_canvas(mask_a, bbox_a, mask_b, bbox_b, pad=pad)
    inter = np.logical_and(a_canvas, b_canvas).sum()
    union = np.logical_or(a_canvas, b_canvas).sum()

    if union == 0:
        return 0.0
    return float(inter / union)


def mask_overlap_fraction_from_crops(mask_a, bbox_a, mask_b, bbox_b, pad=3):
    """
    Fraction of bud mask covered by cell mask on a shared local canvas.
    Good when daughter track is expected to occupy the same pixels as the bud.
    """
    if mask_a.sum() == 0 or mask_b.sum() == 0:
        return 0.0

    a_canvas, b_canvas = place_on_local_canvas(mask_a, bbox_a, mask_b, bbox_b, pad=pad)
    inter = np.logical_and(a_canvas, b_canvas).sum()
    denom = max(int(a_canvas.sum()), 1)
    return float(inter / denom)


def bud_overlap_fraction_inside_cell(
    bud_mask: np.ndarray,
    bud_bbox: tuple[int, int, int, int],
    cell_mask: np.ndarray,
    cell_bbox: tuple[int, int, int, int],
    *,
    canvas_pad: int = 3,
) -> float:
    """
    Fraction of bud foreground pixels that lie inside the candidate cell mask [0, 1].

    Same geometry as :func:`mask_overlap_fraction_from_crops` (shared local canvas);
    complements :func:`bud_fully_encapsulated_by_cell` (boolean at a high threshold).
    """
    return mask_overlap_fraction_from_crops(
        np.asarray(bud_mask, dtype=bool),
        bud_bbox,
        np.asarray(cell_mask, dtype=bool),
        cell_bbox,
        pad=int(canvas_pad),
    )


def bud_engulf_fraction_same_canvas(bud_mask: np.ndarray, cell_mask: np.ndarray) -> float:
    """Bud and cell boolean masks already aligned on the same crop; engulfment fraction in [0, 1]."""
    b = np.asarray(bud_mask, dtype=bool)
    c = np.asarray(cell_mask, dtype=bool)
    n = int(np.count_nonzero(b))
    if n == 0:
        return 0.0
    return float(np.count_nonzero(np.logical_and(b, c)) / float(n))
