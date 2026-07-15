"""Interior-to-interior neck path features on early/late temporal-average crops."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage as ndi
from skimage.graph import route_through_array

from pipeline.lineages.mother_assignment.features import interpretable_v2 as iv2

EPS = iv2.EPS

INTERIOR_PATH_FEATURE_COLUMNS: tuple[str, ...] = (
    "avg_early_interior_path_cost",
    "avg_early_interior_path_ease",
    "avg_early_reference_path_cost",
    "avg_early_path_valid",
    "avg_late_interior_path_cost",
    "avg_late_interior_path_ease",
    "avg_late_reference_path_cost",
    "avg_late_path_valid",
    "avg_late_minus_early_path_ease",
    "avg_early_to_late_path_ease_ratio",
    "interior_connection_score",
)

DEFAULT_INTERIOR_PATH = {
    "interior_path_enabled": True,
    "interior_candidate_erode_px": 6,
    "interior_bud_erode_px": 3,
    "interior_bud_core_radius_px": 4,
    "interior_corridor_half_width_px": 12,
    "interior_early_start_offset": 0,
    "interior_early_end_offset": 3,
    "interior_late_start_offset": 4,
    "interior_late_end_offset": 8,
    "interior_crop_pad_px": 28,
    "interior_reference_angles_deg": (-120, -90, 90, 120),
    "interior_outside_corridor_cost": 1e6,
    "interior_connection_early_weight": 0.7,
}


@dataclass(frozen=True)
class InteriorPathDiagnostics:
    early_avg: np.ndarray
    late_avg: np.ndarray
    early_cost: np.ndarray
    late_cost: np.ndarray
    crop_ys: slice
    crop_xs: slice
    early_path: list[tuple[int, int]]
    late_path: list[tuple[int, int]]
    early_reference_paths: list[list[tuple[int, int]]]
    late_reference_paths: list[list[tuple[int, int]]]
    early_candidate_core: np.ndarray
    late_candidate_core: np.ndarray
    early_bud_core: np.ndarray
    late_bud_core: np.ndarray
    early_corridor: np.ndarray
    late_corridor: np.ndarray
    features: dict[str, float]


def merged_interior_path_config(interp_cfg: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(DEFAULT_INTERIOR_PATH)
    out.update(interp_cfg or {})
    return out


def _frame_to_index(frame: int, n_frames: int) -> int | None:
    frame = int(frame)
    if 0 <= frame < n_frames:
        return frame
    if 0 <= frame - 1 < n_frames:
        return frame - 1
    return None


def _normalize_image(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    if arr.size == 0:
        return arr
    p1, p99 = np.percentile(arr, [1, 99])
    den = max(1e-9, float(p99 - p1))
    return np.clip((arr - p1) / den, 0.0, 1.0)


def _crop_box_from_masks(
    masks: Sequence[np.ndarray | None],
    h: int,
    w: int,
    pad: int,
) -> tuple[slice, slice]:
    union = np.zeros((h, w), dtype=bool)
    for mask in masks:
        if mask is not None:
            union |= mask.astype(bool)
    ys, xs = np.nonzero(union)
    if ys.size == 0:
        cy, cx = h // 2, w // 2
        r = min(h, w) // 6
        return slice(max(0, cy - r), min(h, cy + r)), slice(max(0, cx - r), min(w, cx + r))
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    return slice(y0, y1), slice(x0, x1)


def _eroded_core(mask: np.ndarray, radius_px: int) -> np.ndarray:
    if mask.sum() == 0:
        return np.zeros_like(mask, dtype=bool)
    iters = max(1, int(radius_px))
    core = ndi.binary_erosion(mask.astype(bool), iterations=iters)
    return core if core.sum() > 0 else mask.astype(bool)


def _bud_core(mask: np.ndarray | None, *, erode_px: int, disk_radius_px: int) -> np.ndarray:
    h, w = mask.shape if mask is not None else (0, 0)
    if mask is None or mask.sum() == 0:
        return np.zeros((h, w), dtype=bool)
    core = _eroded_core(mask.astype(bool), erode_px)
    if core.sum() >= 3:
        return core
    centroid = iv2.mask_centroid(mask)
    if centroid is None:
        return core
    yy, xx = np.ogrid[:h, :w]
    r2 = (yy - centroid[0]) ** 2 + (xx - centroid[1]) ** 2
    disk = r2 <= float(disk_radius_px) ** 2
    return disk & mask.astype(bool) if (disk & mask.astype(bool)).any() else disk


def _temporal_mask_union(
    data: iv2.MovieData,
    *,
    frame_lo: int,
    frame_hi: int,
    mask_at_frame: Any,
) -> np.ndarray | None:
    h, w = data.image_shape_hw
    union = np.zeros((h, w), dtype=bool)
    for frame in range(int(frame_lo), int(frame_hi) + 1):
        mask = mask_at_frame(int(frame))
        if mask is not None:
            union |= mask.astype(bool)
    return union if union.any() else None


def _temporal_average_image(
    data: iv2.MovieData,
    *,
    frame_lo: int,
    frame_hi: int,
    crop_ys: slice,
    crop_xs: slice,
) -> np.ndarray | None:
    if data.image is None:
        return None
    stack = np.asarray(data.image)
    n_frames = int(stack.shape[0])
    accum: np.ndarray | None = None
    count = 0
    for frame in range(int(frame_lo), int(frame_hi) + 1):
        idx = _frame_to_index(frame, n_frames)
        if idx is None:
            continue
        crop = np.asarray(stack[idx], dtype=np.float32)[crop_ys, crop_xs]
        if accum is None:
            accum = np.zeros_like(crop, dtype=np.float64)
        accum += crop
        count += 1
    if accum is None or count == 0:
        return None
    return (accum / float(count)).astype(np.float32)


def _corridor_mask(shape: tuple[int, int], start_yx: np.ndarray, end_yx: np.ndarray, half_width: int) -> np.ndarray:
    h, w = shape
    corridor = np.zeros((h, w), dtype=bool)
    vec = end_yx - start_yx
    dist = float(np.linalg.norm(vec))
    if dist <= EPS:
        cy, cx = int(round(start_yx[0])), int(round(start_yx[1]))
        y0, y1 = max(0, cy - half_width), min(h, cy + half_width + 1)
        x0, x1 = max(0, cx - half_width), min(w, cx + half_width + 1)
        corridor[y0:y1, x0:x1] = True
        return corridor
    direction = vec / dist
    perp = np.array([-direction[1], direction[0]], dtype=float)
    n_steps = max(2, int(math.ceil(dist)) + 1)
    for frac in np.linspace(0.0, 1.0, n_steps):
        base = start_yx + frac * vec
        for off in range(-int(half_width), int(half_width) + 1):
            p = base + float(off) * perp
            y = int(round(float(p[0])))
            x = int(round(float(p[1])))
            if 0 <= y < h and 0 <= x < w:
                corridor[y, x] = True
    return ndi.binary_dilation(corridor, iterations=1)


def _seed_point(core: np.ndarray, target_yx: np.ndarray) -> tuple[int, int] | None:
    ys, xs = np.nonzero(core)
    if ys.size == 0:
        return None
    pts = np.column_stack([ys.astype(float), xs.astype(float)])
    d2 = np.sum((pts - target_yx[None, :]) ** 2, axis=1)
    idx = int(np.argmin(d2))
    return int(ys[idx]), int(xs[idx])


def _path_cost(cost_map: np.ndarray, path: Sequence[tuple[int, int]]) -> float:
    if not path:
        return float("inf")
    vals = [float(cost_map[y, x]) for y, x in path]
    return float(np.mean(vals))


def _find_path(
    cost_map: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
) -> tuple[list[tuple[int, int]], float]:
    h, w = cost_map.shape
    if not (0 <= start[0] < h and 0 <= start[1] < w and 0 <= end[0] < h and 0 <= end[1] < w):
        return [], float("inf")
    try:
        indices, weight = route_through_array(cost_map, start, end, fully_connected=True)
    except Exception:
        return [], float("inf")
    path = [(int(y), int(x)) for y, x in indices]
    return path, float(weight) / max(1, len(path))


def _reference_endpoints(
    start_yx: np.ndarray,
    target_yx: np.ndarray,
    *,
    angles_deg: Sequence[float],
    shape: tuple[int, int],
) -> list[np.ndarray]:
    h, w = shape
    vec = target_yx - start_yx
    dist = float(np.linalg.norm(vec))
    if dist <= EPS:
        return []
    base_angle = math.atan2(float(vec[0]), float(vec[1]))
    ends: list[np.ndarray] = []
    for delta in angles_deg:
        angle = base_angle + math.radians(float(delta))
        direction = np.array([math.sin(angle), math.cos(angle)], dtype=float)
        end = start_yx + direction * dist
        end[0] = float(np.clip(end[0], 1, h - 2))
        end[1] = float(np.clip(end[1], 1, w - 2))
        ends.append(end)
    return ends


def interior_path_features_for_average(
    avg_image: np.ndarray,
    candidate_union: np.ndarray,
    bud_union: np.ndarray,
    *,
    cfg: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, Any]]:
    zero = {
        "cost": 0.0,
        "ease": 0.0,
        "reference_cost": 0.0,
        "valid": 0.0,
        "path": [],
        "reference_paths": [],
        "candidate_core": np.zeros_like(avg_image, dtype=bool),
        "bud_core": np.zeros_like(avg_image, dtype=bool),
        "corridor": np.zeros_like(avg_image, dtype=bool),
        "cost_map": np.zeros_like(avg_image, dtype=np.float32),
    }
    if avg_image.size == 0 or candidate_union.sum() == 0 or bud_union.sum() == 0:
        return {k: 0.0 for k in ("cost", "ease", "reference_cost", "valid")}, zero

    cand_core = _eroded_core(candidate_union, int(cfg["interior_candidate_erode_px"]))
    bud_core = _bud_core(
        bud_union,
        erode_px=int(cfg["interior_bud_erode_px"]),
        disk_radius_px=int(cfg["interior_bud_core_radius_px"]),
    )
    cand_cent = iv2.mask_centroid(cand_core)
    bud_cent = iv2.mask_centroid(bud_core)
    if cand_cent is None or bud_cent is None:
        return {k: 0.0 for k in ("cost", "ease", "reference_cost", "valid")}, zero

    corridor = _corridor_mask(
        avg_image.shape,
        cand_cent,
        bud_cent,
        int(cfg["interior_corridor_half_width_px"]),
    )
    norm = _normalize_image(avg_image)
    cost_map = norm.astype(np.float32)
    outside = float(cfg["interior_outside_corridor_cost"])
    cost_map = cost_map.copy()
    cost_map[~corridor] = outside
    cost_map += 0.02  # keep every corridor pixel traversable

    start = _seed_point(cand_core, bud_cent)
    end = _seed_point(bud_core, cand_cent)
    if start is None or end is None:
        return {k: 0.0 for k in ("cost", "ease", "reference_cost", "valid")}, zero

    path, path_cost = _find_path(cost_map, start, end)
    if not path:
        return {k: 0.0 for k in ("cost", "ease", "reference_cost", "valid")}, zero

    ref_costs: list[float] = []
    ref_paths: list[list[tuple[int, int]]] = []
    for ref_end_yx in _reference_endpoints(
        cand_cent,
        bud_cent,
        angles_deg=cfg.get("interior_reference_angles_deg", (-120, -90, 90, 120)),
        shape=avg_image.shape,
    ):
        ref_end = (int(round(ref_end_yx[0])), int(round(ref_end_yx[1])))
        ref_path, ref_cost = _find_path(cost_map, start, ref_end)
        if ref_path:
            ref_costs.append(ref_cost)
            ref_paths.append(ref_path)

    if len(ref_costs) < 2:
        return {
            "cost": float(path_cost),
            "ease": 0.0,
            "reference_cost": 0.0,
            "valid": 0.0,
        }, {
            **zero,
            "path": path,
            "candidate_core": cand_core,
            "bud_core": bud_core,
            "corridor": corridor,
            "cost_map": cost_map,
        }

    reference_cost = float(np.median(ref_costs))
    ease = iv2.clip01(1.0 - path_cost / (reference_cost + EPS))
    return {
        "cost": float(path_cost),
        "ease": float(ease),
        "reference_cost": float(reference_cost),
        "valid": 1.0,
    }, {
        "path": path,
        "reference_paths": ref_paths,
        "candidate_core": cand_core,
        "bud_core": bud_core,
        "corridor": corridor,
        "cost_map": cost_map,
    }


def extract_interior_path_features(
    data: iv2.MovieData,
    event_id: int,
    candidate_cell_id: int,
    interp_cfg: Mapping[str, Any],
) -> dict[str, float]:
    """Compute early/late interior-path features for one event-candidate pair."""
    cfg = merged_interior_path_config(interp_cfg)
    zero = {name: 0.0 for name in INTERIOR_PATH_FEATURE_COLUMNS}
    if not bool(cfg.get("interior_path_enabled", True)) or data.image is None:
        return zero

    bud_insts = iv2.event_bud_instances(data, event_id)
    if not bud_insts:
        return zero
    bud_by_frame = {inst.frame: inst for inst in bud_insts}
    cell_by_key = iv2.build_instances_by_frame_and_id(data.cell_regions, data.cell_masks, "cell_id")
    t_birth = min(bud_by_frame)

    early_lo = t_birth + int(cfg["interior_early_start_offset"])
    early_hi = t_birth + int(cfg["interior_early_end_offset"])
    late_lo = t_birth + int(cfg["interior_late_start_offset"])
    late_hi = t_birth + int(cfg["interior_late_end_offset"])

    frame_masks: list[np.ndarray | None] = []
    for frame in range(early_lo, late_hi + 1):
        frame_masks.append(iv2.get_bud_mask_at(data, bud_by_frame, frame))
        frame_masks.append(iv2.get_cell_mask_at(data, cell_by_key, frame, candidate_cell_id))
    crop_ys, crop_xs = _crop_box_from_masks(
        frame_masks,
        *data.image_shape_hw,
        int(cfg["interior_crop_pad_px"]),
    )

    def _crop(mask: np.ndarray | None) -> np.ndarray | None:
        if mask is None:
            return None
        return mask[crop_ys, crop_xs]

    def _window_union(frame_lo: int, frame_hi: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        cand = _temporal_mask_union(
            data,
            frame_lo=frame_lo,
            frame_hi=frame_hi,
            mask_at_frame=lambda frame, cid=int(candidate_cell_id): iv2.get_cell_mask_at(
                data, cell_by_key, frame, cid
            ),
        )
        bud = _temporal_mask_union(
            data,
            frame_lo=frame_lo,
            frame_hi=frame_hi,
            mask_at_frame=lambda frame: iv2.get_bud_mask_at(data, bud_by_frame, frame),
        )
        return _crop(cand), _crop(bud)

    early_avg = _temporal_average_image(data, frame_lo=early_lo, frame_hi=early_hi, crop_ys=crop_ys, crop_xs=crop_xs)
    late_avg = _temporal_average_image(data, frame_lo=late_lo, frame_hi=late_hi, crop_ys=crop_ys, crop_xs=crop_xs)
    if early_avg is None or late_avg is None:
        return zero

    early_cand, early_bud = _window_union(early_lo, early_hi)
    late_cand, late_bud = _window_union(late_lo, late_hi)
    if early_cand is None or early_bud is None or late_cand is None or late_bud is None:
        return zero

    early_scores, _ = interior_path_features_for_average(early_avg, early_cand, early_bud, cfg=cfg)
    late_scores, _ = interior_path_features_for_average(late_avg, late_cand, late_bud, cfg=cfg)

    early_ease = float(early_scores["ease"])
    late_ease = float(late_scores["ease"])
    late_minus_early = late_ease - early_ease
    ratio = early_ease / (late_ease + EPS) if late_ease > EPS else early_ease
    early_w = float(cfg["interior_connection_early_weight"])
    late_penalty = max(0.0, late_ease - early_ease)
    connection = early_w * early_ease + (1.0 - early_w) * max(0.0, early_ease - late_penalty)

    return {
        "avg_early_interior_path_cost": float(early_scores["cost"]),
        "avg_early_interior_path_ease": early_ease,
        "avg_early_reference_path_cost": float(early_scores["reference_cost"]),
        "avg_early_path_valid": float(early_scores["valid"]),
        "avg_late_interior_path_cost": float(late_scores["cost"]),
        "avg_late_interior_path_ease": late_ease,
        "avg_late_reference_path_cost": float(late_scores["reference_cost"]),
        "avg_late_path_valid": float(late_scores["valid"]),
        "avg_late_minus_early_path_ease": float(late_minus_early),
        "avg_early_to_late_path_ease_ratio": float(ratio),
        "interior_connection_score": float(iv2.clip01(connection)),
    }


def extract_interior_path_diagnostics(
    data: iv2.MovieData,
    event_id: int,
    candidate_cell_id: int,
    interp_cfg: Mapping[str, Any],
) -> InteriorPathDiagnostics | None:
    """Return visualization-friendly diagnostics for one event-candidate pair."""
    cfg = merged_interior_path_config(interp_cfg)
    if data.image is None:
        return None

    bud_insts = iv2.event_bud_instances(data, event_id)
    if not bud_insts:
        return None
    bud_by_frame = {inst.frame: inst for inst in bud_insts}
    cell_by_key = iv2.build_instances_by_frame_and_id(data.cell_regions, data.cell_masks, "cell_id")
    t_birth = min(bud_by_frame)

    early_lo = t_birth + int(cfg["interior_early_start_offset"])
    early_hi = t_birth + int(cfg["interior_early_end_offset"])
    late_lo = t_birth + int(cfg["interior_late_start_offset"])
    late_hi = t_birth + int(cfg["interior_late_end_offset"])

    frame_masks: list[np.ndarray | None] = []
    for frame in range(early_lo, late_hi + 1):
        frame_masks.append(iv2.get_bud_mask_at(data, bud_by_frame, frame))
        frame_masks.append(iv2.get_cell_mask_at(data, cell_by_key, frame, candidate_cell_id))
    crop_ys, crop_xs = _crop_box_from_masks(
        frame_masks,
        *data.image_shape_hw,
        int(cfg["interior_crop_pad_px"]),
    )

    def _crop(mask: np.ndarray | None) -> np.ndarray | None:
        if mask is None:
            return None
        return mask[crop_ys, crop_xs]

    def _window_union(frame_lo: int, frame_hi: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        cand = _temporal_mask_union(
            data,
            frame_lo=frame_lo,
            frame_hi=frame_hi,
            mask_at_frame=lambda frame, cid=int(candidate_cell_id): iv2.get_cell_mask_at(
                data, cell_by_key, frame, cid
            ),
        )
        bud = _temporal_mask_union(
            data,
            frame_lo=frame_lo,
            frame_hi=frame_hi,
            mask_at_frame=lambda frame: iv2.get_bud_mask_at(data, bud_by_frame, frame),
        )
        return _crop(cand), _crop(bud)

    early_avg = _temporal_average_image(data, frame_lo=early_lo, frame_hi=early_hi, crop_ys=crop_ys, crop_xs=crop_xs)
    late_avg = _temporal_average_image(data, frame_lo=late_lo, frame_hi=late_hi, crop_ys=crop_ys, crop_xs=crop_xs)
    early_cand, early_bud = _window_union(early_lo, early_hi)
    late_cand, late_bud = _window_union(late_lo, late_hi)
    if (
        early_avg is None
        or late_avg is None
        or early_cand is None
        or early_bud is None
        or late_cand is None
        or late_bud is None
    ):
        return None

    early_scores, early_diag = interior_path_features_for_average(early_avg, early_cand, early_bud, cfg=cfg)
    late_scores, late_diag = interior_path_features_for_average(late_avg, late_cand, late_bud, cfg=cfg)
    features = extract_interior_path_features(data, event_id, candidate_cell_id, interp_cfg)

    return InteriorPathDiagnostics(
        early_avg=early_avg,
        late_avg=late_avg,
        early_cost=early_diag["cost_map"],
        late_cost=late_diag["cost_map"],
        crop_ys=crop_ys,
        crop_xs=crop_xs,
        early_path=early_diag["path"],
        late_path=late_diag["path"],
        early_reference_paths=early_diag["reference_paths"],
        late_reference_paths=late_diag["reference_paths"],
        early_candidate_core=early_diag["candidate_core"],
        late_candidate_core=late_diag["candidate_core"],
        early_bud_core=early_diag["bud_core"],
        late_bud_core=late_diag["bud_core"],
        early_corridor=early_diag["corridor"],
        late_corridor=late_diag["corridor"],
        features=features,
    )
