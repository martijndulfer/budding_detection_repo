"""Candidate shortlist generation for mother assignment (inference-safe)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .interpretable_v2 import (
    MovieData,
    boundary_mask,
    build_instances_by_frame_and_id,
    clip01,
    distance_to_mask_boundary,
    equivalent_radius,
    event_bud_instances,
    first_frame_by_cell,
    full_mask_for_instance,
    mask_centroid,
)

_NEAREST_CTX_ATTR = "_nearest_candidate_ctx"


@dataclass(frozen=True)
class MovieCandidateContext:
    """Precomputed per-movie lookups for fast nearest-neighbor candidate search."""

    data: MovieData
    cell_by_key: Dict[Tuple[int, int], Any]
    cells_by_frame: Dict[int, Tuple[int, ...]]


def tap_bud_site_yx(
    data: MovieData,
    event_id: int,
    t_birth: int,
    birth_label_frames: int,
) -> Optional[Tuple[float, float]]:
    """Centroid of TAP bud masks over the early birth window."""
    bud_insts = event_bud_instances(data, int(event_id))
    if not bud_insts:
        return None

    early = [inst for inst in bud_insts if t_birth <= inst.frame < t_birth + birth_label_frames]
    if not early:
        early = [inst for inst in bud_insts if inst.frame == t_birth]
    if not early:
        early = bud_insts[:1]

    centroids: List[np.ndarray] = []
    for inst in early:
        c = mask_centroid(full_mask_for_instance(data, inst))
        if c is not None:
            centroids.append(c)
    if not centroids:
        return None
    mean_yx = np.mean(np.vstack(centroids), axis=0)
    return float(mean_yx[0]), float(mean_yx[1])


def build_movie_candidate_context(data: MovieData) -> MovieCandidateContext:
    """Build frame-indexed cell lists for one movie."""
    cell_by_key = build_instances_by_frame_and_id(data.cell_regions, data.cell_masks, "cell_id")
    cells_by_frame: Dict[int, Tuple[int, ...]] = {}
    for frame, grp in data.cell_regions.groupby("frame"):
        cells_by_frame[int(frame)] = tuple(int(c) for c in grp["cell_id"].astype(int).tolist())
    return MovieCandidateContext(data=data, cell_by_key=cell_by_key, cells_by_frame=cells_by_frame)


def _nearest_candidate_context(data: MovieData) -> MovieCandidateContext:
    ctx = getattr(data, _NEAREST_CTX_ATTR, None)
    if ctx is None:
        ctx = build_movie_candidate_context(data)
        setattr(data, _NEAREST_CTX_ATTR, ctx)
    return ctx


def _candidate_generation_cfg(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    return dict(cfg.get("candidate_generation", {}))


def _resolve_band_dilation_iters(gen: Mapping[str, Any], bud_union: np.ndarray) -> int:
    """Return dilation iterations for the budding search annulus around ``bud_union``."""
    cap_iters = int(gen.get("mother_candidate_band_dilation_cap_iters", 64))
    fixed_iters = max(1, int(gen.get("mother_candidate_band_dilation_iters", 10)))
    if not bool(gen.get("mother_candidate_band_scale_from_bud_equivalent_radius", False)):
        return min(fixed_iters, cap_iters)

    width_radii = float(gen.get("mother_candidate_band_width_radii", 1.0))
    r_bud = equivalent_radius(bud_union)
    scaled = max(1, int(math.ceil(width_radii * r_bud)))
    return min(scaled, cap_iters)


def _early_bud_union_and_centroid(
    data: MovieData,
    bud_insts: List[Any],
    t_birth: int,
    mother_birth_frames: int,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Union early bud masks and return their mean centroid."""
    early_buds = [inst for inst in bud_insts if t_birth <= inst.frame < t_birth + mother_birth_frames]
    if not early_buds:
        early_buds = bud_insts[:mother_birth_frames]

    bud_union = np.zeros(data.image_shape_hw, dtype=bool)
    bud_centroids: List[np.ndarray] = []
    for inst in early_buds:
        mask = full_mask_for_instance(data, inst)
        bud_union |= mask
        centroid = mask_centroid(mask)
        if centroid is not None:
            bud_centroids.append(centroid)

    if bud_union.sum() == 0 or not bud_centroids:
        return bud_union, None
    return bud_union, np.mean(np.vstack(bud_centroids), axis=0)


def _bud_search_annulus(bud_union: np.ndarray, dilation_iters: int) -> np.ndarray:
    """Pixels in a ring around the budding mask (outside the bud interior)."""
    dilated = ndi.binary_dilation(bud_union, iterations=max(1, int(dilation_iters)))
    return dilated & ~bud_union


def nearest_bud_site_candidates_for_event(
    ctx: MovieCandidateContext,
    event_id: int,
    cfg: Mapping[str, Any],
) -> List[int]:
    """Return N nearest cell IDs to the TAP budding site over a birth-centered frame window."""
    gen = _candidate_generation_cfg(cfg)
    data = ctx.data

    bud_insts = event_bud_instances(data, int(event_id))
    if not bud_insts:
        return []

    t_birth = min(inst.frame for inst in bud_insts)
    birth_label_frames = int(gen.get("mother_birth_frames", 4))
    site = tap_bud_site_yx(data, int(event_id), int(t_birth), birth_label_frames)
    if site is None:
        return []

    pad = int(gen.get("candidate_frame_pad", 2))
    max_candidates = int(gen.get("max_candidates", 8))
    max_dist_raw = gen.get("max_centroid_dist_px")
    max_dist = float(max_dist_raw) if max_dist_raw not in (None, "", "none", "null") else None

    best_dist: Dict[int, float] = {}
    bud_y, bud_x = site
    for frame in range(int(t_birth) - pad, int(t_birth) + pad + 1):
        for cell_id in ctx.cells_by_frame.get(int(frame), ()):
            inst = ctx.cell_by_key.get((int(frame), int(cell_id)))
            if inst is None:
                continue
            centroid = mask_centroid(full_mask_for_instance(data, inst))
            if centroid is None:
                continue
            dist = float(np.hypot(float(centroid[0] - bud_y), float(centroid[1] - bud_x)))
            if max_dist is not None and dist > max_dist:
                continue
            prev = best_dist.get(int(cell_id))
            if prev is None or dist < prev:
                best_dist[int(cell_id)] = dist

    ranked = sorted(best_dist.items(), key=lambda kv: (kv[1], kv[0]))
    return [cell_id for cell_id, _ in ranked[:max_candidates]]


def band_dilation_candidates_for_event(
    data: MovieData,
    event_id: int,
    cfg: Mapping[str, Any],
    interp_cfg: Mapping[str, Any],
) -> List[int]:
    """Generate candidates via dilated bud-band overlap and centroid proximity."""
    bud_insts = event_bud_instances(data, event_id)
    if not bud_insts:
        return []

    gen = _candidate_generation_cfg(cfg)
    t_birth = min(inst.frame for inst in bud_insts)
    mother_birth_frames = int(gen.get("mother_birth_frames", 4))
    min_age = int(gen.get("min_age_frames", 10))
    max_candidates = int(gen.get("max_candidates", 8))

    first_frames = first_frame_by_cell(data.cell_regions)
    cell_by_key = build_instances_by_frame_and_id(data.cell_regions, data.cell_masks, "cell_id")

    bud_union, bud_centroid = _early_bud_union_and_centroid(
        data, bud_insts, int(t_birth), mother_birth_frames
    )
    if bud_centroid is None:
        return []

    dilation_iters = _resolve_band_dilation_iters(gen, bud_union)
    candidate_band = _bud_search_annulus(bud_union, dilation_iters)

    candidate_scores: Dict[int, Dict[str, float]] = {}

    def consider_candidate(frame: int, cell_id: int, *, age_filter: bool, fallback_bonus: float = 0.0) -> None:
        age = t_birth - int(first_frames.get(cell_id, t_birth))
        if age_filter and age < min_age:
            return
        inst = cell_by_key.get((int(frame), int(cell_id)))
        if inst is None:
            return
        cmask = full_mask_for_instance(data, inst)
        if cmask.sum() == 0:
            return
        band_overlap = float((cmask & candidate_band).sum()) / float(max(1, candidate_band.sum()))
        dist = distance_to_mask_boundary(bud_centroid, cmask)
        centroid = mask_centroid(cmask)
        centroid_dist = float(np.linalg.norm(centroid - bud_centroid)) if centroid is not None else 1e6
        age_score = clip01(age / max(1.0, float(min_age)))
        score = (
            2.0 * band_overlap
            + 1.0 / (1.0 + dist)
            + 0.25 / (1.0 + centroid_dist)
            + 0.10 * age_score
            + fallback_bonus
        )
        prev = candidate_scores.get(cell_id)
        if prev is None or score > prev["score"]:
            candidate_scores[cell_id] = {
                "score": score,
                "band_overlap": band_overlap,
                "dist": dist,
                "centroid_dist": centroid_dist,
                "age": float(age),
            }

    for frame in range(t_birth, t_birth + mother_birth_frames):
        frame_rows = data.cell_regions[data.cell_regions["frame"] == frame]
        for _, row in frame_rows.iterrows():
            consider_candidate(frame, int(row["cell_id"]), age_filter=True)

    min_fallback_candidates = min(max_candidates, int(interp_cfg.get("min_fallback_candidates", 3)))
    if len(candidate_scores) < min_fallback_candidates:
        fallback_frames = list(range(max(0, t_birth - 1), t_birth + mother_birth_frames + 1))
        for frame in fallback_frames:
            frame_rows = data.cell_regions[data.cell_regions["frame"] == frame]
            for _, row in frame_rows.iterrows():
                consider_candidate(frame, int(row["cell_id"]), age_filter=False, fallback_bonus=-0.05)

    ranked = sorted(
        candidate_scores.items(),
        key=lambda kv: (-kv[1]["score"], kv[1]["dist"], kv[0]),
    )
    return [int(cell_id) for cell_id, _ in ranked[:max_candidates]]


def boundary_band_candidates_for_event(
    data: MovieData,
    event_id: int,
    cfg: Mapping[str, Any],
    interp_cfg: Mapping[str, Any],
) -> List[int]:
    """Generate candidates from cells whose boundary touches a bud-size-scaled budding annulus."""
    bud_insts = event_bud_instances(data, event_id)
    if not bud_insts:
        return []

    gen = _candidate_generation_cfg(cfg)
    t_birth = min(inst.frame for inst in bud_insts)
    mother_birth_frames = int(gen.get("mother_birth_frames", 4))
    min_age = int(gen.get("min_age_frames", 10))
    max_candidates = int(gen.get("max_candidates", 8))
    frame_pad = int(gen.get("candidate_frame_pad", 1))

    first_frames = first_frame_by_cell(data.cell_regions)
    cell_by_key = build_instances_by_frame_and_id(data.cell_regions, data.cell_masks, "cell_id")

    bud_union, bud_centroid = _early_bud_union_and_centroid(
        data, bud_insts, int(t_birth), mother_birth_frames
    )
    if bud_centroid is None:
        return []

    dilation_iters = _resolve_band_dilation_iters(gen, bud_union)
    search_zone = _bud_search_annulus(bud_union, dilation_iters)
    if search_zone.sum() == 0:
        return []

    candidate_scores: Dict[int, Dict[str, float]] = {}

    def consider_candidate(frame: int, cell_id: int, *, age_filter: bool, fallback_bonus: float = 0.0) -> None:
        age = t_birth - int(first_frames.get(cell_id, t_birth))
        if age_filter and age < min_age:
            return
        inst = cell_by_key.get((int(frame), int(cell_id)))
        if inst is None:
            return
        cmask = full_mask_for_instance(data, inst)
        if cmask.sum() == 0:
            return

        cell_boundary = boundary_mask(cmask)
        boundary_touch = bool((cell_boundary & search_zone).any())
        mask_overlap_px = int((cmask & search_zone).sum())
        if not boundary_touch and mask_overlap_px == 0:
            return

        boundary_overlap = float((cell_boundary & search_zone).sum()) / float(max(1, search_zone.sum()))
        band_overlap = float(mask_overlap_px) / float(max(1, search_zone.sum()))
        dist = distance_to_mask_boundary(bud_centroid, cmask)
        centroid = mask_centroid(cmask)
        centroid_dist = float(np.linalg.norm(centroid - bud_centroid)) if centroid is not None else 1e6
        age_score = clip01(age / max(1.0, float(min_age)))
        score = (
            3.0 * boundary_overlap
            + 2.0 * band_overlap
            + 1.0 / (1.0 + dist)
            + 0.25 / (1.0 + centroid_dist)
            + 0.10 * age_score
            + fallback_bonus
        )
        prev = candidate_scores.get(cell_id)
        if prev is None or score > prev["score"]:
            candidate_scores[cell_id] = {
                "score": score,
                "boundary_overlap": boundary_overlap,
                "band_overlap": band_overlap,
                "dist": dist,
                "centroid_dist": centroid_dist,
                "age": float(age),
            }

    frame_start = max(0, int(t_birth) - frame_pad)
    frame_end = int(t_birth) + mother_birth_frames + frame_pad
    for frame in range(frame_start, frame_end):
        frame_rows = data.cell_regions[data.cell_regions["frame"] == frame]
        for _, row in frame_rows.iterrows():
            consider_candidate(frame, int(row["cell_id"]), age_filter=True)

    min_fallback_candidates = min(max_candidates, int(interp_cfg.get("min_fallback_candidates", 2)))
    if len(candidate_scores) < min_fallback_candidates:
        for frame in range(max(0, t_birth - 2), t_birth + mother_birth_frames + 2):
            frame_rows = data.cell_regions[data.cell_regions["frame"] == frame]
            for _, row in frame_rows.iterrows():
                consider_candidate(frame, int(row["cell_id"]), age_filter=False, fallback_bonus=-0.10)

    ranked = sorted(
        candidate_scores.items(),
        key=lambda kv: (-kv[1]["score"], kv[1]["dist"], kv[0]),
    )
    return [int(cell_id) for cell_id, _ in ranked[:max_candidates]]


def candidate_generation_mode(cfg: Mapping[str, Any]) -> str:
    """Return normalized candidate-generation mode from config."""
    return str(_candidate_generation_cfg(cfg).get("mode", "nearest_bud_site")).strip().lower()


def candidate_cells_for_event(
    data: MovieData,
    event_id: int,
    cfg: Mapping[str, Any],
    interp_cfg: Mapping[str, Any],
) -> List[int]:
    """Generate a biologically plausible candidate shortlist without manual injection."""
    mode = candidate_generation_mode(cfg)
    if mode in {"nearest_bud_site", "nearest", "nearest_neighbor"}:
        return nearest_bud_site_candidates_for_event(_nearest_candidate_context(data), event_id, cfg)
    if mode in {"band_dilation", "band", "legacy"}:
        return band_dilation_candidates_for_event(data, event_id, cfg, interp_cfg)
    if mode in {"boundary_band", "bud_boundary_band", "boundary"}:
        return boundary_band_candidates_for_event(data, event_id, cfg, interp_cfg)
    raise ValueError(f"Unknown candidate_generation.mode: {mode!r}")
