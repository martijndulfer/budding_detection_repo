"""Planned (subset) feature extraction for interpretable mother-candidate pairs."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from pipeline.derivative_coupling_temporal import extract_derivative_coupling_temporal_features

from .feature_extraction_plan import ExtractionBlock, ExtractionPlan, full_extraction_plan, resolve_extraction_plan
from .interpretable_v2 import (
    MovieData,
    candidate_deformation_features,
    event_bud_instances,
    extract_features_for_event_candidate,
    first_frame_by_cell,
    build_instances_by_frame_and_id,
    get_bud_mask_at,
    get_cell_mask_at,
    mask_centroid,
    boundary_band,
    distance_to_mask_boundary,
    safe_mean,
    safe_max,
    positive_fraction,
    linear_slope,
    clip01,
    motion_vector_from_centroids,
    centroid_series_for_masks,
    local_boundary_normal_toward_bud,
    union_other_cell_masks,
    corridor_neck_features_for_frame,
    EPS,
)


def extract_features_for_event_candidate_planned(
    data: MovieData,
    event_id: int,
    candidate_cell_id: int,
    interp_cfg: Mapping[str, Any],
    plan: ExtractionPlan,
) -> Dict[str, float]:
    """Extract only the columns/blocks required by ``plan``."""
    if plan.is_full:
        return extract_features_for_event_candidate(data, event_id, candidate_cell_id, interp_cfg)

    out = plan.zero_fill()
    bud_insts = event_bud_instances(data, event_id)
    if not bud_insts:
        return out

    bud_by_frame = {inst.frame: inst for inst in bud_insts}
    cell_by_key = build_instances_by_frame_and_id(data.cell_regions, data.cell_masks, "cell_id")
    t_birth = min(bud_by_frame)
    t_end = max(bud_by_frame)

    if plan.needs(ExtractionBlock.DEFORMATION):
        out.update(
            candidate_deformation_features(
                data,
                event_id,
                candidate_cell_id,
                bud_by_frame,
                cell_by_key,
                interp_cfg,
                columns=sorted(plan.deformation_columns),
            )
        )

    if plan.needs(ExtractionBlock.DERIV_COUPLING):
        out.update(
            extract_derivative_coupling_temporal_features(
                data,
                event_id=int(event_id),
                candidate_cell_id=int(candidate_cell_id),
                t_birth=int(t_birth),
                cfg=interp_cfg,
                columns=sorted(plan.deriv_columns),
                measurements=plan.deriv_measurements or None,
            )
        )

    needs_geom = any(
        plan.needs(block)
        for block in (
            ExtractionBlock.CONTACT_LOOP,
            ExtractionBlock.MOTION,
            ExtractionBlock.MOTHER_PLAUSIBILITY,
            ExtractionBlock.NECK_IMAGE,
        )
    )
    if needs_geom:
        out.update(
            _extract_geometry_blocks_planned(
                data,
                event_id,
                candidate_cell_id,
                bud_by_frame,
                cell_by_key,
                interp_cfg,
                plan,
                t_birth=t_birth,
                t_end=t_end,
            )
        )

    return {c: float(out.get(c, 0.0)) for c in plan.output_columns}


def _extract_geometry_blocks_planned(
    data: MovieData,
    event_id: int,
    candidate_cell_id: int,
    bud_by_frame: dict,
    cell_by_key: dict,
    interp_cfg: Mapping[str, Any],
    plan: ExtractionPlan,
    *,
    t_birth: int,
    t_end: int,
) -> Dict[str, float]:
    """Contact / motion / mother plausibility / neck blocks with family gating."""
    early_n = int(interp_cfg.get("early_window_frames", 4))
    motion_future = int(interp_cfg.get("motion_future_frames", 3))
    boundary_ref = float(interp_cfg.get("boundary_distance_reference_px", 12.0))
    age_ref = float(interp_cfg.get("mature_age_reference_frames", 20.0))
    area_ref = float(interp_cfg.get("area_reference_px", 700.0))
    area_min = float(interp_cfg.get("area_min_plausible_px", 150.0))
    area_max = float(interp_cfg.get("area_max_plausible_px", 3000.0))

    all_frames = sorted(bud_by_frame.keys())
    early_frames = all_frames[:early_n]

    overlap_fracs: List[float] = []
    band_fracs: List[float] = []
    boundary_dists: List[float] = []

    if plan.needs(ExtractionBlock.CONTACT_LOOP) or plan.needs(ExtractionBlock.MOTION):
        for frame in all_frames:
            bmask = get_bud_mask_at(data, bud_by_frame, frame)
            cmask = get_cell_mask_at(data, cell_by_key, frame, candidate_cell_id)
            if bmask is None or cmask is None:
                overlap_fracs.append(0.0)
                band_fracs.append(0.0)
                boundary_dists.append(float("nan"))
                continue

            b_area = float(max(1, bmask.sum()))
            overlap_fracs.append(float((bmask & cmask).sum()) / b_area)

            band = boundary_band(
                cmask,
                inner_iters=int(interp_cfg.get("boundary_band_inner_iters", 1)),
                outer_iters=int(interp_cfg.get("boundary_band_outer_iters", 3)),
            )
            band_fracs.append(float((bmask & band).sum()) / b_area)

            bc = mask_centroid(bmask)
            if bc is not None:
                boundary_dists.append(distance_to_mask_boundary(bc, cmask))
            else:
                boundary_dists.append(float("nan"))

    birth_idx = all_frames.index(t_birth)
    birth_bmask = get_bud_mask_at(data, bud_by_frame, t_birth)
    birth_cmask = get_cell_mask_at(data, cell_by_key, t_birth, candidate_cell_id)
    birth_bud_centroid = mask_centroid(birth_bmask) if birth_bmask is not None else None
    birth_candidate_centroid = mask_centroid(birth_cmask) if birth_cmask is not None else None

    birth_boundary_dist = boundary_dists[birth_idx] if boundary_dists else float("nan")
    birth_band_overlap = band_fracs[birth_idx] if band_fracs else 0.0

    features: Dict[str, float] = {}

    if plan.needs(ExtractionBlock.CONTACT_LOOP):
        early_overlap = [overlap_fracs[all_frames.index(f)] for f in early_frames if f in all_frames]
        early_band = [band_fracs[all_frames.index(f)] for f in early_frames if f in all_frames]
        early_dists = [boundary_dists[all_frames.index(f)] for f in early_frames if f in all_frames]
        early_boundary_mean = safe_mean(early_dists, default=boundary_ref)
        early_boundary_min = float(np.nanmin(early_dists)) if np.isfinite(early_dists).any() else boundary_ref
        boundary_slope = linear_slope(boundary_dists)
        birth_boundary_distance_norm = clip01(1.0 - birth_boundary_dist / boundary_ref)
        early_boundary_mean_norm = clip01(1.0 - early_boundary_mean / boundary_ref)
        early_boundary_min_norm = clip01(1.0 - early_boundary_min / boundary_ref)
        positive_slope_norm = clip01(boundary_slope / boundary_ref)
        contact_support = clip01(
            0.35 * safe_max(early_overlap)
            + 0.25 * safe_mean(early_overlap)
            + 0.20 * safe_mean(early_band)
            + 0.20 * early_boundary_min_norm
        )
        contact_values = {
            "early_bud_overlap_mean": safe_mean(early_overlap),
            "early_bud_overlap_max": safe_max(early_overlap),
            "early_bud_overlap_positive_fraction": positive_fraction(early_overlap),
            "lifetime_bud_overlap_mean": safe_mean(overlap_fracs),
            "lifetime_bud_overlap_max": safe_max(overlap_fracs),
            "lifetime_bud_overlap_positive_fraction": positive_fraction(overlap_fracs),
            "birth_band_overlap": birth_band_overlap,
            "early_band_overlap_mean": safe_mean(early_band),
            "birth_boundary_distance_norm": birth_boundary_distance_norm,
            "early_boundary_distance_mean_norm": early_boundary_mean_norm,
            "early_boundary_distance_min_norm": early_boundary_min_norm,
            "boundary_distance_slope_norm": positive_slope_norm,
            "early_close_then_separating": clip01(early_boundary_min_norm * positive_slope_norm),
            "centroid_proximity_norm": clip01(
                1.0
                - float(np.linalg.norm(birth_bud_centroid - birth_candidate_centroid))
                / (4.0 * boundary_ref)
            )
            if birth_bud_centroid is not None and birth_candidate_centroid is not None
            else 0.0,
            "contact_support": contact_support,
        }
        features.update({k: contact_values[k] for k in plan.contact_columns if k in contact_values})

    if plan.needs(ExtractionBlock.MOTION):
        motion_frames = list(range(t_birth, t_birth + motion_future + 1))
        bud_motion_masks = [get_bud_mask_at(data, bud_by_frame, f) for f in motion_frames]
        cand_motion_masks = [get_cell_mask_at(data, cell_by_key, f, candidate_cell_id) for f in motion_frames]
        bud_motion_vec, bud_motion_has_frames = motion_vector_from_centroids(
            centroid_series_for_masks(bud_motion_masks)
        )
        candidate_motion_vec, candidate_motion_has_frames = motion_vector_from_centroids(
            centroid_series_for_masks(cand_motion_masks)
        )
        relative_motion_vec = bud_motion_vec - candidate_motion_vec

        boundary_normal = np.array([0.0, 0.0], dtype=float)
        if birth_cmask is not None and birth_bud_centroid is not None:
            _, boundary_normal = local_boundary_normal_toward_bud(birth_cmask, birth_bud_centroid)

        rel_dot = float(np.dot(relative_motion_vec, boundary_normal))
        tangential_mag = float(
            np.linalg.norm(relative_motion_vec - rel_dot * boundary_normal)
        )
        motion_validity = float(bud_motion_has_frames and candidate_motion_has_frames)
        motion_values = {
            "motion_validity": motion_validity,
            "relative_outward_motion_support": motion_validity * clip01(max(rel_dot, 0.0)),
            "relative_inward_motion_contradiction": motion_validity * clip01(max(-rel_dot, 0.0)),
            "relative_tangential_motion_norm": motion_validity * clip01(tangential_mag / boundary_ref),
            "bud_motion_magnitude_norm": clip01(float(np.linalg.norm(bud_motion_vec)) / boundary_ref),
            "candidate_motion_magnitude_norm": clip01(
                float(np.linalg.norm(candidate_motion_vec)) / boundary_ref
            ),
            "relative_motion_magnitude_norm": clip01(
                float(np.linalg.norm(relative_motion_vec)) / boundary_ref
            ),
            "motion_boundary_normal_y": float(boundary_normal[0])
            if np.linalg.norm(boundary_normal) > EPS
            else 0.0,
            "motion_boundary_normal_x": float(boundary_normal[1])
            if np.linalg.norm(boundary_normal) > EPS
            else 0.0,
        }
        features.update({k: motion_values[k] for k in plan.motion_columns if k in motion_values})

    if plan.needs(ExtractionBlock.MOTHER_PLAUSIBILITY):
        first_frames = first_frame_by_cell(data.cell_regions)
        age_frames = float(t_birth - first_frames.get(candidate_cell_id, t_birth))
        candidate_area_birth = float(birth_cmask.sum()) if birth_cmask is not None else 0.0
        if area_min <= candidate_area_birth <= area_max:
            area_plaus = 1.0
        elif candidate_area_birth < area_min:
            area_plaus = clip01(candidate_area_birth / max(EPS, area_min))
        else:
            area_plaus = clip01(1.0 - (candidate_area_birth - area_max) / max(EPS, area_ref))
        mother_values = {
            "mother_age_norm": clip01(age_frames / max(EPS, age_ref)),
            "mother_age_track_confidence": 1.0,
            "candidate_too_young_penalty": clip01(1.0 - age_frames / max(EPS, age_ref)),
            "candidate_area_birth_norm": clip01(candidate_area_birth / max(EPS, area_ref)),
            "candidate_area_plausibility": area_plaus,
        }
        features.update({k: mother_values[k] for k in plan.mother_columns if k in mother_values})

    if plan.needs(ExtractionBlock.NECK_IMAGE) and data.image is not None and birth_bud_centroid is not None:
        neck_ease_values: List[float] = []
        neck_cost_values: List[float] = []
        neck_ref_cost_values: List[float] = []
        neck_occ_values: List[float] = []
        neck_valid_values: List[float] = []
        neck_ref_n_values: List[float] = []
        early_neck_ease_values: List[float] = []
        post_neck_ease_values: List[float] = []
        post_frames = list(
            range(t_birth, t_end + int(interp_cfg.get("neck_window_post_frames", 4)) + 1)
        )
        blocked_fraction = 0.0
        for frame in post_frames:
            if frame < 0 or frame >= data.image.shape[0]:
                continue
            cmask = get_cell_mask_at(data, cell_by_key, frame, candidate_cell_id)
            if cmask is None:
                continue
            bmask = get_bud_mask_at(data, bud_by_frame, frame)
            bc = mask_centroid(bmask) if bmask is not None else birth_bud_centroid
            if bc is None:
                continue
            blockers = union_other_cell_masks(
                data,
                cell_by_key,
                frame,
                exclude_cell_ids=[candidate_cell_id],
            )
            if bmask is not None:
                blockers = blockers & ~bmask
            nf = corridor_neck_features_for_frame(
                data.image[frame],
                cmask,
                bc,
                blockers,
                interp_cfg,
            )
            neck_ease_values.append(float(nf["ease"]))
            neck_cost_values.append(float(nf["cost"]))
            neck_ref_cost_values.append(float(nf["reference_cost"]))
            neck_occ_values.append(float(nf["occluded_fraction"]))
            neck_valid_values.append(float(nf["valid"]))
            neck_ref_n_values.append(float(nf["reference_n_valid"]))
            if frame in early_frames:
                early_neck_ease_values.append(float(nf["ease"]))
            if frame > t_end:
                post_neck_ease_values.append(float(nf["ease"]))

        neck_values = {
            "neck_corridor_ease_mean": safe_mean(neck_ease_values),
            "neck_corridor_ease_max": safe_max(neck_ease_values),
            "neck_corridor_persistent_fraction": positive_fraction(
                neck_ease_values,
                eps=float(interp_cfg.get("neck_corridor_persistence_threshold", 0.10)),
            ),
            "neck_corridor_occluded_fraction_mean": safe_mean(neck_occ_values, default=1.0),
            "neck_corridor_valid_frame_fraction": safe_mean(neck_valid_values),
            "early_neck_corridor_ease_mean": safe_mean(early_neck_ease_values),
            "post_birth_neck_corridor_ease_mean": safe_mean(post_neck_ease_values),
            "neck_corridor_cost_mean": safe_mean(neck_cost_values),
            "neck_reference_cost_mean": safe_mean(neck_ref_cost_values),
            "neck_reference_n_valid_mean": safe_mean(neck_ref_n_values),
            "line_of_sight_blocked_fraction": clip01(blocked_fraction),
            "line_of_sight_clear_fraction": clip01(1.0 - blocked_fraction),
        }
        features.update({k: neck_values[k] for k in plan.neck_columns if k in neck_values})

    return features


def build_candidate_feature_table_planned(
    data: MovieData,
    cfg: Mapping[str, Any],
    interp_cfg: Mapping[str, Any],
    plan: ExtractionPlan,
) -> pd.DataFrame:
    """Build candidate rows using a planned extraction closure."""
    from .candidate_table_build import (
        collect_candidate_row_tasks,
        extract_candidate_rows,
        log_candidate_build_stats,
    )

    tasks, stats = collect_candidate_row_tasks(data, cfg, interp_cfg)
    rows = extract_candidate_rows(data, cfg, interp_cfg, tasks, plan=plan)
    log_candidate_build_stats(data.movie, stats)
    return pd.DataFrame(rows)


__all__ = [
    "ExtractionPlan",
    "resolve_extraction_plan",
    "full_extraction_plan",
    "extract_features_for_event_candidate_planned",
    "build_candidate_feature_table_planned",
]
