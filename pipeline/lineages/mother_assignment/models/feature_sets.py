"""
Named feature sets for interpretable mother-assignment models.

This module intentionally contains only column-name definitions. It may import
feature-family constants from `mother_assignment.features.interpretable_v2`, but
it does not import or call feature extraction code.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

try:
    from mother_assignment.features.interpretable_v2 import FEATURE_FAMILIES as _FEATURE_FAMILIES
except Exception:
    # Fallback copy matching interpretable_v2. This keeps the model package usable
    # even when only a feature table CSV is available.
    _FEATURE_FAMILIES: Dict[str, List[str]] = {
        "contact_geometry": [
            "early_bud_overlap_mean",
            "early_bud_overlap_max",
            "early_bud_overlap_positive_fraction",
            "lifetime_bud_overlap_mean",
            "lifetime_bud_overlap_max",
            "lifetime_bud_overlap_positive_fraction",
            "birth_band_overlap",
            "early_band_overlap_mean",
            "birth_boundary_distance_norm",
            "early_boundary_distance_mean_norm",
            "early_boundary_distance_min_norm",
            "boundary_distance_slope_norm",
            "early_close_then_separating",
            "centroid_proximity_norm",
            "contact_support",
        ],
        "motion": [
            "motion_validity",
            "relative_outward_motion_support",
            "relative_inward_motion_contradiction",
            "relative_tangential_motion_norm",
            "bud_motion_magnitude_norm",
            "candidate_motion_magnitude_norm",
            "relative_motion_magnitude_norm",
            "motion_boundary_normal_y",
            "motion_boundary_normal_x",
        ],
        "mother_plausibility": [
            "mother_age_norm",
            "candidate_too_young_penalty",
            "candidate_area_birth_norm",
            "candidate_area_plausibility",
        ],
        "image_neck": [
            "neck_corridor_ease_mean",
            "neck_corridor_ease_max",
            "neck_corridor_persistent_fraction",
            "neck_corridor_occluded_fraction_mean",
            "neck_corridor_valid_frame_fraction",
            "early_neck_corridor_ease_mean",
            "post_birth_neck_corridor_ease_mean",
            "neck_corridor_cost_mean",
            "neck_reference_cost_mean",
            "neck_reference_n_valid_mean",
            "line_of_sight_blocked_fraction",
            "line_of_sight_clear_fraction",
        ],
        "candidate_deformation": [
            "candidate_deformation_valid_fraction",
            "deform_local_birth",
            "deform_local_pre_mean",
            "deform_local_early_mean",
            "deform_local_pre_to_birth_delta",
            "deform_local_pre_to_early_delta",
            "deform_local_max",
            "deform_local_slope",
            "deform_local_roughness_birth",
            "deform_local_roughness_pre_to_early_delta",
            "shape_circularity_birth",
            "shape_circularity_drop_pre_to_early",
            "shape_axis_ratio_birth",
            "shape_axis_ratio_pre_to_early_delta",
            "shape_major_axis_bud_alignment_birth",
            "shape_major_axis_bud_alignment_early_mean",
            "shape_major_axis_bud_alignment_pre_to_early_delta",
            "deform_local_bud_area_corr",
            "deform_local_bud_area_corr_valid",
        ],
        "derivative_coupling": [
            "deriv_path_cost_early",
            "deriv_path_cost_pre_to_early_delta",
            "deriv_gradient_barrier_early",
            "deriv_gradient_barrier_pre_to_early_delta",
            "deriv_axis_derivative_alignment_early",
            "deriv_axis_derivative_alignment_pre_to_early_delta",
            "deriv_laplacian_neck_structure_early",
            "deriv_laplacian_neck_structure_pre_to_early_delta",
            "deriv_contact_stability_early",
            "deriv_contact_stability_pre_to_early_delta",
            "deriv_valid_fraction",
        ],
    }

def unique_preserving_order(cols: Sequence[str]) -> List[str]:
    """Deduplicate a sequence while keeping first-seen order."""
    seen = set()
    out = []
    for c in cols:
        if c not in seen:
            out.append(c)
            seen.add(c)
    return out

FEATURE_FAMILIES: Dict[str, List[str]] = {k: list(v) for k, v in _FEATURE_FAMILIES.items()}

FULL_V2 = (
    FEATURE_FAMILIES["contact_geometry"]
    + FEATURE_FAMILIES["motion"]
    + FEATURE_FAMILIES["mother_plausibility"]
    + FEATURE_FAMILIES["image_neck"]
)

COMPACT_V2 = (
    FEATURE_FAMILIES["contact_geometry"]
    + FEATURE_FAMILIES["mother_plausibility"]
    + FEATURE_FAMILIES["image_neck"]
)

CONTACT_PLAUSIBILITY_V2 = (
    FEATURE_FAMILIES["contact_geometry"]
    + FEATURE_FAMILIES["mother_plausibility"]
)

CONTACT_MOTION_PLAUSIBILITY_V2 = (
    FEATURE_FAMILIES["contact_geometry"]
    + FEATURE_FAMILIES["motion"]
    + FEATURE_FAMILIES["mother_plausibility"]
)



NO_MOTION_V2 = COMPACT_V2

NO_IMAGE_NECK_V2 = CONTACT_MOTION_PLAUSIBILITY_V2

FEATURE_SETS: Dict[str, List[str]] = {
    "full_v2": FULL_V2,
    "compact_v2": COMPACT_V2,
    "contact_plausibility_v2": CONTACT_PLAUSIBILITY_V2,
    "contact_motion_plausibility_v2": CONTACT_MOTION_PLAUSIBILITY_V2,
    "no_motion_v2": NO_MOTION_V2,
    "no_image_neck_v2": NO_IMAGE_NECK_V2,
    "contact_geometry_only": FEATURE_FAMILIES["contact_geometry"],
    "motion_only": FEATURE_FAMILIES["motion"],
    "mother_plausibility_only": FEATURE_FAMILIES["mother_plausibility"],
    "image_neck_only": FEATURE_FAMILIES["image_neck"],
}
CLEAN_EXCLUDE_V2 = {
    # Absolute orientation; likely movie/field orientation bias rather than biology.
    "motion_boundary_normal_y",
    "motion_boundary_normal_x",

    # Raw measurement-quality / diagnostic features.
    "neck_corridor_occluded_fraction_mean",
    "neck_corridor_valid_frame_fraction",
    "neck_reference_n_valid_mean",

    # Raw context costs; useful diagnostically but less clean as biological evidence.
    "neck_reference_cost_mean",
}

CLEAN_FULL_V2 = [
    c for c in FULL_V2
    if c not in CLEAN_EXCLUDE_V2
]

FEATURE_SETS["clean_full_v2"] = CLEAN_FULL_V2

NO_ORIENTATION_V2 = [
    c for c in FULL_V2
    if c not in {
        "motion_boundary_normal_y",
        "motion_boundary_normal_x",
    }
]

FEATURE_SETS["no_orientation_v2"] = NO_ORIENTATION_V2

FULL_PLUS_DEFORMATION_V2 = FULL_V2 + FEATURE_FAMILIES["candidate_deformation"]

NO_ORIENTATION_PLUS_DEFORMATION_V2 = [
    c for c in FULL_PLUS_DEFORMATION_V2
    if c not in {
        "motion_boundary_normal_y",
        "motion_boundary_normal_x",
    }
]

DEFORMATION_ONLY_V2 = FEATURE_FAMILIES["candidate_deformation"]

FEATURE_SETS["full_plus_deformation_v2"] = FULL_PLUS_DEFORMATION_V2
FEATURE_SETS["no_orientation_plus_deformation_v2"] = NO_ORIENTATION_PLUS_DEFORMATION_V2
FEATURE_SETS["deformation_only_v2"] = DEFORMATION_ONLY_V2

CANDIDATE_DEFORMATION_CLEAN_V3 = [
    "deform_local_birth",
    "deform_local_pre_mean",
    "deform_local_roughness_pre_to_early_delta",
    "shape_axis_ratio_pre_to_early_delta",
    "shape_major_axis_bud_alignment_early_mean",
    "shape_major_axis_bud_alignment_birth",
    "deform_local_roughness_birth",
    "shape_major_axis_bud_alignment_pre_to_early_delta",
    "deform_local_bud_area_corr",
    "shape_circularity_drop_pre_to_early",
]

FEATURE_SETS["deformation_clean_v3_only"] = CANDIDATE_DEFORMATION_CLEAN_V3

FEATURE_SETS["no_orientation_plus_deformation_clean_v3"] = unique_preserving_order(
    FEATURE_SETS["no_orientation_v2"] + CANDIDATE_DEFORMATION_CLEAN_V3
)

FEATURE_SETS["stable_features_v3"] = FEATURE_SETS[
    "no_orientation_plus_deformation_clean_v3"
]

BIO_MINIMAL_5 = [
    "early_bud_overlap_max",
    "early_band_overlap_mean",
    "relative_inward_motion_contradiction",
    "neck_corridor_ease_max",
    "mother_age_norm",
]

BIO_CORE_8 = [
    "early_bud_overlap_max",
    "early_band_overlap_mean",
    "early_boundary_distance_min_norm",
    "relative_outward_motion_support",
    "relative_inward_motion_contradiction",
    "neck_corridor_ease_max",
    "neck_corridor_persistent_fraction",
    "mother_age_norm",
]

BIO_CORE_10_WITH_DEFORMATION = [
    "early_bud_overlap_max",
    "early_band_overlap_mean",
    "early_boundary_distance_min_norm",
    "relative_outward_motion_support",
    "relative_inward_motion_contradiction",
    "neck_corridor_ease_max",
    "neck_corridor_persistent_fraction",
    "mother_age_norm",
    "deform_local_birth",
    "shape_circularity_drop_pre_to_early",
]

BIO_ROBUST_15 = [
    # Contact / geometry: direct, soft, distance, temporal robustness
    "early_bud_overlap_max",
    "early_bud_overlap_mean",
    "early_band_overlap_mean",
    "birth_band_overlap",
    "early_boundary_distance_min_norm",
    "early_close_then_separating",
    # Motion: support + contradiction + validity
    "motion_validity",
    "relative_outward_motion_support",
    "relative_inward_motion_contradiction",
    # Neck: strength + persistence + early mean + occlusion/visibility
    "neck_corridor_ease_max",
    "neck_corridor_ease_mean",
    "neck_corridor_persistent_fraction",
    "early_neck_corridor_ease_mean",
    "line_of_sight_clear_fraction",
    # Mother plausibility
    "mother_age_norm",
]

BIO_ROBUST_20 = BIO_ROBUST_15 + [
    "candidate_area_plausibility",
    # Deformation
    "deform_local_birth",
    "deform_local_pre_mean",
    "deform_local_roughness_birth",
    "shape_circularity_drop_pre_to_early",
]

FEATURE_SETS["bio_minimal_5"] = BIO_MINIMAL_5
FEATURE_SETS["bio_core_8"] = BIO_CORE_8
FEATURE_SETS["bio_core_10_with_deformation"] = BIO_CORE_10_WITH_DEFORMATION
FEATURE_SETS["bio_robust_15"] = BIO_ROBUST_15
FEATURE_SETS["bio_robust_20"] = BIO_ROBUST_20

# Data-driven prune of stable_features_v3 (job bio_robust_comparison_29351771).
# Nested prefixes of the same ranked list (5 ⊂ 10 ⊂ 15 ⊂ 20).
STABLE_PRUNED_5 = [
    "candidate_area_birth_norm",
    "centroid_proximity_norm",
    "deform_local_birth",
    "neck_corridor_cost_mean",
    "early_boundary_distance_min_norm",
]

STABLE_PRUNED_10 = STABLE_PRUNED_5 + [
    "neck_corridor_ease_max",
    "line_of_sight_blocked_fraction",
    "deform_local_roughness_birth",
    "early_close_then_separating",
    "candidate_motion_magnitude_norm",
]

STABLE_PRUNED_15 = STABLE_PRUNED_10 + [
    "early_bud_overlap_positive_fraction",
    "shape_major_axis_bud_alignment_early_mean",
    "deform_local_roughness_pre_to_early_delta",
    "deform_local_bud_area_corr",
    "lifetime_bud_overlap_max",
]

STABLE_PRUNED_20 = STABLE_PRUNED_15 + [
    "shape_axis_ratio_pre_to_early_delta",
    "neck_reference_cost_mean",
    "motion_validity",
    "relative_motion_magnitude_norm",
    "boundary_distance_slope_norm",
]

FEATURE_SETS["stable_pruned_5"] = STABLE_PRUNED_5
FEATURE_SETS["stable_pruned_10"] = STABLE_PRUNED_10
FEATURE_SETS["stable_pruned_15"] = STABLE_PRUNED_15
FEATURE_SETS["stable_pruned_20"] = STABLE_PRUNED_20

# Search-selected compact thesis set (feature_subset_search, pairwise_logreg LOMO mov1-6).
BIOLOGICAL_FINAL_13 = [
    "candidate_area_birth_norm",
    "centroid_proximity_norm",
    "deform_local_birth",
    "deform_local_roughness_birth",
    "early_band_overlap_mean",
    "early_boundary_distance_min_norm",
    "early_bud_overlap_max",
    "line_of_sight_blocked_fraction",
    "mother_age_norm",
    "motion_validity",
    "neck_corridor_cost_mean",
    "neck_corridor_persistent_fraction",
    "shape_major_axis_bud_alignment_early_mean",
]

FEATURE_SETS["biological_final_13"] = BIOLOGICAL_FINAL_13
FEATURE_SETS["thesis_final_13"] = BIOLOGICAL_FINAL_13

DERIVATIVE_COUPLING = list(_FEATURE_FAMILIES.get("derivative_coupling", []))
FEATURE_FAMILIES["derivative_coupling"] = DERIVATIVE_COUPLING
FEATURE_SETS["derivative_coupling_all"] = DERIVATIVE_COUPLING
FEATURE_SETS["thesis_final_13_plus_deriv"] = unique_preserving_order(
    BIOLOGICAL_FINAL_13 + DERIVATIVE_COUPLING
)

# Validated EE teacher + ET student six-packs (motherhood feature search, mov1-6).
EE_TEACHER_CURATED_6 = [
    "candidate_area_birth_norm",
    "neck_corridor_ease_max",
    "deform_local_birth",
    "deriv_laplacian_neck_structure_pre_to_early_delta",
    "birth_band_overlap",
    "deriv_valid_fraction",
]
ET_STUDENT_CURATED_6 = [
    "candidate_area_birth_norm",
    "deriv_axis_derivative_alignment_early",
    "birth_band_overlap",
    "neck_corridor_ease_max",
    "deriv_path_cost_pre_to_early_delta",
    "centroid_proximity_norm",
]

FEATURE_SETS["ee_teacher_curated6"] = EE_TEACHER_CURATED_6
FEATURE_SETS["et_student_curated6"] = ET_STUDENT_CURATED_6

DEFAULT_PIPELINE_FEATURE_SET = "thesis_final_13"

# Optional backwards-compatible aliases.
FEATURE_SETS["deformation_clean_only_v2"] = FEATURE_SETS["deformation_clean_v3_only"]
FEATURE_SETS["no_orientation_plus_deformation_clean_v2"] = FEATURE_SETS[
    "no_orientation_plus_deformation_clean_v3"
]

def available_feature_sets() -> List[str]:
    """Return all registered feature-set names."""
    return sorted(FEATURE_SETS)


def get_feature_set(name: str, available_columns: Sequence[str] | None = None) -> List[str]:
    """Return feature columns for a named feature set.

    Parameters
    ----------
    name:
        Registered feature-set name.
    available_columns:
        Optional columns present in a concrete candidate table. If provided,
        missing features are silently dropped.
    """
    if name not in FEATURE_SETS:
        raise KeyError(f"Unknown feature set {name!r}. Available: {available_feature_sets()}")
    cols = unique_preserving_order(FEATURE_SETS[name])
    if available_columns is not None:
        available = set(available_columns)
        cols = [c for c in cols if c in available]
    if not cols:
        raise ValueError(f"Feature set {name!r} has no columns available in the table.")
    return cols
