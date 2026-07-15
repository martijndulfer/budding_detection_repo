"""Column names and defaults for temporal derivative-coupling features.

Kept separate from ``derivative_coupling_temporal.py`` so ``interpretable_v2``
can register columns without import cycles.
"""

from __future__ import annotations

DERIV_COUPLING_FEATURE_COLUMNS: tuple[str, ...] = (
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
)

DEFAULT_DERIV_COUPLING: dict[str, float | int] = {
    "deriv_pre_frames": 4,
    "deriv_post_frames": 4,
    "deriv_min_valid_frames": 2,
    "deriv_crop_pad_px": 28,
    "deriv_candidate_erode_px": 6,
    "deriv_bud_erode_px": 3,
    "deriv_bud_core_radius_px": 4,
    "deriv_corridor_half_width_px": 12,
    "deriv_contact_dilate_px": 3,
    "deriv_outside_corridor_cost": 1e6,
    "deriv_max_bud_overlap_frac_cell": 0.5,
}
