"""Winner selection for seeded-detail sweep."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from pipeline.experiments.tap_residual_seeded_detail.detail_metrics import f1_score

REFERENCE_R_MICRO = 0.8347107438016529
REFERENCE_P_MICRO = 0.8938053097345132
REFERENCE_F1_MICRO = 0.863


def _get(row: Mapping[str, Any], key: str, default: float = float("nan")) -> float:
    return float(row.get(key, default))


def normalized_distance_to_reference(row: Mapping[str, Any]) -> float:
    r = _get(row, "R_micro", REFERENCE_R_MICRO)
    p = _get(row, "P_micro", REFERENCE_P_MICRO)
    f1 = _get(row, "F1_micro", REFERENCE_F1_MICRO)
    return math.sqrt(
        (r - REFERENCE_R_MICRO) ** 2
        + (p - REFERENCE_P_MICRO) ** 2
        + (f1 - REFERENCE_F1_MICRO) ** 2
    )


def select_trials_by_role(
    trials: Sequence[Mapping[str, Any]],
    *,
    min_r_micro: float = 0.83,
    min_p_micro: float = 0.89,
) -> dict[str, Mapping[str, Any] | None]:
    """Select recall, precision, F1, and constrained joint winners."""
    if not trials:
        return {
            "recall_optimum": None,
            "precision_optimum": None,
            "f1_optimum": None,
            "joint_optimum": None,
        }

    rows = list(trials)

    recall_opt = max(rows, key=lambda row: (_get(row, "R_micro"), _get(row, "F1_micro")))
    precision_opt = max(rows, key=lambda row: (_get(row, "P_micro"), _get(row, "R_micro")))
    f1_opt = max(rows, key=lambda row: (_get(row, "F1_micro"), _get(row, "R_micro"), _get(row, "P_micro")))

    joint_pool = [
        row for row in rows
        if _get(row, "R_micro") >= min_r_micro and _get(row, "P_micro") >= min_p_micro
    ]
    if joint_pool:
        joint_opt = max(
            joint_pool,
            key=lambda row: (_get(row, "F1_micro"), -_get(row, "detail_score", 0.0)),
        )
    else:
        joint_opt = min(rows, key=normalized_distance_to_reference)

    return {
        "recall_optimum": recall_opt,
        "precision_optimum": precision_opt,
        "f1_optimum": f1_opt,
        "joint_optimum": joint_opt,
    }


def winner_payload(role: str, row: Mapping[str, Any]) -> dict[str, Any]:
    """JSON-serializable winner record."""
    param_keys = (
        "tap_residual_detection_blur_sigma",
        "tap_residual_detail_blur_sigma",
        "tap_residual_detection_threshold_mode",
        "tap_residual_detection_threshold_percentile",
        "tap_residual_detail_threshold_mode",
        "tap_residual_detail_threshold_percentile",
        "tap_residual_seed_min_overlap_px",
        "tap_residual_seed_min_overlap_fraction",
        "tap_residual_detail_min_region_area",
        "tap_residual_detail_max_region_area",
        "tap_residual_detail_min_circularity",
        "tap_residual_detail_max_eccentricity",
        "tap_residual_detail_max_aspect_ratio",
        "max_area_ratio",
        "max_dist",
    )
    params = {k: row[k] for k in param_keys if k in row and row[k] is not None}
    return {
        "role": role,
        "phase": "post_track_detail",
        "trial_id": int(row.get("trial_id", -1)),
        "trial_dir": str(row.get("trial_dir", "")),
        "params": params,
        "metrics": {
            "R_macro": _get(row, "R_macro"),
            "P_macro": _get(row, "P_macro"),
            "R_micro": _get(row, "R_micro"),
            "P_micro": _get(row, "P_micro"),
            "F1_micro": _get(row, "F1_micro"),
            "true_positives": int(row.get("true_positives", 0)),
            "false_negatives": int(row.get("false_negatives", 0)),
            "false_positives": int(row.get("false_positives", 0)),
            "detail_score": _get(row, "detail_score"),
            "mean_mask_area": _get(row, "mean_mask_area"),
            "median_mask_area": _get(row, "median_mask_area"),
        },
    }
