"""Select recall / precision / joint winners from TAP sweep trial rows."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


def _f1(recall: float, precision: float) -> float:
    if not math.isfinite(recall) or not math.isfinite(precision):
        return 0.0
    if recall + precision <= 0:
        return 0.0
    return 2.0 * recall * precision / (recall + precision)


def _get(row: Mapping[str, Any], key: str, default: float = float("-inf")) -> float:
    return float(row.get(key, default))


def select_trials_by_objective(
    trials: Sequence[Mapping[str, Any]],
    *,
    min_recall_floor: float = 0.55,
    min_precision_target: float = 0.88,
    min_precision_floor: float = 0.70,
) -> dict[str, Mapping[str, Any] | None]:
    """
    Pick recall-, precision-, and joint-oriented bests.

    ``precision_optimum`` prefers ``P_macro >= min_precision_target`` with highest
    ``R_macro``; falls back to highest precision otherwise.
    """
    if not trials:
        return {"recall_optimum": None, "precision_optimum": None, "joint_optimum": None}

    candidates = list(trials)

    recall_opt = max(
        candidates,
        key=lambda row: (_get(row, "R_macro"), _get(row, "R_min"), _f1(_get(row, "R_macro"), _get(row, "P_macro"))),
    )

    precision_pool = [
        row for row in candidates if _get(row, "P_macro") >= min_precision_target
    ]
    if precision_pool:
        precision_opt = max(
            precision_pool,
            key=lambda row: (_get(row, "R_macro"), _get(row, "P_macro"), -int(row.get("false_positives", 0))),
        )
    else:
        precision_opt = max(
            candidates,
            key=lambda row: (_get(row, "P_macro"), _get(row, "R_macro"), -int(row.get("false_positives", 0))),
        )

    joint_pool = [
        row for row in candidates
        if _get(row, "R_macro") >= min_recall_floor and _get(row, "P_macro") >= min_precision_floor
    ] or candidates
    joint_opt = max(
        joint_pool,
        key=lambda row: (
            _f1(_get(row, "R_macro"), _get(row, "P_macro")),
            _get(row, "R_macro"),
            _get(row, "P_macro"),
        ),
    )

    return {
        "recall_optimum": recall_opt,
        "precision_optimum": precision_opt,
        "joint_optimum": joint_opt,
    }


def winner_payload(
    role: str,
    row: Mapping[str, Any],
    *,
    phase: str,
    extra_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable winner record."""
    params = dict(extra_params or {})
    for key in (
        "tap_residual_blur_sigma",
        "tap_residual_threshold_mode",
        "tap_residual_threshold_percentile",
        "max_area_ratio",
        "max_dist",
        "max_area_cv",
        "min_duration",
        "postfilter",
    ):
        if key in row and row[key] is not None:
            params[key] = row[key]

    return {
        "role": role,
        "phase": phase,
        "trial_id": int(row.get("trial_id", -1)),
        "trial_dir": str(row.get("trial_dir", "")),
        "params": params,
        "metrics": {
            "R_macro": float(row.get("R_macro", float("nan"))),
            "P_macro": float(row.get("P_macro", float("nan"))),
            "R_micro": float(row.get("R_micro", float("nan"))),
            "P_micro": float(row.get("P_micro", float("nan"))),
            "true_positives": int(row.get("true_positives", 0)),
            "false_negatives": int(row.get("false_negatives", 0)),
            "false_positives": int(row.get("false_positives", 0)),
        },
    }
