"""Objective scoring for cell segmentation sweep trials."""

from __future__ import annotations

import math
from typing import Any, Mapping


def compute_objective(
    aggregate: Mapping[str, Any],
    *,
    min_recall_floor: float = 0.70,
    min_coverage_floor: float = 0.60,
) -> dict[str, Any]:
    """
    Scalar objective prioritizing initial candidate recall with frame-coverage guardrails.

    Weighting: 0.55 recall + 0.35 frame coverage + 0.10 worst-movie coverage floor.
    """
    recall = float(aggregate.get("initial_candidate_recall_macro", float("nan")))
    coverage = float(aggregate.get("frame_coverage_macro", float("nan")))
    coverage_min = float(aggregate.get("frame_coverage_min_worst_movie", float("nan")))

    warnings: list[str] = []
    penalty = 0.0

    if not math.isfinite(recall):
        warnings.append("non_finite_recall")
        penalty += 1.0
        recall = 0.0
    if not math.isfinite(coverage):
        warnings.append("non_finite_coverage")
        penalty += 0.5
        coverage = 0.0
    if not math.isfinite(coverage_min):
        coverage_min = coverage

    if recall < min_recall_floor:
        warnings.append("recall_below_floor")
        penalty += 0.35 * (min_recall_floor - recall)
    if coverage_min < min_coverage_floor:
        warnings.append("coverage_collapse")
        penalty += 0.25 * (min_coverage_floor - coverage_min)

    objective_value = (
        0.55 * recall
        + 0.35 * coverage
        + 0.10 * coverage_min
        - penalty
    )

    return {
        "initial_candidate_recall_macro": recall,
        "frame_coverage_macro": coverage,
        "frame_coverage_min_worst_movie": coverage_min,
        "objective_value": float(objective_value),
        "warning_flags": warnings,
    }
