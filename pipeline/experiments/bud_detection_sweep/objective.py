"""Objective scoring for bud detection sweep trials."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


def _f1(recall: float, precision: float) -> float:
    """Compute finite-safe F1 score from recall and precision."""
    if not math.isfinite(recall) or not math.isfinite(precision):
        return 0.0
    if recall + precision <= 0:
        return 0.0
    return 2.0 * recall * precision / (recall + precision)


def compute_objective(
    aggregate: Mapping[str, Any],
    *,
    reference_events_total: int,
    fp_inflation_threshold: float = 1.8,
    min_recall_floor: float = 0.45,
) -> dict[str, Any]:
    """
    Scalar objective prioritizing recall with FP / collapse guardrails.

    Returns metrics dict including ``objective_value`` and ``warning_flags``.
    """
    recalls = [float(m["recall"]) for m in aggregate.get("per_movie", [])]
    precisions = [float(m["precision"]) for m in aggregate.get("per_movie", [])]
    f1s = [_f1(r, p) for r, p in zip(recalls, precisions)]

    recall_macro = float(aggregate.get("R_macro", sum(recalls) / max(len(recalls), 1)))
    precision_macro = float(aggregate.get("P_macro", sum(precisions) / max(len(precisions), 1)))
    f1_macro = sum(f1s) / max(len(f1s), 1)
    recall_min = float(aggregate.get("R_min", min(recalls) if recalls else 0.0))

    n_pred = int(aggregate.get("true_positives", 0) + aggregate.get("false_positives", 0))
    n_ref = int(reference_events_total)
    fp_inflation = (n_pred / n_ref) if n_ref > 0 else float("inf")

    warnings: list[str] = []
    penalty = 0.0

    if n_pred == 0:
        warnings.append("empty_detections")
        penalty += 1.0
    if recall_min < min_recall_floor:
        warnings.append("movie_recall_collapse")
        penalty += 0.35 * (min_recall_floor - recall_min)
    if fp_inflation > fp_inflation_threshold:
        warnings.append("event_count_inflation")
        penalty += 0.20 * min(fp_inflation - fp_inflation_threshold, 2.0)
    if not math.isfinite(recall_macro) or not math.isfinite(precision_macro):
        warnings.append("non_finite_metrics")
        penalty += 1.0

    objective_value = (
        0.55 * recall_macro
        + 0.30 * f1_macro
        + 0.10 * precision_macro
        + 0.05 * recall_min
        - penalty
    )

    return {
        "recall_macro": recall_macro,
        "precision_macro": precision_macro,
        "f1_macro": f1_macro,
        "recall_min": recall_min,
        "n_pred_events_total": n_pred,
        "n_reference_events_total": n_ref,
        "fp_inflation_ratio": fp_inflation,
        "objective_value": float(objective_value),
        "warning_flags": warnings,
    }


def reference_event_count(per_movie: Sequence[Mapping[str, Any]]) -> int:
    """Total manual event count across per-movie evaluation summaries."""
    return sum(int(m.get("n_manual_events", 0)) for m in per_movie)
