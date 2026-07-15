"""Train-fold normalization helpers for thesis results (no leakage across LOMO splits)."""

from __future__ import annotations

from typing import List

from mother_assignment.models.feature_normalization import (
    NORMALIZED_FEATURE_SET_REGISTRY,
    NORMALIZED_FEATURE_SET_THESIS13,
    normalize_fold_frames,
)

EXPECTED_NORMALIZED_FEATURE_SET = NORMALIZED_FEATURE_SET_THESIS13

__all__ = [
    "EXPECTED_NORMALIZED_FEATURE_SET",
    "normalize_fold_frames",
    "resolve_raw_feature_set",
]


def resolve_raw_feature_set(feature_set: str, columns) -> List[str]:
    """Map a base or normalized policy name to concrete candidate-table columns."""
    from mother_assignment.models.feature_sets import get_feature_set

    if feature_set in NORMALIZED_FEATURE_SET_REGISTRY:
        base = NORMALIZED_FEATURE_SET_REGISTRY[feature_set]
        if base is None:
            raise ValueError(
                f"Normalized feature set {feature_set!r} has no base column registry entry."
            )
        return list(get_feature_set(base, columns))
    return list(get_feature_set(feature_set, columns))
