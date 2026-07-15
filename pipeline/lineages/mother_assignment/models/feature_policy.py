"""Feature policy for mother-assignment training and inference.

Equal-energy / untrained label-free teachers score **raw** ``thesis_final_13``
columns (within-event percentile evidence). All **trained** rankers (pairwise
logreg, ExtraTrees, pseudo/hybrid students) use train-fold-normalized features
under the ``thesis_final_13_normalized`` policy.
"""

from __future__ import annotations

from mother_assignment.models.feature_normalization import (
    NORMALIZED_FEATURE_SET_REGISTRY,
    NORMALIZED_FEATURE_SET_THESIS13,
    RAW_THESIS13_FEATURE_SET,
    normalize_fold_frames,
    resolve_normalized_allowlist,
)
from mother_assignment.models.feature_sets import get_feature_set

RAW_FEATURE_SET = RAW_THESIS13_FEATURE_SET
NORMALIZED_FEATURE_SET = NORMALIZED_FEATURE_SET_THESIS13


def raw_feature_columns(df, *, columns=None) -> list[str]:
    """Concrete thesis_final_13 columns for equal-energy scoring."""
    cols = df.columns if columns is None else columns
    return list(get_feature_set(RAW_FEATURE_SET, cols))


def is_normalized_policy(feature_set: str) -> bool:
    return feature_set in NORMALIZED_FEATURE_SET_REGISTRY


def normalized_allowlist(df) -> list[str]:
    """Column allowlist for trained models under the default normalized policy."""
    return list(resolve_normalized_allowlist(NORMALIZED_FEATURE_SET, df) or raw_feature_columns(df))


def resolve_trained_feature_policy(
    feature_set: str,
    *,
    normalized_feature_set: str | None = None,
) -> tuple[str, str | None]:
    """Map a CLI/config feature-set name to (raw columns, normalized training policy).

    Returns ``(raw_set, None)`` for feature sets that do not use fold normalization
    (e.g. ``full_v2``, ``stable_features_v3``). For ``thesis_final_13`` or an
    explicit normalized policy name, returns the raw column registry plus the
    normalized policy trained models must use.
    """
    if feature_set in NORMALIZED_FEATURE_SET_REGISTRY:
        base = NORMALIZED_FEATURE_SET_REGISTRY[feature_set]
        raw = base or RAW_FEATURE_SET
        return raw, feature_set
    if feature_set == RAW_FEATURE_SET:
        policy = normalized_feature_set or NORMALIZED_FEATURE_SET
        return RAW_FEATURE_SET, policy
    return feature_set, None


def uses_normalized_pairwise_training(feature_set: str, model_name: str) -> bool:
    """Whether ``model_name`` should train via the normalized pairwise path."""
    _, policy = resolve_trained_feature_policy(feature_set)
    return policy is not None and model_name in {"pairwise_logreg", "pairwise"}
