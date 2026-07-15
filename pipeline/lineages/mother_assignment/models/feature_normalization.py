"""
Feature-normalization policy for non-linear mother-candidate classifiers.

Fits scalers only on training data to avoid leakage across LOMO folds.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler

EXCLUDE_COLUMNS = [
    "movie",
    "event_id",
    "t_birth",
    "candidate_cell_id",
    "candidate_generation_rank",
    "manual_mother_cell_id",
    "is_manual_mother",
    "event_has_manual",
    "manual_in_initial_candidates",
    "candidate_was_force_included_manual",
]

DROP_FEATURE_COLUMNS = [
    "motion_boundary_normal_y",
    "motion_boundary_normal_x",
]

PASS_THROUGH_01 = [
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
    "motion_validity",
    "relative_outward_motion_support",
    "relative_inward_motion_contradiction",
    "relative_tangential_motion_norm",
    "bud_motion_magnitude_norm",
    "candidate_motion_magnitude_norm",
    "relative_motion_magnitude_norm",
    "mother_age_norm",
    "mother_age_track_confidence",
    "candidate_too_young_penalty",
    "candidate_area_birth_norm",
    "candidate_area_plausibility",
    "neck_corridor_ease_mean",
    "neck_corridor_ease_max",
    "neck_corridor_persistent_fraction",
    "neck_corridor_occluded_fraction_mean",
    "neck_corridor_valid_frame_fraction",
    "early_neck_corridor_ease_mean",
    "post_birth_neck_corridor_ease_mean",
    "line_of_sight_blocked_fraction",
    "line_of_sight_clear_fraction",
    "candidate_deformation_valid_fraction",
    "shape_circularity_birth",
    "shape_major_axis_bud_alignment_birth",
    "shape_major_axis_bud_alignment_early_mean",
    "deform_local_bud_area_corr_valid",
]

SIGNED_OR_DELTA_FEATURES = [
    "deform_local_birth",
    "deform_local_pre_mean",
    "deform_local_early_mean",
    "deform_local_pre_to_birth_delta",
    "deform_local_pre_to_early_delta",
    "deform_local_max",
    "deform_local_slope",
    "deform_local_roughness_birth",
    "deform_local_roughness_pre_to_early_delta",
    "shape_circularity_drop_pre_to_early",
    "shape_axis_ratio_pre_to_early_delta",
    "shape_major_axis_bud_alignment_pre_to_early_delta",
    "deform_local_bud_area_corr",
]

DERIV_PASS_THROUGH_01 = [
    "deriv_valid_fraction",
    "deriv_contact_stability_early",
    "deriv_contact_stability_pre_to_early_delta",
]

DERIV_SIGNED_OR_DELTA = [
    "deriv_path_cost_early",
    "deriv_path_cost_pre_to_early_delta",
    "deriv_gradient_barrier_early",
    "deriv_gradient_barrier_pre_to_early_delta",
    "deriv_axis_derivative_alignment_early",
    "deriv_axis_derivative_alignment_pre_to_early_delta",
    "deriv_laplacian_neck_structure_early",
    "deriv_laplacian_neck_structure_pre_to_early_delta",
]

PASS_THROUGH_01 = PASS_THROUGH_01 + DERIV_PASS_THROUGH_01
SIGNED_OR_DELTA_FEATURES = SIGNED_OR_DELTA_FEATURES + DERIV_SIGNED_OR_DELTA

RAW_SCALE_FEATURES = [
    "neck_corridor_cost_mean",
    "neck_reference_cost_mean",
    "neck_reference_n_valid_mean",
    "shape_axis_ratio_birth",
]

NORMALIZED_FEATURE_SET_ALL = "interpretable_normalized_all"
NORMALIZED_FEATURE_SET_THESIS13 = "thesis_final_13_normalized"
NORMALIZED_FEATURE_SET_EE6 = "ee_teacher_curated6_normalized"
RAW_THESIS13_FEATURE_SET = "thesis_final_13"

# Registered feature-set name used to resolve column allowlists for normalized policies.
NORMALIZED_FEATURE_SET_REGISTRY: dict[str, str | None] = {
    NORMALIZED_FEATURE_SET_ALL: None,
    NORMALIZED_FEATURE_SET_THESIS13: "thesis_final_13",
    NORMALIZED_FEATURE_SET_EE6: "ee_teacher_curated6",
}

FEATURE_SET_NAME = NORMALIZED_FEATURE_SET_ALL


def available(columns: Iterable[str], df: pd.DataFrame) -> list[str]:
    """Return columns that are present in the dataframe."""
    return [c for c in columns if c in df.columns]


def clip_01_array(x: np.ndarray) -> np.ndarray:
    """Clip numerical array to [0,1], replacing non-finite values with 0."""
    x = np.asarray(x, dtype=float)
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(x, 0.0, 1.0)


def log1p_signed_array(x: np.ndarray) -> np.ndarray:
    """Apply sign-preserving log1p transform."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


def resolve_normalized_allowlist(
    normalized_feature_set: str,
    df: pd.DataFrame,
) -> list[str] | None:
    """Return explicit feature allowlist for a normalized policy, or None for all."""
    if normalized_feature_set not in NORMALIZED_FEATURE_SET_REGISTRY:
        raise KeyError(
            f"Unknown normalized feature set {normalized_feature_set!r}. "
            f"Options: {sorted(NORMALIZED_FEATURE_SET_REGISTRY)}"
        )
    registry_name = NORMALIZED_FEATURE_SET_REGISTRY[normalized_feature_set]
    if registry_name is None:
        return None
    from .feature_sets import get_feature_set

    return get_feature_set(registry_name, df.columns)


def _collect_policy_groups(
    df: pd.DataFrame,
    feature_allowlist: Iterable[str] | None,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Return pass-through, signed, raw, and combined used columns."""
    pass_01 = available(PASS_THROUGH_01, df)
    signed = available(SIGNED_OR_DELTA_FEATURES, df)
    raw = available(RAW_SCALE_FEATURES, df)

    if feature_allowlist is not None:
        allow = set(feature_allowlist)
        pass_01 = [c for c in pass_01 if c in allow]
        signed = [c for c in signed if c in allow]
        raw = [c for c in raw if c in allow]
        used = [c for c in feature_allowlist if c in pass_01 or c in signed or c in raw]
    else:
        used = pass_01 + signed + raw

    return pass_01, signed, raw, used


def make_feature_preprocessor(
    df: pd.DataFrame,
    *,
    feature_allowlist: Iterable[str] | None = None,
) -> tuple[ColumnTransformer, list[str]]:
    """
    Build a train-fold-fitted sklearn preprocessor.

    Returns
    -------
    preprocessor:
        ColumnTransformer that normalizes features.
    feature_columns:
        Final feature columns used.
    """
    pass_01, signed, raw, used = _collect_policy_groups(df, feature_allowlist)
    if not used:
        raise ValueError("No usable feature columns found.")

    pass_01_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("clip01", FunctionTransformer(clip_01_array, feature_names_out="one-to-one")),
        ]
    )

    signed_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("robust", RobustScaler(quantile_range=(5.0, 95.0))),
        ]
    )

    raw_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("log1p_abs", FunctionTransformer(log1p_signed_array, feature_names_out="one-to-one")),
            ("robust", RobustScaler(quantile_range=(5.0, 95.0))),
        ],
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("bounded_01", pass_01_pipe, pass_01),
            ("signed_delta", signed_pipe, signed),
            ("raw_scale", raw_pipe, raw),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor, used


def prepare_xy(
    df: pd.DataFrame,
    label_col: str = "is_manual_mother",
    *,
    feature_allowlist: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return model input dataframe and label vector."""
    if label_col not in df.columns:
        raise ValueError(f"Missing label column: {label_col}")

    y = df[label_col].astype(int)
    _, feature_cols = make_feature_preprocessor(df, feature_allowlist=feature_allowlist)
    X = df[feature_cols].copy()
    return X, y


def event_balanced_weights(df: pd.DataFrame) -> np.ndarray:
    """Return per-row weights so each event contributes equally."""
    group_size = df.groupby(["movie", "event_id"])["candidate_cell_id"].transform("count")
    return 1.0 / group_size.to_numpy(dtype=float)


def normalize_fold_frames(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    normalized_feature_set: str = NORMALIZED_FEATURE_SET_THESIS13,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Fit preprocessor on train rows only; transform train and test feature columns."""
    allowlist = resolve_normalized_allowlist(normalized_feature_set, train_df)
    preprocessor, used = make_feature_preprocessor(train_df, feature_allowlist=allowlist)
    X_train, _ = prepare_xy(train_df, feature_allowlist=allowlist)
    preprocessor.fit(X_train)

    def _transform(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df.copy()
        out = df.copy()
        X, _ = prepare_xy(df, feature_allowlist=allowlist)
        X_norm = preprocessor.transform(X)
        if hasattr(X_norm, "toarray"):
            X_norm = X_norm.toarray()
        arr = np.asarray(X_norm, dtype=float)
        for j, col in enumerate(used):
            out[col] = arr[:, j]
        return out

    return _transform(train_df), _transform(test_df), list(used)


def feature_policy_summary(
    df: pd.DataFrame,
    *,
    normalized_feature_set: str = NORMALIZED_FEATURE_SET_ALL,
) -> dict[str, list[str] | int | str]:
    """Summarize which policy groups are active for a candidate table."""
    feature_allowlist = resolve_normalized_allowlist(normalized_feature_set, df)
    pass_01, signed, raw, used = _collect_policy_groups(df, feature_allowlist)
    return {
        "feature_set": normalized_feature_set,
        "n_features": len(used),
        "pass_through_01": pass_01,
        "signed_or_delta": signed,
        "raw_scale": raw,
        "dropped_orientation": available(DROP_FEATURE_COLUMNS, df),
        "excluded_metadata": available(EXCLUDE_COLUMNS, df),
    }
