"""UNUSED by current pipeline/runtime experiment stages.

This module is not invoked by the active matrix runner stages under
``mother_assignment.experiments.runner``. Kept as an optional standalone
analysis utility.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


METADATA_COLUMNS = {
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
}


# Feature-specific biological expectation.
#
# higher:
#   The manual mother is expected to have a larger value than a competitor.
#
# lower:
#   The manual mother is expected to have a smaller value than a competitor.
#
# abs_higher:
#   The manual mother is expected to have a larger absolute magnitude.
#   Useful for signed deformation/delta features if direction is ambiguous.
#
# learned_or_contextual:
#   The feature is probably not a standalone monotonic cue. It is still reported,
#   but should be interpreted as contextual unless validated in contact-matched mode.
EXPECTED_DIRECTIONS: Dict[str, str] = {
    # Contact / geometry: true mother should be closer / more contacted.
    "contact_support": "higher",
    "early_boundary_distance_min_norm": "higher",
    "birth_boundary_distance_norm": "higher",
    "early_boundary_distance_mean_norm": "higher",
    "centroid_proximity_norm": "higher",
    "birth_band_overlap": "higher",
    "early_band_overlap_mean": "higher",
    "early_bud_overlap_mean": "higher",
    "early_bud_overlap_max": "higher",
    "early_bud_overlap_positive_fraction": "higher",
    "lifetime_bud_overlap_mean": "higher",
    "lifetime_bud_overlap_max": "higher",
    "lifetime_bud_overlap_positive_fraction": "higher",
    "early_close_then_separating": "higher",
    "boundary_distance_slope_norm": "higher",

    # Motion.
    "motion_validity": "higher",
    "relative_outward_motion_support": "higher",
    "relative_inward_motion_contradiction": "lower",
    "relative_tangential_motion_norm": "learned_or_contextual",
    "bud_motion_magnitude_norm": "learned_or_contextual",
    "candidate_motion_magnitude_norm": "learned_or_contextual",
    "relative_motion_magnitude_norm": "learned_or_contextual",

    # Absolute orientation should generally not be biologically interpreted.
    "motion_boundary_normal_y": "learned_or_contextual",
    "motion_boundary_normal_x": "learned_or_contextual",

    # Mother plausibility.
    "mother_age_norm": "higher",
    "candidate_too_young_penalty": "lower",
    "candidate_area_birth_norm": "learned_or_contextual",
    "candidate_area_plausibility": "higher",

    # Neck/corridor.
    "neck_corridor_ease_mean": "higher",
    "neck_corridor_ease_max": "higher",
    "neck_corridor_persistent_fraction": "higher",
    "early_neck_corridor_ease_mean": "higher",
    "post_birth_neck_corridor_ease_mean": "higher",
    "line_of_sight_clear_fraction": "higher",
    "line_of_sight_blocked_fraction": "lower",
    "neck_corridor_occluded_fraction_mean": "lower",
    "neck_corridor_valid_frame_fraction": "higher",

    # Raw costs / diagnostics.
    "neck_corridor_cost_mean": "lower",
    "neck_reference_cost_mean": "learned_or_contextual",
    "neck_reference_n_valid_mean": "learned_or_contextual",

    # Clean deformation v3.
    #
    # These are kept as higher by default because your trained stable model gave
    # positive coefficients, but the validity script now supports competitor modes
    # that are more appropriate than max-feature competitor.
    "deform_local_birth": "higher",
    "deform_local_pre_mean": "higher",
    "deform_local_roughness_pre_to_early_delta": "higher",
    "shape_axis_ratio_pre_to_early_delta": "higher",
    "shape_major_axis_bud_alignment_early_mean": "higher",
    "shape_major_axis_bud_alignment_birth": "higher",
    "deform_local_roughness_birth": "higher",
    "shape_major_axis_bud_alignment_pre_to_early_delta": "higher",
    "deform_local_bud_area_corr": "higher",
    "shape_circularity_drop_pre_to_early": "higher",

    # Other deformation diagnostics.
    "candidate_deformation_valid_fraction": "higher",
    "deform_local_early_mean": "learned_or_contextual",
    "deform_local_pre_to_birth_delta": "learned_or_contextual",
    "deform_local_pre_to_early_delta": "learned_or_contextual",
    "deform_local_max": "learned_or_contextual",
    "deform_local_slope": "learned_or_contextual",
    "deform_local_bud_area_corr_valid": "learned_or_contextual",
    "shape_circularity_birth": "learned_or_contextual",
    "shape_axis_ratio_birth": "learned_or_contextual",
}


def numeric_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return numeric candidate-feature columns excluding metadata/label fields."""
    return [
        c
        for c in df.columns
        if c not in METADATA_COLUMNS and pd.api.types.is_numeric_dtype(df[c])
    ]


def safe_float(x: Any, default: float = np.nan) -> float:
    """Safely cast values to finite ``float``, returning ``default`` on failure."""
    try:
        y = float(x)
    except Exception:
        return float(default)
    return y if np.isfinite(y) else float(default)


def transformed_value(value: float, direction: str, transform: str) -> float:
    """Transform a raw feature value for validity testing.

    Parameters
    ----------
    value:
        Raw feature value.

    direction:
        Expected direction from EXPECTED_DIRECTIONS.

    transform:
        - auto: use abs() only for abs_higher features.
        - raw: use raw value.
        - abs: always use abs(value).
    """
    value = safe_float(value)

    if transform == "abs":
        return abs(value)
    if transform == "raw":
        return value
    if transform != "auto":
        raise ValueError(f"Unknown transform: {transform}")

    if direction == "abs_higher":
        return abs(value)
    return value


def competitor_value(
    manual_value: float,
    other_values: np.ndarray,
    *,
    direction: str,
    competitor_mode: str,
) -> float:
    """Select or summarize competitor value.

    Modes
    -----
    max_feature:
        For higher-is-better features, compare manual to max(other).
        For lower-is-better features, compare manual to min(other).
        This asks whether the manual mother beats the strongest same-feature
        competitor.

    mean_other:
        Compare manual to mean(other). This is less harsh and often better for
        contextual features such as deformation.

    median_other:
        Compare manual to median(other).

    top_contact_other:
        Handled outside this function because it needs access to contact_support.
    """
    other_values = np.asarray(other_values, dtype=float)
    other_values = other_values[np.isfinite(other_values)]
    if other_values.size == 0:
        return float("nan")

    if competitor_mode == "mean_other":
        return float(other_values.mean())
    if competitor_mode == "median_other":
        return float(np.median(other_values))
    if competitor_mode == "max_feature":
        if direction == "lower":
            return float(other_values.min())
        return float(other_values.max())

    raise ValueError(f"competitor_value does not handle mode: {competitor_mode}")


def evidence_difference(manual: float, competitor: float, *, direction: str) -> float:
    """Positive value means evidence favours the manual mother."""
    if not np.isfinite(manual) or not np.isfinite(competitor):
        return float("nan")

    if direction == "lower":
        return float(competitor - manual)

    # higher, abs_higher, learned/contextual default to higher-is-better reporting.
    return float(manual - competitor)


def choose_top_contact_other(other: pd.DataFrame) -> Optional[pd.Series]:
    """Pick non-manual competitor with highest ``contact_support`` when available."""
    if other.empty:
        return None
    if "contact_support" not in other.columns:
        return other.iloc[0]
    tmp = other.copy()
    tmp["_contact_support_tmp"] = pd.to_numeric(tmp["contact_support"], errors="coerce").fillna(-np.inf)
    return tmp.sort_values("_contact_support_tmp", ascending=False).iloc[0]


def paired_manual_vs_competitor(
    df: pd.DataFrame,
    feature: str,
    *,
    competitor_mode: str,
    transform: str,
    expected_directions: Mapping[str, str],
) -> Dict[str, float | str]:
    """Compare manual mother feature value to competitor summary per event.

    One row/event contributes:
        manual transformed feature value
        competitor transformed feature value
        evidence_diff

    evidence_diff > 0 always means the feature favours the manual mother under
    the expected direction.
    """
    if feature not in df.columns:
        return {
            "feature": feature,
            "n_events": 0,
            "error": "feature_missing",
        }

    direction = expected_directions.get(feature, "higher")

    labelled = df[pd.to_numeric(df["event_has_manual"], errors="coerce").fillna(0).astype(int) == 1].copy()
    rows: List[Tuple[float, float, float]] = []

    for _, g in labelled.groupby(["movie", "event_id"], sort=False):
        manual = g[pd.to_numeric(g["is_manual_mother"], errors="coerce").fillna(0).astype(int) == 1]
        other = g[pd.to_numeric(g["is_manual_mother"], errors="coerce").fillna(0).astype(int) == 0]

        if len(manual) != 1 or other.empty:
            continue

        manual_raw = safe_float(manual.iloc[0][feature])
        manual_val = transformed_value(manual_raw, direction, transform)

        if competitor_mode == "top_contact_other":
            comp_row = choose_top_contact_other(other)
            if comp_row is None:
                continue
            comp_raw = safe_float(comp_row[feature])
            comp_val = transformed_value(comp_raw, direction, transform)
        else:
            other_vals = np.asarray(
                [
                    transformed_value(safe_float(v), direction, transform)
                    for v in other[feature].to_numpy()
                ],
                dtype=float,
            )
            comp_val = competitor_value(
                manual_val,
                other_vals,
                direction=direction,
                competitor_mode=competitor_mode,
            )

        diff = evidence_difference(manual_val, comp_val, direction=direction)
        if np.isfinite(manual_val) and np.isfinite(comp_val) and np.isfinite(diff):
            rows.append((manual_val, comp_val, diff))

    if not rows:
        return {
            "feature": feature,
            "expected_direction": direction,
            "competitor_mode": competitor_mode,
            "transform": transform,
            "n_events": 0,
        }

    arr = np.asarray(rows, dtype=float)
    diffs = arr[:, 2]

    try:
        from scipy.stats import wilcoxon

        if np.any(np.abs(diffs) > 0):
            p_value = float(
                wilcoxon(
                    diffs,
                    alternative="two-sided",
                    zero_method="wilcox",
                ).pvalue
            )
        else:
            p_value = 1.0
    except Exception:
        p_value = float("nan")

    return {
        "feature": feature,
        "expected_direction": direction,
        "competitor_mode": competitor_mode,
        "transform": transform,
        "n_events": int(len(diffs)),
        "manual_mean": float(arr[:, 0].mean()),
        "competitor_mean": float(arr[:, 1].mean()),
        "mean_evidence_diff_manual_minus_competitor": float(diffs.mean()),
        "median_evidence_diff_manual_minus_competitor": float(np.median(diffs)),
        "manual_favoured_fraction": float(np.mean(diffs > 0)),
        "manual_equal_fraction": float(np.mean(np.isclose(diffs, 0.0))),
        "manual_disfavoured_fraction": float(np.mean(diffs < 0)),
        "wilcoxon_p": p_value,
    }


def run(
    candidates: Path,
    out: Path,
    features: Optional[Sequence[str]] = None,
    competitor_modes: Sequence[str] = ("max_feature",),
    transform: str = "auto",
) -> None:
    """Execute feature-validity comparisons and write per-mode CSV summaries."""
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(candidates)

    if "event_has_manual" not in df.columns or "is_manual_mother" not in df.columns:
        raise ValueError(
            "Candidate table must contain event_has_manual and is_manual_mother "
            "for feature validity testing."
        )

    if features is None or len(features) == 0:
        features = numeric_feature_columns(df)

    all_rows: List[Dict[str, Any]] = []

    for mode in competitor_modes:
        mode_rows = []
        for feature in features:
            result = paired_manual_vs_competitor(
                df,
                feature,
                competitor_mode=mode,
                transform=transform,
                expected_directions=EXPECTED_DIRECTIONS,
            )
            mode_rows.append(result)
            all_rows.append(result)

        res = pd.DataFrame(mode_rows)
        if not res.empty:
            sort_cols = [
                "manual_favoured_fraction",
                "mean_evidence_diff_manual_minus_competitor",
            ]
            existing_sort = [c for c in sort_cols if c in res.columns]
            if existing_sort:
                res = res.sort_values(existing_sort, ascending=[False] * len(existing_sort))

        path = out / f"feature_validity_{mode}.csv"
        res.to_csv(path, index=False)
        print(f"Wrote: {path}")

    all_res = pd.DataFrame(all_rows)
    all_path = out / "feature_validity_all_modes.csv"
    all_res.to_csv(all_path, index=False)
    print(f"Wrote: {all_path}")

    metadata = {
        "candidates": str(candidates),
        "competitor_modes": list(competitor_modes),
        "transform": transform,
        "n_features": len(features),
        "n_rows": int(len(df)),
        "n_labelled_events": int(
            df[pd.to_numeric(df["event_has_manual"], errors="coerce").fillna(0).astype(int) == 1]
            .groupby(["movie", "event_id"])
            .ngroups
        ),
        "direction_notes": {
            "higher": "manual feature value expected to exceed competitor",
            "lower": "manual feature value expected to be lower than competitor",
            "abs_higher": "manual absolute feature magnitude expected to exceed competitor",
            "learned_or_contextual": "reported as higher by default, but not interpreted as standalone monotonic evidence",
        },
    }

    import json

    with (out / "feature_validity_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the feature-validity experiment utility."""
    parser = argparse.ArgumentParser(
        description=(
            "Feature validity tests: compare the manual mother to competitors "
            "within the same event under feature-specific biological directions."
        )
    )
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--features", nargs="*", default=None)

    parser.add_argument(
        "--competitor-mode",
        nargs="+",
        default=["max_feature"],
        choices=[
            "max_feature",
            "mean_other",
            "median_other",
            "top_contact_other",
        ],
        help=(
            "Competitor definition. max_feature asks whether the manual mother "
            "beats the strongest same-feature competitor. mean/median are less "
            "strict. top_contact_other compares against the highest-contact "
            "non-mother candidate."
        ),
    )

    parser.add_argument(
        "--transform",
        default="auto",
        choices=["auto", "raw", "abs"],
        help=(
            "Feature transform before comparison. auto uses abs only for "
            "features marked abs_higher. raw uses raw values. abs uses absolute "
            "values for all features."
        ),
    )

    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for feature-validity reporting."""
    args = parse_args()
    run(
        candidates=args.candidates,
        out=args.out,
        features=args.features,
        competitor_modes=args.competitor_mode,
        transform=args.transform,
    )


if __name__ == "__main__":
    main()