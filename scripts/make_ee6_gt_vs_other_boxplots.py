#!/usr/bin/env python3
"""Boxplots of mother-assignment feature sets: GT mother vs other shortlist candidates."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _path in (_REPO_ROOT, _REPO_ROOT / "pipeline" / "lineages"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from feature_family_visual_utils import merge_anchor_labels  # noqa: E402
from mother_assignment.experiments.feature_validity import (  # noqa: E402
    EXPECTED_DIRECTIONS,
    competitor_value,
    evidence_difference,
    paired_manual_vs_competitor,
)
from mother_assignment.models.data import apply_candidate_filter, events_with_manual_present  # noqa: E402
from mother_assignment.models.derivative_features import enrich_derivative_coupling_features  # noqa: E402
from mother_assignment.models.feature_normalization import (  # noqa: E402
    NORMALIZED_FEATURE_SET_EE6,
    NORMALIZED_FEATURE_SET_THESIS13,
)
from mother_assignment.models.feature_sets import (  # noqa: E402
    EE_TEACHER_CURATED_6,
    FEATURE_FAMILIES,
    get_feature_set,
    unique_preserving_order,
)

ALL_FEATURES_RAW = "__all__"

DERIV_LOWER_IS_BETTER = frozenset(
    {
        "deriv_path_cost_early",
        "deriv_path_cost_pre_to_early_delta",
        "deriv_gradient_barrier_early",
        "deriv_gradient_barrier_pre_to_early_delta",
    }
)
DERIV_HIGHER_IS_BETTER = frozenset(
    {
        "deriv_axis_derivative_alignment_early",
        "deriv_axis_derivative_alignment_pre_to_early_delta",
        "deriv_contact_stability_early",
        "deriv_contact_stability_pre_to_early_delta",
        "deriv_laplacian_neck_structure_early",
        "deriv_laplacian_neck_structure_pre_to_early_delta",
    }
)

DEFAULT_EXPERIMENT_ROOT = Path(
    "/scratch/p324228/runtime_data/yeast/experiments/delta_1_27206857"
)
DEFAULT_LABELS_DIR = (
    _REPO_ROOT
    / "figures/derivative_coupling_temporal/labelling/centroid_anchor_labelling"
)
DEFAULT_BUILT_FEATURES_DIR = Path(
    "/scratch/p324228/runtime_data/yeast/thesis_results/experiment_30039765/"
    "inputs/built_features/crop_percentile/unmerged/features"
)
DEFAULT_CROP_RUN_ROOT = Path(
    "/scratch/p324228/runtime_data/yeast/crop_detail_threshold/run_29497240"
)
DEFAULT_CROP_DETAIL = "crop_percentile"
DEFAULT_CELL_REGIONS_CSV = (
    DEFAULT_CROP_RUN_ROOT / DEFAULT_CROP_DETAIL / "features" / "cell_regions_all.csv"
)
DEFAULT_OUT_ROOT = _REPO_ROOT / "figures/mother_assignment_feature_families/generated"

FEATURE_LABELS: dict[str, str] = {
    "candidate_area_birth_norm": "Area at birth (norm)",
    "centroid_proximity_norm": "Centroid proximity (norm)",
    "neck_corridor_ease_max": "Neck corridor ease (max)",
    "neck_corridor_cost_mean": "Neck corridor cost (mean)",
    "neck_corridor_persistent_fraction": "Neck persistent fraction",
    "deform_local_birth": "Local deformation (birth)",
    "deform_local_roughness_birth": "Local roughness (birth)",
    "deriv_laplacian_neck_structure_pre_to_early_delta": "Laplacian neck structure Δ",
    "birth_band_overlap": "Birth band overlap",
    "early_band_overlap_mean": "Early band overlap (mean)",
    "early_boundary_distance_min_norm": "Early boundary distance min (norm)",
    "early_bud_overlap_max": "Early bud overlap (max)",
    "line_of_sight_blocked_fraction": "Line-of-sight blocked fraction",
    "mother_age_norm": "Mother age (norm)",
    "motion_validity": "Motion validity",
    "shape_major_axis_bud_alignment_early_mean": "Major-axis alignment (early mean)",
    "deriv_valid_fraction": "Derivative valid fraction",
}

EE6_FAMILY: dict[str, str] = {
    "candidate_area_birth_norm": "mother plausibility",
    "neck_corridor_ease_max": "image neck",
    "deform_local_birth": "candidate deformation",
    "deriv_laplacian_neck_structure_pre_to_early_delta": "derivative coupling",
    "birth_band_overlap": "contact geometry",
    "deriv_valid_fraction": "derivative coupling",
}


@dataclass(frozen=True)
class FeatureSetSpec:
    raw: str
    normalized: str | None
    slug: str
    title: str
    plot_ncols: int = 1


FEATURE_SET_SPECS: dict[str, FeatureSetSpec] = {
    "ee_teacher_curated6": FeatureSetSpec(
        raw="ee_teacher_curated6",
        normalized=NORMALIZED_FEATURE_SET_EE6,
        slug="ee6",
        title="ee_teacher_curated6",
    ),
    "thesis_final_13": FeatureSetSpec(
        raw="thesis_final_13",
        normalized=NORMALIZED_FEATURE_SET_THESIS13,
        slug="thesis13",
        title="thesis_final_13",
    ),
    "all_features": FeatureSetSpec(
        raw=ALL_FEATURES_RAW,
        normalized=None,
        slug="all_features",
        title="all interpretable features",
        plot_ncols=3,
    ),
}


def _feature_to_family_map() -> dict[str, str]:
    out: dict[str, str] = {}
    for family, cols in FEATURE_FAMILIES.items():
        label = family.replace("_", " ")
        for col in cols:
            out[col] = label
    return out


FEATURE_TO_FAMILY = _feature_to_family_map()


def all_scored_features(df: pd.DataFrame) -> list[str]:
    ordered = unique_preserving_order(c for cols in FEATURE_FAMILIES.values() for c in cols)
    return [c for c in ordered if c in df.columns]


def resolve_features(spec: FeatureSetSpec, df: pd.DataFrame) -> list[str]:
    if spec.raw == ALL_FEATURES_RAW:
        return all_scored_features(df)
    return list(get_feature_set(spec.raw, df.columns))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-set",
        choices=sorted(FEATURE_SET_SPECS),
        default="ee_teacher_curated6",
        help="Feature set to plot (default: ee_teacher_curated6)",
    )
    parser.add_argument(
        "--experiment-root",
        type=Path,
        default=DEFAULT_EXPERIMENT_ROOT,
        help="Experiment root containing eval_movN directories",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=DEFAULT_LABELS_DIR,
        help="Directory with movN_candidates_anchor_labelled.csv files",
    )
    parser.add_argument(
        "--movies",
        nargs="*",
        default=[f"mov{i}" for i in range(1, 7)],
        help="Movies to include (default: mov1..mov6)",
    )
    parser.add_argument(
        "--candidate-filter",
        default="fair_adult_disk_pm1",
        help="Candidate shortlist filter (default: fair_adult_disk_pm1)",
    )
    parser.add_argument(
        "--candidates-csv",
        type=Path,
        default=DEFAULT_BUILT_FEATURES_DIR / "candidates_labelled.csv",
        help="Pooled labelled candidates CSV (default: thesis crop_percentile/unmerged built_features)",
    )
    parser.add_argument(
        "--cell-regions-csv",
        type=Path,
        default=DEFAULT_CELL_REGIONS_CSV,
        help="Cell regions for fair_adult_disk_pm1 geometry (default: crop_run crop_percentile/unmerged/features/)",
    )
    parser.add_argument(
        "--crop-run-root",
        type=Path,
        default=DEFAULT_CROP_RUN_ROOT,
        help="Crop-detail eval root for bud centroids (fair_adult_disk_pm1)",
    )
    parser.add_argument(
        "--crop-detail",
        default=DEFAULT_CROP_DETAIL,
        help="Crop-detail subdirectory under crop-run-root (default: crop_percentile)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: generated/<slug>_boxplots/)",
    )
    return parser.parse_args(argv)


def _default_out_dir(spec: FeatureSetSpec) -> Path:
    return DEFAULT_OUT_ROOT / f"{spec.slug}_boxplots"


def _filter_kwargs_for_candidate_filter(
    candidate_filter: str,
    *,
    cell_regions_csv: Path | None,
    crop_run_root: Path | None,
    crop_detail: str | None,
) -> dict[str, object]:
    from mother_assignment.models.candidate_geometry_filter import requires_geometry_filter

    if not requires_geometry_filter(candidate_filter):
        return {}
    if cell_regions_csv is None or not cell_regions_csv.is_file():
        raise FileNotFoundError(
            f"Filter {candidate_filter!r} requires --cell-regions-csv (missing: {cell_regions_csv})"
        )
    kwargs: dict[str, object] = {"cell_regions_csv": cell_regions_csv}
    if crop_run_root is not None:
        kwargs["crop_run_root"] = crop_run_root
    if crop_detail:
        kwargs["crop_detail"] = crop_detail
    return kwargs


def load_labelled_candidates(
    *,
    experiment_root: Path,
    labels_dir: Path,
    movies: list[str],
    candidate_filter: str,
    spec: FeatureSetSpec,
    candidates_csv: Path | None = None,
    cell_regions_csv: Path | None = None,
    crop_run_root: Path | None = None,
    crop_detail: str | None = None,
) -> pd.DataFrame:
    filter_kwargs = _filter_kwargs_for_candidate_filter(
        candidate_filter,
        cell_regions_csv=cell_regions_csv,
        crop_run_root=crop_run_root,
        crop_detail=crop_detail,
    )

    if candidates_csv is not None and candidates_csv.is_file():
        df = pd.read_csv(candidates_csv, low_memory=False)
        if "movie" not in df.columns:
            raise ValueError(f"{candidates_csv} is missing a movie column.")
        if movies:
            movie_set = {str(m) for m in movies}
            df = df[df["movie"].astype(str).isin(movie_set)].copy()
    else:
        parts: list[pd.DataFrame] = []
        for movie in movies:
            per_movie_csv = (
                experiment_root / f"eval_{movie}" / "lineages" / "interpretable_candidates.csv"
            )
            labels_csv = labels_dir / f"{movie}_candidates_anchor_labelled.csv"
            if not per_movie_csv.is_file():
                raise FileNotFoundError(f"Missing candidates table: {per_movie_csv}")
            if not labels_csv.is_file():
                raise FileNotFoundError(f"Missing anchor labels: {labels_csv}")
            cands = pd.read_csv(per_movie_csv)
            if "movie" not in cands.columns:
                cands["movie"] = movie
            parts.append(merge_anchor_labels(cands, labels_csv))
        df = pd.concat(parts, ignore_index=True)

    if spec.raw == ALL_FEATURES_RAW:
        df = enrich_derivative_coupling_features(df, "derivative_coupling_all")
    else:
        df = enrich_derivative_coupling_features(df, spec.raw, spec.normalized)
    df = events_with_manual_present(
        apply_candidate_filter(df, candidate_filter, **filter_kwargs)
    )
    if df.empty:
        raise ValueError("No labelled candidate rows after filtering.")
    return df


def _boxplot_pair(
    ax: plt.Axes,
    gt_vals: np.ndarray,
    other_vals: np.ndarray,
    *,
    title: str,
    ylabel: str,
) -> None:
    data = [
        gt_vals[np.isfinite(gt_vals)],
        other_vals[np.isfinite(other_vals)],
    ]
    bp = ax.boxplot(
        data,
        tick_labels=["GT mother", "other candidates"],
        patch_artist=True,
        widths=0.55,
        showfliers=True,
        medianprops={"color": "black", "linewidth": 1.2},
    )
    colors = ("#2ca02c", "#9aa0a6")
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax.set_title(title, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)
    ax.tick_params(axis="x", labelsize=8)


def _feature_title(feat: str) -> str:
    if feat in FEATURE_LABELS:
        return FEATURE_LABELS[feat]
    family = FEATURE_TO_FAMILY.get(feat, "")
    if family:
        return f"{family}: {feat}"
    return feat


def render_composite_boxplots(
    df: pd.DataFrame,
    features: list[str],
    *,
    spec: FeatureSetSpec,
    out_path: Path,
) -> None:
    n_feat = len(features)
    ncols = max(1, int(spec.plot_ncols))
    nrows = int(np.ceil(n_feat / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.6 * ncols, 1.35 * nrows),
        sharex=False,
    )
    axes_flat = np.atleast_1d(axes).ravel()

    gt_mask = pd.to_numeric(df["is_manual_mother"], errors="coerce").fillna(0).astype(int) == 1
    gt = df.loc[gt_mask]
    other = df.loc[~gt_mask]

    title_fs = 7 if n_feat > 20 else 9
    for i, feat in enumerate(features):
        gt_vals = pd.to_numeric(gt[feat], errors="coerce").to_numpy(dtype=float)
        other_vals = pd.to_numeric(other[feat], errors="coerce").to_numpy(dtype=float)
        _boxplot_pair(
            axes_flat[i],
            gt_vals,
            other_vals,
            title=_feature_title(feat),
            ylabel="feature value",
        )
        axes_flat[i].title.set_fontsize(title_fs)

    for j in range(n_feat, len(axes_flat)):
        axes_flat[j].set_visible(False)

    n_gt = int(gt_mask.sum())
    n_other = int((~gt_mask).sum())
    n_events = df.groupby(["movie", "event_id"]).ngroups
    fig.suptitle(
        f"{spec.title}: GT mother vs other shortlist candidates "
        f"({n_events} events, {n_gt} GT / {n_other} other rows, {n_feat} features)",
        fontsize=11,
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def write_summary_csv(
    df: pd.DataFrame,
    features: list[str],
    out_path: Path,
) -> None:
    rows: list[dict[str, object]] = []
    gt_mask = pd.to_numeric(df["is_manual_mother"], errors="coerce").fillna(0).astype(int) == 1
    for feat in features:
        for group_name, mask in (
            ("gt_mother", gt_mask),
            ("other_candidates", ~gt_mask),
        ):
            vals = pd.to_numeric(df.loc[mask, feat], errors="coerce").dropna()
            rows.append(
                {
                    "feature": feat,
                    "group": group_name,
                    "n": int(vals.size),
                    "median": float(vals.median()) if vals.size else float("nan"),
                    "mean": float(vals.mean()) if vals.size else float("nan"),
                    "q25": float(vals.quantile(0.25)) if vals.size else float("nan"),
                    "q75": float(vals.quantile(0.75)) if vals.size else float("nan"),
                }
            )
    pd.DataFrame(rows).to_csv(out_path, index=False)


def compute_event_relative_margins(
    df: pd.DataFrame,
    features: list[str],
) -> pd.DataFrame:
    """Per-event GT-vs-competitor margin, normalized by within-event feature range."""
    directions = _expected_directions_for_features(features)
    rows: list[dict[str, object]] = []
    labelled = df[pd.to_numeric(df["event_has_manual"], errors="coerce").fillna(0).astype(int) == 1].copy()

    for (movie, event_id), group in labelled.groupby(["movie", "event_id"], sort=False):
        manual = group[pd.to_numeric(group["is_manual_mother"], errors="coerce").fillna(0).astype(int) == 1]
        other = group[pd.to_numeric(group["is_manual_mother"], errors="coerce").fillna(0).astype(int) == 0]
        if len(manual) != 1 or other.empty:
            continue

        for feat in features:
            if feat not in group.columns:
                continue
            direction = directions.get(feat, "higher")
            gt_raw = float(pd.to_numeric(manual.iloc[0][feat], errors="coerce"))
            other_raw = pd.to_numeric(other[feat], errors="coerce").to_numpy(dtype=float)
            comp_raw = competitor_value(
                gt_raw,
                other_raw,
                direction=direction,
                competitor_mode="max_feature",
            )
            raw_margin = evidence_difference(gt_raw, comp_raw, direction=direction)
            shortlist = np.asarray(
                [v for v in [gt_raw, *other_raw.tolist()] if np.isfinite(v)],
                dtype=float,
            )
            if shortlist.size == 0:
                rel_margin = float("nan")
                event_span = float("nan")
            else:
                event_span = float(np.max(shortlist) - np.min(shortlist))
                if event_span < 1e-12:
                    rel_margin = 0.0 if np.isfinite(raw_margin) and abs(raw_margin) < 1e-12 else float("nan")
                else:
                    rel_margin = float(raw_margin / event_span) if np.isfinite(raw_margin) else float("nan")

            rows.append(
                {
                    "movie": str(movie),
                    "event_id": int(event_id),
                    "feature": feat,
                    "direction": direction,
                    "gt_value": gt_raw,
                    "best_competitor_value": comp_raw,
                    "raw_margin": raw_margin,
                    "event_span": event_span,
                    "relative_margin": rel_margin,
                    "gt_favoured": bool(np.isfinite(raw_margin) and raw_margin > 0),
                }
            )

    return pd.DataFrame(rows)


def write_margin_csv(margins: pd.DataFrame, out_path: Path) -> None:
    margins.to_csv(out_path, index=False)


def write_margin_summary_csv(margins: pd.DataFrame, out_path: Path) -> None:
    if margins.empty:
        pd.DataFrame().to_csv(out_path, index=False)
        return
    rows: list[dict[str, object]] = []
    for feat, grp in margins.groupby("feature", sort=False):
        rel = pd.to_numeric(grp["relative_margin"], errors="coerce").dropna()
        raw = pd.to_numeric(grp["raw_margin"], errors="coerce").dropna()
        favoured = grp["gt_favoured"].astype(bool)
        rows.append(
            {
                "feature": feat,
                "n_events": int(len(grp)),
                "median_relative_margin": float(rel.median()) if rel.size else float("nan"),
                "mean_relative_margin": float(rel.mean()) if rel.size else float("nan"),
                "q25_relative_margin": float(rel.quantile(0.25)) if rel.size else float("nan"),
                "q75_relative_margin": float(rel.quantile(0.75)) if rel.size else float("nan"),
                "median_raw_margin": float(raw.median()) if raw.size else float("nan"),
                "frac_gt_favoured": float(favoured.mean()) if favoured.size else float("nan"),
            }
        )
    pd.DataFrame(rows).to_csv(out_path, index=False)


def render_margin_barplots(
    margins: pd.DataFrame,
    features: list[str],
    *,
    spec: FeatureSetSpec,
    out_path: Path,
) -> None:
    """One panel per feature: sorted per-event relative margins (GT vs best competitor)."""
    n_feat = len(features)
    ncols = max(1, int(spec.plot_ncols))
    nrows = int(np.ceil(n_feat / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.6 * ncols, 1.35 * nrows),
        sharex=False,
    )
    axes_flat = np.atleast_1d(axes).ravel()

    title_fs = 7 if n_feat > 20 else 9
    for i, feat in enumerate(features):
        ax = axes_flat[i]
        sub = margins.loc[margins["feature"] == feat].copy()
        rel = pd.to_numeric(sub["relative_margin"], errors="coerce").dropna().to_numpy(dtype=float)
        if rel.size == 0:
            ax.set_title(_feature_title(feat), fontsize=title_fs)
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue

        order = np.argsort(rel)
        rel_sorted = rel[order]
        colors = ["#2ca02c" if v > 0 else "#9aa0a6" if np.isclose(v, 0.0) else "#d62728" for v in rel_sorted]
        ax.bar(np.arange(rel_sorted.size), rel_sorted, color=colors, width=1.0, linewidth=0)
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.7)
        frac_pos = float(np.mean(rel > 0))
        med = float(np.median(rel))
        ax.set_title(_feature_title(feat), fontsize=title_fs)
        ax.set_ylabel("event rel. margin", fontsize=7)
        ax.set_xlabel("events (sorted)", fontsize=7)
        ax.grid(True, axis="y", alpha=0.25)
        ax.tick_params(axis="both", labelsize=6)
        ax.text(
            0.98,
            0.95,
            f"median={med:+.2f}\nGT wins {100*frac_pos:.0f}%",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=6,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
        )

    for j in range(n_feat, len(axes_flat)):
        axes_flat[j].set_visible(False)

    n_events = int(margins[["movie", "event_id"]].drop_duplicates().shape[0]) if not margins.empty else 0
    fig.suptitle(
        f"{spec.title}: per-event relative margin (GT vs best competitor / event range)\n"
        f"({n_events} events, green = GT favoured)",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _expected_directions_for_features(features: list[str]) -> dict[str, str]:
    directions = dict(EXPECTED_DIRECTIONS)
    for feat in DERIV_LOWER_IS_BETTER:
        directions[feat] = "lower"
    for feat in DERIV_HIGHER_IS_BETTER:
        directions[feat] = "higher"
    directions["deriv_valid_fraction"] = "higher"
    return {f: directions.get(f, "higher") for f in features}


def _higher_is_better_for_ranking(feature: str, directions: dict[str, str]) -> bool:
    if feature in DERIV_LOWER_IS_BETTER:
        return False
    if feature in DERIV_HIGHER_IS_BETTER:
        return True
    return directions.get(feature, "higher") != "lower"


def standalone_top1(df: pd.DataFrame, feature: str, *, directions: dict[str, str]) -> tuple[float, int, int]:
    """Return (accuracy, n_correct, n_events) for untrained single-feature ranking."""
    labelled = df[pd.to_numeric(df["event_has_manual"], errors="coerce").fillna(0).astype(int) == 1].copy()
    if labelled.empty or feature not in labelled.columns:
        return float("nan"), 0, 0
    hib = _higher_is_better_for_ranking(feature, directions)
    ranked = labelled.sort_values(["movie", "event_id", feature], ascending=[True, True, not hib])
    ranked["pred_rank"] = ranked.groupby(["movie", "event_id"]).cumcount() + 1
    top1 = ranked[ranked["pred_rank"] == 1]
    n_events = int(top1.groupby(["movie", "event_id"]).ngroups)
    n_correct = int(pd.to_numeric(top1["is_manual_mother"], errors="coerce").fillna(0).astype(int).sum())
    acc = float(n_correct / n_events) if n_events else float("nan")
    return acc, n_correct, n_events


def _observed_median_direction(
    gt_median: float,
    other_median: float,
    *,
    tol: float = 1e-9,
) -> str:
    if not np.isfinite(gt_median) or not np.isfinite(other_median):
        return "unknown"
    diff = gt_median - other_median
    if abs(diff) <= tol:
        return "equal"
    return "higher" if diff > 0 else "lower"


def _direction_agrees(expected: str, observed: str) -> str:
    if expected in {"learned_or_contextual", "abs_higher"}:
        if observed == "equal":
            return "unclear"
        return "yes" if observed in {"higher", "lower"} else "no"
    if observed == "equal":
        return "unclear"
    return "yes" if expected == observed else "no"


def compute_ee6_standalone_table(df: pd.DataFrame) -> pd.DataFrame:
    features = list(EE_TEACHER_CURATED_6)
    directions = _expected_directions_for_features(features)
    rows: list[dict[str, object]] = []
    for feat in features:
        acc, n_correct, n_events = standalone_top1(df, feat, directions=directions)
        rank_dir = "higher" if _higher_is_better_for_ranking(feat, directions) else "lower"
        rows.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "family": EE6_FAMILY.get(feat, ""),
                "ranking_direction": rank_dir,
                "standalone_top1": acc,
                "n_correct": n_correct,
                "n_events": n_events,
            }
        )
    return pd.DataFrame(rows)


def compute_ee6_direction_table(df: pd.DataFrame) -> pd.DataFrame:
    features = list(EE_TEACHER_CURATED_6)
    directions = _expected_directions_for_features(features)
    gt_mask = pd.to_numeric(df["is_manual_mother"], errors="coerce").fillna(0).astype(int) == 1
    gt = df.loc[gt_mask]
    other = df.loc[~gt_mask]
    rows: list[dict[str, object]] = []
    for feat in features:
        expected = directions.get(feat, "higher")
        gt_med = float(pd.to_numeric(gt[feat], errors="coerce").median())
        other_med = float(pd.to_numeric(other[feat], errors="coerce").median())
        observed = _observed_median_direction(gt_med, other_med)
        paired = paired_manual_vs_competitor(
            df,
            feat,
            competitor_mode="max_feature",
            transform="auto",
            expected_directions=directions,
        )
        rows.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "family": EE6_FAMILY.get(feat, ""),
                "expected_direction": expected,
                "observed_median_direction": observed,
                "median_gt": gt_med,
                "median_other": other_med,
                "gt_beats_max_competitor_fraction": paired.get("manual_favoured_fraction", float("nan")),
                "median_evidence_diff": paired.get("median_evidence_diff_manual_minus_competitor", float("nan")),
                "direction_agrees": _direction_agrees(expected, observed),
                "ranking_direction": "higher"
                if _higher_is_better_for_ranking(feat, directions)
                else "lower",
            }
        )
    return pd.DataFrame(rows)


def _tex_escape_feature(name: str) -> str:
    return r"\texttt{" + name.replace("_", r"\_") + "}"


def write_ee6_latex_tables(
    standalone: pd.DataFrame,
    directions: pd.DataFrame,
    out_path: Path,
    *,
    n_events: int,
) -> None:
    lines = [
        "% Auto-generated ee_teacher_curated6 summary tables.",
        f"% Evaluated on {n_events} labelled events (top-4 shortlist, mov1--mov6).",
        "",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Independent top-1 accuracy of \texttt{ee\_teacher\_curated6} features on labelled events.}",
        r"\label{tab:ee6-standalone-top1}",
        r"\small",
        r"\begin{tabular}{@{}llcc@{}}",
        r"\toprule",
        r"Feature & Family & Top-1 & Correct / events \\",
        r"\midrule",
    ]
    for row in standalone.itertuples():
        acc_pct = 100.0 * float(row.standalone_top1)
        lines.append(
            f"{_tex_escape_feature(row.feature)} & {row.family} & "
            f"{acc_pct:.1f}\\% & {int(row.n_correct)}/{int(row.n_events)} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Expected biological direction vs.\ observed pooled median direction for \texttt{ee\_teacher\_curated6}. "
            r"Observed direction compares GT-mother vs.\ other-candidate medians; "
            r"GT-beats-max is the per-event fraction where the manual mother beats the strongest same-feature competitor.}",
            r"\label{tab:ee6-direction-validation}",
            r"\small",
            r"\begin{tabular}{@{}llllcc@{}}",
            r"\toprule",
            r"Feature & Expected & Observed (median) & Agrees? & GT beats max & Median $\Delta$ \\",
            r"\midrule",
        ]
    )
    for row in directions.itertuples():
        gt_frac = float(row.gt_beats_max_competitor_fraction)
        med_delta = float(row.median_evidence_diff)
        lines.append(
            f"{_tex_escape_feature(row.feature)} & {row.expected_direction} & "
            f"{row.observed_median_direction} & {row.direction_agrees} & "
            f"{100.0 * gt_frac:.1f}\\% & {med_delta:+.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_ee6_analysis_tables(df: pd.DataFrame, out_dir: Path) -> None:
    n_events = int(df.groupby(["movie", "event_id"]).ngroups)
    standalone = compute_ee6_standalone_table(df)
    directions = compute_ee6_direction_table(df)
    standalone_path = out_dir / "ee6_standalone_top1.csv"
    directions_path = out_dir / "ee6_direction_validation.csv"
    tex_path = out_dir / "ee6_tables.tex"
    standalone.to_csv(standalone_path, index=False)
    directions.to_csv(directions_path, index=False)
    write_ee6_latex_tables(standalone, directions, tex_path, n_events=n_events)
    print(f"Wrote {standalone_path}")
    print(f"Wrote {directions_path}")
    print(f"Wrote {tex_path}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    spec = FEATURE_SET_SPECS[args.feature_set]
    out_dir = Path(args.out) if args.out is not None else _default_out_dir(spec)

    candidates_csv = args.candidates_csv if args.candidates_csv.is_file() else None
    df_raw = load_labelled_candidates(
        experiment_root=args.experiment_root,
        labels_dir=args.labels_dir,
        movies=list(args.movies),
        candidate_filter=args.candidate_filter,
        spec=spec,
        candidates_csv=candidates_csv,
        cell_regions_csv=args.cell_regions_csv,
        crop_run_root=args.crop_run_root,
        crop_detail=args.crop_detail,
    )
    n_events = int(df_raw.groupby(["movie", "event_id"]).ngroups)
    print(
        f"Loaded {len(df_raw)} candidate rows across {n_events} labelled events "
        f"(filter={args.candidate_filter})"
    )
    features = resolve_features(spec, df_raw)
    margins = compute_event_relative_margins(df_raw, features)

    png_path = out_dir / f"{spec.slug}_gt_vs_other_boxplots.png"
    margin_png_path = out_dir / f"{spec.slug}_gt_vs_other_margins.png"
    csv_path = out_dir / f"{spec.slug}_gt_vs_other_summary.csv"
    margin_csv_path = out_dir / f"{spec.slug}_event_relative_margins.csv"
    margin_summary_csv_path = out_dir / f"{spec.slug}_event_relative_margin_summary.csv"
    render_composite_boxplots(df_raw, features, spec=spec, out_path=png_path)
    render_margin_barplots(margins, features, spec=spec, out_path=margin_png_path)
    write_summary_csv(df_raw, features, csv_path)
    write_margin_csv(margins, margin_csv_path)
    write_margin_summary_csv(margins, margin_summary_csv_path)
    if spec.slug == "ee6":
        write_ee6_analysis_tables(df_raw, out_dir)
    print(f"Wrote {png_path}")
    print(f"Wrote {margin_png_path}")
    print(f"Wrote {margin_csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
