"""Per-feature and ranker margin statistics (label-free and labelled validation)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from mother_assignment.experiments.feature_validity import EXPECTED_DIRECTIONS
from mother_assignment.features.derivative_coupling_constants import DERIV_COUPLING_FEATURE_COLUMNS
from mother_assignment.models import feature_normalization as fn
from mother_assignment.models.evaluate import score_and_rank
from mother_assignment.experiments.label_free_ranking.rankers import build_label_free_ranker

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
        "deriv_laplacian_neck_structure_early",
        "deriv_laplacian_neck_structure_pre_to_early_delta",
        "deriv_contact_stability_early",
        "deriv_contact_stability_pre_to_early_delta",
        "deriv_valid_fraction",
    }
)

EXCLUDED_FEATURES = frozenset(
    {
        "motion_boundary_normal_x",
        "motion_boundary_normal_y",
    }
)

EXCLUDED_PREFIXES = (
    "anchor_",
    "manual_",
)


def register_deriv_normalization() -> None:
    deriv_cols = list(DERIV_COUPLING_FEATURE_COLUMNS)
    fn.SIGNED_OR_DELTA_FEATURES = list(fn.SIGNED_OR_DELTA_FEATURES) + [
        c
        for c in deriv_cols
        if c
        not in {
            "deriv_valid_fraction",
            "deriv_contact_stability_early",
            "deriv_contact_stability_pre_to_early_delta",
        }
    ]
    fn.PASS_THROUGH_01 = list(fn.PASS_THROUGH_01) + [
        c
        for c in deriv_cols
        if c
        in {
            "deriv_valid_fraction",
            "deriv_contact_stability_early",
            "deriv_contact_stability_pre_to_early_delta",
        }
    ]
    for feat in DERIV_LOWER_IS_BETTER:
        EXPECTED_DIRECTIONS[feat] = "lower"
    for feat in DERIV_HIGHER_IS_BETTER:
        EXPECTED_DIRECTIONS[feat] = "higher"
    EXPECTED_DIRECTIONS["deriv_valid_fraction"] = "higher"


def higher_is_better(feature: str) -> bool:
    if feature in DERIV_LOWER_IS_BETTER:
        return False
    if feature in DERIV_HIGHER_IS_BETTER:
        return True
    return EXPECTED_DIRECTIONS.get(feature, "higher") != "lower"


def candidate_feature_pool(columns: Sequence[str], sample_df: pd.DataFrame | None = None) -> list[str]:
    """Numeric interpretable columns available for selection."""
    skip = {
        "movie",
        "event_id",
        "candidate_cell_id",
        "is_manual_mother",
        "event_has_manual",
        "manual_mother_cell_id",
        "t_birth",
        "frame",
        "cell_id",
        "track_id",
        "anchor_label_source",
        "annotation_status",
    }
    out: list[str] = []
    for col in columns:
        if col in skip or col in EXCLUDED_FEATURES:
            continue
        if any(col.startswith(p) for p in EXCLUDED_PREFIXES):
            continue
        if col.startswith("Unnamed"):
            continue
        if sample_df is not None and col in sample_df.columns:
            vals = pd.to_numeric(sample_df[col], errors="coerce")
            if vals.isna().all():
                continue
        out.append(col)
    return sorted(out)


def _single_feature_event_margins(
    df: pd.DataFrame,
    feature: str,
) -> pd.DataFrame:
    if feature not in df.columns:
        return pd.DataFrame()
    hib = higher_is_better(feature)
    rows: list[dict[str, object]] = []
    for (movie, event_id), grp in df.groupby(["movie", "event_id"], sort=False):
        vals = pd.to_numeric(grp[feature], errors="coerce")
        if vals.isna().all():
            continue
        ranked = grp.assign(_v=vals).sort_values("_v", ascending=not hib, na_position="last")
        if ranked.empty:
            continue
        top1_val = float(ranked.iloc[0]["_v"])
        top2_val = float(ranked.iloc[1]["_v"]) if len(ranked) > 1 else float("nan")
        span = float(vals.max() - vals.min())
        if hib:
            raw_margin = top1_val - top2_val if np.isfinite(top2_val) else float("nan")
        else:
            raw_margin = top2_val - top1_val if np.isfinite(top2_val) else float("nan")
        rel_margin = raw_margin / span if np.isfinite(raw_margin) and span > 1e-9 else float("nan")
        strict = bool(np.isfinite(raw_margin) and raw_margin > 1e-9)
        rows.append(
            {
                "movie": str(movie),
                "event_id": int(event_id),
                "feature": feature,
                "raw_margin_top1_top2": raw_margin,
                "relative_margin_top1_top2": rel_margin,
                "strict_positive_margin": int(strict),
                "event_span": span,
                "n_candidates": int(len(grp)),
            }
        )
    return pd.DataFrame(rows)


def standalone_top1_accuracy(df: pd.DataFrame, feature: str) -> tuple[float, int, int]:
    """Labelled validation: single-feature top-1 accuracy."""
    labelled = df[pd.to_numeric(df["event_has_manual"], errors="coerce").fillna(0).astype(int) == 1].copy()
    if labelled.empty or feature not in labelled.columns:
        return float("nan"), 0, 0
    hib = higher_is_better(feature)
    ranked = labelled.sort_values(["movie", "event_id", feature], ascending=[True, True, not hib])
    ranked["pred_rank"] = ranked.groupby(["movie", "event_id"]).cumcount() + 1
    top1 = ranked[ranked["pred_rank"] == 1]
    n_events = int(top1.groupby(["movie", "event_id"]).ngroups)
    n_correct = int(pd.to_numeric(top1["is_manual_mother"], errors="coerce").fillna(0).astype(int).sum())
    acc = float(n_correct / n_events) if n_events else float("nan")
    return acc, n_correct, n_events


def gt_favoured_fraction(df: pd.DataFrame, feature: str) -> float:
    """Fraction of labelled events where GT beats best same-feature competitor."""
    labelled = df[pd.to_numeric(df["event_has_manual"], errors="coerce").fillna(0).astype(int) == 1].copy()
    if labelled.empty or feature not in labelled.columns:
        return float("nan")
    hib = higher_is_better(feature)
    wins = 0
    total = 0
    for (_, _), grp in labelled.groupby(["movie", "event_id"], sort=False):
        gt = grp[pd.to_numeric(grp["is_manual_mother"], errors="coerce").fillna(0).astype(int) == 1]
        if gt.empty:
            continue
        gt_val = float(gt.iloc[0][feature])
        others = grp[pd.to_numeric(grp["is_manual_mother"], errors="coerce").fillna(0).astype(int) == 0]
        if others.empty:
            continue
        comp = float(others[feature].max() if hib else others[feature].min())
        favoured = gt_val >= comp if hib else gt_val <= comp
        wins += int(favoured)
        total += 1
    return float(wins / total) if total else float("nan")


def per_feature_margin_summary(
    df: pd.DataFrame,
    features: Sequence[str],
) -> pd.DataFrame:
    """Label-free margin stats + labelled validation columns per feature."""
    rows: list[dict[str, object]] = []
    for feat in features:
        ev = _single_feature_event_margins(df, feat)
        strict = ev[ev["strict_positive_margin"] == 1] if not ev.empty else ev
        acc, n_correct, n_events = standalone_top1_accuracy(df, feat)
        rows.append(
            {
                "feature": feat,
                "median_raw_margin": float(ev["raw_margin_top1_top2"].median()) if not ev.empty else float("nan"),
                "mean_raw_margin": float(ev["raw_margin_top1_top2"].mean()) if not ev.empty else float("nan"),
                "median_raw_margin_strict": float(strict["raw_margin_top1_top2"].median())
                if not strict.empty
                else float("nan"),
                "median_relative_margin": float(ev["relative_margin_top1_top2"].median())
                if not ev.empty
                else float("nan"),
                "frac_events_strict_margin": float(strict.shape[0] / len(ev)) if len(ev) else float("nan"),
                "frac_events_positive_margin": float((ev["raw_margin_top1_top2"] > 0).mean())
                if not ev.empty
                else float("nan"),
                "n_events": int(ev[["movie", "event_id"]].drop_duplicates().shape[0]) if not ev.empty else 0,
                "standalone_top1_accuracy": acc,
                "standalone_n_correct": n_correct,
                "standalone_n_labelled_events": n_events,
                "frac_gt_favoured": gt_favoured_fraction(df, feat),
            }
        )
    return pd.DataFrame(rows)


def add_event_margins_label_free(scored: pd.DataFrame) -> pd.DataFrame:
    if scored.empty:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    for (movie, event_id), grp in scored.groupby(["movie", "event_id"], sort=False):
        ranked = grp.sort_values("pred_rank")
        if ranked.empty:
            continue
        top1 = ranked.iloc[0]
        top2 = ranked.iloc[1] if len(ranked) > 1 else None
        score2 = float(top2["model_score"]) if top2 is not None else float("nan")
        rows.append(
            {
                "movie": str(movie),
                "event_id": int(event_id),
                "top1_candidate_cell_id": int(top1["candidate_cell_id"]),
                "top1_score": float(top1["model_score"]),
                "top2_score": score2,
                "margin_top1_top2": float(top1["model_score"]) - score2 if np.isfinite(score2) else float("nan"),
                "n_candidates": int(len(grp)),
            }
        )
    return pd.DataFrame(rows)


def ee_teacher_median_margin(df: pd.DataFrame, features: Sequence[str]) -> float:
    """Label-free EE teacher decisiveness: median top1-top2 margin across events."""
    feats = [f for f in features if f in df.columns]
    if not feats:
        return float("nan")
    ranker = build_label_free_ranker("untrained_equal_energy")
    pred = score_and_rank(df, ranker, feats)
    events = add_event_margins_label_free(pred)
    if events.empty:
        return float("nan")
    return float(events["margin_top1_top2"].median())


def ee_teacher_top1_accuracy(df: pd.DataFrame, features: Sequence[str]) -> float:
    """Labelled validation: EE teacher top-1 on manual events."""
    feats = [f for f in features if f in df.columns]
    if not feats:
        return float("nan")
    ranker = build_label_free_ranker("untrained_equal_energy")
    pred = score_and_rank(df, ranker, feats)
    labelled = pred[pd.to_numeric(pred["event_has_manual"], errors="coerce").fillna(0).astype(int) == 1]
    top1 = labelled[labelled["pred_rank"] == 1]
    if top1.empty:
        return float("nan")
    return float(pd.to_numeric(top1["is_manual_mother"], errors="coerce").fillna(0).astype(int).mean())
