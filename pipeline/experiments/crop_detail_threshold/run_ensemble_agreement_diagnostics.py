"""
Ensemble / agreement diagnostics for pairwise_logreg vs ExtraTrees predictions.

Tests whether model intersections, consensus gates, and margin-aware tie-breaking
improve accuracy or confidence calibration.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from pipeline.lineages.mother_assignment.models.data import events_with_manual_present
from pipeline.experiments.crop_detail_threshold.model_diagnostics import format_markdown_table

logger = logging.getLogger(__name__)

DEFAULT_PAIRWISE_PRED = (
    "/scratch/p324228/runtime_data/yeast/crop_detail_threshold/"
    "nonlinear_lomo_thesis13_29730969/"
    "baseline_pairwise_logreg_thesis_final_13_normalized/lomo_predictions.csv"
)
DEFAULT_ET_PRED = (
    "/scratch/p324228/runtime_data/yeast/crop_detail_threshold/"
    "nonlinear_lomo_thesis13_29730969/extra_trees/lomo_predictions.csv"
)

THESIS13_EXPECTED: dict[str, float] = {
    "n_events": 298,
    "pairwise_only_top1": 0.779,
    "extra_trees_only_top1": 0.842,
    "consensus_only_coverage": 0.876,
    "consensus_only_top1": 0.866,
    "high_confidence_consensus_coverage": 0.151,
    "high_confidence_consensus_top1": 0.978,
    "margin_tiebreak_top1": 0.812,
    "consensus_else_extra_trees_top1": 0.842,
    "oracle_top1": 0.862,
    "agreement_events": 261,
    "disagreement_events": 37,
    "disagreement_extra_trees_acc": 0.676,
    "disagreement_pairwise_acc": 0.162,
    "both_high_margin_events": 45,
    "both_high_margin_acc": 0.978,
}
THESIS13_TOLERANCE = 0.005

SCORE_ALIASES = ("model_score", "score", "top1_score")
RANK_ALIASES = ("pred_rank", "rank")

# Policy definitions (intended semantics):
# 1. pairwise_only — full coverage; always pairwise top-1.
# 2. extra_trees_only — full coverage; always ExtraTrees top-1.
# 3. consensus_only — predict only when top-1 candidates agree; else review.
# 4. high_confidence_consensus — agree AND both margins >= model-specific Q75.
# 5. consensus_else_extra_trees — agree → shared top-1; disagree → ExtraTrees
#    (top-1 accuracy equals extra_trees_only).
# 6. margin_tiebreak — agree → consensus; disagree → higher margin *percentile*.
# 7. conservative_margin_tiebreak — disagree rescue via Q75 vs Q50; else ExtraTrees.
# 8. review_disagreements — same predictions as consensus_only; disagreements flagged review.
POLICIES = [
    "pairwise_only",
    "extra_trees_only",
    "consensus_only",
    "high_confidence_consensus",
    "consensus_else_extra_trees",
    "margin_tiebreak",
    "conservative_margin_tiebreak",
    "review_disagreements",
]

FULL_COVERAGE_POLICIES = frozenset(
    {
        "pairwise_only",
        "extra_trees_only",
        "consensus_else_extra_trees",
        "margin_tiebreak",
        "conservative_margin_tiebreak",
    }
)
PARTIAL_COVERAGE_POLICIES = frozenset(
    {"consensus_only", "high_confidence_consensus", "review_disagreements"}
)


@dataclass
class EnsembleAnalysisResult:
    events: pd.DataFrame
    policy_outputs: dict[str, pd.DataFrame]
    policy_summary: pd.DataFrame
    per_movie: pd.DataFrame
    margin_diag: pd.DataFrame
    oracle: dict[str, float]
    thresholds: dict[str, dict[str, float]]


def _first_col(columns: set[str], aliases: tuple[str, ...]) -> str | None:
    for name in aliases:
        if name in columns:
            return name
    return None


def normalize_predictions(
    df: pd.DataFrame,
    *,
    score_col: str | None = None,
    rank_col: str | None = None,
) -> pd.DataFrame:
    """Normalize prediction columns to model_score / pred_rank."""
    out = df.copy()
    score_col = score_col or _first_col(set(out.columns), SCORE_ALIASES)
    rank_col = rank_col or _first_col(set(out.columns), RANK_ALIASES)
    if score_col is None or rank_col is None:
        raise ValueError(f"Could not infer score/rank columns from {list(out.columns)}")
    out["model_score"] = pd.to_numeric(out[score_col], errors="coerce")
    out["pred_rank"] = pd.to_numeric(out[rank_col], errors="coerce").astype(int)
    out["movie"] = out["movie"].astype(str)
    out["event_id"] = pd.to_numeric(out["event_id"], errors="coerce").astype(int)
    out["candidate_cell_id"] = pd.to_numeric(out["candidate_cell_id"], errors="coerce").astype(int)
    required = {"movie", "event_id", "candidate_cell_id", "is_manual_mother", "event_has_manual"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"Predictions missing columns: {sorted(missing)}")
    return out


def _event_top1_block(pred: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """One row per labelled event with top-1/top-2 scores and correctness."""
    labelled = events_with_manual_present(pred)
    rows: list[dict[str, object]] = []
    for (movie, event_id), grp in labelled.groupby(["movie", "event_id"], sort=False):
        # pred_rank=1 is best; break ties by higher score then stable cell id.
        ranked = grp.sort_values(
            ["pred_rank", "model_score", "candidate_cell_id"],
            ascending=[True, False, True],
        )
        if ranked.empty:
            continue
        top1 = ranked.iloc[0]
        score2 = float(ranked.iloc[1]["model_score"]) if len(ranked) > 1 else float("nan")
        manual = ranked.loc[ranked["is_manual_mother"] == 1]
        if manual.empty:
            continue
        manual_id = int(manual.iloc[0]["candidate_cell_id"])
        rows.append(
            {
                "movie": str(movie),
                "event_id": int(event_id),
                f"{prefix}_top1_cell_id": int(top1["candidate_cell_id"]),
                f"{prefix}_top1_score": float(top1["model_score"]),
                f"{prefix}_top2_score": score2,
                f"{prefix}_margin": float(top1["model_score"]) - score2 if np.isfinite(score2) else float("nan"),
                f"{prefix}_top1_correct": int(top1["is_manual_mother"] == 1),
                "manual_mother_cell_id": manual_id,
            }
        )
    return pd.DataFrame(rows)


def build_event_comparison(
    pairwise_pred: pd.DataFrame,
    extra_trees_pred: pd.DataFrame,
) -> pd.DataFrame:
    """Merge pairwise and ExtraTrees into one labelled event table."""
    pw = normalize_predictions(pairwise_pred)
    et = normalize_predictions(extra_trees_pred)
    pw_ev = _event_top1_block(pw, "pairwise")
    et_ev = _event_top1_block(et, "extra_trees")

    pw_keys = set(zip(pw_ev["movie"], pw_ev["event_id"]))
    et_keys = set(zip(et_ev["movie"], et_ev["event_id"]))
    only_pw = pw_keys - et_keys
    only_et = et_keys - pw_keys
    if only_pw or only_et:
        logger.warning(
            "Dropping %d pairwise-only and %d ExtraTrees-only events from inner merge",
            len(only_pw),
            len(only_et),
        )

    events = pw_ev.merge(et_ev, on=["movie", "event_id", "manual_mother_cell_id"], how="inner")
    events["models_agree"] = events["pairwise_top1_cell_id"] == events["extra_trees_top1_cell_id"]
    both_ok = (events["pairwise_top1_correct"] == 1) & (events["extra_trees_top1_correct"] == 1)
    et_only = (events["pairwise_top1_correct"] == 0) & (events["extra_trees_top1_correct"] == 1)
    pw_only = (events["pairwise_top1_correct"] == 1) & (events["extra_trees_top1_correct"] == 0)
    neither = (events["pairwise_top1_correct"] == 0) & (events["extra_trees_top1_correct"] == 0)
    events["outcome_class"] = np.select(
        [both_ok, et_only, pw_only, neither],
        ["both_correct", "extra_trees_only", "pairwise_only", "both_wrong"],
        default="unknown",
    )
    return events.sort_values(["movie", "event_id"]).reset_index(drop=True)


def compute_margin_thresholds(events: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Adaptive Q25/Q50/Q75 thresholds per model (separate scales)."""
    out: dict[str, dict[str, float]] = {}
    for prefix in ("pairwise", "extra_trees"):
        margins = events[f"{prefix}_margin"].dropna()
        if margins.empty:
            out[prefix] = {"q25": 0.0, "q50": 0.0, "q75": 0.0, "high": 2.0, "medium": 1.0, "low": 0.5}
            continue
        out[prefix] = {
            "q25": float(margins.quantile(0.25)),
            "q50": float(margins.quantile(0.50)),
            "q75": float(margins.quantile(0.75)),
            "high": float(margins.quantile(0.75)),
            "medium": float(margins.quantile(0.50)),
            "low": float(margins.quantile(0.25)),
        }
    return out


def add_margin_percentiles(events: pd.DataFrame) -> pd.DataFrame:
    out = events.copy()
    for prefix in ("pairwise", "extra_trees"):
        col = f"{prefix}_margin"
        out[f"{prefix}_margin_pctile"] = out[col].rank(pct=True, method="average")
    return out


def _predicted_cell_id(
    row: pd.Series,
    policy: str,
    thr: dict[str, dict[str, float]],
) -> tuple[int | None, str]:
    """Return (predicted_cell_id or None, decision_tier)."""
    pw_id = int(row["pairwise_top1_cell_id"])
    et_id = int(row["extra_trees_top1_cell_id"])
    agree = bool(row["models_agree"])
    pw_m = float(row["pairwise_margin"])
    et_m = float(row["extra_trees_margin"])
    pw_hi = thr["pairwise"]["high"]
    et_hi = thr["extra_trees"]["high"]
    pw_pct = float(row.get("pairwise_margin_pctile", 0.5))
    et_pct = float(row.get("extra_trees_margin_pctile", 0.5))

    if policy == "pairwise_only":
        return pw_id, "pairwise_only"
    if policy == "extra_trees_only":
        return et_id, "extra_trees_only"
    if policy == "consensus_only":
        return (pw_id, "consensus") if agree else (None, "review_no_consensus")
    if policy == "high_confidence_consensus":
        if agree and pw_m >= pw_hi and et_m >= et_hi:
            return pw_id, "consensus_high"
        return None, "review_not_high_conf_consensus"
    if policy == "consensus_else_extra_trees":
        return (pw_id, "consensus") if agree else (et_id, "extra_trees_disagreement")
    if policy == "margin_tiebreak":
        if agree:
            return pw_id, "consensus"
        # Calibrated margin percentiles, not raw scores. Tie → ExtraTrees (deterministic).
        return (et_id, "extra_trees_margin") if et_pct > pw_pct else (
            (pw_id, "pairwise_margin") if pw_pct > et_pct else (et_id, "extra_trees_margin_tie")
        )
    if policy == "conservative_margin_tiebreak":
        if agree:
            return pw_id, "consensus"
        if et_m >= et_hi and pw_m <= thr["pairwise"]["medium"]:
            return et_id, "extra_trees_rescue"
        if pw_m >= pw_hi and et_m <= thr["extra_trees"]["medium"]:
            return pw_id, "pairwise_rescue"
        return et_id, "extra_trees_default"
    if policy == "review_disagreements":
        return (pw_id, "consensus") if agree else (None, "review_disagreement")
    raise KeyError(f"Unknown policy: {policy}")


def _is_correct(row: pd.Series, predicted_id: int | None) -> float:
    if predicted_id is None:
        return np.nan
    return float(int(predicted_id) == int(row["manual_mother_cell_id"]))


def evaluate_policy(events: pd.DataFrame, policy: str, thr: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Per-event policy outcomes."""
    rows: list[dict[str, object]] = []
    for _, row in events.iterrows():
        pred_id, tier = _predicted_cell_id(row, policy, thr)
        correct = _is_correct(row, pred_id)
        rows.append(
            {
                "movie": row["movie"],
                "event_id": int(row["event_id"]),
                "policy": policy,
                "predicted_mother_cell_id": pred_id,
                "decision_tier": tier,
                "is_predicted": pred_id is not None,
                "is_review": pred_id is None,
                "is_correct": correct,
                "models_agree": bool(row["models_agree"]),
                "outcome_class": row["outcome_class"],
            }
        )
    return pd.DataFrame(rows)


def summarize_policy(outcomes: pd.DataFrame, *, events_total: int) -> dict[str, Any]:
    predicted = outcomes.loc[outcomes["is_predicted"]].copy()
    n_pred = int(len(predicted))
    n_review = int(outcomes["is_review"].sum())
    n_correct = int(predicted["is_correct"].sum()) if n_pred else 0
    return {
        "policy": str(outcomes["policy"].iloc[0]),
        "n_events_total": int(events_total),
        "n_predicted": n_pred,
        "coverage": float(n_pred / events_total) if events_total else float("nan"),
        "n_review": n_review,
        "n_correct": n_correct,
        "top1_accuracy_on_predicted": float(predicted["is_correct"].mean()) if n_pred else float("nan"),
        "top1_accuracy_full": float(predicted["is_correct"].mean()) if n_pred else float("nan"),
    }


def per_movie_policy_summary(outcomes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (movie, policy), grp in outcomes.groupby(["movie", "policy"], sort=False):
        pred = grp.loc[grp["is_predicted"]]
        rows.append(
            {
                "movie": str(movie),
                "policy": str(policy),
                "n_events": int(len(grp)),
                "n_predicted": int(len(pred)),
                "coverage": float(len(pred) / len(grp)) if len(grp) else float("nan"),
                "top1_accuracy_on_predicted": float(pred["is_correct"].mean()) if len(pred) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def margin_diagnostics(events: pd.DataFrame, thr: dict[str, dict[str, float]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def _acc(mask: pd.Series, col: str) -> float:
        sub = events.loc[mask]
        return float(sub[col].mean()) if len(sub) else float("nan")

    agree = events["models_agree"]
    disagree = ~agree
    both_hi = (events["pairwise_margin"] >= thr["pairwise"]["high"]) & (
        events["extra_trees_margin"] >= thr["extra_trees"]["high"]
    )
    both_lo = (events["pairwise_margin"] <= thr["pairwise"]["low"]) & (
        events["extra_trees_margin"] <= thr["extra_trees"]["low"]
    )
    et_pct_wins = events["extra_trees_margin_pctile"] > events["pairwise_margin_pctile"]
    pw_pct_wins = events["pairwise_margin_pctile"] > events["extra_trees_margin_pctile"]

    slices = [
        ("agreement_events", agree, "pairwise_top1_correct"),
        ("agreement_events_extra_trees", agree, "extra_trees_top1_correct"),
        ("disagreement_extra_trees_correct", disagree, "extra_trees_top1_correct"),
        ("disagreement_pairwise_correct", disagree, "pairwise_top1_correct"),
        ("both_margins_high_pairwise", both_hi, "pairwise_top1_correct"),
        ("both_margins_high_extra_trees", both_hi, "extra_trees_top1_correct"),
        ("both_margins_low_pairwise", both_lo, "pairwise_top1_correct"),
        ("both_margins_low_extra_trees", both_lo, "extra_trees_top1_correct"),
        ("et_margin_pctile_higher_et", et_pct_wins, "extra_trees_top1_correct"),
        ("pw_margin_pctile_higher_pw", pw_pct_wins, "pairwise_top1_correct"),
    ]
    for name, mask, col in slices:
        rows.append({"slice": name, "n_events": int(mask.sum()), "accuracy": _acc(mask, col)})
    return pd.DataFrame(rows)


def oracle_accuracy(events: pd.DataFrame) -> dict[str, float]:
    counts = events["outcome_class"].value_counts()
    oracle_correct = int(
        counts.get("both_correct", 0) + counts.get("extra_trees_only", 0) + counts.get("pairwise_only", 0)
    )
    n = len(events)
    return {
        "n_events": int(n),
        "oracle_correct": oracle_correct,
        "oracle_top1_accuracy": float(oracle_correct / n) if n else float("nan"),
        "pairwise_top1_accuracy": float(events["pairwise_top1_correct"].mean()) if n else float("nan"),
        "extra_trees_top1_accuracy": float(events["extra_trees_top1_correct"].mean()) if n else float("nan"),
    }


def validate_ensemble_outputs(
    events: pd.DataFrame,
    policy_outputs: dict[str, pd.DataFrame],
    policy_summary: pd.DataFrame,
    *,
    thresholds: dict[str, dict[str, float]],
    strict: bool = True,
) -> list[str]:
    """Return validation warnings; raise AssertionError when strict and checks fail."""
    issues: list[str] = []
    n = len(events)

    def fail(msg: str) -> None:
        issues.append(msg)
        if strict:
            raise AssertionError(msg)

    if events.duplicated(subset=["movie", "event_id"]).any():
        fail("Duplicate (movie, event_id) rows in event comparison table")

    vc = events["outcome_class"].value_counts()
    if int(vc.sum()) != n:
        fail(f"Outcome classes do not sum to n_events ({vc.sum()} != {n})")

    n_agree = int(events["models_agree"].sum())
    if n_agree + int((~events["models_agree"]).sum()) != n:
        fail("Agreement + disagreement does not equal n_events")

    agree_mask = events["models_agree"]
    if not (events.loc[agree_mask, "pairwise_top1_cell_id"] == events.loc[agree_mask, "extra_trees_top1_cell_id"]).all():
        fail("Agreement events have mismatched top-1 cell ids")
    disagree_mask = ~events["models_agree"]
    if not disagree_mask.empty:
        if not (events.loc[disagree_mask, "pairwise_top1_cell_id"] != events.loc[disagree_mask, "extra_trees_top1_cell_id"]).all():
            fail("Disagreement events have identical top-1 cell ids")

    summary = policy_summary.set_index("policy")
    et_acc = float(summary.loc["extra_trees_only", "top1_accuracy_on_predicted"])
    ce_acc = float(summary.loc["consensus_else_extra_trees", "top1_accuracy_on_predicted"])
    if not np.isclose(et_acc, ce_acc, atol=1e-9):
        fail(f"consensus_else_extra_trees ({ce_acc}) != extra_trees_only ({et_acc})")

    cons_pred = int(summary.loc["consensus_only", "n_predicted"])
    if cons_pred != n_agree:
        fail(f"consensus_only n_predicted ({cons_pred}) != agreement events ({n_agree})")

    rev_pred = int(summary.loc["review_disagreements", "n_predicted"])
    rev_rev = int(summary.loc["review_disagreements", "n_review"])
    if rev_pred != n_agree:
        fail(f"review_disagreements n_predicted ({rev_pred}) != agreement events ({n_agree})")
    if rev_rev != int(disagree_mask.sum()):
        fail(f"review_disagreements n_review ({rev_rev}) != disagreement events")

    hi_out = policy_outputs["high_confidence_consensus"]
    hi_pred = hi_out.loc[hi_out["is_predicted"]]
    if not hi_pred.empty:
        merged = hi_pred.merge(
            events,
            on=["movie", "event_id"],
            how="left",
            suffixes=("_out", ""),
        )
        bad = merged[
            ~(merged["models_agree"])
            | (merged["pairwise_margin"] < thresholds["pairwise"]["high"])
            | (merged["extra_trees_margin"] < thresholds["extra_trees"]["high"])
        ]
        if not bad.empty:
            fail(f"high_confidence_consensus has {len(bad)} events violating AND thresholds")

    oracle = oracle_accuracy(events)
    expected_oracle = int(((events["pairwise_top1_correct"] == 1) | (events["extra_trees_top1_correct"] == 1)).sum())
    if int(oracle["oracle_correct"]) != expected_oracle:
        fail("Oracle correct count inconsistent with outcome classes")

    for policy, out in policy_outputs.items():
        row = summary.loc[policy]
        n_pred = int(row["n_predicted"])
        n_correct = int(row["n_correct"])
        cov = float(row["coverage"])
        acc = float(row["top1_accuracy_on_predicted"])
        if n_correct > n_pred:
            fail(f"{policy}: n_correct > n_predicted")
        if not (0.0 <= cov <= 1.0 or np.isnan(cov)):
            fail(f"{policy}: coverage out of range")
        if n_pred and not (0.0 <= acc <= 1.0):
            fail(f"{policy}: accuracy out of range")
        if policy in FULL_COVERAGE_POLICIES:
            if n_pred != n:
                fail(f"{policy}: expected full coverage ({n_pred} != {n})")
            if int(row["n_review"]) != 0:
                fail(f"{policy}: expected zero review events")
        if policy in PARTIAL_COVERAGE_POLICIES:
            if n_pred + int(row["n_review"]) != n:
                fail(f"{policy}: n_predicted + n_review != n_events")

    if thresholds["pairwise"]["high"] == thresholds["extra_trees"]["high"] and (
        events["pairwise_margin"].median() < 1.0 and events["extra_trees_margin"].median() < 1.0
    ):
        # Only warn when scales clearly differ but thresholds accidentally equal
        if not np.isclose(events["pairwise_margin"].median(), events["extra_trees_margin"].median(), rtol=0.1):
            issues.append("Warning: pairwise and ExtraTrees Q75 thresholds are equal despite different scales")

    return issues


def build_synthetic_predictions() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Six-event deterministic toy dataset for smoke/unit tests."""
    pw_rows: list[dict[str, object]] = []
    et_rows: list[dict[str, object]] = []

    def add(model_rows: list, event_id: int, cands: list[tuple[int, float, int, int]]) -> None:
        for cell_id, score, rank, is_manual in cands:
            model_rows.append(
                {
                    "movie": "mov1",
                    "event_id": event_id,
                    "candidate_cell_id": cell_id,
                    "score": score,
                    "rank": rank,
                    "is_manual_mother": is_manual,
                    "event_has_manual": 1,
                }
            )

    # 1: both correct, agree, high margins
    add(pw_rows, 1, [(10, 5.0, 1, 1), (20, 2.0, 2, 0)])
    add(et_rows, 1, [(10, 0.90, 1, 1), (20, 0.30, 2, 0)])
    # 2: both wrong, agree, high margins
    add(pw_rows, 2, [(20, 4.0, 1, 0), (10, 3.0, 2, 1)])
    add(et_rows, 2, [(20, 0.85, 1, 0), (10, 0.80, 2, 1)])
    # 3: ET only, disagree
    add(pw_rows, 3, [(20, 4.0, 1, 0), (10, 1.0, 2, 1)])
    add(et_rows, 3, [(10, 0.95, 1, 1), (20, 0.20, 2, 0)])
    # 4: pairwise only, disagree
    add(pw_rows, 4, [(10, 5.0, 1, 1), (20, 1.0, 2, 0)])
    add(et_rows, 4, [(20, 0.80, 1, 0), (10, 0.75, 2, 1)])
    # 5: both wrong, disagree, low margins (manual present as rank 3)
    add(pw_rows, 5, [(30, 1.10, 1, 0), (40, 1.00, 2, 0), (10, 0.50, 3, 1)])
    add(et_rows, 5, [(40, 0.55, 1, 0), (30, 0.54, 2, 0), (10, 0.50, 3, 1)])
    # 6: both correct, agree, low margins
    add(pw_rows, 6, [(10, 1.05, 1, 1), (20, 1.00, 2, 0)])
    add(et_rows, 6, [(10, 0.56, 1, 1), (20, 0.55, 2, 0)])

    return pd.DataFrame(pw_rows), pd.DataFrame(et_rows)


def run_ensemble_analysis(
    pairwise_pred: pd.DataFrame,
    extra_trees_pred: pd.DataFrame,
    *,
    validate: bool = True,
) -> EnsembleAnalysisResult:
    events = build_event_comparison(pairwise_pred, extra_trees_pred)
    thr = compute_margin_thresholds(events)
    events = add_margin_percentiles(events)

    policy_outputs: dict[str, pd.DataFrame] = {}
    summary_rows: list[dict[str, Any]] = []
    per_movie_frames: list[pd.DataFrame] = []
    for policy in POLICIES:
        outcomes = evaluate_policy(events, policy, thr)
        outcomes["policy"] = policy
        policy_outputs[policy] = outcomes
        summary_rows.append(summarize_policy(outcomes, events_total=len(events)))
        per_movie_frames.append(per_movie_policy_summary(outcomes))

    policy_summary = pd.DataFrame(summary_rows)
    per_movie = pd.concat(per_movie_frames, ignore_index=True)
    margin_diag = margin_diagnostics(events, thr)
    oracle = oracle_accuracy(events)

    if validate:
        validate_ensemble_outputs(
            events,
            policy_outputs,
            policy_summary,
            thresholds=thr,
            strict=True,
        )

    return EnsembleAnalysisResult(
        events=events,
        policy_outputs=policy_outputs,
        policy_summary=policy_summary,
        per_movie=per_movie,
        margin_diag=margin_diag,
        oracle=oracle,
        thresholds=thr,
    )


def build_logic_audit(
    events: pd.DataFrame,
    policy_summary: pd.DataFrame,
    margin_diag: pd.DataFrame,
    oracle: dict[str, float],
) -> str:
    summary = policy_summary.set_index("policy")
    full = summary.loc[summary["coverage"] >= 0.999].sort_values("top1_accuracy_on_predicted", ascending=False)
    partial = summary.loc[summary["coverage"] < 0.999].sort_values("top1_accuracy_on_predicted", ascending=False)
    hi_cov = summary.loc[
        (summary["coverage"] >= 0.10) & (summary.index != "pairwise_only")
    ].sort_values("top1_accuracy_on_predicted", ascending=False)

    best_full = str(full.index[0]) if not full.empty else "n/a"
    best_partial = str(partial.index[0]) if not partial.empty else "n/a"
    best_hi = str(hi_cov.index[0]) if not hi_cov.empty else "high_confidence_consensus"

    et_acc = float(summary.loc["extra_trees_only", "top1_accuracy_on_predicted"])
    mt_acc = float(summary.loc["margin_tiebreak", "top1_accuracy_on_predicted"])
    cons_acc = float(summary.loc["consensus_only", "top1_accuracy_on_predicted"])
    pw_acc = float(summary.loc["pairwise_only", "top1_accuracy_on_predicted"])
    hi_acc = float(summary.loc["high_confidence_consensus", "top1_accuracy_on_predicted"])
    ce_acc = float(summary.loc["consensus_else_extra_trees", "top1_accuracy_on_predicted"])
    oracle_acc = float(oracle["oracle_top1_accuracy"])
    gap = oracle_acc - et_acc

    consensus_beats_both = cons_acc > max(pw_acc, et_acc)
    margin_beats_et = mt_acc > et_acc + 1e-9
    ce_equals_et = np.isclose(ce_acc, et_acc, atol=1e-9)

    lines = [
        "## Logic audit",
        "",
        f"1. **Best full-coverage policy**: `{best_full}` ({float(full.iloc[0]['top1_accuracy_on_predicted']):.4f})",
        f"2. **Best partial-coverage policy by accuracy**: `{best_partial}` ({float(partial.iloc[0]['top1_accuracy_on_predicted']):.4f})",
        f"3. **Best high-confidence policy (≥10% coverage)**: `{best_hi}`",
        f"4. **Consensus improves precision over both models**: {'yes' if consensus_beats_both else 'no'} "
        f"(consensus={cons_acc:.4f}, pairwise={pw_acc:.4f}, ExtraTrees={et_acc:.4f})",
        f"5. **Margin tie-break beats ExtraTrees full coverage**: {'yes' if margin_beats_et else 'no'} "
        f"(margin_tiebreak={mt_acc:.4f}, ExtraTrees={et_acc:.4f})",
        f"6. **consensus_else_extra_trees equals ExtraTrees**: {'yes' if ce_equals_et else 'no'}",
        f"7. **Oracle upper bound**: {oracle_acc:.4f}; gap to ExtraTrees: {gap * 100:.1f} pp",
        "",
        "### Recommendation",
        f"- Production full-coverage model: **{best_full}**",
        f"- High-confidence auto-assignment: **high_confidence_consensus** ({hi_acc:.4f} at "
        f"{float(summary.loc['high_confidence_consensus', 'coverage']):.1%} coverage)",
        "- Manual-review queue: **disagreements** and **low-margin** events "
        f"({int((~events['models_agree']).sum())} disagreement events in this run)",
    ]
    if oracle_acc >= 0.85 and et_acc >= 0.83:
        lines.extend(
            [
                "",
                "For thesis13-scale data this supports:",
                "- ExtraTrees as best full-coverage model",
                "- high_confidence_consensus as auto-assignment gate",
                "- disagreements and low-margin events as review queue",
                f"- Oracle ceiling only +{gap * 100:.1f} pp over ExtraTrees",
            ]
        )
    return "\n".join(lines)


def validate_expected_thesis13(
    result: EnsembleAnalysisResult,
    *,
    tolerance: float = THESIS13_TOLERANCE,
) -> tuple[bool, pd.DataFrame]:
    summary = result.policy_summary.set_index("policy")
    margin = result.margin_diag.set_index("slice")
    actual = {
        "n_events": float(len(result.events)),
        "pairwise_only_top1": float(summary.loc["pairwise_only", "top1_accuracy_on_predicted"]),
        "extra_trees_only_top1": float(summary.loc["extra_trees_only", "top1_accuracy_on_predicted"]),
        "consensus_only_coverage": float(summary.loc["consensus_only", "coverage"]),
        "consensus_only_top1": float(summary.loc["consensus_only", "top1_accuracy_on_predicted"]),
        "high_confidence_consensus_coverage": float(summary.loc["high_confidence_consensus", "coverage"]),
        "high_confidence_consensus_top1": float(summary.loc["high_confidence_consensus", "top1_accuracy_on_predicted"]),
        "margin_tiebreak_top1": float(summary.loc["margin_tiebreak", "top1_accuracy_on_predicted"]),
        "consensus_else_extra_trees_top1": float(summary.loc["consensus_else_extra_trees", "top1_accuracy_on_predicted"]),
        "oracle_top1": float(result.oracle["oracle_top1_accuracy"]),
        "agreement_events": float(margin.loc["agreement_events", "n_events"]),
        "disagreement_events": float(margin.loc["disagreement_extra_trees_correct", "n_events"]),
        "disagreement_extra_trees_acc": float(margin.loc["disagreement_extra_trees_correct", "accuracy"]),
        "disagreement_pairwise_acc": float(margin.loc["disagreement_pairwise_correct", "accuracy"]),
        "both_high_margin_events": float(margin.loc["both_margins_high_pairwise", "n_events"]),
        "both_high_margin_acc": float(margin.loc["both_margins_high_pairwise", "accuracy"]),
    }
    rows = []
    ok = True
    for key, expected in THESIS13_EXPECTED.items():
        got = actual[key]
        diff = got - expected
        passed = abs(diff) <= tolerance
        ok = ok and passed
        rows.append(
            {
                "metric": key,
                "expected": expected,
                "actual": got,
                "diff": diff,
                "tolerance": tolerance,
                "passed": passed,
            }
        )
    return ok, pd.DataFrame(rows)


def count_false_attractors(track_csv: Path | None) -> int:
    if track_csv is None or not track_csv.exists():
        return -1
    df = pd.read_csv(track_csv)
    col = "track_error_type" if "track_error_type" in df.columns else "combined_track_class"
    if col not in df.columns:
        return -1
    return int(df[col].astype(str).str.contains("false_attractor", case=False, na=False).sum())


def build_markdown_report(
    result: EnsembleAnalysisResult,
    *,
    best_full: str,
    best_conf: str,
) -> str:
    events = result.events
    policy_summary = result.policy_summary
    per_movie = result.per_movie
    margin_diag = result.margin_diag
    oracle = result.oracle

    outcome_counts = events["outcome_class"].value_counts().to_dict()
    lines = [
        "# Ensemble / agreement diagnostics",
        "",
        "## Outcome counts (pairwise vs ExtraTrees)",
        "",
        "| outcome | n |",
        "| --- | --- |",
    ]
    for k, v in sorted(outcome_counts.items()):
        lines.append(f"| {k} | {v} |")

    lines.extend(["", "## Policy summary", "", format_markdown_table(policy_summary)])
    lines.extend(["", "## Per-movie policy (top policies)", ""])
    if not per_movie.empty:
        top = per_movie.loc[per_movie["policy"].isin([best_full, best_conf, "high_confidence_consensus"])]
        lines.append(format_markdown_table(top))
    lines.extend(["", "## Margin diagnostics", "", format_markdown_table(margin_diag)])
    lines.extend(
        [
            "",
            "## Oracle and model baselines",
            "",
            f"- Oracle top-1 upper bound: **{oracle['oracle_top1_accuracy']:.4f}** ({oracle['oracle_correct']}/{oracle['n_events']})",
            f"- Pairwise only: **{oracle['pairwise_top1_accuracy']:.4f}**",
            f"- ExtraTrees only: **{oracle['extra_trees_top1_accuracy']:.4f}**",
            "",
            build_logic_audit(events, policy_summary, margin_diag, oracle),
        ]
    )
    return "\n".join(lines)


def resolve_predictions_from_bundle_root(
    bundle_root: Path,
    *,
    model_type: str,
    scheme: str = "pooled",
) -> Path | None:
    canonical = bundle_root / "_canonical"
    if not canonical.is_dir():
        return None
    for d in sorted(canonical.iterdir()):
        if not d.is_dir():
            continue
        manifest_path = d / "bundle_manifest.json"
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("model_type") != model_type:
            continue
        if scheme and manifest.get("training_scheme") != scheme:
            continue
        pred = d / "validation_predictions.csv"
        if pred.exists():
            return pred
    return None


def write_ensemble_outputs(result: EnsembleAnalysisResult, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    events = result.events
    thr = result.thresholds
    policy_summary = result.policy_summary

    paths = {
        "ensemble_event_comparison": out_dir / "ensemble_event_comparison.csv",
        "ensemble_policy_summary": out_dir / "ensemble_policy_summary.csv",
        "ensemble_policy_per_movie": out_dir / "ensemble_policy_per_movie.csv",
        "ensemble_margin_diagnostics": out_dir / "ensemble_margin_diagnostics.csv",
        "ensemble_disagreement_cases": out_dir / "ensemble_disagreement_cases.csv",
        "pairwise_only_wins": out_dir / "pairwise_only_wins.csv",
        "extra_trees_only_wins": out_dir / "extra_trees_only_wins.csv",
        "high_confidence_consensus_events": out_dir / "high_confidence_consensus_events.csv",
        "oracle_summary": out_dir / "oracle_summary.json",
        "ensemble_report": out_dir / "ENSEMBLE_REPORT.md",
    }

    events.to_csv(paths["ensemble_event_comparison"], index=False)
    policy_summary.to_csv(paths["ensemble_policy_summary"], index=False)
    result.per_movie.to_csv(paths["ensemble_policy_per_movie"], index=False)
    result.margin_diag.to_csv(paths["ensemble_margin_diagnostics"], index=False)
    events.loc[~events["models_agree"]].to_csv(paths["ensemble_disagreement_cases"], index=False)
    events.loc[events["outcome_class"] == "pairwise_only"].to_csv(paths["pairwise_only_wins"], index=False)
    events.loc[events["outcome_class"] == "extra_trees_only"].to_csv(paths["extra_trees_only_wins"], index=False)
    hi_mask = (
        events["models_agree"]
        & (events["pairwise_margin"] >= thr["pairwise"]["high"])
        & (events["extra_trees_margin"] >= thr["extra_trees"]["high"])
    )
    events.loc[hi_mask].to_csv(paths["high_confidence_consensus_events"], index=False)
    paths["oracle_summary"].write_text(json.dumps(result.oracle, indent=2), encoding="utf-8")
    return paths


def run_ensemble_diagnostics(
    *,
    pairwise_predictions: Path,
    extra_trees_predictions: Path,
    out_dir: Path,
    pairwise_track_reliability: Path | None = None,
    extra_trees_track_reliability: Path | None = None,
    validate_expected: bool = False,
) -> tuple[EnsembleAnalysisResult, dict[str, Path]]:
    pw_pred = pd.read_csv(pairwise_predictions)
    et_pred = pd.read_csv(extra_trees_predictions)
    result = run_ensemble_analysis(pw_pred, et_pred, validate=True)

    result.policy_summary["n_false_attractors_pairwise_tracks"] = count_false_attractors(pairwise_track_reliability)
    result.policy_summary["n_false_attractors_extra_trees_tracks"] = count_false_attractors(extra_trees_track_reliability)

    paths = write_ensemble_outputs(result, out_dir)

    full_cov = result.policy_summary.loc[result.policy_summary["coverage"] >= 0.999].sort_values(
        "top1_accuracy_on_predicted", ascending=False
    )
    hi_policies = result.policy_summary.loc[
        result.policy_summary["policy"].isin(["high_confidence_consensus", "consensus_only"])
    ].sort_values("top1_accuracy_on_predicted", ascending=False)
    best_full = str(full_cov.iloc[0]["policy"]) if not full_cov.empty else "extra_trees_only"
    best_conf = str(hi_policies.iloc[0]["policy"]) if not hi_policies.empty else "high_confidence_consensus"

    report = build_markdown_report(result, best_full=best_full, best_conf=best_conf)
    paths["ensemble_report"].write_text(report, encoding="utf-8")
    print(report)

    if validate_expected:
        ok, table = validate_expected_thesis13(result)
        print("\n## Thesis13 validation\n")
        print(format_markdown_table(table))
        if ok:
            print("\nTHESIS13 VALIDATION PASSED")
        else:
            print("\nTHESIS13 VALIDATION FAILED")
            sys.exit(1)

    return result, paths


def run_smoke_test() -> int:
    pw, et = build_synthetic_predictions()
    result = run_ensemble_analysis(pw, et, validate=True)
    print("SMOKE TEST PASSED\n")
    view = result.policy_summary[
        ["policy", "n_predicted", "coverage", "top1_accuracy_on_predicted"]
    ].copy()
    print(format_markdown_table(view))
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairwise-predictions", type=Path, default=None)
    p.add_argument("--extra-trees-predictions", type=Path, default=None)
    p.add_argument("--bundle-root", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--pairwise-track-reliability", type=Path, default=None)
    p.add_argument("--extra-trees-track-reliability", type=Path, default=None)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--validate-expected-thesis13", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.smoke_test:
        return run_smoke_test()

    if args.out is None:
        raise SystemExit("--out is required unless --smoke-test is set")

    pw_path = args.pairwise_predictions
    et_path = args.extra_trees_predictions
    if args.bundle_root is not None:
        root = Path(args.bundle_root)
        pw_path = pw_path or resolve_predictions_from_bundle_root(root, model_type="pairwise_logreg")
        et_path = et_path or resolve_predictions_from_bundle_root(root, model_type="extra_trees")
    if pw_path is None:
        pw_path = Path(DEFAULT_PAIRWISE_PRED.replace("$USER", "p324228"))
    if et_path is None:
        et_path = Path(DEFAULT_ET_PRED.replace("$USER", "p324228"))

    run_ensemble_diagnostics(
        pairwise_predictions=pw_path,
        extra_trees_predictions=et_path,
        out_dir=args.out,
        pairwise_track_reliability=args.pairwise_track_reliability,
        extra_trees_track_reliability=args.extra_trees_track_reliability,
        validate_expected=args.validate_expected_thesis13,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
