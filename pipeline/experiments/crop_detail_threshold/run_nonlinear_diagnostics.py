#!/usr/bin/env python3
"""
Diagnostics for ExtraTrees vs pairwise_logreg on thesis_final_13 (normalized LOMO).

Produces per-movie comparison, combined confidence / false-attractor analysis,
feature importance, permutation importance, and event-level error disagreement.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.inspection import permutation_importance

from pipeline.experiments.crop_detail_threshold.feature_normalization import (
    NORMALIZED_FEATURE_SET_THESIS13,
    event_balanced_weights,
    prepare_xy,
    resolve_normalized_allowlist,
)
from pipeline.experiments.crop_detail_threshold.run_nonlinear_lomo import (
    build_normalized_classifier_pipeline,
)
from pipeline.lineages.mother_assignment.models.data import events_with_manual_present
from pipeline.lineages.mother_assignment.models.evaluate import margin_calibration_table
from pipeline.paths import expand_path

logger = logging.getLogger(__name__)

DEFAULT_EXPERIMENT_DIR = (
    "/scratch/$USER/runtime_data/yeast/crop_detail_threshold/nonlinear_lomo_thesis13_29730969"
)
DEFAULT_CELL_REGIONS = "/scratch/$USER/runtime_data/yeast/experiments/delta_1_27206857"


def _import_confidence_helpers():
    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts.analyze_combined_track_confidence import (
        build_combined_event_table,
        build_track_table,
        classify_event_label_free,
        classify_label_free_track,
        compute_track_prediction_stats,
        load_track_span_summary,
        plot_combined_classification,
    )
    from scripts.analyze_ranker_score_vs_track_reliability import (
        _labelled_mask,
        add_event_margins,
    )

    return {
        "add_event_margins": add_event_margins,
        "_labelled_mask": _labelled_mask,
        "compute_track_prediction_stats": compute_track_prediction_stats,
        "load_track_span_summary": load_track_span_summary,
        "build_track_table": build_track_table,
        "build_combined_event_table": build_combined_event_table,
        "classify_event_label_free": classify_event_label_free,
        "classify_label_free_track": classify_label_free_track,
        "plot_combined_classification": plot_combined_classification,
    }


def load_predictions(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing predictions: {path}")
    return pd.read_csv(path)


def per_movie_comparison(
    extra_trees_summary: pd.DataFrame,
    pairwise_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Build side-by-side per-movie LOMO metrics."""
    et = extra_trees_summary.loc[extra_trees_summary["test_movie"] != "ALL"].copy()
    pw = pairwise_summary.loc[pairwise_summary["test_movie"] != "ALL"].copy()
    merged = et.merge(
        pw,
        on="test_movie",
        how="outer",
        suffixes=("_extra_trees", "_pairwise"),
    )
    rows = []
    for _, row in merged.iterrows():
        movie = row["test_movie"]
        et_top1 = float(row["top1_accuracy_extra_trees"])
        pw_top1 = float(row["top1_accuracy_pairwise"])
        rows.append(
            {
                "test_movie": movie,
                "n_events": int(row.get("n_events_extra_trees", row.get("n_events_pairwise", 0))),
                "extra_trees_top1": et_top1,
                "pairwise_top1": pw_top1,
                "delta_top1_et_minus_pw": et_top1 - pw_top1,
                "extra_trees_top2": float(row["top2_accuracy_extra_trees"]),
                "pairwise_top2": float(row["top2_accuracy_pairwise"]),
                "delta_top2_et_minus_pw": float(row["top2_accuracy_extra_trees"])
                - float(row["top2_accuracy_pairwise"]),
            }
        )
    out = pd.DataFrame(rows).sort_values("test_movie")
    overall = {
        "test_movie": "ALL",
        "n_events": int(
            extra_trees_summary.loc[extra_trees_summary["test_movie"] == "ALL", "n_events"].iloc[0]
        ),
        "extra_trees_top1": float(
            extra_trees_summary.loc[extra_trees_summary["test_movie"] == "ALL", "top1_accuracy"].iloc[0]
        ),
        "pairwise_top1": float(
            pairwise_summary.loc[pairwise_summary["test_movie"] == "ALL", "top1_accuracy"].iloc[0]
        ),
        "delta_top1_et_minus_pw": float(
            extra_trees_summary.loc[extra_trees_summary["test_movie"] == "ALL", "top1_accuracy"].iloc[0]
        )
        - float(
            pairwise_summary.loc[pairwise_summary["test_movie"] == "ALL", "top1_accuracy"].iloc[0]
        ),
        "extra_trees_top2": float(
            extra_trees_summary.loc[extra_trees_summary["test_movie"] == "ALL", "top2_accuracy"].iloc[0]
        ),
        "pairwise_top2": float(
            pairwise_summary.loc[pairwise_summary["test_movie"] == "ALL", "top2_accuracy"].iloc[0]
        ),
        "delta_top2_et_minus_pw": float(
            extra_trees_summary.loc[extra_trees_summary["test_movie"] == "ALL", "top2_accuracy"].iloc[0]
        )
        - float(
            pairwise_summary.loc[pairwise_summary["test_movie"] == "ALL", "top2_accuracy"].iloc[0]
        ),
    }
    return pd.concat([out, pd.DataFrame([overall])], ignore_index=True)


def event_outcome_table(pred: pd.DataFrame) -> pd.DataFrame:
    """One row per labelled event with top-1 outcome and margin."""
    labelled = pred.loc[pred["event_has_manual"] == 1].copy()
    rows: list[dict[str, Any]] = []
    for (movie, event_id), grp in labelled.groupby(["movie", "event_id"], sort=False):
        ranked = grp.sort_values("pred_rank")
        top1 = ranked.iloc[0]
        top2_score = float(ranked.iloc[1]["model_score"]) if len(ranked) > 1 else float("nan")
        manual = grp.loc[grp["is_manual_mother"] == 1]
        manual_row = manual.iloc[0] if not manual.empty else None
        rows.append(
            {
                "movie": movie,
                "event_id": int(event_id),
                "test_movie": top1.get("test_movie", ""),
                "top1_candidate_cell_id": int(top1["candidate_cell_id"]),
                "top1_score": float(top1["model_score"]),
                "top2_score": top2_score,
                "margin_top1_top2": float(top1["model_score"]) - top2_score
                if np.isfinite(top2_score)
                else float("nan"),
                "top1_correct": int(top1["is_manual_mother"] == 1),
                "manual_mother_cell_id": int(manual_row["candidate_cell_id"])
                if manual_row is not None
                else -1,
                "manual_rank": int(manual_row["pred_rank"]) if manual_row is not None else -1,
                "manual_score": float(manual_row["model_score"]) if manual_row is not None else float("nan"),
                "n_candidates": int(len(grp)),
            }
        )
    return pd.DataFrame(rows)


def compare_event_errors(
    et_events: pd.DataFrame,
    pw_events: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare event-level correctness between ExtraTrees and pairwise."""
    merged = et_events.merge(
        pw_events,
        on=["movie", "event_id"],
        suffixes=("_et", "_pw"),
    )
    merged["outcome"] = "both_correct"
    merged.loc[
        (merged["top1_correct_et"] == 1) & (merged["top1_correct_pw"] == 0),
        "outcome",
    ] = "extra_trees_only"
    merged.loc[
        (merged["top1_correct_et"] == 0) & (merged["top1_correct_pw"] == 1),
        "outcome",
    ] = "pairwise_only"
    merged.loc[
        (merged["top1_correct_et"] == 0) & (merged["top1_correct_pw"] == 0),
        "outcome",
    ] = "both_wrong"

    counts = merged["outcome"].value_counts().to_dict()
    summary = {
        "n_events": int(len(merged)),
        "counts": counts,
        "extra_trees_only": int(counts.get("extra_trees_only", 0)),
        "pairwise_only": int(counts.get("pairwise_only", 0)),
        "both_wrong": int(counts.get("both_wrong", 0)),
        "both_correct": int(counts.get("both_correct", 0)),
        "net_events_gained_by_extra_trees": int(counts.get("extra_trees_only", 0))
        - int(counts.get("pairwise_only", 0)),
    }
    return merged.sort_values(["movie", "event_id"]), summary


def adaptive_confidence_thresholds(events: pd.DataFrame) -> dict[str, float]:
    """
    Choose label-free margin thresholds matched to each model's score scale.

    Pairwise logistic scores use large decision-function margins (often >2).
    Tree classifiers output probabilities in ~[0, 1], so fixed thresholds of 2.0
    would never flag high-confidence events.
    """
    margins = events["margin_top1_top2"].dropna()
    if margins.empty:
        return {
            "high_margin_threshold": 2.0,
            "low_margin_threshold": 1.5,
            "min_high_margin_fraction": 0.75,
            "event_auto_margin": 2.0,
        }
    if float(margins.median()) < 1.0:
        return {
            "high_margin_threshold": float(margins.quantile(0.75)),
            "low_margin_threshold": float(margins.quantile(0.25)),
            "min_high_margin_fraction": 0.75,
            "event_auto_margin": float(margins.quantile(0.75)),
        }
    return {
        "high_margin_threshold": 2.0,
        "low_margin_threshold": 1.5,
        "min_high_margin_fraction": 0.75,
        "event_auto_margin": 2.0,
    }


def run_confidence_analysis(
    pred: pd.DataFrame,
    out_dir: Path,
    *,
    model_name: str,
    cell_regions: Path,
    frame_interval_min: float,
    min_repeated_assignments: int,
    high_margin_threshold: float | None = None,
    low_margin_threshold: float | None = None,
    min_high_margin_fraction: float = 0.75,
    event_auto_margin: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Label-free combined confidence analysis for one model's LOMO predictions."""
    helpers = _import_confidence_helpers()
    out_dir.mkdir(parents=True, exist_ok=True)

    from types import SimpleNamespace

    labelled = pred.loc[helpers["_labelled_mask"](pred)].copy()
    events = helpers["add_event_margins"](labelled)

    adaptive = adaptive_confidence_thresholds(events)
    high_margin_threshold = (
        adaptive["high_margin_threshold"]
        if high_margin_threshold is None
        else high_margin_threshold
    )
    low_margin_threshold = (
        adaptive["low_margin_threshold"] if low_margin_threshold is None else low_margin_threshold
    )
    event_auto_margin = (
        adaptive["event_auto_margin"] if event_auto_margin is None else event_auto_margin
    )

    pred_stats = helpers["compute_track_prediction_stats"](
        events,
        high_margin=high_margin_threshold,
    )
    span_summary = helpers["load_track_span_summary"](
        cell_regions,
        frame_interval_min=frame_interval_min,
    )

    args = SimpleNamespace(
        classification_mode="label_free",
        min_repeated_assignments=min_repeated_assignments,
        high_margin_threshold=high_margin_threshold,
        low_margin_threshold=low_margin_threshold,
        min_high_margin_fraction=min_high_margin_fraction,
    )
    tracks = helpers["build_track_table"](pred_stats, span_summary, None, args)
    combined_events = helpers["build_combined_event_table"](events, tracks, None)

    class_map = tracks.set_index(["movie", "candidate_cell_id"])["track_class"]
    combined_events["top1_track_class"] = combined_events.apply(
        lambda r: class_map.get((r["movie"], r["top1_candidate_cell_id"]), "rare_or_insufficient_data"),
        axis=1,
    )
    combined_events["event_decision"] = combined_events.apply(
        lambda r: helpers["classify_event_label_free"](
            r,
            event_margin=event_auto_margin,
            track_class=str(r["top1_track_class"]),
        ),
        axis=1,
    )

    combined_events.to_csv(out_dir / "combined_event_track_table.csv", index=False)
    tracks.to_csv(out_dir / "combined_track_classification.csv", index=False)
    helpers["plot_combined_classification"](tracks, out_dir, label_free=True)

    class_counts = tracks["track_class"].value_counts().to_dict()
    auto = combined_events.loc[combined_events["event_decision"] == "auto_assign"]
    stats = {
        "model": model_name,
        "high_margin_threshold": high_margin_threshold,
        "low_margin_threshold": low_margin_threshold,
        "event_auto_margin": event_auto_margin,
        "margin_scale": "probability" if adaptive["high_margin_threshold"] < 1.0 else "decision_function",
        "n_tracks_high_confidence_repeated_mother": int(
            class_counts.get("high_confidence_repeated_mother", 0)
        ),
        "n_tracks_false_attractor": int(class_counts.get("false_attractor", 0)),
        "n_tracks_mixed_or_ambiguous": int(class_counts.get("mixed_or_ambiguous", 0)),
        "n_tracks_rare_or_insufficient_data": int(class_counts.get("rare_or_insufficient_data", 0)),
        "n_auto_assign_events": int(len(auto)),
        "auto_assign_diagnostic_accuracy": float(auto["top1_correct"].mean()) if len(auto) else float("nan"),
        "auto_assign_coverage": float(len(auto) / len(combined_events)) if len(combined_events) else float("nan"),
        "overall_top1_accuracy": float(combined_events["top1_correct"].mean()),
    }
    (out_dir / "confidence_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return combined_events, tracks, stats


def compare_false_attractors(
    et_tracks: pd.DataFrame,
    pw_tracks: pd.DataFrame,
) -> pd.DataFrame:
    """Tracks classified as false attractor by one model but not the other."""
    et = et_tracks[["movie", "candidate_cell_id", "track_class", "median_margin_top1", "n_predicted_top1_assignments"]].copy()
    pw = pw_tracks[["movie", "candidate_cell_id", "track_class", "median_margin_top1", "n_predicted_top1_assignments"]].copy()
    merged = et.merge(pw, on=["movie", "candidate_cell_id"], how="outer", suffixes=("_et", "_pw"))
    merged["track_class_et"] = merged["track_class_et"].fillna("absent")
    merged["track_class_pw"] = merged["track_class_pw"].fillna("absent")

    def _status(row: pd.Series) -> str:
        et_fa = row["track_class_et"] == "false_attractor"
        pw_fa = row["track_class_pw"] == "false_attractor"
        if et_fa and not pw_fa:
            return "false_attractor_extra_trees_only"
        if pw_fa and not et_fa:
            return "false_attractor_pairwise_only"
        if et_fa and pw_fa:
            return "false_attractor_both"
        return "not_false_attractor_both"

    merged["false_attractor_status"] = merged.apply(_status, axis=1)
    return merged.sort_values(["false_attractor_status", "movie", "candidate_cell_id"])


def summarize_gini_importance(importances_path: Path) -> pd.DataFrame:
    """Aggregate saved LOMO fold feature importances."""
    imp = pd.read_csv(importances_path)
    g = imp.groupby("feature")["importance"]
    out = g.agg(["mean", "std", "min", "max"]).reset_index()
    out = out.sort_values("mean", ascending=False)
    return out


def compute_permutation_importance_lomo(
    candidates: pd.DataFrame,
    *,
    normalized_feature_set: str,
    seed: int = 7,
    n_repeats: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-fit ExtraTrees per LOMO fold and compute test-fold permutation importance."""
    labelled = events_with_manual_present(candidates)
    feature_allowlist = resolve_normalized_allowlist(normalized_feature_set, labelled)
    movies = sorted(labelled["movie"].unique())
    clf_builder = lambda s: ExtraTreesClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        random_state=s,
        n_jobs=1,
    )

    fold_rows: list[pd.DataFrame] = []
    for test_movie in movies:
        train_df = labelled[labelled["movie"] != test_movie].copy()
        test_df = labelled[labelled["movie"] == test_movie].copy()
        if train_df["is_manual_mother"].nunique() < 2:
            continue

        model, used_features = build_normalized_classifier_pipeline(
            train_df,
            clf_builder(seed),
            feature_allowlist=feature_allowlist,
        )
        weights = event_balanced_weights(train_df)
        X_train, y_train = prepare_xy(train_df, feature_allowlist=feature_allowlist)
        model.fit(X_train, y_train, clf__sample_weight=weights)

        X_test, y_test = prepare_xy(test_df, feature_allowlist=feature_allowlist)
        result = permutation_importance(
            model,
            X_test,
            y_test,
            n_repeats=n_repeats,
            random_state=seed,
            scoring="roc_auc",
        )
        fold_rows.append(
            pd.DataFrame(
                {
                    "feature": used_features,
                    "importance_mean": result.importances_mean,
                    "importance_std": result.importances_std,
                    "test_movie": test_movie,
                }
            )
        )

    by_fold = pd.concat(fold_rows, ignore_index=True) if fold_rows else pd.DataFrame()
    if by_fold.empty:
        return by_fold, by_fold

    summary = (
        by_fold.groupby("feature")[["importance_mean"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = ["feature", "perm_importance_mean", "perm_importance_std"]
    summary = summary.sort_values("perm_importance_mean", ascending=False)
    return by_fold, summary


def _df_to_md_table(df: pd.DataFrame, max_rows: int = 15) -> str:
    if df.empty:
        return "(empty)"
    view = df.head(max_rows)
    cols = list(view.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in view.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    if len(df) > max_rows:
        lines.append(f"\n*(showing {max_rows} of {len(df)} rows)*")
    return "\n".join(lines)


def write_diagnosis(
    *,
    per_movie: pd.DataFrame,
    error_summary: dict[str, Any],
    et_conf: dict[str, int],
    pw_conf: dict[str, int],
    false_attractor_compare: pd.DataFrame,
    et_only: pd.DataFrame,
    pw_only: pd.DataFrame,
    both_wrong: pd.DataFrame,
) -> str:
    """Narrative diagnosis for the biological question."""
    lines = [
        "# ExtraTrees vs pairwise_logreg (thesis_final_13 normalized) — diagnostic summary",
        "",
        "## Per-movie LOMO",
        "",
        per_movie.to_markdown(index=False) if hasattr(per_movie, "to_markdown") else _df_to_md_table(per_movie),
        "",
        "## Event-level disagreement",
        "",
        f"- Events where **only ExtraTrees** is correct: {error_summary['extra_trees_only']}",
        f"- Events where **only pairwise** is correct: {error_summary['pairwise_only']}",
        f"- Both wrong: {error_summary['both_wrong']}",
        f"- Both correct: {error_summary['both_correct']}",
        f"- Net events gained by ExtraTrees: {error_summary['net_events_gained_by_extra_trees']}",
        "",
        "## Confidence / false-attractor tracks (label-free)",
        "",
        "| Metric | ExtraTrees | pairwise_logreg |",
        "|--------|------------|-----------------|",
        f"| High-confidence repeated mother tracks | {et_conf['n_tracks_high_confidence_repeated_mother']} | {pw_conf['n_tracks_high_confidence_repeated_mother']} |",
        f"| False-attractor tracks | {et_conf['n_tracks_false_attractor']} | {pw_conf['n_tracks_false_attractor']} |",
        f"| Auto-assign events (coverage) | {et_conf['n_auto_assign_events']} ({et_conf['auto_assign_coverage']:.1%}) | {pw_conf['n_auto_assign_events']} ({pw_conf['auto_assign_coverage']:.1%}) |",
        f"| Auto-assign diagnostic accuracy | {et_conf['auto_assign_diagnostic_accuracy']:.3f} | {pw_conf['auto_assign_diagnostic_accuracy']:.3f} |",
        "",
        f"*Margin thresholds (adaptive per score scale): ExtraTrees "
        f"high={et_conf.get('high_margin_threshold', float('nan')):.3f}, "
        f"pairwise high={pw_conf.get('high_margin_threshold', float('nan')):.3f}*",
        "",
    ]

    fa_status = false_attractor_compare["false_attractor_status"].value_counts()
    lines.extend(
        [
            "## False-attractor track comparison",
            "",
        ]
    )
    for status, count in fa_status.items():
        lines.append(f"- {status}: {count}")

    lines.extend(["", "## Biological interpretation", ""])

    et_gain = error_summary["net_events_gained_by_extra_trees"] > 0
    auto_assign_acc = et_conf.get("auto_assign_diagnostic_accuracy")
    pw_auto_acc = pw_conf.get("auto_assign_diagnostic_accuracy")
    auto_assign_acc = float("nan") if auto_assign_acc is None or (isinstance(auto_assign_acc, float) and np.isnan(auto_assign_acc)) else auto_assign_acc
    pw_auto_acc = float("nan") if pw_auto_acc is None or (isinstance(pw_auto_acc, float) and np.isnan(pw_auto_acc)) else pw_auto_acc
    fa_improved = et_conf["n_tracks_false_attractor"] < pw_conf["n_tracks_false_attractor"]
    hc_improved = (
        et_conf["n_tracks_high_confidence_repeated_mother"]
        > pw_conf["n_tracks_high_confidence_repeated_mother"]
    )

    if et_gain and (fa_improved or hc_improved):
        lines.append(
            "ExtraTrees appears to improve mother assignment by fixing additional "
            "ambiguous events **and** shifting track-confidence structure favourably "
            "(fewer false-attractor tracks and/or more high-confidence repeated mothers)."
        )
    elif et_gain and not fa_improved and not hc_improved:
        lines.append(
            "ExtraTrees gains labelled events over pairwise, but **does not clearly "
            "reduce false attractors or increase high-confidence repeated mothers**. "
            "The improvement may come from trading one error type for another at the event level."
        )
    else:
        lines.append("ExtraTrees does not show a net event-level gain over pairwise on this split.")

    if not et_only.empty:
        lines.extend(
            [
                "",
                f"### Sample events recovered by ExtraTrees only ({len(et_only)} total)",
                "",
                et_only.head(10).to_markdown(index=False)
                if hasattr(et_only, "to_markdown")
                else _df_to_md_table(et_only, max_rows=10),
            ]
        )
    if not pw_only.empty:
        lines.extend(
            [
                "",
                f"### Sample events lost by ExtraTrees vs pairwise ({len(pw_only)} total)",
                "",
                pw_only.head(10).to_markdown(index=False)
                if hasattr(pw_only, "to_markdown")
                else _df_to_md_table(pw_only, max_rows=10),
            ]
        )
    if not both_wrong.empty:
        med_margin = both_wrong["margin_top1_top2_et"].median()
        lines.extend(
            [
                "",
                f"### Shared failures ({len(both_wrong)} events)",
                "",
                f"Median top1-top2 margin (ExtraTrees): {med_margin:.3f}",
                "These are genuinely ambiguous mother assignments that neither model resolves.",
            ]
        )

    return "\n".join(lines) + "\n"


def run_diagnostics(
    *,
    experiment_dir: Path,
    labelled_csv: Path | None,
    out_dir: Path,
    cell_regions: Path,
    frame_interval_min: float,
    seed: int,
    permutation_repeats: int,
) -> dict[str, Any]:
    """Run full ExtraTrees vs pairwise thesis13 diagnostic suite."""
    experiment_dir = Path(experiment_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    et_pred = load_predictions(experiment_dir / "extra_trees" / "lomo_predictions.csv")
    pw_pred = load_predictions(
        experiment_dir / "baseline_pairwise_logreg_thesis_final_13_normalized" / "lomo_predictions.csv"
    )
    et_summary = pd.read_csv(experiment_dir / "extra_trees" / "lomo_summary.csv")
    pw_summary = pd.read_csv(
        experiment_dir / "baseline_pairwise_logreg_thesis_final_13_normalized" / "lomo_summary.csv"
    )

    per_movie = per_movie_comparison(et_summary, pw_summary)
    per_movie.to_csv(out_dir / "per_movie_comparison.csv", index=False)

    et_events = event_outcome_table(et_pred)
    pw_events = event_outcome_table(pw_pred)
    disagreement, error_summary = compare_event_errors(et_events, pw_events)
    disagreement.to_csv(out_dir / "event_disagreement.csv", index=False)
    et_only = disagreement.loc[disagreement["outcome"] == "extra_trees_only"].copy()
    pw_only = disagreement.loc[disagreement["outcome"] == "pairwise_only"].copy()
    both_wrong = disagreement.loc[disagreement["outcome"] == "both_wrong"].copy()
    et_only.to_csv(out_dir / "extra_trees_only_wins.csv", index=False)
    pw_only.to_csv(out_dir / "pairwise_only_wins.csv", index=False)
    both_wrong.to_csv(out_dir / "both_wrong.csv", index=False)
    (out_dir / "error_summary.json").write_text(json.dumps(error_summary, indent=2), encoding="utf-8")

    conf_kw = dict(
        cell_regions=cell_regions,
        frame_interval_min=frame_interval_min,
        min_repeated_assignments=4,
    )
    et_events_conf, et_tracks, et_conf = run_confidence_analysis(
        et_pred,
        out_dir / "confidence" / "extra_trees",
        model_name="extra_trees",
        **conf_kw,
    )
    pw_events_conf, pw_tracks, pw_conf = run_confidence_analysis(
        pw_pred,
        out_dir / "confidence" / "pairwise_logreg",
        model_name="pairwise_logreg",
        **conf_kw,
    )
    pd.DataFrame([et_conf, pw_conf]).to_csv(out_dir / "confidence_comparison.csv", index=False)

    fa_compare = compare_false_attractors(et_tracks, pw_tracks)
    fa_compare.to_csv(out_dir / "false_attractor_track_comparison.csv", index=False)

    gini_by_fold = experiment_dir / "extra_trees" / "feature_importances.csv"
    gini_summary = summarize_gini_importance(gini_by_fold)
    gini_summary.to_csv(out_dir / "gini_importance_summary.csv", index=False)

    if labelled_csv is None:
        cfg_path = experiment_dir / "experiment_config.yaml"
        if cfg_path.is_file():
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            if cfg.get("labelled_csv"):
                labelled_csv = Path(cfg["labelled_csv"])
    if labelled_csv is None:
        raise FileNotFoundError("Provide --labelled-csv or an experiment_config.yaml with labelled_csv")

    labelled_csv = Path(labelled_csv)
    candidates = pd.read_csv(labelled_csv)
    perm_by_fold, perm_summary = compute_permutation_importance_lomo(
        candidates,
        normalized_feature_set=NORMALIZED_FEATURE_SET_THESIS13,
        seed=seed,
        n_repeats=permutation_repeats,
    )
    perm_by_fold.to_csv(out_dir / "permutation_importance_by_fold.csv", index=False)
    perm_summary.to_csv(out_dir / "permutation_importance_summary.csv", index=False)

    margin_calibration_table(et_pred).to_csv(out_dir / "margin_calibration_extra_trees.csv", index=False)
    margin_calibration_table(pw_pred).to_csv(out_dir / "margin_calibration_pairwise.csv", index=False)

    diagnosis = write_diagnosis(
        per_movie=per_movie,
        error_summary=error_summary,
        et_conf=et_conf,
        pw_conf=pw_conf,
        false_attractor_compare=fa_compare,
        et_only=et_only,
        pw_only=pw_only,
        both_wrong=both_wrong,
    )
    (out_dir / "DIAGNOSIS.md").write_text(diagnosis, encoding="utf-8")

    meta = {
        "experiment_dir": str(experiment_dir.resolve()),
        "labelled_csv": str(labelled_csv.resolve()),
        "out_dir": str(out_dir.resolve()),
        "error_summary": error_summary,
        "confidence_extra_trees": et_conf,
        "confidence_pairwise": pw_conf,
    }
    (out_dir / "diagnostics_config.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    logger.info("Wrote diagnostics to %s", out_dir)
    return meta


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ExtraTrees vs pairwise thesis13 LOMO diagnostics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--experiment-dir", type=str, default=DEFAULT_EXPERIMENT_DIR)
    parser.add_argument("--labelled-csv", type=str, default=None)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--cell-regions", type=str, default=DEFAULT_CELL_REGIONS)
    parser.add_argument("--frame-interval-min", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--permutation-repeats", type=int, default=10)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )
    meta = run_diagnostics(
        experiment_dir=Path(expand_path(args.experiment_dir)),
        labelled_csv=Path(expand_path(args.labelled_csv)) if args.labelled_csv else None,
        out_dir=Path(expand_path(args.out)),
        cell_regions=Path(expand_path(args.cell_regions)),
        frame_interval_min=args.frame_interval_min,
        seed=args.seed,
        permutation_repeats=args.permutation_repeats,
    )
    print(json.dumps(meta["error_summary"], indent=2))
    print(f"\nWrote diagnostics to {meta['out_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
