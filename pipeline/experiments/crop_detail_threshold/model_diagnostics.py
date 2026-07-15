"""Evaluation and reporting helpers for standard model-bundle training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

from pipeline.lineages.mother_assignment.experiments.label_free_ranking.rankers import (
    build_label_free_ranker,
)
from pipeline.lineages.mother_assignment.models.data import events_with_manual_present
from pipeline.lineages.mother_assignment.models.evaluate import (
    event_top1_accuracy,
    event_topk_accuracy,
    score_and_rank,
    summarize_ranked_predictions,
)
from pipeline.lineages.mother_assignment.validation.track_metrics import (
    adaptive_confidence_thresholds,
    add_event_margins,
    build_per_track_assignment_reliability,
    margin_calibration_from_events,
)

_LABEL_FREE_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "lineages"
    / "mother_assignment"
    / "experiments"
    / "label_free_ranking"
    / "config.yaml"
)


def load_default_bio_weights() -> dict[str, float]:
    if not _LABEL_FREE_CONFIG.exists():
        return {}
    with _LABEL_FREE_CONFIG.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    return {str(k): float(v) for k, v in (cfg.get("bio_weights") or {}).items()}


@dataclass
class BundleDiagnostics:
    predictions: pd.DataFrame
    event_metrics: dict[str, Any]
    per_movie_metrics: pd.DataFrame
    per_track_reliability: pd.DataFrame
    events_with_margins: pd.DataFrame
    margin_calibration: pd.DataFrame
    confidence_calibration: pd.DataFrame
    false_attractor_tracks: pd.DataFrame
    under_recovered_tracks: pd.DataFrame
    high_confidence_tracks: pd.DataFrame
    feature_importance: pd.DataFrame | None = None


def evaluate_untrained_feature_baselines(
    labelled_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    bio_weights: dict[str, float] | None = None,
    models: Sequence[str] = ("untrained_equal_energy", "untrained_bio_energy"),
) -> dict[str, BundleDiagnostics]:
    """Score all labelled events with fixed-weight untrained rankers."""
    work = events_with_manual_present(labelled_df)
    weights = bio_weights if bio_weights is not None else load_default_bio_weights()
    out: dict[str, BundleDiagnostics] = {}

    for model_name in models:
        ranker = build_label_free_ranker(model_name, bio_weights=weights)
        pred = score_and_rank(work, ranker, feature_cols)
        pred["model"] = model_name
        pred["feature_set"] = "thesis_final_13"
        out[model_name] = evaluate_bundle_predictions(pred)
    return out


def summarize_margin_calibration_quantiles(
    diagnostics_by_model: dict[str, BundleDiagnostics],
    *,
    model_labels: dict[str, str] | None = None,
) -> pd.DataFrame:
    """One row per model with top-1 accuracy and quantile auto-assign operating points."""
    labels = model_labels or {}
    rows: list[dict[str, Any]] = []
    for model, diag in diagnostics_by_model.items():
        cal = diag.confidence_calibration
        if cal.empty:
            continue
        row: dict[str, Any] = {
            "model": labels.get(model, model),
            "model_key": model,
            "n_events": diag.event_metrics.get("n_events"),
            "top1_accuracy": diag.event_metrics.get("top1_accuracy"),
            "top2_accuracy": diag.event_metrics.get("top2_accuracy"),
            "top3_accuracy": diag.event_metrics.get("top3_accuracy"),
        }
        qrows = cal.dropna(subset=["threshold_type"]) if "threshold_type" in cal.columns else pd.DataFrame()
        for _, q in qrows.iterrows():
            tag = str(q["threshold_type"]).replace("quantile_", "")
            row[f"{tag}_margin"] = q.get("threshold_value")
            row[f"{tag}_coverage"] = q.get("coverage_fraction")
            row[f"{tag}_top1_accuracy"] = q.get("top1_accuracy_auto")
            row[f"{tag}_n_auto"] = q.get("n_auto_assigned_events")
        rows.append(row)
    return pd.DataFrame(rows)


def _event_level_flags(pred: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    labelled = pred[pred["event_has_manual"] == 1].copy()
    for (movie, event_id), grp in labelled.groupby(["movie", "event_id"], sort=False):
        ranked = grp.sort_values("pred_rank")
        manual = ranked.loc[ranked["is_manual_mother"] == 1]
        if manual.empty:
            continue
        manual_rank = int(manual.iloc[0]["pred_rank"])
        rows.append(
            {
                "movie": str(movie),
                "event_id": int(event_id),
                "top1_correct": int(manual_rank == 1),
                "top2_correct": int(manual_rank <= 2),
                "top3_correct": int(manual_rank <= 3),
                "manual_rank": manual_rank,
                "n_candidates": int(len(grp)),
            }
        )
    return pd.DataFrame(rows)


def summarize_event_metrics(pred: pd.DataFrame) -> dict[str, Any]:
    ev = _event_level_flags(pred)
    if ev.empty:
        return {
            "n_events": 0,
            "n_candidates": 0,
            "mean_candidates_per_event": float("nan"),
            "top1_accuracy": float("nan"),
            "top2_accuracy": float("nan"),
            "top3_accuracy": float("nan"),
            "top1_correct_count": 0,
            "top2_correct_count": 0,
            "top3_correct_count": 0,
        }
    labelled = pred[pred["event_has_manual"] == 1]
    return {
        "n_events": int(len(ev)),
        "n_candidates": int(len(labelled)),
        "mean_candidates_per_event": float(ev["n_candidates"].mean()),
        "top1_accuracy": float(ev["top1_correct"].mean()),
        "top2_accuracy": float(ev["top2_correct"].mean()),
        "top3_accuracy": float(ev["top3_correct"].mean()),
        "top1_correct_count": int(ev["top1_correct"].sum()),
        "top2_correct_count": int(ev["top2_correct"].sum()),
        "top3_correct_count": int(ev["top3_correct"].sum()),
    }


def per_movie_metrics_table(pred: pd.DataFrame) -> pd.DataFrame:
    ev = _event_level_flags(pred)
    if ev.empty:
        return pd.DataFrame()
    rows = []
    for movie, grp in ev.groupby("movie", sort=False):
        rows.append(
            {
                "validation_movie": str(movie),
                "n_events": int(len(grp)),
                "top1_accuracy": float(grp["top1_correct"].mean()),
                "top2_accuracy": float(grp["top2_correct"].mean()),
                "top3_accuracy": float(grp["top3_correct"].mean()),
            }
        )
    return pd.DataFrame(rows)


def _margin_aware_track_class(row: pd.Series, *, high_thr: float, low_thr: float) -> str:
    n_pred = int(row.get("n_predicted_top1_assignments", 0) or 0)
    n_manual = int(row.get("n_manual_mother_events", 0) or 0)
    pred_acc = float(row.get("predicted_track_accuracy", float("nan")))
    manual_rec = float(row.get("manual_track_recall", float("nan")))
    med_margin = float(row.get("median_margin_top1", float("nan")))

    if n_pred >= 4 and np.isfinite(pred_acc) and pred_acc >= 0.80 and np.isfinite(med_margin) and med_margin >= high_thr:
        return "high_confidence_repeated_mother"
    if n_pred >= 4 and np.isfinite(pred_acc) and pred_acc <= 0.50 and np.isfinite(med_margin) and med_margin <= low_thr:
        return "false_attractor_margin_aware"
    if n_manual >= 4 and np.isfinite(manual_rec) and manual_rec <= 0.50:
        return "under_recovered_true_mother"
    return "mixed_or_ambiguous"


def enrich_track_reliability(
    per_track: pd.DataFrame,
    events: pd.DataFrame,
    pred_stats: pd.DataFrame | None = None,
) -> pd.DataFrame:
    out = per_track.copy()
    if pred_stats is not None and not pred_stats.empty:
        out = out.merge(
            pred_stats.drop(columns=["n_predicted_top1_assignments"], errors="ignore"),
            on=["movie", "candidate_cell_id"],
            how="left",
        )
    adaptive = adaptive_confidence_thresholds(events) if not events.empty else {}
    high_thr = float(adaptive.get("high_margin_threshold", 2.0))
    low_thr = float(adaptive.get("low_margin_threshold", 1.5))
    if "median_margin_top1" not in out.columns:
        out["median_margin_top1"] = np.nan
    out["combined_track_class"] = out.apply(
        lambda r: _margin_aware_track_class(r, high_thr=high_thr, low_thr=low_thr),
        axis=1,
    )
    return out


def compute_track_prediction_stats(events: pd.DataFrame, *, high_margin: float) -> pd.DataFrame:
    work = events.copy()
    work["high_margin_event"] = (work["margin_top1_top2"] >= float(high_margin)).astype(int)
    col = "top1_candidate_cell_id" if "top1_candidate_cell_id" in work.columns else "top1_cell_id"
    return (
        work.groupby(["movie", col], as_index=False)
        .agg(
            n_predicted_top1_assignments=("event_id", "count"),
            median_margin_top1=("margin_top1_top2", "median"),
            mean_margin_top1=("margin_top1_top2", "mean"),
            min_margin_top1=("margin_top1_top2", "min"),
            max_margin_top1=("margin_top1_top2", "max"),
            fraction_high_margin_events=("high_margin_event", "mean"),
        )
        .rename(columns={col: "candidate_cell_id"})
    )


def build_confidence_calibration(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame()
    margins = events["margin_top1_top2"].dropna()
    if margins.empty:
        return pd.DataFrame()

    q25, q50, q75, q90, q95 = [float(margins.quantile(q)) for q in (0.25, 0.5, 0.75, 0.9, 0.95)]
    bin_edges = sorted({float(margins.min()), 0.0, q25, q50, q75, float(margins.max())})
    bin_edges = list(dict.fromkeys(bin_edges))

    rows: list[dict[str, object]] = []
    for i in range(len(bin_edges) - 1):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == len(bin_edges) - 2:
            sel = events[(events["margin_top1_top2"] >= lo) & (events["margin_top1_top2"] <= hi)]
        else:
            sel = events[(events["margin_top1_top2"] >= lo) & (events["margin_top1_top2"] < hi)]
        rows.append(
            {
                "bin_lo": lo,
                "bin_hi": hi,
                "n_events": int(len(sel)),
                "top1_accuracy": float(sel["top1_correct"].mean()) if len(sel) else float("nan"),
                "top2_accuracy": float("nan"),
                "mean_margin": float(sel["margin_top1_top2"].mean()) if len(sel) else float("nan"),
                "median_margin": float(sel["margin_top1_top2"].median()) if len(sel) else float("nan"),
            }
        )

    for thr_type, thr in [
        ("quantile_Q50", q50),
        ("quantile_Q75", q75),
        ("quantile_Q90", q90),
        ("quantile_Q95", q95),
    ]:
        sel = events[events["margin_top1_top2"] >= thr]
        n_total = len(events)
        rows.append(
            {
                "threshold_type": thr_type,
                "threshold_value": thr,
                "n_auto_assigned_events": int(len(sel)),
                "coverage_fraction": float(len(sel) / n_total) if n_total else float("nan"),
                "top1_accuracy_auto": float(sel["top1_correct"].mean()) if len(sel) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def compare_model_predictions(
    pred_a: pd.DataFrame,
    pred_b: pd.DataFrame,
    *,
    model_a: str = "pairwise_logreg",
    model_b: str = "extra_trees",
) -> pd.DataFrame:
    ev_a = _event_level_flags(pred_a).rename(
        columns={"top1_correct": f"{model_a}_correct"}
    )
    ev_b = _event_level_flags(pred_b).rename(
        columns={"top1_correct": f"{model_b}_correct"}
    )
    merged = ev_a.merge(ev_b, on=["movie", "event_id"], how="inner", suffixes=("_a", "_b"))
    if merged.empty:
        return pd.DataFrame()
    rows = []
    for key, grp in merged.groupby(["movie"], sort=False):
        a_ok = grp[f"{model_a}_correct"].astype(int)
        b_ok = grp[f"{model_b}_correct"].astype(int)
        both = int(((a_ok == 1) & (b_ok == 1)).sum())
        a_only = int(((a_ok == 1) & (b_ok == 0)).sum())
        b_only = int(((a_ok == 0) & (b_ok == 1)).sum())
        neither = int(((a_ok == 0) & (b_ok == 0)).sum())
        rows.append(
            {
                "validation_movie": str(key) if not isinstance(key, tuple) else str(key[0]),
                "both_correct": both,
                f"{model_a}_only": a_only,
                f"{model_b}_only": b_only,
                "both_wrong": neither,
                f"net_gain_{model_b}": b_only - a_only,
            }
        )
    all_row = {
        "validation_movie": "ALL",
        "both_correct": int(((merged[f"{model_a}_correct"] == 1) & (merged[f"{model_b}_correct"] == 1)).sum()),
        f"{model_a}_only": int(((merged[f"{model_a}_correct"] == 1) & (merged[f"{model_b}_correct"] == 0)).sum()),
        f"{model_b}_only": int(((merged[f"{model_a}_correct"] == 0) & (merged[f"{model_b}_correct"] == 1)).sum()),
        "both_wrong": int(((merged[f"{model_a}_correct"] == 0) & (merged[f"{model_b}_correct"] == 0)).sum()),
    }
    all_row[f"net_gain_{model_b}"] = all_row[f"{model_b}_only"] - all_row[f"{model_a}_only"]
    rows.append(all_row)
    return pd.DataFrame(rows)


def derive_hard_events(pred: pd.DataFrame) -> pd.DataFrame:
    ev = _event_level_flags(pred)
    hard = ev.loc[ev["top1_correct"] == 0, ["movie", "event_id"]].copy()
    hard["event_id"] = hard["event_id"].astype(int)
    return hard.drop_duplicates()


def evaluate_bundle_predictions(
    pred: pd.DataFrame,
    *,
    track_span_summary: pd.DataFrame | None = None,
    feature_importance: pd.DataFrame | None = None,
) -> BundleDiagnostics:
    events = add_event_margins(pred)
    adaptive = adaptive_confidence_thresholds(events) if not events.empty else {}
    pred_stats = (
        compute_track_prediction_stats(events, high_margin=adaptive.get("high_margin_threshold", 2.0))
        if not events.empty
        else pd.DataFrame()
    )
    track_summary = track_span_summary if track_span_summary is not None else pd.DataFrame(
        columns=["movie", "candidate_cell_id"]
    )
    per_track = build_per_track_assignment_reliability(events, track_summary)
    per_track = enrich_track_reliability(per_track, events, pred_stats)

    false_attractors = per_track.loc[per_track["track_error_type"] == "false_attractor"].copy()
    under_recovered = per_track.loc[per_track["track_error_type"] == "under_recovered_true_mother"].copy()
    high_conf = per_track.loc[per_track["combined_track_class"] == "high_confidence_repeated_mother"].copy()

    return BundleDiagnostics(
        predictions=pred,
        event_metrics=summarize_event_metrics(pred),
        per_movie_metrics=per_movie_metrics_table(pred),
        per_track_reliability=per_track,
        events_with_margins=events,
        margin_calibration=margin_calibration_from_events(events),
        confidence_calibration=build_confidence_calibration(events),
        false_attractor_tracks=false_attractors,
        under_recovered_tracks=under_recovered,
        high_confidence_tracks=high_conf,
        feature_importance=feature_importance,
    )


def rank_and_score(
    df: pd.DataFrame,
    ranker: Any,
    feature_cols: Sequence[str],
    *,
    model_type: str,
) -> pd.DataFrame:
    if model_type == "pairwise_logreg" and hasattr(ranker, "score") and "feature_cols" not in ranker.score.__code__.co_varnames:
        out = df.copy()
        if hasattr(ranker, "feature_cols") and ranker.feature_cols:
            out["model_score"] = ranker.score(out)
        else:
            out = score_and_rank(df, ranker, feature_cols)
            return out
        out = out.sort_values(["movie", "event_id", "model_score"], ascending=[True, True, False])
        out["pred_rank"] = out.groupby(["movie", "event_id"]).cumcount() + 1
        return out
    return score_and_rank(df, ranker, feature_cols)


def predictions_to_json_metrics(pred: pd.DataFrame) -> dict[str, Any]:
    return summarize_event_metrics(pred)


def _event_weighted_mean(df: pd.DataFrame, value_col: str, weight_col: str = "n_events") -> float:
    weights = df[weight_col].astype(float)
    values = df[value_col].astype(float)
    mask = weights > 0
    if not mask.any():
        return float("nan")
    w = weights[mask]
    v = values[mask]
    return float((v * w).sum() / w.sum())


def aggregate_ladder_summary(ladder_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate held-out ladder folds by model, feature_set, and train_movie_count."""
    if ladder_df is None or ladder_df.empty:
        return pd.DataFrame()
    work = ladder_df.copy()
    if "validation_type" in work.columns:
        work = work[work["validation_type"] == "heldout_movies"]
    if work.empty:
        return pd.DataFrame()

    group_cols = ["model", "feature_set", "train_movie_count"]
    rows: list[dict[str, Any]] = []
    for keys, grp in work.groupby(group_cols, sort=True):
        model, feature_set, train_movie_count = keys
        n_events = grp["n_events"].astype(float)
        row: dict[str, Any] = {
            "model": model,
            "feature_set": feature_set,
            "train_movie_count": int(train_movie_count),
            "n_bundles": int(len(grp)),
            "total_validation_events": int(n_events.sum()),
            "mean_top1": float(grp["top1_accuracy"].mean()),
            "std_top1": float(grp["top1_accuracy"].std(ddof=0)) if len(grp) > 1 else 0.0,
            "min_top1": float(grp["top1_accuracy"].min()),
            "max_top1": float(grp["top1_accuracy"].max()),
            "event_weighted_top1": _event_weighted_mean(grp, "top1_accuracy"),
            "mean_top2": float(grp["top2_accuracy"].mean()),
            "std_top2": float(grp["top2_accuracy"].std(ddof=0)) if len(grp) > 1 else 0.0,
            "event_weighted_top2": _event_weighted_mean(grp, "top2_accuracy"),
            "mean_top3": float(grp["top3_accuracy"].mean()),
            "std_top3": float(grp["top3_accuracy"].std(ddof=0)) if len(grp) > 1 else 0.0,
            "event_weighted_top3": _event_weighted_mean(grp, "top3_accuracy"),
        }
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["model", "feature_set", "train_movie_count"])


def aggregate_lomo_train5_summary(
    ladder_df: pd.DataFrame,
    per_movie_df: pd.DataFrame,
) -> pd.DataFrame:
    """One row per model for train-size-5 leave-one-movie-out held-out folds."""
    if ladder_df is None or ladder_df.empty:
        return pd.DataFrame()
    work = ladder_df[ladder_df["train_movie_count"] == 5].copy()
    if "validation_type" in work.columns:
        work = work[work["validation_type"] == "heldout_movies"]
    if work.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for (model, feature_set), grp in work.groupby(["model", "feature_set"], sort=True):
        bundle_names = set(grp["bundle_name"].astype(str))
        per_movie = per_movie_df.copy()
        if not per_movie.empty and "bundle_name" in per_movie.columns:
            per_movie = per_movie[per_movie["bundle_name"].isin(bundle_names)]
        per_movie_list: list[str] = []
        if not per_movie.empty and "validation_movie" in per_movie.columns:
            for movie, mgrp in per_movie.groupby("validation_movie", sort=True):
                per_movie_list.append(f"{movie}={float(mgrp['top1_accuracy'].mean()):.4f}")

        rows.append(
            {
                "model": model,
                "feature_set": feature_set,
                "n_folds": int(len(grp)),
                "event_weighted_top1": _event_weighted_mean(grp, "top1_accuracy"),
                "mean_top1": float(grp["top1_accuracy"].mean()),
                "std_top1": float(grp["top1_accuracy"].std(ddof=0)) if len(grp) > 1 else 0.0,
                "per_movie_top1": "; ".join(per_movie_list),
            }
        )
    return pd.DataFrame(rows).sort_values(["model", "feature_set"])


def summarize_track_error_counts(
    track_df: pd.DataFrame,
    *,
    error_type: str,
    sort_col: str | None = None,
) -> dict[str, Any]:
    """Row and unique-track counts for false-attractor or under-recovered summaries."""
    if track_df is None or track_df.empty:
        return {
            "n_rows_across_bundles": 0,
            "n_unique_tracks": 0,
            "by_model": {},
        }
    work = track_df.copy()
    if "model" not in work.columns:
        work["model"] = "unknown"
    unique_key = ["model", "movie", "candidate_cell_id"]
    for col in unique_key:
        if col not in work.columns:
            return {
                "n_rows_across_bundles": int(len(work)),
                "n_unique_tracks": int(len(work)),
                "by_model": work["model"].value_counts().to_dict(),
            }
    by_model: dict[str, dict[str, int]] = {}
    for model, grp in work.groupby("model", sort=True):
        by_model[str(model)] = {
            "n_false_attractor_rows_across_bundles" if error_type == "false_attractor" else "n_under_recovered_rows_across_bundles": int(len(grp)),
            "n_unique_false_attractor_tracks" if error_type == "false_attractor" else "n_unique_under_recovered_tracks": int(
                grp.drop_duplicates(subset=["movie", "candidate_cell_id"]).shape[0]
            ),
        }
    return {
        "n_rows_across_bundles": int(len(work)),
        "n_unique_tracks": int(work.drop_duplicates(subset=unique_key).shape[0]),
        "by_model": by_model,
        "top_tracks": (
            work.sort_values(sort_col, ascending=False).head(10)
            if sort_col and sort_col in work.columns
            else work.head(10)
        ),
    }


def build_interpretation_section(
    *,
    ladder_aggregated: pd.DataFrame,
    lomo_train5: pd.DataFrame,
    false_attractor_counts: dict[str, Any],
    under_recovered_counts: dict[str, Any],
    model_comparison: pd.DataFrame,
) -> list[str]:
    """Answer thesis-oriented questions from aggregated metrics."""
    lines = ["## Interpretation", ""]

    # ExtraTrees vs pairwise on average
    if not lomo_train5.empty and {"model", "event_weighted_top1"}.issubset(lomo_train5.columns):
        pw = lomo_train5.loc[lomo_train5["model"] == "pairwise_logreg", "event_weighted_top1"]
        et = lomo_train5.loc[lomo_train5["model"] == "extra_trees", "event_weighted_top1"]
        if len(pw) and len(et):
            delta = float(et.iloc[0] - pw.iloc[0])
            winner = "extra_trees" if delta > 0 else "pairwise_logreg" if delta < 0 else "tie"
            lines.append(
                f"- **ExtraTrees vs pairwise (train-5 LOMO, event-weighted top-1)**: "
                f"{winner} leads by {abs(delta):.4f} "
                f"(pairwise={float(pw.iloc[0]):.4f}, extra_trees={float(et.iloc[0]):.4f})."
            )
        else:
            lines.append("- **ExtraTrees vs pairwise**: insufficient train-5 LOMO rows for comparison.")
    elif not model_comparison.empty and "validation_movie" in model_comparison.columns:
        all_row = model_comparison.loc[model_comparison["validation_movie"] == "ALL"]
        if not all_row.empty and "net_gain_extra_trees" in all_row.columns:
            net = int(all_row.iloc[0]["net_gain_extra_trees"])
            lines.append(
                f"- **ExtraTrees vs pairwise (event-level net gain)**: "
                f"extra_trees wins {net} more held-out events than pairwise on matched folds."
            )
        else:
            lines.append("- **ExtraTrees vs pairwise**: no aggregated comparison available.")
    else:
        lines.append("- **ExtraTrees vs pairwise**: no aggregated comparison available.")

    # Training movie count trend
    if not ladder_aggregated.empty:
        trend_bits: list[str] = []
        for model, grp in ladder_aggregated.groupby("model", sort=True):
            ordered = grp.sort_values("train_movie_count")
            parts = [
                f"k={int(r.train_movie_count)}:{float(r.event_weighted_top1):.4f}"
                for r in ordered.itertuples()
            ]
            if len(parts) >= 2:
                first = float(ordered.iloc[0]["event_weighted_top1"])
                last = float(ordered.iloc[-1]["event_weighted_top1"])
                direction = "improves" if last > first else "does not improve" if last < first else "is flat"
                trend_bits.append(f"{model} {direction} ({first:.4f} -> {last:.4f})")
        if trend_bits:
            lines.append(
                "- **Effect of more training movies (event-weighted top-1)**: " + "; ".join(trend_bits) + "."
            )
        else:
            lines.append("- **Effect of more training movies**: not enough ladder sizes to assess trend.")
    else:
        lines.append("- **Effect of more training movies**: ladder aggregation unavailable.")

    # False attractors
    fa_by_model = false_attractor_counts.get("by_model", {})
    if fa_by_model:
        bits = []
        for model, counts in sorted(fa_by_model.items()):
            rows = counts.get("n_false_attractor_rows_across_bundles", counts.get("n_rows_across_bundles", 0))
            uniq = counts.get("n_unique_false_attractor_tracks", counts.get("n_unique_tracks", 0))
            bits.append(f"{model}: {rows} bundle-rows / {uniq} unique tracks")
        lines.append(f"- **False-attractor behaviour**: {'; '.join(bits)}.")
    else:
        lines.append("- **False-attractor behaviour**: no false-attractor tracks detected.")

    lines.append(
        "- **Pooled model role**: pooled bundles are for production/inference on all movies; "
        "held-out validation should use ladder/LOMO folds, not pooled in-sample metrics."
    )
    lines.append("")
    return lines


def format_markdown_table(df: pd.DataFrame, *, max_rows: int = 50) -> str:
    if df is None or df.empty:
        return "_no rows_"
    view = df.head(max_rows)
    cols = [str(c) for c in view.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in view.iterrows():
        cells = []
        for c in cols:
            val = row[c]
            if isinstance(val, float):
                cells.append(f"{val:.4f}" if np.isfinite(val) else "")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    if len(df) > max_rows:
        lines.append(f"\n_({len(df) - max_rows} additional rows omitted)_")
    return "\n".join(lines)


def _compact_track_table(df: pd.DataFrame, *, kind: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if kind == "false_attractor":
        preferred = [
            "model",
            "movie",
            "candidate_cell_id",
            "bundle_name",
            "n_predicted_top1_assignments",
            "predicted_track_accuracy",
            "median_margin_top1",
            "track_error_type",
        ]
    else:
        preferred = [
            "model",
            "movie",
            "candidate_cell_id",
            "bundle_name",
            "n_manual_mother_events",
            "manual_track_recall",
            "n_predicted_top1_assignments",
            "track_error_type",
        ]
    cols = [c for c in preferred if c in df.columns]
    return df[cols] if cols else df


def build_slurm_report(
    *,
    header: dict[str, Any],
    ladder_aggregated: pd.DataFrame,
    lomo_train5: pd.DataFrame,
    model_comparison: pd.DataFrame,
    false_attractor_counts: dict[str, Any],
    under_recovered_counts: dict[str, Any],
    feature_importance: pd.DataFrame,
    untrained_margin_summary: pd.DataFrame | None = None,
    output_files: dict[str, str],
    verdict: dict[str, str],
    interpretation: list[str] | None = None,
    max_detail_rows: int = 10,
) -> str:
    sections = [
        "# Standard mother-assignment model training report",
        "",
        "## 1. Run configuration",
        "```json",
        json.dumps(header, indent=2, default=str),
        "```",
        "",
        "## 2. Training-size ladder (aggregated)",
        format_markdown_table(ladder_aggregated, max_rows=100),
        "",
        "_See `training_size_generalization.png` for the learning-curve plot._",
        "",
        "## 3. Train-size-5 LOMO summary",
        format_markdown_table(lomo_train5, max_rows=20),
        "",
        "## 4. Pairwise vs ExtraTrees (matched folds)",
        format_markdown_table(model_comparison, max_rows=20),
        "",
        "## 5. Untrained-feature margin calibration",
    ]
    if untrained_margin_summary is not None and not untrained_margin_summary.empty:
        sections.append(format_markdown_table(untrained_margin_summary, max_rows=20))
        sections.append(
            "\n_Full margin curves: `margin_calibration_untrained_equal_energy.csv`, "
            "`margin_calibration_untrained_bio_energy.csv`._"
        )
    else:
        sections.append("_untrained margin calibration not computed_")
    sections.extend(
        [
            "",
            "## 6. False-attractor summary",
        ]
    )

    fa_by_model = false_attractor_counts.get("by_model", {})
    if fa_by_model:
        fa_rows = []
        for model, counts in sorted(fa_by_model.items()):
            fa_rows.append(
                {
                    "model": model,
                    "n_false_attractor_rows_across_bundles": counts.get(
                        "n_false_attractor_rows_across_bundles", counts.get("n_rows_across_bundles", 0)
                    ),
                    "n_unique_false_attractor_tracks": counts.get(
                        "n_unique_false_attractor_tracks", counts.get("n_unique_tracks", 0)
                    ),
                }
            )
        sections.append(format_markdown_table(pd.DataFrame(fa_rows), max_rows=20))
    else:
        sections.append("_no false-attractor tracks_")

    top_fa = _compact_track_table(false_attractor_counts.get("top_tracks", pd.DataFrame()), kind="false_attractor")
    sections.extend(
        [
            "",
            f"### Top {max_detail_rows} false-attractor tracks",
            format_markdown_table(top_fa, max_rows=max_detail_rows),
            "",
            "## 7. Under-recovered summary",
        ]
    )

    ur_by_model = under_recovered_counts.get("by_model", {})
    if ur_by_model:
        ur_rows = []
        for model, counts in sorted(ur_by_model.items()):
            ur_rows.append(
                {
                    "model": model,
                    "n_under_recovered_rows_across_bundles": counts.get(
                        "n_under_recovered_rows_across_bundles", counts.get("n_rows_across_bundles", 0)
                    ),
                    "n_unique_under_recovered_tracks": counts.get(
                        "n_unique_under_recovered_tracks", counts.get("n_unique_tracks", 0)
                    ),
                }
            )
        sections.append(format_markdown_table(pd.DataFrame(ur_rows), max_rows=20))
    else:
        sections.append("_no under-recovered tracks_")

    top_ur = _compact_track_table(under_recovered_counts.get("top_tracks", pd.DataFrame()), kind="under_recovered")
    sections.extend(
        [
            "",
            f"### Top {max_detail_rows} under-recovered tracks",
            format_markdown_table(top_ur, max_rows=max_detail_rows),
            "",
            "## 8. ExtraTrees feature importance (top 15)",
            format_markdown_table(
                feature_importance.head(15) if not feature_importance.empty else feature_importance,
                max_rows=15,
            ),
            "",
            "## 9. Full detail CSV paths",
        ]
    )
    for name, path in output_files.items():
        sections.append(f"- **{name}**: `{path}`")

    sections.extend(
        [
            "",
            "## FINAL VERDICT",
            f"- **Best single held-out fold**: {verdict.get('best_single_heldout_fold', 'n/a')}",
            f"- **Best average train-size-5 model**: {verdict.get('best_avg_train5', 'n/a')}",
            f"- **Best event-weighted train-size-5 model**: {verdict.get('best_event_weighted_train5', 'n/a')}",
            f"- **Best pooled production bundle**: {verdict.get('best_pooled_production', 'n/a')}",
            f"- **Recommended thesis validation model**: {verdict.get('thesis_validation_model', 'n/a')}",
            f"- **Recommended production inference model**: {verdict.get('production_inference_model', 'n/a')}",
            f"- **False-attractor counts (rows / unique tracks)**: {verdict.get('false_attractors', 'n/a')}",
            f"- **Under-recovered counts (rows / unique tracks)**: {verdict.get('under_recovered', 'n/a')}",
        ]
    )
    if interpretation:
        sections.extend([""] + interpretation)
    return "\n".join(sections)
