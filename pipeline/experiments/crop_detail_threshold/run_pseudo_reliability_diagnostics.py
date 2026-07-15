#!/usr/bin/env python3
"""
Reliability diagnostics for pseudo-label and hybrid LOMO predictions.

Evaluates track-level reliability, margin calibration, and model comparisons
using manual labels only (never pseudo-labels as ground truth).
"""

from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from pipeline.experiments.crop_detail_threshold.model_diagnostics import (
    BundleDiagnostics,
    compare_model_predictions,
    evaluate_bundle_predictions,
    evaluate_untrained_feature_baselines,
    format_markdown_table,
)
from pipeline.lineages.mother_assignment.models.data import (
    events_with_manual_present,
    load_candidate_table,
)
from pipeline.lineages.mother_assignment.models.feature_sets import get_feature_set
from pipeline.lineages.mother_assignment.validation.track_metrics import add_event_margins

logger = logging.getLogger(__name__)

DEFAULT_MODELS = [
    "equal_energy_teacher",
    "pseudo_extra_trees_Q50_hard",
    "supervised_extra_trees",
    "hybrid_Q75_w05",
    "hybrid_Q50_disagreement_w05",
]

MODEL_LABELS = {
    "equal_energy_teacher": "Equal-energy teacher",
    "pseudo_extra_trees_Q50_hard": "Pseudo ExtraTrees Q50 hard",
    "supervised_extra_trees": "Supervised ExtraTrees",
    "hybrid_Q75_w05": "Hybrid ExtraTrees Q75 w=0.5",
    "hybrid_Q50_disagreement_w05": "Hybrid disagreement-filtered Q50 w=0.5",
}

COMPARISONS = [
    ("pseudo_extra_trees_Q50_hard", "equal_energy_teacher", "Pseudo ET Q50 vs teacher"),
    ("pseudo_extra_trees_Q50_hard", "supervised_extra_trees", "Pseudo ET Q50 vs supervised ET"),
    ("hybrid_Q75_w05", "supervised_extra_trees", "Hybrid Q75 w=0.5 vs supervised ET"),
    ("hybrid_Q50_disagreement_w05", "supervised_extra_trees", "Hybrid disagreement vs supervised ET"),
]


def _normalize_predictions(df: pd.DataFrame, *, source: str) -> pd.DataFrame:
    out = df.copy()
    if "experiment_id" in out.columns:
        out["model_regime"] = out["experiment_id"].astype(str)
    elif "model_name" in out.columns:
        out["model_regime"] = out["model_name"].astype(str)
    else:
        raise ValueError(f"{source}: missing experiment_id or model_name")

    if "model_score" not in out.columns and "score" in out.columns:
        out["model_score"] = out["score"]
    if "pred_rank" not in out.columns and "rank" in out.columns:
        out["pred_rank"] = out["rank"]

    required = {"movie", "event_id", "candidate_cell_id", "model_score", "pred_rank", "is_manual_mother", "event_has_manual"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"{source}: missing columns {sorted(missing)}")

    out["movie"] = out["movie"].astype(str)
    out["event_id"] = pd.to_numeric(out["event_id"], errors="coerce").astype(int)
    out["candidate_cell_id"] = pd.to_numeric(out["candidate_cell_id"], errors="coerce").astype(int)
    out["prediction_source"] = source
    return out


def _load_prediction_sources(
    *,
    pseudo_predictions: Path | None,
    hybrid_predictions: Path | None,
    supervised_predictions: Path | None,
    teacher_predictions: Path | None,
    labelled_csv: Path,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    if pseudo_predictions and pseudo_predictions.exists():
        frames.append(_normalize_predictions(pd.read_csv(pseudo_predictions, low_memory=False), source="pseudo"))
    if hybrid_predictions and hybrid_predictions.exists():
        frames.append(_normalize_predictions(pd.read_csv(hybrid_predictions, low_memory=False), source="hybrid"))
    if supervised_predictions and supervised_predictions.exists():
        frames.append(
            _normalize_predictions(pd.read_csv(supervised_predictions, low_memory=False), source="supervised")
        )
    if teacher_predictions and teacher_predictions.exists():
        frames.append(_normalize_predictions(pd.read_csv(teacher_predictions, low_memory=False), source="teacher"))

    if not frames:
        raise ValueError("No prediction inputs found.")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["model_regime", "movie", "event_id", "candidate_cell_id"], keep="first")

    if "equal_energy_teacher" not in set(combined["model_regime"]):
        logger.warning("Deriving equal-energy teacher from labelled CSV.")
        labelled = events_with_manual_present(load_candidate_table(labelled_csv))
        feature_cols = get_feature_set("thesis_final_13", labelled.columns)
        teacher_diag = evaluate_untrained_feature_baselines(
            labelled, feature_cols, models=("untrained_equal_energy",)
        )["untrained_equal_energy"]
        teacher_pred = teacher_diag.predictions.copy()
        teacher_pred["model_regime"] = "equal_energy_teacher"
        teacher_pred["prediction_source"] = "derived_teacher"
        combined = pd.concat([combined, teacher_pred], ignore_index=True)

    return combined


def _margin_bins(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame()
    margins = events["margin_top1_top2"].dropna()
    if margins.empty:
        return pd.DataFrame()
    qs = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
    edges = [float(margins.quantile(q)) for q in qs]
    labels = ["Q0-Q25", "Q25-Q50", "Q50-Q75", "Q75-Q90", "Q90-Q100"]
    rows: list[dict[str, Any]] = []
    for i, label in enumerate(labels):
        lo, hi = edges[i], edges[i + 1]
        if i == len(labels) - 1:
            sel = events[(events["margin_top1_top2"] >= lo) & (events["margin_top1_top2"] <= hi)]
        else:
            sel = events[(events["margin_top1_top2"] >= lo) & (events["margin_top1_top2"] < hi)]
        rows.append(
            {
                "bin_label": label,
                "bin_lo": lo,
                "bin_hi": hi,
                "n_events": int(len(sel)),
                "top1_accuracy": float(sel["top1_correct"].mean()) if len(sel) else float("nan"),
                "mean_margin": float(sel["margin_top1_top2"].mean()) if len(sel) else float("nan"),
                "median_margin": float(sel["margin_top1_top2"].median()) if len(sel) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _track_summary_row(model_regime: str, diag: BundleDiagnostics) -> dict[str, Any]:
    pt = diag.per_track_reliability
    if pt.empty:
        vc: dict[str, int] = {}
        cc: dict[str, int] = {}
    else:
        vc = pt["track_error_type"].value_counts().to_dict()
        cc = pt["combined_track_class"].value_counts().to_dict()
    return {
        "model_regime": model_regime,
        "model_label": MODEL_LABELS.get(model_regime, model_regime),
        "n_reliable_repeated_mother": vc.get("reliable_repeated_mother", 0),
        "n_false_attractor": vc.get("false_attractor", 0),
        "n_under_recovered_true_mother": vc.get("under_recovered_true_mother", 0),
        "n_mixed_or_ambiguous": vc.get("mixed_or_ambiguous", 0),
        "n_rare_or_insufficient_data": vc.get("rare_or_insufficient_data", 0),
        "n_high_confidence_repeated_mother": cc.get("high_confidence_repeated_mother", 0),
        "n_false_attractor_margin_aware": cc.get("false_attractor_margin_aware", 0),
    }


def _compare_with_disagreement(
    pred_a: pd.DataFrame,
    pred_b: pd.DataFrame,
    *,
    model_a: str,
    model_b: str,
    comparison_name: str,
) -> dict[str, Any]:
    cmp_df = compare_model_predictions(pred_a, pred_b, model_a="a", model_b="b")
    all_row = cmp_df.loc[cmp_df["validation_movie"] == "ALL"].iloc[0].to_dict() if not cmp_df.empty else {}

    ev_a = add_event_margins(pred_a)
    ev_b = add_event_margins(pred_b)
    top_a = ev_a[["movie", "event_id", "top1_candidate_cell_id", "top1_correct"]].rename(
        columns={"top1_candidate_cell_id": "top1_a", "top1_correct": "correct_a"}
    )
    top_b = ev_b[["movie", "event_id", "top1_candidate_cell_id", "top1_correct"]].rename(
        columns={"top1_candidate_cell_id": "top1_b", "top1_correct": "correct_b"}
    )
    merged = top_a.merge(top_b, on=["movie", "event_id"], how="inner")
    disagree = merged[merged["top1_a"] != merged["top1_b"]]
    n_disagree = int(len(disagree))
    a_acc_dis = float(disagree["correct_a"].mean()) if n_disagree else float("nan")
    b_acc_dis = float(disagree["correct_b"].mean()) if n_disagree else float("nan")

    return {
        "comparison": comparison_name,
        "model_a": model_a,
        "model_b": model_b,
        "both_correct": int(all_row.get("both_correct", 0)),
        "a_only_correct": int(all_row.get("a_only", 0)),
        "b_only_correct": int(all_row.get("b_only", 0)),
        "both_wrong": int(all_row.get("both_wrong", 0)),
        "net_gain_a_over_b": int(all_row.get("a_only", 0)) - int(all_row.get("b_only", 0)),
        "disagreement_events": n_disagree,
        "a_accuracy_on_disagreements": a_acc_dis,
        "b_accuracy_on_disagreements": b_acc_dis,
    }


def _calibration_rows(model_regime: str, diag: BundleDiagnostics) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cal = diag.confidence_calibration
    if cal.empty:
        return rows
    qpart = cal.dropna(subset=["threshold_type"]) if "threshold_type" in cal.columns else pd.DataFrame()
    for _, r in qpart.iterrows():
        rows.append(
            {
                "model_regime": model_regime,
                "model_label": MODEL_LABELS.get(model_regime, model_regime),
                "threshold_type": r.get("threshold_type"),
                "threshold_value": r.get("threshold_value"),
                "n_auto_assigned_events": r.get("n_auto_assigned_events"),
                "coverage_fraction": r.get("coverage_fraction"),
                "top1_accuracy_auto": r.get("top1_accuracy_auto"),
            }
        )
    return rows


def _build_interpretation(summary: pd.DataFrame, comparisons: pd.DataFrame) -> list[str]:
    lines = ["## Final interpretation", ""]

    def _row(regime: str) -> pd.Series | None:
        sub = summary[summary["model_regime"] == regime]
        return sub.iloc[0] if len(sub) else None

    teacher = _row("equal_energy_teacher")
    pseudo = _row("pseudo_extra_trees_Q50_hard")
    supervised = _row("supervised_extra_trees")
    hybrid = _row("hybrid_Q75_w05")
    hybrid_safe = _row("hybrid_Q50_disagreement_w05")

    if teacher is not None and pseudo is not None:
        fa_t, fa_p = int(teacher["n_false_attractor"]), int(pseudo["n_false_attractor"])
        lines.append(
            f"1. **Pseudo-only vs teacher**: top-1 {pseudo['top1_accuracy']:.3f} vs {teacher['top1_accuracy']:.3f}; "
            f"false attractors {fa_p} vs {fa_t} "
            f"({'improved' if fa_p <= fa_t else 'worse'} track reliability)."
        )
    if pseudo is not None and supervised is not None:
        fa_p, fa_s = int(pseudo["n_false_attractor"]), int(supervised["n_false_attractor"])
        lines.append(
            f"2. **Pseudo-only vs supervised**: false attractors {fa_p} vs {fa_s} "
            f"({'fewer than' if fa_p < fa_s else 'not fewer than'} supervised)."
        )
    if hybrid is not None and supervised is not None:
        fa_h, fa_s = int(hybrid["n_false_attractor"]), int(supervised["n_false_attractor"])
        hc_h, hc_s = int(hybrid["n_high_confidence_repeated_mother"]), int(supervised["n_high_confidence_repeated_mother"])
        lines.append(
            f"3. **Hybrid Q75 vs supervised**: top-1 {hybrid['top1_accuracy']:.3f} vs {supervised['top1_accuracy']:.3f}; "
            f"false attractors {fa_h} vs {fa_s}; high-confidence repeated mothers {hc_h} vs {hc_s}."
        )
    if hybrid_safe is not None and hybrid is not None and supervised is not None:
        lines.append(
            f"4. **Disagreement-filtered hybrid vs Q75 hybrid**: top-1 {hybrid_safe['top1_accuracy']:.3f} vs "
            f"{hybrid['top1_accuracy']:.3f}; false attractors {int(hybrid_safe['n_false_attractor'])} vs "
            f"{int(hybrid['n_false_attractor'])}."
        )

    # recommendations
    best_top1 = summary.loc[summary["top1_accuracy"].idxmax()] if not summary.empty else None
    best_fa = summary.loc[summary["n_false_attractor"].idxmin()] if not summary.empty else None
    lines.extend(["", "5. **Recommended use:**"])
    if best_top1 is not None:
        lines.append(f"   - Full-coverage inference: {best_top1['model_label']} (top-1 {best_top1['top1_accuracy']:.3f})")
    if hybrid is not None:
        q75_auto = hybrid.get("Q75_top1_accuracy_auto", np.nan)
        lines.append(
            f"   - High-confidence auto-assignment: Hybrid Q75 w=0.5 "
            f"(Q75 auto-accuracy {q75_auto:.3f} at coverage {hybrid.get('Q75_coverage', np.nan):.3f})"
            if np.isfinite(q75_auto)
            else "   - High-confidence auto-assignment: Hybrid Q75 w=0.5"
        )
    lines.append("   - Manual review queue: events below model-specific Q50 margin.")
    if pseudo is not None and teacher is not None and float(pseudo["top1_accuracy"]) > float(teacher["top1_accuracy"]):
        lines.append(
            "   - Self-supervised thesis claim: pseudo-only ExtraTrees improves event-level top-1 over equal-energy teacher; "
            "track-level reliability should be checked against supervised/hybrid models."
        )
    if best_fa is not None and hybrid is not None and int(hybrid["n_false_attractor"]) <= int(supervised["n_false_attractor"] if supervised is not None else 999):
        lines.append(
            f"   - Strongest final model candidate: Hybrid Q75 w=0.5 if false-attractor count remains <= supervised."
        )
    lines.append("")
    return lines


def run_pseudo_reliability_diagnostics(
    *,
    labelled_csv: Path,
    out_dir: Path,
    pseudo_predictions: Path | None = None,
    hybrid_predictions: Path | None = None,
    supervised_predictions: Path | None = None,
    teacher_predictions: Path | None = None,
    models_to_report: Sequence[str] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    models = list(models_to_report or DEFAULT_MODELS)

    combined = _load_prediction_sources(
        pseudo_predictions=pseudo_predictions,
        hybrid_predictions=hybrid_predictions,
        supervised_predictions=supervised_predictions,
        teacher_predictions=teacher_predictions,
        labelled_csv=labelled_csv,
    )

    available = set(combined["model_regime"].unique())
    missing = [m for m in models if m not in available]
    for m in missing:
        logger.warning("Model regime %s not found in predictions; skipping.", m)
    models = [m for m in models if m in available]
    if not models:
        raise ValueError("No requested model regimes available in prediction inputs.")

    diagnostics: dict[str, BundleDiagnostics] = {}
    event_rows: list[dict[str, Any]] = []
    per_movie_frames: list[pd.DataFrame] = []
    per_track_frames: list[pd.DataFrame] = []
    track_summary_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    margin_bin_frames: list[pd.DataFrame] = []
    false_attr_frames: list[pd.DataFrame] = []
    under_frames: list[pd.DataFrame] = []

    for regime in models:
        pred = combined[combined["model_regime"] == regime].copy()
        pred = pred[pred["event_has_manual"] == 1].copy()
        diag = evaluate_bundle_predictions(pred)
        diagnostics[regime] = diag

        em = diag.event_metrics
        row = {
            "model_regime": regime,
            "model_label": MODEL_LABELS.get(regime, regime),
            "n_events": em.get("n_events"),
            "top1_accuracy": em.get("top1_accuracy"),
            "top2_accuracy": em.get("top2_accuracy"),
            "top3_accuracy": em.get("top3_accuracy"),
            "mean_candidates_per_event": em.get("mean_candidates_per_event"),
        }
        cal = diag.confidence_calibration
        if not cal.empty and "threshold_type" in cal.columns:
            for tag in ("Q50", "Q75", "Q90", "Q95"):
                sub = cal.loc[cal["threshold_type"] == f"quantile_{tag}"]
                if not sub.empty:
                    row[f"{tag}_coverage"] = float(sub.iloc[0]["coverage_fraction"])
                    row[f"{tag}_top1_accuracy_auto"] = float(sub.iloc[0]["top1_accuracy_auto"])
        event_rows.append(row)
        track_summary_rows.append(_track_summary_row(regime, diag))

        pm = diag.per_movie_metrics.copy()
        if not pm.empty:
            pm["model_regime"] = regime
            pm["model_label"] = MODEL_LABELS.get(regime, regime)
            per_movie_frames.append(pm)

        pt = diag.per_track_reliability.copy()
        if not pt.empty:
            pt["model_regime"] = regime
            pt["model_label"] = MODEL_LABELS.get(regime, regime)
            per_track_frames.append(pt)

        calibration_rows.extend(_calibration_rows(regime, diag))
        mb = _margin_bins(diag.events_with_margins)
        if not mb.empty:
            mb["model_regime"] = regime
            mb["model_label"] = MODEL_LABELS.get(regime, regime)
            margin_bin_frames.append(mb)

        fa = diag.false_attractor_tracks.copy()
        if not fa.empty:
            fa["model_regime"] = regime
            per_track_cols = [c for c in fa.columns if c in pt.columns]
            if "n_predicted_top1_assignments" in fa.columns:
                fa["false_positive_assignments"] = (
                    fa["n_predicted_top1_assignments"] - fa.get("n_correct_top1_assignments", 0)
                )
            false_attr_frames.append(fa)

        ur = diag.under_recovered_tracks.copy()
        if not ur.empty:
            ur["model_regime"] = regime
            if "n_manual_mother_events" in ur.columns and "n_manual_recovered_top1" in ur.columns:
                ur["missed_true_events"] = ur["n_manual_mother_events"] - ur["n_manual_recovered_top1"]
            under_frames.append(ur)

    event_metrics = pd.DataFrame(event_rows)
    summary = event_metrics.merge(pd.DataFrame(track_summary_rows), on=["model_regime", "model_label"], how="left")

    comparison_rows = []
    for model_a, model_b, name in COMPARISONS:
        if model_a not in diagnostics or model_b not in diagnostics:
            logger.warning("Skipping comparison %s: missing model.", name)
            continue
        comparison_rows.append(
            _compare_with_disagreement(
                diagnostics[model_a].predictions,
                diagnostics[model_b].predictions,
                model_a=model_a,
                model_b=model_b,
                comparison_name=name,
            )
        )
    comparisons = pd.DataFrame(comparison_rows)

    per_movie = pd.concat(per_movie_frames, ignore_index=True) if per_movie_frames else pd.DataFrame()
    per_track = pd.concat(per_track_frames, ignore_index=True) if per_track_frames else pd.DataFrame()
    calibration = pd.DataFrame(calibration_rows)
    margin_bins = pd.concat(margin_bin_frames, ignore_index=True) if margin_bin_frames else pd.DataFrame()

    false_attr = pd.concat(false_attr_frames, ignore_index=True) if false_attr_frames else pd.DataFrame()
    if not false_attr.empty and "false_positive_assignments" in false_attr.columns:
        false_attr = false_attr.sort_values("false_positive_assignments", ascending=False)
    under = pd.concat(under_frames, ignore_index=True) if under_frames else pd.DataFrame()
    if not under.empty and "missed_true_events" in under.columns:
        under = under.sort_values("missed_true_events", ascending=False)

    paths = {
        "pseudo_reliability_event_metrics.csv": out_dir / "pseudo_reliability_event_metrics.csv",
        "pseudo_reliability_per_movie_metrics.csv": out_dir / "pseudo_reliability_per_movie_metrics.csv",
        "pseudo_reliability_per_track.csv": out_dir / "pseudo_reliability_per_track.csv",
        "pseudo_reliability_track_summary.csv": out_dir / "pseudo_reliability_track_summary.csv",
        "pseudo_reliability_confidence_calibration.csv": out_dir / "pseudo_reliability_confidence_calibration.csv",
        "pseudo_reliability_margin_bins.csv": out_dir / "pseudo_reliability_margin_bins.csv",
        "pseudo_reliability_false_attractors.csv": out_dir / "pseudo_reliability_false_attractors.csv",
        "pseudo_reliability_under_recovered.csv": out_dir / "pseudo_reliability_under_recovered.csv",
        "pseudo_reliability_model_comparisons.csv": out_dir / "pseudo_reliability_model_comparisons.csv",
    }
    event_metrics.to_csv(paths["pseudo_reliability_event_metrics.csv"], index=False)
    per_movie.to_csv(paths["pseudo_reliability_per_movie_metrics.csv"], index=False)
    per_track.to_csv(paths["pseudo_reliability_per_track.csv"], index=False)
    summary.to_csv(paths["pseudo_reliability_track_summary.csv"], index=False)
    calibration.to_csv(paths["pseudo_reliability_confidence_calibration.csv"], index=False)
    margin_bins.to_csv(paths["pseudo_reliability_margin_bins.csv"], index=False)
    false_attr.to_csv(paths["pseudo_reliability_false_attractors.csv"], index=False)
    under.to_csv(paths["pseudo_reliability_under_recovered.csv"], index=False)
    comparisons.to_csv(paths["pseudo_reliability_model_comparisons.csv"], index=False)

    report_lines = [
        "# Pseudo-label and hybrid reliability diagnostics",
        "",
        f"Labelled CSV: `{labelled_csv}`",
        "",
        "## Overall accuracy",
        format_markdown_table(
            summary[
                [
                    "model_label",
                    "n_events",
                    "top1_accuracy",
                    "top2_accuracy",
                    "top3_accuracy",
                    "n_false_attractor",
                    "n_under_recovered_true_mother",
                    "n_high_confidence_repeated_mother",
                    "Q75_top1_accuracy_auto",
                ]
            ].rename(columns={"Q75_top1_accuracy_auto": "Q75_auto_top1"}),
            max_rows=20,
        ),
        "",
        "## Per-movie accuracy",
        format_markdown_table(per_movie, max_rows=40),
        "",
        "## Track reliability summary",
        format_markdown_table(
            summary[
                [
                    "model_label",
                    "n_reliable_repeated_mother",
                    "n_false_attractor",
                    "n_under_recovered_true_mother",
                    "n_high_confidence_repeated_mother",
                    "n_false_attractor_margin_aware",
                ]
            ],
            max_rows=20,
        ),
        "",
        "## Confidence calibration (quantile thresholds)",
        format_markdown_table(calibration, max_rows=30),
        "",
        "## Direct comparisons",
        format_markdown_table(comparisons, max_rows=20),
        "",
        "## False-attractor examples (top 20)",
        format_markdown_table(false_attr.head(20), max_rows=20),
        "",
        "## Under-recovered examples (top 20)",
        format_markdown_table(under.head(20), max_rows=20),
        "",
    ]
    report_lines.extend(_build_interpretation(summary, comparisons))
    for name, path in paths.items():
        report_lines.append(f"- `{path}`")

    report_path = out_dir / "PSEUDO_RELIABILITY_REPORT.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(summary[["model_label", "top1_accuracy", "n_false_attractor", "n_under_recovered_true_mother", "n_high_confidence_repeated_mother", "Q75_top1_accuracy_auto"]].to_string(index=False))
    print(f"\nReport: {report_path}")
    return report_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labelled-csv", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pseudo-predictions", type=Path, default=None)
    p.add_argument("--hybrid-predictions", type=Path, default=None)
    p.add_argument("--supervised-predictions", type=Path, default=None)
    p.add_argument("--teacher-predictions", type=Path, default=None)
    p.add_argument("--models-to-report", nargs="*", default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=pd.errors.DtypeWarning)
        run_pseudo_reliability_diagnostics(
            labelled_csv=args.labelled_csv,
            out_dir=args.out,
            pseudo_predictions=args.pseudo_predictions,
            hybrid_predictions=args.hybrid_predictions,
            supervised_predictions=args.supervised_predictions,
            teacher_predictions=args.teacher_predictions,
            models_to_report=args.models_to_report,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
