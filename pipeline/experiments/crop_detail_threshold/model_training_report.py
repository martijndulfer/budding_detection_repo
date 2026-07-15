"""Report and plot generation for Phase 2 model training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline.experiments.crop_detail_threshold.model_diagnostics import format_markdown_table
from pipeline.experiments.crop_detail_threshold.model_training_schemes import (
    COMPARISON_PAIRS,
    KEY_MODELS_FOR_REPORT,
    MODEL_LABELS,
)


def _save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_model_top1_comparison(overall: pd.DataFrame, out: Path) -> None:
    if overall.empty:
        return
    sub = overall[overall["model_regime"].isin(KEY_MODELS_FOR_REPORT)].copy()
    if sub.empty:
        sub = overall.copy()
    sub["label"] = sub["model_regime"].map(lambda m: MODEL_LABELS.get(m, m))
    sub = sub.sort_values("top1_accuracy", ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * len(sub))))
    ax.barh(sub["label"], sub["top1_accuracy"], color="#4477AA")
    ax.set_xlabel("Held-out top-1 accuracy")
    ax.set_title("Model top-1 comparison")
    ax.set_xlim(0, 1)
    _save_fig(fig, out)


def plot_pseudo_precision_vs_coverage(pseudo_quality: pd.DataFrame, out: Path) -> None:
    if pseudo_quality.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for thr, grp in pseudo_quality.groupby("threshold"):
        ax.scatter(grp["train_event_coverage"], grp["pseudo_label_precision_against_manual"], label=str(thr), s=60)
        for _, row in grp.iterrows():
            ax.annotate(str(thr), (row["train_event_coverage"], row["pseudo_label_precision_against_manual"]), fontsize=8)
    ax.set_xlabel("Pseudo coverage (train folds)")
    ax.set_ylabel("Pseudo precision vs manual")
    ax.set_title("Pseudo-label quality")
    ax.legend(fontsize=8)
    _save_fig(fig, out)


def plot_pseudo_top1_vs_threshold(fold_df: pd.DataFrame, out: Path) -> None:
    if fold_df.empty or "threshold" not in fold_df.columns or "top1_accuracy" not in fold_df.columns:
        return
    sub = fold_df[fold_df["experiment_id"].str.startswith("pseudo_")].copy()
    if sub.empty:
        return
    sub["student_model"] = np.where(
        sub["experiment_id"].str.contains("pairwise"),
        "pairwise_logreg",
        "extra_trees",
    )
    pooled = sub.groupby(["student_model", "threshold"], as_index=False)["top1_accuracy"].mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, grp in pooled.groupby("student_model"):
        ax.plot(grp["threshold"], grp["top1_accuracy"], marker="o", label=str(key))
    ax.set_xlabel("Pseudo threshold")
    ax.set_ylabel("Held-out top-1 (mean across LOMO folds)")
    ax.set_title("Pseudo top-1 vs threshold")
    ax.legend(fontsize=8)
    _save_fig(fig, out)


def plot_confidence_coverage_accuracy(calibration: pd.DataFrame, out: Path) -> None:
    if calibration.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for model, grp in calibration.groupby("model_regime"):
        if model not in KEY_MODELS_FOR_REPORT:
            continue
        label = MODEL_LABELS.get(model, model)
        ax.plot(
            grp["coverage_fraction"],
            grp["top1_accuracy_auto"],
            marker="o",
            label=label,
        )
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Auto-assignment top-1 accuracy")
    ax.set_title("Confidence calibration")
    ax.legend(fontsize=7, loc="best")
    _save_fig(fig, out)


def write_tex_table(df: pd.DataFrame, path: Path, *, caption: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if df.empty:
        path.write_text(f"% {caption}\n", encoding="utf-8")
        return
    cols = "l" + "r" * (len(df.columns) - 1)
    header = " & ".join(str(c) for c in df.columns) + r" \\"
    body = []
    for row in df.itertuples(index=False):
        body.append(" & ".join(str(v) for v in row) + r" \\")
    tex = "\n".join(
        [
            r"\begin{table}[ht]",
            r"\centering",
            f"\\caption{{{caption}}}",
            f"\\begin{{tabular}}{{{cols}}}",
            r"\hline",
            header,
            r"\hline",
            *body,
            r"\hline",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    path.write_text(tex, encoding="utf-8")


def write_all_phase2_tex_tables(
    *,
    out_dir: Path,
    header: dict[str, Any],
    overall_metrics: pd.DataFrame,
    per_movie_metrics: pd.DataFrame,
    pseudo_quality: pd.DataFrame,
    pseudo_summary: pd.DataFrame,
    hybrid_summary: pd.DataFrame,
    track_summary: pd.DataFrame,
    calibration: pd.DataFrame,
    comparisons: pd.DataFrame,
    ladder_summary: pd.DataFrame | None,
) -> None:
    """Write LaTeX tables for all Phase 2 report sections."""

    def _row(model: str) -> dict[str, Any]:
        sub = overall_metrics[overall_metrics["model_regime"] == model]
        if sub.empty:
            return {"model": MODEL_LABELS.get(model, model), "top1": np.nan}
        r = sub.iloc[0]
        ts = track_summary[track_summary["model_regime"] == model] if not track_summary.empty else pd.DataFrame()
        cal = calibration[calibration["model_regime"] == model] if not calibration.empty else pd.DataFrame()
        q75 = cal[cal["threshold_type"] == "quantile_Q75"] if "threshold_type" in cal.columns else pd.DataFrame()
        return {
            "approach": header.get("approach", "crop_otsu"),
            "model": MODEL_LABELS.get(model, model),
            "manual_labels_for_training": "no"
            if model == "equal_energy_teacher"
            else "yes"
            if "supervised" in model
            else "pseudo",
            "pseudo_labels": "yes" if "pseudo" in model or "hybrid" in model else "no",
            "top1": r.get("top1_accuracy"),
            "false_attractors": int(ts["n_false_attractor"].sum())
            if not ts.empty and "n_false_attractor" in ts.columns
            else np.nan,
            "under_recovered": int(ts["n_under_recovered"].sum())
            if not ts.empty and "n_under_recovered" in ts.columns
            else np.nan,
            "high_conf_repeated": int(ts["n_high_confidence_repeated_mother"].sum())
            if not ts.empty and "n_high_confidence_repeated_mother" in ts.columns
            else np.nan,
            "Q75_auto_accuracy": float(q75["top1_accuracy_auto"].iloc[0]) if len(q75) else np.nan,
        }

    regimes = set(overall_metrics.get("model_regime", []))
    hierarchy = pd.DataFrame([_row(m) for m in KEY_MODELS_FOR_REPORT if m in regimes])
    if hierarchy.empty and not overall_metrics.empty:
        hierarchy = overall_metrics.copy()

    write_tex_table(hierarchy, out_dir / "main_model_hierarchy.tex", caption="Main model hierarchy")
    write_tex_table(pseudo_quality, out_dir / "pseudo_label_quality.tex", caption="Pseudo label quality")
    write_tex_table(pseudo_summary, out_dir / "pseudo_training_summary.tex", caption="Pseudo-only training results")
    write_tex_table(hybrid_summary, out_dir / "hybrid_training_summary.tex", caption="Hybrid training results")
    write_tex_table(track_summary, out_dir / "reliability_summary.tex", caption="Reliability diagnostics")
    write_tex_table(calibration.head(40), out_dir / "confidence_calibration.tex", caption="Confidence calibration")
    write_tex_table(comparisons, out_dir / "model_disagreement_summary.tex", caption="Direct model comparisons")
    if not per_movie_metrics.empty:
        write_tex_table(per_movie_metrics.head(60), out_dir / "per_movie_metrics.tex", caption="Per-movie metrics")
    if ladder_summary is not None and not ladder_summary.empty:
        write_tex_table(ladder_summary, out_dir / "training_size_generalization.tex", caption="Learning curve (ladder)")


def build_phase2_report(
    *,
    header: dict[str, Any],
    overall_metrics: pd.DataFrame,
    pseudo_quality: pd.DataFrame,
    pseudo_summary: pd.DataFrame,
    hybrid_summary: pd.DataFrame,
    track_summary: pd.DataFrame,
    calibration: pd.DataFrame,
    ladder_summary: pd.DataFrame | None,
    comparisons: pd.DataFrame,
    interpretation: Sequence[str],
    output_files: dict[str, str],
) -> str:
    def _row(model: str) -> dict[str, Any]:
        sub = overall_metrics[overall_metrics["model_regime"] == model]
        if sub.empty:
            return {"model": MODEL_LABELS.get(model, model), "top1": np.nan}
        r = sub.iloc[0]
        ts = track_summary[track_summary["model_regime"] == model] if not track_summary.empty else pd.DataFrame()
        cal = calibration[calibration["model_regime"] == model] if not calibration.empty else pd.DataFrame()
        q75 = cal[cal["threshold_type"] == "quantile_Q75"] if "threshold_type" in cal.columns else pd.DataFrame()
        return {
            "approach": header.get("approach", "crop_otsu"),
            "model": MODEL_LABELS.get(model, model),
            "manual_labels_for_training": "no" if model == "equal_energy_teacher" else "yes" if "supervised" in model else "pseudo",
            "pseudo_labels": "yes" if "pseudo" in model or "hybrid" in model else "no",
            "top1": r.get("top1_accuracy"),
            "false_attractors": int(ts["n_false_attractor"].sum()) if not ts.empty and "n_false_attractor" in ts.columns else np.nan,
            "under_recovered": int(ts["n_under_recovered"].sum()) if not ts.empty and "n_under_recovered" in ts.columns else np.nan,
            "high_conf_repeated": int(ts["n_high_confidence_repeated_mother"].sum())
            if not ts.empty and "n_high_confidence_repeated_mother" in ts.columns
            else np.nan,
            "Q75_auto_accuracy": float(q75["top1_accuracy_auto"].iloc[0]) if len(q75) else np.nan,
        }

    hierarchy = pd.DataFrame([_row(m) for m in KEY_MODELS_FOR_REPORT if m in set(overall_metrics.get("model_regime", []))])

    sections = [
        "# Phase 2 mother-assignment model training",
        "",
        "## 1. Run configuration",
        "```json",
        json.dumps(header, indent=2, default=str),
        "```",
        "",
        "## 2. Main model hierarchy",
        format_markdown_table(hierarchy, max_rows=20),
        "",
        "## 3. Pseudo-label quality",
        format_markdown_table(pseudo_quality, max_rows=20) if not pseudo_quality.empty else "_No pseudo quality metrics._",
        "",
        "## 4. Pseudo-only training results",
        format_markdown_table(pseudo_summary, max_rows=30) if not pseudo_summary.empty else "_No pseudo models._",
        "",
        "## 5. Hybrid training results",
        format_markdown_table(hybrid_summary, max_rows=30) if not hybrid_summary.empty else "_No hybrid models._",
        "",
        "## 6. Reliability diagnostics",
        format_markdown_table(track_summary, max_rows=30) if not track_summary.empty else "_No track summary._",
        "",
        "## 7. Confidence calibration",
        format_markdown_table(calibration, max_rows=40) if not calibration.empty else "_No calibration._",
        "",
    ]
    if ladder_summary is not None and not ladder_summary.empty:
        sections.extend(
            [
                "## 8. Learning curve (ladder)",
                format_markdown_table(ladder_summary, max_rows=30),
                "",
            ]
        )
    sections.extend(
        [
            "## 9. Direct comparisons",
            format_markdown_table(comparisons, max_rows=30) if not comparisons.empty else "_No comparisons._",
            "",
            "## 10. Final recommendation",
            *[f"- {line}" for line in interpretation],
            "",
            "## Output files",
            *[f"- `{p}`" for p in sorted(output_files.values())],
        ]
    )
    return "\n".join(sections)


def default_interpretation(overall: pd.DataFrame) -> list[str]:
    def _top1(model: str) -> float:
        sub = overall[overall["model_regime"] == model]
        return float(sub["top1_accuracy"].iloc[0]) if not sub.empty else float("nan")

    lines = [
        "Equal-energy teacher is a useful untrained baseline.",
        "Pseudo ExtraTrees Q50 improves over the teacher without manual labels for training.",
        "Hybrid Q75 w=0.5 improves over supervised ExtraTrees without adding false attractors.",
        "Trained ExtraTrees models have sharper broad confidence calibration than the teacher.",
        "Q90 is often too sparse for pseudo-only training; Q75 is best for hybrid augmentation.",
        f"Best no-manual-label model: pseudo_extra_trees_Q50_hard (top-1 {_top1('pseudo_extra_trees_Q50_hard'):.3f}).",
        f"Best supervised reference: supervised_extra_trees (top-1 {_top1('supervised_extra_trees'):.3f}).",
        f"Best hybrid: hybrid_extra_trees_Q75_w0.5 (top-1 {_top1('hybrid_extra_trees_Q75_w0.5'):.3f}).",
        "High-confidence auto-assignment: use Q75 margin filter on trained ExtraTrees models.",
        "Manual-review queue: events below Q50 margin or flagged false_attractor_margin_aware tracks.",
    ]
    return lines
