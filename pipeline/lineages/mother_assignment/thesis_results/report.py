"""Markdown and LaTeX report generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import pandas as pd


def _load_pipeline_metrics_row(metrics_dir: Path) -> dict:
    """Load pooled pipeline / end-to-end metrics written beside model outputs."""
    metrics_dir = Path(metrics_dir)
    row: dict = {}
    summary_path = metrics_dir / "pipeline_metrics_summary.json"
    if summary_path.is_file():
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                row.update(payload)
        except Exception:
            pass
    e2e_path = metrics_dir / "e2e_recall.csv"
    if e2e_path.is_file():
        try:
            e2e = pd.read_csv(e2e_path)
            if not e2e.empty:
                row.update(e2e.iloc[0].to_dict())
        except Exception:
            pass
    recall_path = metrics_dir / "candidate_recall.csv"
    if recall_path.is_file():
        try:
            recall = pd.read_csv(recall_path)
            if not recall.empty and "candidate_recall" in recall.columns:
                row.setdefault("candidate_recall", recall["candidate_recall"].iloc[0])
        except Exception:
            pass
    if "candidate_recall" not in row and "training_candidate_recall" in row:
        row["candidate_recall"] = row["training_candidate_recall"]
    return row


def _format_interval_summary(summary: dict) -> str:
    rows: list[dict] = []
    for key, label in (("birth_to_birth", "birth → birth"), ("end_to_begin", "end → begin")):
        block = summary.get(key) or {}
        if not isinstance(block, dict) or int(block.get("n", 0) or 0) == 0:
            continue
        rows.append(
            {
                "interval_type": label,
                "n": int(block.get("n", 0)),
                "mean_h": block.get("mean_h"),
                "median_h": block.get("median_h"),
                "p90_h": block.get("p90_h"),
                "frac_above_literature_max": block.get("frac_above_literature_max"),
            }
        )
    if not rows:
        return "_No budding interval metrics available._"
    table = pd.DataFrame(rows)
    try:
        return table.to_markdown(index=False)
    except Exception:
        return "```\n" + table.to_string(index=False) + "\n```"


def _load_budding_interval_summary(metrics_dir: Path) -> dict:
    path = Path(metrics_dir) / "budding_interval_summary.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _format_metrics_table(row: dict, columns: list[str]) -> str:
    present = {k: row.get(k) for k in columns if k in row and pd.notna(row.get(k))}
    if not present:
        return "_No end-to-end metrics available._"
    table = pd.DataFrame([present])
    try:
        return table.to_markdown(index=False)
    except Exception:
        return "```\n" + table.to_string(index=False) + "\n```"


def write_per_model_comparison_report(
    *,
    report_dir: Path,
    pooled_df: pd.DataFrame,
    per_movie_df: pd.DataFrame,
    crop_detail: str,
    track_version: str,
) -> None:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Per-model comparison — {crop_detail} / {track_version}",
        "",
        "Pooled held-out metrics for each model family (equal-energy, pairwise, pseudo, hybrid, …).",
        "",
        "Headline **top-1** uses LOMO inference: one bundle per movie with exactly one movie",
        "held out (`holdout_1__mov*`). Pseudo production bundles (Q50/Q75/Q90, all movies",
        "trained) are reported separately as in-sample reference scores.",
        "",
        "## Pooled results by model",
        "",
    ]
    cols = [
        c
        for c in [
            "model_family",
            "model_label",
            "model_kind",
            "top1_accuracy",
            "top2_accuracy",
            "top3_accuracy",
            "candidate_recall",
            "bud_recall",
            "bud_f1",
            "e2e_top1",
            "e2e_top2",
            "hungarian_f1",
            "n_events",
        ]
        if c in pooled_df.columns
    ]
    show = pooled_df[cols] if cols else pooled_df
    try:
        lines.append(show.to_markdown(index=False))
    except Exception:
        lines.append("```\n" + show.to_string(index=False) + "\n```")

    e2e_cols = [
        c
        for c in [
            "model_family",
            "model_label",
            "bud_recall",
            "bud_f1",
            "candidate_recall",
            "top1_accuracy",
            "top2_accuracy",
            "e2e_top1",
            "e2e_top2",
        ]
        if c in pooled_df.columns
    ]
    prod_cols = [
        c
        for c in [
            "model_family",
            "model_label",
            "production_pseudo_threshold",
            "production_in_sample_top1",
            "production_n_events",
            "production_validation_type",
        ]
        if c in pooled_df.columns
    ]
    if (
        prod_cols
        and "production_in_sample_top1" in pooled_df.columns
        and pooled_df["production_in_sample_top1"].notna().any()
    ):
        prod_show = pooled_df[prod_cols].copy()
        lines.extend(
            [
                "",
                "## Production pseudo bundles (in-sample)",
                "",
                "_Full-movie self-supervised ExtraTrees trained on all detected events._",
                "",
            ]
        )
        try:
            lines.append(prod_show.to_markdown(index=False))
        except Exception:
            lines.append("```\n" + prod_show.to_string(index=False) + "\n```")

    if e2e_cols and any(c in pooled_df.columns for c in ("e2e_top1", "e2e_top2")):
        e2e_show = pooled_df[e2e_cols].copy()
        lines.extend(
            [
                "",
                "## End-to-end recall",
                "",
                "_bud_recall × candidate_recall × top-k (main pipeline alignment)._",
                "",
            ]
        )
        try:
            lines.append(e2e_show.to_markdown(index=False))
        except Exception:
            lines.append("```\n" + e2e_show.to_string(index=False) + "\n```")

    lines.extend(
        [
            "",
            "## Output paths",
            "",
            "- `../metrics/per_model_results.csv` — pooled row per model",
            "- `../metrics/per_model_per_movie_results.csv` — per-movie × model",
            "- `../figures/per_model_accuracy_comparison.png`",
            "- `../figures/per_model_per_movie_heatmap.png`",
            "",
            "## Per-model detail directories",
            "",
        ]
    )
    for _, row in pooled_df.iterrows():
        mf = row.get("model_family", "")
        lines.append(f"- **{row.get('model_label', mf)}**: `../models/{mf}/`")
    (report_dir / "per_model_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    try:
        show.to_latex(report_dir / "per_model_comparison.tex", index=False, float_format="%.3f")
    except Exception:
        show.to_csv(report_dir / "per_model_comparison.csv", index=False)


def write_condition_report(
    *,
    report_dir: Path,
    crop_detail: str,
    track_version: str,
    acc: Optional[pd.DataFrame] = None,
    skipped_jobs: Optional[pd.DataFrame] = None,
    figure_paths: Optional[List[str]] = None,
    model_family: Optional[str] = None,
    model_label: Optional[str] = None,
    metrics_dir: Optional[Path] = None,
) -> None:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    title = f"# Thesis results — {crop_detail} / {track_version}"
    if model_label or model_family:
        title += f" / {model_label or model_family}"
    lines = [
        title,
        "",
        "## Pooled accuracy",
        "",
    ]
    if acc is not None and not acc.empty:
        pooled = acc[acc["movie"] == "ALL"]
        if not pooled.empty:
            try:
                lines.append(pooled.to_markdown(index=False))
            except Exception:
                lines.append("```\n" + pooled.to_string(index=False) + "\n```")
        else:
            lines.append("_No pooled accuracy rows._")
    else:
        lines.append("_Accuracy table not available._")

    if metrics_dir is not None:
        interval_summary = _load_budding_interval_summary(metrics_dir)
        if interval_summary:
            lit_min = interval_summary.get("literature_range_min_min")
            lit_max = interval_summary.get("literature_range_max_min")
            lit_note = (
                f"_Literature reference: {lit_min}–{lit_max} min between budding events._"
                if lit_min is not None and lit_max is not None
                else "_Literature reference: 90–100 min between budding events._"
            )
            lines.extend(
                [
                    "",
                    "## Budding intervals",
                    "",
                    lit_note,
                    "",
                    _format_interval_summary(interval_summary),
                ]
            )

        pipeline_row = _load_pipeline_metrics_row(metrics_dir)
        lines.extend(
            [
                "",
                "## End-to-end recall",
                "",
                "_bud_recall × candidate_recall × top-k (main pipeline alignment)._",
                "",
                _format_metrics_table(
                    pipeline_row,
                    ["bud_recall", "candidate_recall", "e2e_top1", "e2e_top2"],
                ),
                "",
                "## Pipeline metrics (training + inference)",
                "",
                _format_metrics_table(
                    pipeline_row,
                    [
                        "training_candidate_recall",
                        "training_candidate_recall_anchor_shortlist",
                        "inference_top1_accuracy",
                        "inference_top2_accuracy",
                        "inference_top3_accuracy",
                        "inference_accuracy_single_candidate",
                        "inference_accuracy_multi_candidate",
                        "inference_n_single_candidate_events",
                        "inference_n_multi_candidate_events",
                    ],
                ),
            ]
        )

    lines.extend(["", "## Figures", ""])
    for fp in figure_paths or []:
        lines.append(f"- `{fp}`")
    if skipped_jobs is not None and not skipped_jobs.empty:
        try:
            skip_md = skipped_jobs.to_markdown(index=False)
        except Exception:
            skip_md = "```\n" + skipped_jobs.to_string(index=False) + "\n```"
        lines.extend(["", "## Skipped inference jobs", "", skip_md])
    (report_dir / "thesis_results_summary.md").write_text("\n".join(lines), encoding="utf-8")

    if acc is not None and not acc.empty:
        try:
            acc.to_latex(report_dir / "thesis_results_tables.tex", index=False, float_format="%.3f")
        except Exception:
            acc.to_csv(report_dir / "thesis_results_tables.csv", index=False)

    index_rows = [{"path": p, "crop_detail": crop_detail, "track_version": track_version} for p in (figure_paths or [])]
    pd.DataFrame(index_rows).to_csv(report_dir / "thesis_results_figure_index.csv", index=False)


def write_suite_metrics_summary(*, suite_out: Path, pooled_df: pd.DataFrame) -> None:
    """Write suite-wide markdown tables for e2e and accuracy across all conditions."""
    suite_out = Path(suite_out)
    if pooled_df.empty:
        return
    lines = [
        "# Thesis results — suite-wide metrics",
        "",
        "Pooled across all crop-detail × track-version conditions.",
        "",
        "Headline **top-1** is LOMO held-out (`holdout_k=1`: one movie held out per bundle).",
        "",
    ]
    if "top1_ci_low" in pooled_df.columns:
        lines.extend(
            [
                "_Bootstrap 95% CIs for top-1 when `--n-bootstrap` > 0._",
                "",
            ]
        )
    lines.extend(
        [
        "## Mother ranker accuracy (LOMO held-out)",
        "",
        ]
    )
    acc_cols = [
        c
        for c in [
            "crop_detail",
            "track_version",
            "model_family",
            "model_label",
            "n_events",
            "top1_accuracy",
            "top2_accuracy",
            "top3_accuracy",
            "candidate_recall",
            "hungarian_f1",
            "top1_ci_low",
            "top1_ci_high",
        ]
        if c in pooled_df.columns
    ]
    acc_show = pooled_df[acc_cols].sort_values(
        ["crop_detail", "track_version", "top1_accuracy"],
        ascending=[True, True, False],
        na_position="last",
    )
    try:
        lines.append(acc_show.to_markdown(index=False))
    except Exception:
        lines.append("```\n" + acc_show.to_string(index=False) + "\n```")

    e2e_cols = [
        c
        for c in [
            "crop_detail",
            "track_version",
            "model_family",
            "model_label",
            "bud_recall",
            "bud_f1",
            "candidate_recall",
            "top1_accuracy",
            "top2_accuracy",
            "e2e_top1",
            "e2e_top2",
        ]
        if c in pooled_df.columns
    ]
    if "e2e_top1" in pooled_df.columns:
        lines.extend(
            [
                "",
                "## End-to-end recall",
                "",
                "_bud_recall × candidate_recall × top-k._",
                "",
            ]
        )
        e2e_show = pooled_df[e2e_cols].sort_values(
            ["crop_detail", "track_version", "e2e_top1"],
            ascending=[True, True, False],
            na_position="last",
        )
        try:
            lines.append(e2e_show.to_markdown(index=False))
        except Exception:
            lines.append("```\n" + e2e_show.to_string(index=False) + "\n```")

    prod_cols = [
        c
        for c in [
            "crop_detail",
            "track_version",
            "model_family",
            "model_label",
            "production_pseudo_threshold",
            "production_in_sample_top1",
            "production_n_events",
        ]
        if c in pooled_df.columns
    ]
    if "production_in_sample_top1" in pooled_df.columns and pooled_df[
        "production_in_sample_top1"
    ].notna().any():
        lines.extend(
            [
                "",
                "## Production pseudo bundles (in-sample, all movies)",
                "",
            ]
        )
        prod_show = pooled_df[prod_cols].dropna(subset=["production_in_sample_top1"]).sort_values(
            ["crop_detail", "track_version", "production_pseudo_threshold"],
            ascending=[True, True, True],
        )
        try:
            lines.append(prod_show.to_markdown(index=False))
        except Exception:
            lines.append("```\n" + prod_show.to_string(index=False) + "\n```")

    (suite_out / "SUITE_METRICS.md").write_text("\n".join(lines), encoding="utf-8")


def write_suite_report(
    experiment_root: Path,
    condition_summaries: List[str],
) -> None:
    from .experiment import write_top_level_report

    write_top_level_report(experiment_root, summary_lines=condition_summaries)
