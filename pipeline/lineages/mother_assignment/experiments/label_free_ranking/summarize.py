"""Summarize label-free ranking experiment outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_suite_report(
    summary: pd.DataFrame,
    out_path: Path,
    *,
    config_path: Path | None = None,
) -> None:
    """Write a markdown comparison table for the experiment suite."""
    lines = [
        "# Label-free mother ranking experiment matrix",
        "",
        "Comparison of supervised, untrained biological energy, and self-supervised",
        "consistency models on the same candidate-feature tables.",
        "",
    ]
    if config_path is not None:
        lines.extend(
            [
                f"Config: `{config_path}`",
                "",
            ]
        )

    if summary.empty:
        lines.append("_No summary rows found._")
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    all_rows = summary[summary["test_movie"] == "ALL"].copy()
    if all_rows.empty:
        lines.append("_No ALL-movie summary rows found._")
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    cols = [
        "experiment_id",
        "model",
        "feature_set",
        "uses_manual_labels",
        "n_events",
        "mean_candidates_per_event",
        "top1_accuracy",
        "top2_accuracy",
        "top3_accuracy",
        "strict_top1_estimate",
    ]
    present = [c for c in cols if c in all_rows.columns]
    table = all_rows[present].sort_values(
        by=["uses_manual_labels", "top1_accuracy"],
        ascending=[False, False],
    )

    lines.extend(
        [
            "## Overall LOMO top-k accuracy (ALL movies)",
            "",
            _markdown_table(table),
            "",
            "## Per held-out movie",
            "",
        ]
    )

    by_movie = summary[summary["test_movie"] != "ALL"].copy()
    if by_movie.empty:
        lines.append("_No per-movie rows found._")
    else:
        movie_cols = [
            "experiment_id",
            "test_movie",
            "top1_accuracy",
            "top2_accuracy",
            "top3_accuracy",
            "n_events",
        ]
        movie_present = [c for c in movie_cols if c in by_movie.columns]
        movie_table = by_movie[movie_present].sort_values(
            by=["experiment_id", "test_movie"],
            ascending=[True, True],
        )
        lines.append(_markdown_table(movie_table))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _markdown_table(df: pd.DataFrame) -> str:
    """Render a simple markdown table without external dependencies."""
    if df.empty:
        return "_empty_"
    headers = list(df.columns)
    rows = [[_fmt_cell(v) for v in row] for row in df.itertuples(index=False, name=None)]
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]

    def fmt_row(cells: list[str]) -> str:
        return "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |"

    sep = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    out = [fmt_row(headers), sep]
    out.extend(fmt_row(r) for r in rows)
    return "\n".join(out)


def _fmt_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, bool):
        return str(value)
    return str(value)
