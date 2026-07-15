"""Write thesis comparison table from benchmark summaries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_benchmark_report(
    summary: pd.DataFrame,
    experiment_index: list[dict],
    out_path: Path,
    *,
    config_path: Path | None = None,
    candidates_path: Path | None = None,
) -> pd.DataFrame:
    """Write markdown report and return the comparison table dataframe."""
    id_to_meta = {str(row["experiment_id"]): row for row in experiment_index}
    all_rows = summary[summary["test_movie"] == "ALL"].copy() if not summary.empty else pd.DataFrame()

    table_rows: list[dict] = []
    for _, row in all_rows.iterrows():
        exp_id = str(row.get("experiment_id", ""))
        meta = id_to_meta.get(exp_id, {})
        table_rows.append(
            {
                "experiment_id": exp_id,
                "label": meta.get("label", exp_id),
                "model": row.get("model", meta.get("model")),
                "model_type": meta.get("model_type", ""),
                "uses_manual_labels": bool(row.get("uses_manual_labels", meta.get("uses_manual_labels", False))),
                "feature_set": row.get("feature_set", meta.get("feature_set")),
                "n_events": int(row.get("n_events", 0) or 0),
                "macro_top1": float(row.get("top1_accuracy", float("nan"))),
                "macro_top2": float(row.get("top2_accuracy", float("nan"))),
                "macro_top3": float(row.get("top3_accuracy", float("nan"))),
                "strict_top1_estimate": float(row.get("strict_top1_estimate", float("nan")))
                if pd.notna(row.get("strict_top1_estimate"))
                else float("nan"),
            }
        )

    comparison = pd.DataFrame(table_rows)
    if not comparison.empty:
        comparison = comparison.sort_values("macro_top1", ascending=False).reset_index(drop=True)

    lines = [
        "# Mother-ranking benchmark (thesis comparison table)",
        "",
        "LOMO macro top-1 on the main pipeline candidate shortlist (`thesis_final_13`).",
        "Same segmentation, bud tracks, and ~8 candidate mothers per event.",
        "",
    ]
    if config_path is not None:
        lines.append(f"Config: `{config_path}`")
    if candidates_path is not None:
        lines.append(f"Candidates: `{candidates_path}`")
    lines.append("")

    if comparison.empty:
        lines.append("_No results._")
    else:
        display = comparison[
            ["label", "model_type", "uses_manual_labels", "macro_top1", "macro_top2", "n_events"]
        ].copy()
        display["uses_manual_labels"] = display["uses_manual_labels"].map({True: "yes", False: "no"})
        display["macro_top1"] = display["macro_top1"].map(lambda x: f"{x:.1%}")
        display["macro_top2"] = display["macro_top2"].map(lambda x: f"{x:.1%}")
        lines.extend(["## Overall LOMO top-1 (ALL movies)", "", _markdown_table(display), ""])

        folds = summary[summary["test_movie"].astype(str).str.match(r"^mov\d+$")].copy()
        if not folds.empty:
            lines.extend(["## Per-movie fold top-1", ""])
            pivot = folds.pivot_table(
                index="experiment_id",
                columns="test_movie",
                values="top1_accuracy",
                aggfunc="first",
            )
            pivot = pivot.reindex(comparison["experiment_id"])
            pivot.index = [id_to_meta.get(i, {}).get("label", i) for i in pivot.index]
            pivot = pivot.map(lambda x: f"{x:.1%}" if pd.notna(x) else "")
            lines.append(_markdown_table(pivot.reset_index().rename(columns={"index": "method"})))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return comparison


def _markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_empty_"
    headers = list(df.columns)
    rows = [[_fmt_cell(v) for v in row] for row in df.itertuples(index=False, name=None)]
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]

    def fmt_row(cells: list[str]) -> str:
        return "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |"

    sep = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    return "\n".join([fmt_row(headers), sep, *(fmt_row(r) for r in rows)])


def _fmt_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, bool):
        return str(value)
    return str(value)
