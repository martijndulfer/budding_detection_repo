#!/usr/bin/env python3
"""Combine feature-validity and LOMO model summaries for thesis feature sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd

from mother_assignment.models.feature_sets import FEATURE_SETS, get_feature_set, DEFAULT_PIPELINE_FEATURE_SET


DEFAULT_FEATURE_SETS: tuple[str, ...] = (
    DEFAULT_PIPELINE_FEATURE_SET,
    "bio_core_8",
    "bio_core_10_with_deformation",
    "bio_robust_15",
    "bio_robust_20",
    "stable_features_v3",
)

DEFAULT_MODELS: tuple[str, ...] = (
    "pairwise_logreg",
    "linear_svm",
)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _ensure_metadata_column(df: pd.DataFrame, column: str, value: str, position: int) -> pd.DataFrame:
    """Add metadata column when absent; leave existing values untouched."""
    out = df.copy()
    if column not in out.columns:
        out.insert(position, column, value)
    return out


def feature_validity_summary(
    validity_dir: Path,
    *,
    feature_set: str,
    competitor_mode: str = "top_contact_other",
) -> pd.DataFrame:
    """Load one feature-validity CSV and annotate with feature-set metadata."""
    path = validity_dir / f"feature_validity_{competitor_mode}.csv"
    df = _read_csv(path)
    if df.empty:
        return df
    out = _ensure_metadata_column(df, "feature_set", feature_set, 0)
    out = _ensure_metadata_column(out, "competitor_mode", competitor_mode, 1)
    return out


def lomo_summary_rows(lomo_summary_csv: Path, *, feature_set: str, model: str) -> pd.DataFrame:
    """Load LOMO summary and tag with feature set + model."""
    df = _read_csv(lomo_summary_csv)
    if df.empty:
        return df
    out = _ensure_metadata_column(df, "feature_set", feature_set, 0)
    out = _ensure_metadata_column(out, "model", model, 1)
    return out


def aggregate_feature_validity(validity_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-feature validity into one row per feature set."""
    if validity_df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for (feature_set, competitor_mode), group in validity_df.groupby(["feature_set", "competitor_mode"], sort=True):
        favoured = pd.to_numeric(group.get("manual_favoured_fraction"), errors="coerce")
        diffs = pd.to_numeric(group.get("mean_evidence_diff_manual_minus_competitor"), errors="coerce")
        pvals = pd.to_numeric(group.get("wilcoxon_p"), errors="coerce")
        sig = pvals < 0.05 if pvals.notna().any() else pd.Series(dtype=float)
        rows.append(
            {
                "feature_set": feature_set,
                "competitor_mode": competitor_mode,
                "n_features": int(len(group)),
                "mean_manual_favoured_fraction": float(favoured.mean()) if favoured.notna().any() else float("nan"),
                "median_manual_favoured_fraction": float(favoured.median()) if favoured.notna().any() else float("nan"),
                "features_favoured_ge_0.60": int((favoured >= 0.60).sum()) if favoured.notna().any() else 0,
                "features_sig_p_lt_0.05": int(sig.sum()) if len(sig) else 0,
                "mean_evidence_diff": float(diffs.mean()) if diffs.notna().any() else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def build_matrix(
    *,
    run_root: Path,
    feature_sets: Sequence[str],
    models: Sequence[str],
    competitor_mode: str = "top_contact_other",
) -> dict[str, pd.DataFrame]:
    """Collect validity + LOMO artifacts written by the SLURM launcher."""
    validity_parts: list[pd.DataFrame] = []
    lomo_parts: list[pd.DataFrame] = []

    for feature_set in feature_sets:
        validity_dir = run_root / feature_set / "feature_validity"
        validity_parts.append(
            feature_validity_summary(validity_dir, feature_set=feature_set, competitor_mode=competitor_mode)
        )
        for model in models:
            summary_csv = run_root / feature_set / model / "lomo_summary.csv"
            lomo_parts.append(lomo_summary_rows(summary_csv, feature_set=feature_set, model=model))

    feature_validity_detail = pd.concat(validity_parts, ignore_index=True) if validity_parts else pd.DataFrame()
    lomo_detail = pd.concat(lomo_parts, ignore_index=True) if lomo_parts else pd.DataFrame()

    feature_validity_agg = aggregate_feature_validity(feature_validity_detail)
    lomo_all = lomo_detail[lomo_detail["test_movie"] == "ALL"].copy() if not lomo_detail.empty else pd.DataFrame()
    lomo_by_movie = lomo_detail[lomo_detail["test_movie"] != "ALL"].copy() if not lomo_detail.empty else pd.DataFrame()

    matrix = pd.DataFrame()
    if not feature_validity_agg.empty and not lomo_all.empty:
        matrix = feature_validity_agg.merge(
            lomo_all[
                [
                    c
                    for c in [
                        "feature_set",
                        "model",
                        "n_events",
                        "mean_candidates_per_event",
                        "top1_accuracy",
                        "top2_accuracy",
                        "top3_accuracy",
                        "candidate_recall",
                        "strict_top1_estimate",
                    ]
                    if c in lomo_all.columns
                ]
            ],
            on="feature_set",
            how="outer",
        )
    elif not lomo_all.empty:
        matrix = lomo_all.copy()
    elif not feature_validity_agg.empty:
        matrix = feature_validity_agg.copy()

    return {
        "feature_validity_detail": feature_validity_detail,
        "feature_validity_aggregate": feature_validity_agg,
        "lomo_summary_all_movies": lomo_all,
        "lomo_summary_by_movie": lomo_by_movie,
        "combined_matrix": matrix,
    }


def write_markdown_report(
    tables: dict[str, pd.DataFrame],
    out_path: Path,
    *,
    feature_sets: Sequence[str],
    models: Sequence[str],
) -> None:
    """Write a human-readable markdown report for thesis/defence use."""
    lines = [
        "# Bio feature-set LOMO matrix",
        "",
        "Models: " + ", ".join(models),
        "",
        "Feature sets:",
    ]
    for name in feature_sets:
        cols = get_feature_set(name)
        lines.append(f"- `{name}` ({len(cols)}): " + ", ".join(cols))
    lines.extend(["", "## Feature validity (aggregate)", ""])

    agg = tables.get("feature_validity_aggregate", pd.DataFrame())
    if agg.empty:
        lines.append("_No feature validity results found._")
    else:
        lines.append(_df_to_markdown(agg))

    lines.extend(["", "## LOMO performance (all movies)", ""])
    lomo_all = tables.get("lomo_summary_all_movies", pd.DataFrame())
    if lomo_all.empty:
        lines.append("_No LOMO summary results found._")
    else:
        show_cols = [
            c
            for c in [
                "feature_set",
                "model",
                "n_events",
                "top1_accuracy",
                "top2_accuracy",
                "top3_accuracy",
                "candidate_recall",
                "strict_top1_estimate",
            ]
            if c in lomo_all.columns
        ]
        lines.append(_df_to_markdown(lomo_all[show_cols].sort_values(["feature_set", "model"])))

    lines.extend(["", "## LOMO performance (held-out movie)", ""])
    lomo_by = tables.get("lomo_summary_by_movie", pd.DataFrame())
    if lomo_by.empty:
        lines.append("_No per-movie LOMO rows found._")
    else:
        show_cols = [
            c
            for c in [
                "feature_set",
                "model",
                "test_movie",
                "n_events",
                "top1_accuracy",
                "top2_accuracy",
                "top3_accuracy",
            ]
            if c in lomo_by.columns
        ]
        lines.append(
            _df_to_markdown(
                lomo_by[show_cols].sort_values(["feature_set", "model", "test_movie"])
            )
        )

    lines.extend(["", "## Per-feature validity detail", ""])
    detail = tables.get("feature_validity_detail", pd.DataFrame())
    if detail.empty:
        lines.append("_No per-feature validity rows found._")
    else:
        show_cols = [
            c
            for c in [
                "feature_set",
                "feature",
                "expected_direction",
                "n_events",
                "manual_favoured_fraction",
                "mean_evidence_diff_manual_minus_competitor",
                "wilcoxon_p",
            ]
            if c in detail.columns
        ]
        lines.append(_df_to_markdown(detail[show_cols].sort_values(["feature_set", "feature"])))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_empty_"
    view = df.copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "n/a")
    headers = list(view.columns)
    rows = [[str(view.iloc[i][c]) for c in headers] for i in range(len(view))]
    sep = ["---"] * len(headers)
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--feature-set", action="append", dest="feature_sets")
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument(
        "--competitor-mode",
        default="top_contact_other",
        choices=["max_feature", "mean_other", "median_other", "top_contact_other"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    feature_sets = args.feature_sets or list(DEFAULT_FEATURE_SETS)
    models = args.models or list(DEFAULT_MODELS)
    tables = build_matrix(
        run_root=args.run_root,
        feature_sets=feature_sets,
        models=models,
        competitor_mode=args.competitor_mode,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        if df is None or df.empty:
            continue
        path = args.out / f"{name}.csv"
        df.to_csv(path, index=False)
        print(path)
    write_markdown_report(
        tables,
        args.out / "BIO_FEATURE_LOMO_MATRIX.md",
        feature_sets=feature_sets,
        models=models,
    )
    meta = {
        "run_root": str(args.run_root),
        "feature_sets": {name: get_feature_set(name) for name in feature_sets},
        "models": models,
        "competitor_mode": args.competitor_mode,
    }
    (args.out / "BIO_FEATURE_LOMO_MATRIX.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(args.out / "BIO_FEATURE_LOMO_MATRIX.md")


if __name__ == "__main__":
    main()
