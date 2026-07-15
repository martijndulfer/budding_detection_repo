"""Aggregate suite accuracy with pooled and per-movie bootstrap uncertainty."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from .bootstrap_metrics import (
    bootstrap_macro_mean_movie_accuracy,
    bootstrap_per_movie_accuracy_table,
    bootstrap_top1_accuracy,
)

logger = logging.getLogger(__name__)


def _event_predictions_path(model_dir: Path) -> Path:
    return model_dir / "inference" / "heldout_bundle_event_predictions.csv"


def _condition_key(crop_detail: str, track_version: str) -> str:
    return f"{crop_detail}/{track_version}"


def collect_model_accuracy_uncertainty(
    *,
    model_dir: Path,
    crop_detail: str,
    track_version: str,
    model_family: str,
    n_bootstrap: int,
    seed: int,
) -> tuple[dict, pd.DataFrame]:
    """Return pooled summary row and per-movie uncertainty table for one model."""
    metrics_dir = model_dir / "metrics"
    acc_path = metrics_dir / "per_movie_accuracy.csv"
    acc = pd.read_csv(acc_path) if acc_path.is_file() else pd.DataFrame()

    event_path = _event_predictions_path(model_dir)
    event_pred = pd.read_csv(event_path) if event_path.is_file() else pd.DataFrame()

    pooled_stats = bootstrap_top1_accuracy(
        event_pred,
        n_bootstrap=n_bootstrap,
        seed=seed + (hash(model_family) % 10_000),
    )
    macro_stats = bootstrap_macro_mean_movie_accuracy(
        acc,
        n_bootstrap=n_bootstrap,
        seed=seed + 13 + (hash(model_family) % 10_000),
    )
    per_movie_boot = bootstrap_per_movie_accuracy_table(
        event_pred,
        n_bootstrap=n_bootstrap,
        seed=seed + 29,
    )

    pooled_point = float("nan")
    if not acc.empty and "movie" in acc.columns:
        pooled_row = acc.loc[acc["movie"].astype(str) == "ALL"]
        if not pooled_row.empty and "top1_accuracy" in pooled_row.columns:
            pooled_point = float(pooled_row["top1_accuracy"].iloc[0])

    row = {
        "crop_detail": crop_detail,
        "track_version": track_version,
        "model_family": model_family,
        "model_dir": str(model_dir.resolve()),
        "pooled_top1_accuracy": pooled_stats["top1_accuracy"]
        if pd.notna(pooled_stats["top1_accuracy"])
        else pooled_point,
        "pooled_top1_ci_low": pooled_stats["top1_ci_low"],
        "pooled_top1_ci_high": pooled_stats["top1_ci_high"],
        "pooled_n_events": pooled_stats["n_events"],
        "mean_per_movie_top1": macro_stats["mean_per_movie_top1"],
        "mean_per_movie_top1_ci_low": macro_stats["mean_per_movie_top1_ci_low"],
        "mean_per_movie_top1_ci_high": macro_stats["mean_per_movie_top1_ci_high"],
        "n_movies": macro_stats["n_movies"],
        "n_bootstrap": int(n_bootstrap),
    }

    if not per_movie_boot.empty:
        per_movie_boot = per_movie_boot.copy()
        per_movie_boot["crop_detail"] = crop_detail
        per_movie_boot["track_version"] = track_version
        per_movie_boot["model_family"] = model_family
        if not acc.empty:
            acc_movies = acc.loc[acc["movie"].astype(str) != "ALL", ["movie", "n_events"]]
            per_movie_boot = per_movie_boot.merge(
                acc_movies,
                on="movie",
                how="left",
                suffixes=("", "_acc"),
            )
            if "n_events_acc" in per_movie_boot.columns:
                per_movie_boot["n_events"] = per_movie_boot["n_events_acc"].fillna(
                    per_movie_boot["n_events"]
                )
                per_movie_boot = per_movie_boot.drop(columns=["n_events_acc"])
    return row, per_movie_boot


def aggregate_suite_accuracy_uncertainty(
    suite_out: Path,
    *,
    n_bootstrap: int = 1000,
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scan suite model dirs and return pooled + per-movie uncertainty tables."""
    suite_out = Path(suite_out)
    pooled_rows: list[dict] = []
    per_movie_parts: list[pd.DataFrame] = []

    for event_path in sorted(suite_out.rglob("inference/heldout_bundle_event_predictions.csv")):
        model_dir = event_path.parent.parent
        rel = model_dir.relative_to(suite_out)
        parts = rel.parts
        # layout: {crop_detail}/tracks_{unmerged|merged}/models/{model_family}
        if len(parts) != 4 or parts[2] != "models" or not parts[1].startswith("tracks_"):
            logger.warning("Unexpected model path layout: %s", rel)
            continue
        crop_detail, track_part, _, model_family = parts
        track_version = track_part.removeprefix("tracks_")

        try:
            row, per_movie = collect_model_accuracy_uncertainty(
                model_dir=model_dir,
                crop_detail=crop_detail,
                track_version=track_version,
                model_family=model_family,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            pooled_rows.append(row)
            if not per_movie.empty:
                per_movie_parts.append(per_movie)
        except Exception as exc:
            logger.warning("Skip %s: %s", model_dir, exc)

    pooled_df = pd.DataFrame(pooled_rows)
    per_movie_df = pd.concat(per_movie_parts, ignore_index=True) if per_movie_parts else pd.DataFrame()

    if not pooled_df.empty:
        pooled_df = pooled_df.sort_values(
            ["crop_detail", "track_version", "pooled_top1_accuracy"],
            ascending=[True, True, False],
            na_position="last",
        )
    if not per_movie_df.empty:
        per_movie_df = per_movie_df.sort_values(
            ["crop_detail", "track_version", "model_family", "movie"],
            na_position="last",
        )
    return pooled_df, per_movie_df


def _format_pct(value: float) -> str:
    if pd.isna(value):
        return "—"
    return f"{100.0 * float(value):.1f}%"


def _format_ci(low: float, high: float) -> str:
    if pd.isna(low) or pd.isna(high):
        return "—"
    return f"[{_format_pct(low)}, {_format_pct(high)}]"


def write_aggregate_accuracy_report(
    suite_out: Path,
    *,
    pooled_df: pd.DataFrame,
    per_movie_df: pd.DataFrame,
    experiment_root: Optional[Path] = None,
    n_bootstrap: int = 1000,
) -> None:
    """Write CSV + markdown aggregate under suite_out."""
    suite_out = Path(suite_out)
    pooled_df.to_csv(suite_out / "accuracy_with_uncertainty.csv", index=False)
    if not per_movie_df.empty:
        per_movie_df.to_csv(suite_out / "per_movie_accuracy_with_uncertainty.csv", index=False)

    full_path = suite_out / "per_model_results_all_conditions.csv"
    if full_path.is_file() and not pooled_df.empty:
        full_df = pd.read_csv(full_path)
        merge_keys = ["crop_detail", "track_version", "model_family"]
        if all(k in full_df.columns for k in merge_keys):
            uncertainty_cols = [
                c
                for c in pooled_df.columns
                if c
                not in {
                    "model_dir",
                    "crop_detail",
                    "track_version",
                    "model_family",
                }
            ]
            merged = full_df.merge(
                pooled_df[merge_keys + uncertainty_cols],
                on=merge_keys,
                how="left",
            )
            merged.to_csv(suite_out / "aggregate_results_all_conditions.csv", index=False)

    lines = [
        "# Thesis results — aggregate accuracy with uncertainty",
        "",
        f"Experiment: `{experiment_root or suite_out.parent}`",
        "",
        f"Bootstrap: **{n_bootstrap}** event-level resamples for pooled and per-movie CIs;",
        "macro mean uses movie-level bootstrap (unweighted mean across mov1–mov6).",
        "",
        "## Pooled vs macro per-movie top-1 (LOMO held-out)",
        "",
        "| crop_detail | track | model_family | pooled top-1 | pooled 95% CI | "
        "mean/movie top-1 | macro 95% CI | n_events |",
        "|:--|:--|:--|--:|--:|--:|--:|--:|",
    ]
    for _, row in pooled_df.iterrows():
        lines.append(
            "| {crop} | {track} | {model} | {pooled} | {pooled_ci} | {macro} | {macro_ci} | {n} |".format(
                crop=row.get("crop_detail", ""),
                track=row.get("track_version", ""),
                model=row.get("model_family", ""),
                pooled=_format_pct(row.get("pooled_top1_accuracy")),
                pooled_ci=_format_ci(row.get("pooled_top1_ci_low"), row.get("pooled_top1_ci_high")),
                macro=_format_pct(row.get("mean_per_movie_top1")),
                macro_ci=_format_ci(
                    row.get("mean_per_movie_top1_ci_low"),
                    row.get("mean_per_movie_top1_ci_high"),
                ),
                n=int(row.get("pooled_n_events", 0) or 0),
            )
        )

    if not per_movie_df.empty:
        lines.extend(
            [
                "",
                "## Per-movie detail",
                "",
                "Full table: `per_movie_accuracy_with_uncertainty.csv`",
                "",
            ]
        )
        best = pooled_df.sort_values("pooled_top1_accuracy", ascending=False).head(1)
        if not best.empty:
            b = best.iloc[0]
            subset = per_movie_df[
                (per_movie_df["crop_detail"] == b["crop_detail"])
                & (per_movie_df["track_version"] == b["track_version"])
                & (per_movie_df["model_family"] == b["model_family"])
            ]
            if not subset.empty:
                lines.extend(
                    [
                        f"### Best pooled model: {b['model_family']} ({b['crop_detail']}, {b['track_version']})",
                        "",
                        "| movie | top-1 | 95% CI | n_events |",
                        "|:--|--:|--:|--:|",
                    ]
                )
                for _, m in subset.iterrows():
                    lines.append(
                        f"| {m['movie']} | {_format_pct(m['top1_accuracy'])} | "
                        f"{_format_ci(m['top1_ci_low'], m['top1_ci_high'])} | {int(m.get('n_events', 0) or 0)} |"
                    )

    lines.extend(
        [
            "",
            "## Related artifacts",
            "",
            "- `per_model_results_all_conditions.csv` — full metrics (top-k, e2e, candidate recall)",
            "- `SUITE_METRICS.md` — suite-wide tables",
            "- `accuracy_with_uncertainty.csv` — machine-readable pooled + macro summary",
            "- `aggregate_results_all_conditions.csv` — full metrics merged with uncertainty columns",
            "",
        ]
    )
    (suite_out / "AGGREGATE_METRICS.md").write_text("\n".join(lines), encoding="utf-8")


def run_aggregate_accuracy_report(
    suite_out: Path,
    *,
    experiment_root: Optional[Path] = None,
    n_bootstrap: int = 1000,
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute and write suite aggregate accuracy report."""
    pooled_df, per_movie_df = aggregate_suite_accuracy_uncertainty(
        suite_out,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    write_aggregate_accuracy_report(
        suite_out,
        pooled_df=pooled_df,
        per_movie_df=per_movie_df,
        experiment_root=experiment_root,
        n_bootstrap=n_bootstrap,
    )
    return pooled_df, per_movie_df
