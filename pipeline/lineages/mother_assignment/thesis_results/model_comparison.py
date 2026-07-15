"""Aggregate metrics across model families within a condition or suite."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd

from .model_families import ModelFamilySpec

logger = logging.getLogger(__name__)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return pd.DataFrame()


def _pooled_row(acc: pd.DataFrame) -> pd.Series | None:
    if acc.empty or "movie" not in acc.columns:
        return None
    pooled = acc.loc[acc["movie"].astype(str) == "ALL"]
    if pooled.empty:
        return None
    return pooled.iloc[0]


def collect_family_metrics_row(
    *,
    model_dir: Path,
    family: ModelFamilySpec,
    crop_detail: str,
    track_version: str,
    candidate_filter: str,
) -> dict:
    """One summary row for a single model family under a condition."""
    metrics_dir = model_dir / "metrics"
    inference_dir = model_dir / "inference"

    acc = _read_csv(metrics_dir / "per_movie_accuracy.csv")
    pooled = _pooled_row(acc)
    hung = _read_csv(metrics_dir / "hungarian_event_matching_summary.csv")
    recall = _read_csv(metrics_dir / "candidate_recall.csv")
    e2e = _read_csv(metrics_dir / "e2e_recall.csv")
    margin = _read_csv(metrics_dir / "confidence_margin_stats.csv")
    infer_pooled = _read_csv(inference_dir / "heldout_bundle_pooled_summary.csv")

    row: dict = {
        "model_family": family.id,
        "model_kind": family.kind,
        "model_label": family.label,
        "backend_model": family.model,
        "feature_set": family.effective_feature_set(),
        "pairwise_feature_set": family.feature_set,
        "crop_detail": crop_detail,
        "track_version": track_version,
        "candidate_filter": candidate_filter,
        "model_dir": str(model_dir.resolve()),
    }

    if pooled is not None:
        for col in (
            "n_events",
            "top1_accuracy",
            "top2_accuracy",
            "top3_accuracy",
            "candidate_recall",
            "strict_top1_estimate",
        ):
            if col in pooled.index:
                row[col] = pooled[col]

    if not infer_pooled.empty:
        row["heldout_top1_accuracy"] = infer_pooled["top1_accuracy"].iloc[0]
        row["heldout_n_events"] = infer_pooled.get("n_events", pd.Series([None])).iloc[0]
        if "primary_holdout_k" in infer_pooled.columns:
            row["primary_holdout_k"] = infer_pooled["primary_holdout_k"].iloc[0]
        if "aggregation" in infer_pooled.columns:
            row["heldout_aggregation"] = infer_pooled["aggregation"].iloc[0]

    prod_path = inference_dir / "production" / "production_bundle_pooled_summary.csv"
    prod = _read_csv(prod_path)
    if not prod.empty:
        row["production_in_sample_top1"] = prod["top1_accuracy"].iloc[0]
        row["production_n_events"] = prod.get("n_events", pd.Series([None])).iloc[0]
        if "pseudo_threshold" in prod.columns:
            row["production_pseudo_threshold"] = prod["pseudo_threshold"].iloc[0]
        if "validation_type" in prod.columns:
            row["production_validation_type"] = prod["validation_type"].iloc[0]

    if not hung.empty:
        for col in ("precision", "recall", "f1", "n_exact", "n_gt", "n_pred"):
            if col in hung.columns:
                row[f"hungarian_{col}"] = hung[col].iloc[0]

    if not recall.empty and "candidate_recall" in recall.columns:
        row["candidate_recall_metric"] = recall["candidate_recall"].iloc[0]
    if not e2e.empty:
        for col in ("e2e_top1", "e2e_top2"):
            if col in e2e.columns:
                row[col] = e2e[col].iloc[0]
    bud_path = model_dir.parent.parent / "metrics" / "bud_recall.csv"
    bud = _read_csv(bud_path)
    if not bud.empty and "bud_recall" in bud.columns:
        pooled_bud = bud.loc[bud["movie"].astype(str) == "ALL"]
        if not pooled_bud.empty:
            row["bud_recall"] = pooled_bud["bud_recall"].iloc[0]
            if "bud_precision" in pooled_bud.columns:
                row["bud_precision"] = pooled_bud["bud_precision"].iloc[0]
            if "bud_f1" in pooled_bud.columns:
                row["bud_f1"] = pooled_bud["bud_f1"].iloc[0]
    if not margin.empty:
        for col in ("mean", "median", "high_confidence_correct", "high_confidence_wrong"):
            if col in margin.columns:
                row[f"margin_{col}"] = margin[col].iloc[0]

    return row


def collect_per_movie_by_model(
    *,
    cond_dir: Path,
    families: Sequence[ModelFamilySpec],
    crop_detail: str,
    track_version: str,
    candidate_filter: str,
) -> pd.DataFrame:
    """Per-movie accuracy rows stacked with model_family column."""
    parts: List[pd.DataFrame] = []
    for family in families:
        acc_path = cond_dir / "models" / family.id / "metrics" / "per_movie_accuracy.csv"
        acc = _read_csv(acc_path)
        if acc.empty:
            continue
        acc = acc.loc[acc["movie"].astype(str) != "ALL"].copy()
        acc["model_family"] = family.id
        acc["model_label"] = family.label
        acc["model_kind"] = family.kind
        parts.append(acc)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out["crop_detail"] = crop_detail
    out["track_version"] = track_version
    out["candidate_filter"] = candidate_filter
    return out


def aggregate_per_model_results(
    *,
    cond_dir: Path,
    families: Sequence[ModelFamilySpec],
    crop_detail: str,
    track_version: str,
    candidate_filter: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (pooled per model, per movie × model)."""
    pooled_rows: List[dict] = []
    for family in families:
        model_dir = cond_dir / "models" / family.id
        if not model_dir.is_dir():
            logger.warning("Missing model dir: %s", model_dir)
            continue
        pooled_rows.append(
            collect_family_metrics_row(
                model_dir=model_dir,
                family=family,
                crop_detail=crop_detail,
                track_version=track_version,
                candidate_filter=candidate_filter,
            )
        )
    pooled_df = pd.DataFrame(pooled_rows)
    per_movie_df = collect_per_movie_by_model(
        cond_dir=cond_dir,
        families=families,
        crop_detail=crop_detail,
        track_version=track_version,
        candidate_filter=candidate_filter,
    )
    return pooled_df, per_movie_df


def write_per_model_results(
    *,
    cond_dir: Path,
    families: Sequence[ModelFamilySpec],
    crop_detail: str,
    track_version: str,
    candidate_filter: str,
    dpi: int = 300,
) -> pd.DataFrame:
    """Write condition-level per-model CSVs, figure, and comparison report."""
    from .figures import plot_per_model_comparison
    from .report import write_per_model_comparison_report

    cond_dir = Path(cond_dir)
    metrics_dir = cond_dir / "metrics"
    figures_dir = cond_dir / "figures"
    report_dir = cond_dir / "report"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    pooled_df, per_movie_df = aggregate_per_model_results(
        cond_dir=cond_dir,
        families=families,
        crop_detail=crop_detail,
        track_version=track_version,
        candidate_filter=candidate_filter,
    )
    if not pooled_df.empty:
        pooled_df = pooled_df.sort_values("top1_accuracy", ascending=False, na_position="last")
        pooled_df.to_csv(metrics_dir / "per_model_results.csv", index=False)
    if not per_movie_df.empty:
        per_movie_df.to_csv(metrics_dir / "per_model_per_movie_results.csv", index=False)

    if not pooled_df.empty:
        plot_per_model_comparison(
            pooled_df,
            figures_dir / "per_model_accuracy_comparison.png",
            crop_detail=crop_detail,
            track_version=track_version,
            dpi=dpi,
        )
        if not per_movie_df.empty:
            from .figures import plot_per_model_per_movie_heatmap

            plot_per_model_per_movie_heatmap(
                per_movie_df,
                figures_dir / "per_model_per_movie_heatmap.png",
                crop_detail=crop_detail,
                track_version=track_version,
                dpi=dpi,
            )
        write_per_model_comparison_report(
            report_dir=report_dir,
            pooled_df=pooled_df,
            per_movie_df=per_movie_df,
            crop_detail=crop_detail,
            track_version=track_version,
        )
    return pooled_df


def aggregate_suite_per_model_results(suite_out: Path) -> pd.DataFrame:
    """Collect per_model_results.csv from every condition under suite_out."""
    suite_out = Path(suite_out)
    parts: List[pd.DataFrame] = []
    for path in suite_out.rglob("metrics/per_model_results.csv"):
        try:
            df = pd.read_csv(path)
            parts.append(df)
        except Exception as exc:
            logger.warning("Skip %s: %s", path, exc)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(suite_out / "per_model_results_all_conditions.csv", index=False)
    return out
