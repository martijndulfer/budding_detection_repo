"""Optional validation against manual labels (never used for training)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.experiments.crop_detail_threshold.model_diagnostics import (
    evaluate_bundle_predictions,
    format_markdown_table,
    summarize_margin_calibration_quantiles,
)


def apply_manual_labels_for_validation(
    candidates: pd.DataFrame,
    labelled_csv: Path,
) -> pd.DataFrame:
    """Attach manual mother flags from labelled CSV for validation only."""
    manual = pd.read_csv(labelled_csv, low_memory=False)
    keys = ["movie", "event_id", "candidate_cell_id"]
    manual = manual[keys + ["is_manual_mother", "event_has_manual"]].drop_duplicates()
    out = candidates.drop(columns=["is_manual_mother", "event_has_manual"], errors="ignore")
    out = out.merge(manual, on=keys, how="left")
    out["is_manual_mother"] = out["is_manual_mother"].fillna(0).astype(int)
    out["event_has_manual"] = out["event_has_manual"].fillna(0).astype(int)
    return out


def run_validation_if_available(
    ranked: pd.DataFrame,
    *,
    labelled_csv: Path | None,
    model_key: str,
) -> dict[str, Any]:
    if labelled_csv is None or not labelled_csv.exists():
        return {"validation_available": False}
    labelled = apply_manual_labels_for_validation(ranked, labelled_csv)
    if labelled["event_has_manual"].sum() == 0:
        return {"validation_available": False}
    diag = evaluate_bundle_predictions(labelled)
    summary = summarize_margin_calibration_quantiles({model_key: diag})
    return {
        "validation_available": True,
        "event_metrics": diag.event_metrics,
        "track_summary": {
            "n_false_attractor": int((diag.per_track_reliability["track_error_type"] == "false_attractor").sum())
            if not diag.per_track_reliability.empty
            else 0,
            "n_under_recovered": int(
                (diag.per_track_reliability["track_error_type"] == "under_recovered_true_mother").sum()
            )
            if not diag.per_track_reliability.empty
            else 0,
            "n_high_confidence_repeated_mother": int(
                (diag.per_track_reliability["combined_track_class"] == "high_confidence_repeated_mother").sum()
            )
            if not diag.per_track_reliability.empty
            else 0,
        },
        "calibration_summary": summary.to_dict(orient="records"),
    }


def format_validation_table(results: list[dict[str, Any]]) -> str:
    rows = []
    for r in results:
        if not r.get("validation_available"):
            continue
        em = r.get("event_metrics", {})
        ts = r.get("track_summary", {})
        rows.append(
            {
                "model": r.get("model_key"),
                "top1": em.get("top1_accuracy"),
                "top2": em.get("top2_accuracy"),
                "false_attractors": ts.get("n_false_attractor"),
                "under_recovered": ts.get("n_under_recovered"),
                "high_conf_repeated": ts.get("n_high_confidence_repeated_mother"),
            }
        )
    if not rows:
        return "_No manual labels available for validation._"
    return format_markdown_table(pd.DataFrame(rows), max_rows=20)
