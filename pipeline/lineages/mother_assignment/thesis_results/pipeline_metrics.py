"""Step-8-aligned inference metrics for thesis reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

import numpy as np
import pandas as pd

from mother_assignment.experiments.metrics import summarize_prediction_table
from .candidate_loading import condition_candidate_recall_stats

from .metrics import compute_e2e_recall

if TYPE_CHECKING:
    from .discovery import ConditionInputs


def _ranked_event_predictions(candidate_pred: pd.DataFrame) -> pd.DataFrame:
    if candidate_pred.empty:
        return pd.DataFrame()
    work = candidate_pred.copy()
    if "pred_rank" not in work.columns and "model_score" in work.columns:
        work = work.sort_values(["movie", "event_id", "model_score"], ascending=[True, True, False])
        work["pred_rank"] = work.groupby(["movie", "event_id"]).cumcount() + 1
    return work


def _event_level_table(candidate_pred: pd.DataFrame) -> pd.DataFrame:
    ranked = _ranked_event_predictions(candidate_pred)
    if ranked.empty or "pred_rank" not in ranked.columns:
        return pd.DataFrame()
    label_col = "is_manual_mother" if "is_manual_mother" in ranked.columns else None
    if label_col is None:
        return pd.DataFrame()
    rows = []
    for (movie, event_id), g in ranked.groupby(["movie", "event_id"], sort=True):
        top1 = g.loc[g["pred_rank"] == 1]
        if top1.empty:
            continue
        row = top1.iloc[0]
        manual = g[label_col].astype(int).max() if label_col in g.columns else 0
        pred_id = row.get("candidate_cell_id")
        manual_id = row.get("manual_mother_cell_id")
        rows.append(
            {
                "movie": movie,
                "event_id": int(event_id),
                "n_candidates": int(len(g)),
                "top1_correct": int(row.get(label_col, 0)),
                "manual_mother_cell_id": manual_id,
                "predicted_mother_cell_id": pred_id,
                "is_correct": int(
                    pd.notna(manual_id)
                    and pd.notna(pred_id)
                    and int(manual_id) == int(pred_id)
                ),
            }
        )
    return pd.DataFrame(rows)


def write_pipeline_metrics(
    *,
    out_dir: Path,
    candidate_pred: pd.DataFrame,
    crop_detail: str,
    track_version: str,
    model: str,
    feature_set: str,
    candidate_filter: str,
    training_candidates_csv: Path,
    bud_recall: Optional[float] = None,
    geometry_inputs: Optional["ConditionInputs"] = None,
    crop_run_root: Path | str | None = None,
    daughter_inference: str | None = None,
) -> None:
    """Write main-pipeline-aligned training/inference metrics beside model outputs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "crop_detail": crop_detail,
        "track_version": track_version,
        "model": model,
        "feature_set": feature_set,
        "candidate_filter": candidate_filter,
    }

    train_recall = condition_candidate_recall_stats(
        training_candidates_csv,
        candidate_filter=candidate_filter,
        geometry_inputs=geometry_inputs,
        crop_run_root=crop_run_root,
        daughter_inference=daughter_inference,
        cell_regions_csv=getattr(geometry_inputs, "cell_regions_csv", None),
        bud_regions_csv=getattr(geometry_inputs, "bud_regions_csv", None),
        crop_detail=crop_detail if geometry_inputs is None else geometry_inputs.crop_detail,
    )

    ranked = _ranked_event_predictions(candidate_pred)
    infer_summary = summarize_prediction_table(ranked) if not ranked.empty else {}
    events = _event_level_table(ranked)

    single = events.loc[events["n_candidates"] == 1] if not events.empty else pd.DataFrame()
    multi = events.loc[events["n_candidates"] > 1] if not events.empty else pd.DataFrame()

    e2e = compute_e2e_recall(
        bud_recall=bud_recall,
        candidate_recall=float(train_recall.get("candidate_recall", float("nan"))),
        top1=float(infer_summary.get("top1_accuracy", float("nan"))),
        top2=float(infer_summary.get("top2_accuracy", float("nan"))),
    )

    summary: Dict[str, Any] = {
        **meta,
        "training_candidate_recall": float(train_recall.get("candidate_recall", np.nan)),
        "training_candidate_recall_anchor_shortlist": float(
            train_recall.get("candidate_recall_anchor_shortlist", np.nan)
        ),
        "training_n_ranker_evaluable_events": float(
            train_recall.get("n_ranker_evaluable_events", np.nan)
        ),
        "inference_top1_accuracy": float(infer_summary.get("top1_accuracy", np.nan)),
        "inference_top2_accuracy": float(infer_summary.get("top2_accuracy", np.nan)),
        "inference_top3_accuracy": float(infer_summary.get("top3_accuracy", np.nan)),
        "inference_n_labelled_events": float(infer_summary.get("n_events", np.nan)),
        "inference_mean_candidates_per_event": float(
            infer_summary.get("mean_candidates_per_event", np.nan)
        ),
        "inference_accuracy_single_candidate": float(single["is_correct"].mean())
        if not single.empty
        else float("nan"),
        "inference_accuracy_multi_candidate": float(multi["is_correct"].mean())
        if not multi.empty
        else float("nan"),
        "inference_n_single_candidate_events": int(len(single)),
        "inference_n_multi_candidate_events": int(len(multi)),
        "bud_recall": float(bud_recall) if bud_recall is not None else float("nan"),
        **e2e,
    }
    (out_dir / "pipeline_metrics_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=True),
        encoding="utf-8",
    )
    pd.DataFrame([summary]).to_csv(out_dir / "pipeline_metrics_summary.csv", index=False)

    if not events.empty:
        events = events.assign(**meta)
        events.to_csv(out_dir / "pipeline_event_outcomes.csv", index=False)

    train_row = {**meta, **{f"train_{k}": v for k, v in train_recall.items()}}
    pd.DataFrame([train_row]).to_csv(out_dir / "training_candidate_recall.csv", index=False)
