"""Step 7 mother-assignment figures: metrics, prediction rasters, confidence bins."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

logger = logging.getLogger(__name__)

PRED_COLOR = "#E69F00"


def select_representative_cells_pred_only(
    pred: pd.DataFrame,
    *,
    n_cells: int = 15,
    min_events: int = 3,
) -> pd.DataFrame:
    """Pick diverse high-activity mother cells from predictions only."""
    if pred.empty:
        return pd.DataFrame()
    mother_col = "mother_cell_id" if "mother_cell_id" in pred.columns else "predicted_mother_cell_id"
    counts = (
        pred.groupby(["movie", mother_col], as_index=False)
        .size()
        .rename(columns={"size": "n_pred_events", mother_col: "mother_cell_id"})
    )
    eligible = counts.loc[counts["n_pred_events"] >= min_events].sort_values(
        ["n_pred_events", "movie", "mother_cell_id"],
        ascending=[False, True, True],
    )
    return eligible.head(n_cells).assign(representative_15=True)


def plot_pred_only_cell_raster(
    pred_events: pd.DataFrame,
    out_png: Path,
    *,
    n_cells: int = 15,
    title: str = "",
    frame_interval_min: float = 5.0,
    dpi: int = 300,
) -> pd.DataFrame:
    """BudFinder-style raster with predicted budding ticks only (no ground truth)."""
    rep = select_representative_cells_pred_only(pred_events, n_cells=n_cells)
    if rep.empty:
        out_png = Path(out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        rep.to_csv(out_png.with_suffix(".csv"), index=False)
        return rep

    fig, ax = plt.subplots(figsize=(12, max(4, 0.35 * len(rep))))
    y_labels = [
        f"{r.movie} cell {int(r.mother_cell_id)} ({int(r.n_pred_events)} buds)"
        for r in rep.itertuples(index=False)
    ]
    y_pos = np.arange(len(rep))

    for yi, row in enumerate(rep.itertuples(index=False)):
        frames = pred_events.loc[
            (pred_events["movie"].astype(str) == str(row.movie))
            & (pred_events["mother_cell_id"].astype(int) == int(row.mother_cell_id)),
            "t_birth",
        ].to_numpy()
        if len(frames):
            ax.vlines(frames, yi - 0.3, yi + 0.3, colors=PRED_COLOR, linewidth=2.0, alpha=0.9)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel(f"Time (frames; {frame_interval_min} min/frame)")
    ax.set_title(title or "Representative mother cells — predicted budding events")
    ax.grid(axis="x", alpha=0.2, linestyle=":")
    ax.set_xlim(left=0)
    ax.legend(
        handles=[Line2D([0], [0], color=PRED_COLOR, linewidth=2, label="Predicted")],
        loc="upper right",
    )
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    rep.to_csv(out_png.parent / "representative_cells_pred_only.csv", index=False)
    pred_events.to_csv(out_png.parent / "raster_pred_events.csv", index=False)
    return rep


def plot_predictions_by_confidence_bin(
    event_pred: pd.DataFrame,
    out_png: Path,
    *,
    title: str = "",
    dpi: int = 300,
) -> pd.DataFrame:
    """Bar chart of event counts per model confidence bin."""
    if event_pred.empty or "confidence_bin" not in event_pred.columns:
        return pd.DataFrame()
    order = ["low", "medium", "high", "very_high"]
    counts = (
        event_pred["confidence_bin"]
        .astype(str)
        .value_counts()
        .reindex(order, fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(counts.index.astype(str), counts.to_numpy(), color="#56B4E9", edgecolor="black")
    ax.set_xlabel("Confidence bin (top1 − top2 margin)")
    ax.set_ylabel("Predicted events")
    ax.set_title(title or "Predictions grouped by model confidence")
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    summary = counts.rename_axis("confidence_bin").reset_index(name="n_events")
    summary.to_csv(out_png.with_suffix(".csv"), index=False)
    return summary


def _pred_events_from_ranked(ranked_df: pd.DataFrame) -> pd.DataFrame:
    top1 = ranked_df.loc[ranked_df["pred_rank"] == 1].copy()
    if top1.empty:
        return pd.DataFrame()
    out = top1.rename(columns={"candidate_cell_id": "mother_cell_id"})
    if "t_birth" not in out.columns:
        return pd.DataFrame()
    return out[["movie", "mother_cell_id", "event_id", "t_birth"]].drop_duplicates()


def write_mother_assignment_visualizations(
    *,
    lineage_dir: Path,
    output_dir: Path,
    cell_regions_csv: Path | None = None,
    model_id: str = "mother_assignment",
    feature_set: str = "",
    frame_interval_min: float = 5.0,
    n_representative_cells: int = 15,
    dpi: int = 300,
) -> dict[str, Any]:
    """Write production mother-assignment metrics and prediction figures."""
    lineage_dir = Path(lineage_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ranked_path = lineage_dir / "local_scored_candidates.csv"
    pred_path = lineage_dir / "mother_assignment_predictions.csv"
    if not ranked_path.is_file():
        logger.warning("Skipping mother-assignment figures (missing %s)", ranked_path)
        return {}

    ranked_df = pd.read_csv(ranked_path)
    event_pred = pd.read_csv(pred_path) if pred_path.is_file() else pd.DataFrame()
    pred_events = _pred_events_from_ranked(ranked_df)

    written: dict[str, str] = {}
    meta = {
        "model": model_id,
        "feature_set": feature_set,
        "n_events": int(event_pred["event_id"].nunique()) if not event_pred.empty else 0,
    }

    if not event_pred.empty and "confidence_bin" in event_pred.columns:
        plot_predictions_by_confidence_bin(
            event_pred,
            output_dir / "predictions_by_confidence_bin.png",
            title=f"{model_id} — predictions by confidence",
            dpi=dpi,
        )
        written["predictions_by_confidence_bin"] = str(
            output_dir / "predictions_by_confidence_bin.png"
        )
        by_bin = (
            event_pred.groupby("confidence_bin", observed=False)
            .size()
            .rename("n_events")
            .reset_index()
        )
        by_bin.to_csv(output_dir / "predictions_by_confidence_bin.csv", index=False)

    if not pred_events.empty:
        plot_pred_only_cell_raster(
            pred_events,
            output_dir / "representative_15_cell_raster_pred_only.png",
            n_cells=n_representative_cells,
            title=f"{model_id} — representative predicted mother cells",
            frame_interval_min=frame_interval_min,
            dpi=dpi,
        )
        written["representative_15_cell_raster_pred_only"] = str(
            output_dir / "representative_15_cell_raster_pred_only.png"
        )

    metrics_dir = output_dir / "mother_assignment_metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    if not ranked_df.empty:
        from mother_assignment.thesis_results.pipeline_metrics import write_pipeline_metrics
        from mother_assignment.validation.margin_calibration import write_margin_calibration_artifacts

        write_pipeline_metrics(
            out_dir=metrics_dir,
            candidate_pred=ranked_df,
            crop_detail="production",
            track_version="production",
            model=model_id,
            feature_set=feature_set or "unknown",
            candidate_filter="none",
            training_candidates_csv=lineage_dir / "mother_candidate_features.csv",
        )
        written["pipeline_metrics"] = str(metrics_dir / "pipeline_metrics_summary.json")

        margin_paths = write_margin_calibration_artifacts(
            metrics_dir,
            candidate_pred=ranked_df,
            event_pred=event_pred if not event_pred.empty else None,
            meta={"model": model_id, "feature_set": feature_set or "unknown"},
            title_prefix=str(model_id),
            write_plots=True,
        )
        written.update(margin_paths)

    if cell_regions_csv is not None and Path(cell_regions_csv).is_file():
        from mother_assignment.thesis_results.track_metrics import write_cell_track_metrics

        write_cell_track_metrics(
            out_dir=metrics_dir,
            candidate_pred=ranked_df,
            cell_regions_csv=Path(cell_regions_csv),
            crop_detail="production",
            track_version="production",
            model=model_id,
            feature_set=feature_set or "unknown",
            candidate_filter="none",
        )
        written["cell_track_metrics"] = str(metrics_dir / "cell_track_metrics.csv")

    manifest_path = output_dir / "mother_assignment_figures_manifest.json"
    manifest_path.write_text(json.dumps({"written": written, **meta}, indent=2) + "\n")
    written["manifest"] = str(manifest_path)
    return written
