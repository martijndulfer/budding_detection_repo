"""Thesis figures including 15-cell BudFinder-style raster plots."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from pipeline.experiments.crop_detail_threshold.research_inference.budfinder_plots import (
    GT_COLOR,
    PRED_COLOR,
    MotherKey,
)

from .event_matching import (
    extract_gt_mother_bud_frames_from_ranked,
    extract_pred_mother_bud_frames_from_ranked,
)


def select_representative_cells(
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    *,
    n_cells: int = 15,
    min_events: int = 3,
) -> pd.DataFrame:
    """Select diverse mother cells for raster plots."""
    gt_counts = (
        gt.groupby(["movie", "mother_cell_id"], as_index=False)
        .size()
        .rename(columns={"size": "n_gt_events"})
    )
    pred_counts = (
        pred.groupby(["movie", "mother_cell_id"], as_index=False)
        .size()
        .rename(columns={"size": "n_pred_events"})
    )
    merged = gt_counts.merge(
        pred_counts,
        on=["movie", "mother_cell_id"],
        how="outer",
    ).fillna(0)
    merged["n_events"] = merged["n_gt_events"] + merged["n_pred_events"]
    eligible = merged.loc[merged["n_events"] >= min_events].sort_values(
        ["n_events", "n_gt_events", "movie", "mother_cell_id"],
        ascending=[False, False, True, True],
    )
    rows = []
    n_perfect = max(1, n_cells // 3)
    n_mixed = max(1, n_cells // 3)
    taken = set()
    for _, r in eligible.head(n_cells * 2).iterrows():
        key = (str(r.movie), int(r.mother_cell_id))
        if key in taken:
            continue
        bucket = "mixed"
        if len([x for x in rows if x["selection_bucket"] == "high_activity"]) < n_perfect:
            bucket = "high_activity"
        elif len([x for x in rows if x["selection_bucket"] == "mixed"]) < n_mixed:
            bucket = "mixed"
        else:
            bucket = "imperfect_candidate"
        rows.append(
            {
                "movie": r.movie,
                "mother_cell_id": int(r.mother_cell_id),
                "n_gt_events": int(r.n_gt_events),
                "n_pred_events": int(r.n_pred_events),
                "selection_bucket": bucket,
                "representative_15": True,
            }
        )
        taken.add(key)
        if len(rows) >= n_cells:
            break
    return pd.DataFrame(rows)


def plot_representative_cell_raster(
    gt_events: pd.DataFrame,
    pred_events: pd.DataFrame,
    cell_tracks: Optional[pd.DataFrame],
    out_png: Path,
    *,
    n_cells: int = 15,
    selection: str = "meaningful",
    title: str = "",
    frame_interval_min: float = 5.0,
    dpi: int = 300,
) -> pd.DataFrame:
    """BudFinder-style raster: blue GT ticks, orange predicted ticks."""
    if selection == "meaningful":
        rep = select_representative_cells(gt_events, pred_events, n_cells=n_cells)
    else:
        rep = select_representative_cells(gt_events, pred_events, n_cells=n_cells, min_events=1)

    mothers = [
        MotherKey(str(r.movie), int(r.mother_cell_id)) for r in rep.itertuples(index=False)
    ]
    if not mothers:
        rep.to_csv(out_png.with_suffix(".csv"), index=False)
        return rep

    fig, ax = plt.subplots(figsize=(12, max(4, 0.35 * len(mothers))))
    y_labels = [m.label() for m in mothers]
    y_pos = np.arange(len(mothers))

    for yi, mother in enumerate(mothers):
        gt_frames = gt_events.loc[
            (gt_events["movie"].astype(str) == mother.movie)
            & (gt_events["mother_cell_id"] == mother.cell_id),
            "t_birth",
        ].to_numpy()
        pred_frames = pred_events.loc[
            (pred_events["movie"].astype(str) == mother.movie)
            & (pred_events["mother_cell_id"] == mother.cell_id),
            "t_birth",
        ].to_numpy()
        if len(gt_frames):
            ax.vlines(gt_frames, yi - 0.35, yi + 0.35, colors=GT_COLOR, linewidth=2.0, alpha=0.9)
        if len(pred_frames):
            ax.vlines(pred_frames, yi - 0.25, yi + 0.25, colors=PRED_COLOR, linewidth=2.0, alpha=0.85)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel(f"Time (frames; {frame_interval_min} min/frame)")
    ax.set_title(title or "Representative mother cells — GT (blue) vs predicted (orange)")
    ax.grid(axis="x", alpha=0.2, linestyle=":")
    ax.set_xlim(left=0)
    legend_elems = [
        Line2D([0], [0], color=GT_COLOR, linewidth=2, label="Ground truth"),
        Line2D([0], [0], color=PRED_COLOR, linewidth=2, label="Predicted"),
    ]
    ax.legend(handles=legend_elems, loc="upper right")
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    rep.to_csv(out_png.parent / "representative_cells_15.csv", index=False)
    gt_events.to_csv(out_png.parent / "raster_gt_events.csv", index=False)
    pred_events.to_csv(out_png.parent / "raster_pred_events.csv", index=False)
    return rep


def plot_training_curve(
    curve_df: pd.DataFrame,
    out_png: Path,
    *,
    title: str,
    dpi: int = 300,
) -> None:
    if curve_df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    x = curve_df["n_train_movies"].astype(int)
    for col, label in [
        ("top1_accuracy", "Top-1"),
        ("top2_accuracy", "Top-2"),
        ("top3_accuracy", "Top-3"),
    ]:
        if col in curve_df.columns:
            ax.plot(x, curve_df[col].astype(float), marker="o", label=label)
    ax.set_xlabel("Number of training movies")
    ax.set_ylabel("Held-out accuracy")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_bars(acc: pd.DataFrame, out_png: Path, *, title: str, dpi: int = 300) -> None:
    per_movie = acc[acc["movie"] != "ALL"].copy()
    if per_movie.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    movies = per_movie["movie"].astype(str)
    x = np.arange(len(movies))
    width = 0.25
    for i, col in enumerate(["top1_accuracy", "top2_accuracy", "top3_accuracy"]):
        if col in per_movie.columns:
            ax.bar(x + i * width, per_movie[col].astype(float), width, label=col.replace("_", " "))
    ax.set_xticks(x + width)
    ax.set_xticklabels(movies, rotation=45, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.legend()
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_per_model_comparison(
    pooled_df: pd.DataFrame,
    out_png: Path,
    *,
    crop_detail: str,
    track_version: str,
    dpi: int = 300,
) -> None:
    """Bar chart: pooled top-k accuracy by model family."""
    if pooled_df.empty:
        return
    df = pooled_df.sort_values("top1_accuracy", ascending=True, na_position="last")
    labels = df.get("model_label", df["model_family"]).astype(str)
    y = np.arange(len(df))
    height = 0.25
    fig, ax = plt.subplots(figsize=(9, max(4, 0.45 * len(df))))
    for i, col in enumerate(["top1_accuracy", "top2_accuracy", "top3_accuracy"]):
        if col not in df.columns:
            continue
        vals = df[col].astype(float)
        ax.barh(y + i * height, vals, height=height, label=col.replace("_", " "))
    ax.set_yticks(y + height)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Held-out accuracy")
    ax.set_xlim(0, 1.0)
    ax.set_title(f"Pooled accuracy by model — {crop_detail} / {track_version}")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_per_model_per_movie_heatmap(
    per_movie_df: pd.DataFrame,
    out_png: Path,
    *,
    crop_detail: str,
    track_version: str,
    dpi: int = 300,
) -> None:
    """Heatmap: movies × model families (top-1 accuracy)."""
    if per_movie_df.empty or "model_family" not in per_movie_df.columns:
        return
    pivot = per_movie_df.pivot_table(
        index="movie",
        columns="model_family",
        values="top1_accuracy",
        aggfunc="first",
    )
    if pivot.empty:
        return
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * pivot.shape[1]), max(4, 0.5 * pivot.shape[0])))
    im = ax.imshow(pivot.astype(float).to_numpy(), aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(np.arange(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(pivot.shape[0]))
    ax.set_yticklabels(pivot.index.astype(str))
    ax.set_title(f"Top-1 accuracy by movie and model — {crop_detail} / {track_version}")
    fig.colorbar(im, ax=ax, label="top1_accuracy")
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def write_condition_figures(
    *,
    figures_dir: Path,
    candidate_pred: pd.DataFrame,
    combo_summary: Optional[pd.DataFrame],
    acc: pd.DataFrame,
    event_pred: pd.DataFrame,
    crop_detail: str,
    track_version: str,
    frame_interval_min: float,
    n_representative_cells: int,
    dpi: int,
) -> None:
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    title_prefix = f"{crop_detail} / {track_version}"
    plot_accuracy_bars(
        acc,
        figures_dir / "per_movie_accuracy.png",
        title=f"{title_prefix} per-movie accuracy",
        dpi=dpi,
    )
    pooled = acc[acc["movie"] == "ALL"]
    if not pooled.empty:
        plot_accuracy_bars(
            pooled.assign(movie="pooled"),
            figures_dir / "pooled_accuracy.png",
            title=f"{title_prefix} pooled accuracy",
            dpi=dpi,
        )
    if combo_summary is not None and not combo_summary.empty:
        from .metrics import training_curve_from_combo_summary

        curve = training_curve_from_combo_summary(
            combo_summary,
            crop_detail=crop_detail,
            track_version=track_version,
        )
        curve.to_csv(figures_dir / "training_curve_accuracy_vs_training_data.csv", index=False)
        plot_training_curve(
            curve,
            figures_dir / "training_curve_accuracy_vs_training_data.png",
            title=f"{title_prefix} accuracy vs training movies",
            dpi=dpi,
        )
    gt = extract_gt_mother_bud_frames_from_ranked(candidate_pred)
    pred = extract_pred_mother_bud_frames_from_ranked(candidate_pred)
    plot_representative_cell_raster(
        gt,
        pred,
        None,
        figures_dir / "representative_15_cell_raster.png",
        n_cells=n_representative_cells,
        title=f"{title_prefix} — representative mother cells",
        frame_interval_min=frame_interval_min,
        dpi=dpi,
    )
    for movie in sorted(candidate_pred["movie"].unique()):
        sub = candidate_pred[candidate_pred["movie"] == movie]
        gt_m = gt[gt["movie"] == movie]
        pred_m = pred[pred["movie"] == movie]
        if gt_m.empty and pred_m.empty:
            continue
        plot_representative_cell_raster(
            gt_m,
            pred_m,
            None,
            figures_dir / f"representative_15_cell_raster_{movie}.png",
            n_cells=min(n_representative_cells, 15),
            title=f"{title_prefix} — {movie}",
            frame_interval_min=frame_interval_min,
            dpi=dpi,
        )
