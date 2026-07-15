"""Plot held-out accuracy vs number of training movies for ladder bundle training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from .model_diagnostics import aggregate_ladder_summary

MODEL_LABELS = {
    "pairwise_logreg": "Pairwise logistic",
    "extra_trees": "ExtraTrees",
}
MODEL_COLORS = {
    "pairwise_logreg": "#4477AA",
    "extra_trees": "#CC6677",
}
MODEL_MARKERS = {
    "pairwise_logreg": "o",
    "extra_trees": "s",
}


def _prepare_plot_tables(
    ladder_aggregated: pd.DataFrame | None,
    ladder_raw: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if ladder_aggregated is not None and not ladder_aggregated.empty:
        agg = ladder_aggregated.copy()
    elif ladder_raw is not None and not ladder_raw.empty:
        agg = aggregate_ladder_summary(ladder_raw)
    else:
        return pd.DataFrame(), pd.DataFrame()

    raw = pd.DataFrame()
    if ladder_raw is not None and not ladder_raw.empty:
        raw = ladder_raw.copy()
        if "validation_type" in raw.columns:
            raw = raw[raw["validation_type"] == "heldout_movies"]
    return agg, raw


def plot_training_size_generalization(
    *,
    ladder_aggregated: pd.DataFrame | None = None,
    ladder_raw: pd.DataFrame | None = None,
    out_dir: Path,
    metric: str = "event_weighted_top1",
    title: str = "Held-out generalization vs training movie count",
) -> dict[str, Path]:
    """Plot ladder learning curves for each model type.

    Returns paths to PNG/PDF/CSV artifacts. Uses event-weighted top-1 as the
    primary curve with fold std error bars; individual held-out folds are shown
    as faint points.
    """
    agg, raw = _prepare_plot_tables(ladder_aggregated, ladder_raw)
    if agg.empty:
        raise ValueError("No held-out ladder metrics available for plotting.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_df = agg.sort_values(["model", "train_movie_count"]).copy()
    plot_df.to_csv(out_dir / "training_size_generalization_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 5.5), layout="constrained")

    for model, grp in plot_df.groupby("model", sort=True):
        label = MODEL_LABELS.get(str(model), str(model))
        color = MODEL_COLORS.get(str(model), None)
        marker = MODEL_MARKERS.get(str(model), "o")
        x = grp["train_movie_count"].astype(int)
        y = grp[metric].astype(float)
        yerr = grp["std_top1"].astype(float)

        if not raw.empty and "model" in raw.columns:
            fold_pts = raw.loc[raw["model"] == model]
            ax.scatter(
                fold_pts["train_movie_count"].astype(int),
                fold_pts["top1_accuracy"].astype(float),
                s=18,
                alpha=0.22,
                color=color,
                linewidths=0,
                zorder=1,
            )

        ax.errorbar(
            x,
            y,
            yerr=yerr,
            label=label,
            color=color,
            marker=marker,
            markersize=7,
            linewidth=2.0,
            capsize=4,
            zorder=3,
        )

    ax.set_xlabel("Training movies (held-out validation on remaining movies)")
    ax.set_ylabel("Held-out top-1 accuracy")
    ax.set_title(title)
    ax.set_xticks(sorted(plot_df["train_movie_count"].unique()))
    ax.set_ylim(0.65, 1.0)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", framealpha=0.9)

    # Annotate fold counts under x-axis tick labels
    tick_counts = (
        plot_df.groupby("train_movie_count")["n_bundles"]
        .max()
        .to_dict()
    )
    xticks = ax.get_xticks()
    xlabels = [f"{int(t)}\n({tick_counts.get(int(t), tick_counts.get(t, ''))} folds)" for t in xticks]
    ax.set_xticklabels(xlabels)

    note = (
        "Solid lines: event-weighted mean top-1 across held-out folds at each training size. "
        "Error bars: std across folds. Faint points: individual fold accuracies."
    )
    fig.text(0.01, 0.01, note, ha="left", va="bottom", fontsize=8.5, color="#333333")

    png_path = out_dir / "training_size_generalization.png"
    pdf_path = out_dir / "training_size_generalization.pdf"
    fig.savefig(png_path, dpi=180)
    fig.savefig(pdf_path)
    plt.close(fig)

    return {
        "png": png_path,
        "pdf": pdf_path,
        "csv": out_dir / "training_size_generalization_curve.csv",
    }


def write_training_size_interpretation(
    ladder_aggregated: pd.DataFrame,
    *,
    out_path: Path,
) -> str:
    """Short text summary of whether more training movies help each model."""
    lines = ["Training-size generalization summary", ""]
    if ladder_aggregated.empty:
        lines.append("No ladder aggregation available.")
        out_path.write_text("\n".join(lines), encoding="utf-8")
        return "\n".join(lines)

    for model, grp in ladder_aggregated.groupby("model", sort=True):
        ordered = grp.sort_values("train_movie_count")
        label = MODEL_LABELS.get(str(model), str(model))
        first_k = int(ordered.iloc[0]["train_movie_count"])
        last_k = int(ordered.iloc[-1]["train_movie_count"])
        first_acc = float(ordered.iloc[0]["event_weighted_top1"])
        last_acc = float(ordered.iloc[-1]["event_weighted_top1"])
        delta = last_acc - first_acc
        direction = "improves" if delta > 0.005 else "plateaus" if abs(delta) <= 0.005 else "declines"
        lines.append(
            f"{label}: {first_acc:.3f} at {first_k} movie(s) -> {last_acc:.3f} at {last_k} movie(s) "
            f"({direction}, Δ={delta:+.3f})."
        )
    text = "\n".join(lines) + "\n"
    out_path.write_text(text, encoding="utf-8")
    return text
