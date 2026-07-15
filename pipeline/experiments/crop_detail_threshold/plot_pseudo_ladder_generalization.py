"""Learning-curve plots for pseudo-label ladder experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXPERIMENT_LABELS = {
    "equal_energy_teacher": "Equal-energy teacher",
    "pseudo_extra_trees_Q50_hard": "Pseudo ExtraTrees Q50 hard",
    "supervised_extra_trees": "Supervised ExtraTrees",
    "supervised_pairwise": "Supervised pairwise",
}

EXPERIMENT_COLORS = {
    "equal_energy_teacher": "#888888",
    "pseudo_extra_trees_Q50_hard": "#CC6677",
    "supervised_extra_trees": "#4477AA",
    "supervised_pairwise": "#228833",
}

EXPERIMENT_MARKERS = {
    "equal_energy_teacher": "v",
    "pseudo_extra_trees_Q50_hard": "s",
    "supervised_extra_trees": "o",
    "supervised_pairwise": "^",
}

PLOT_ORDER = [
    "equal_energy_teacher",
    "pseudo_extra_trees_Q50_hard",
    "supervised_pairwise",
    "supervised_extra_trees",
]


def _event_weighted_mean(grp: pd.DataFrame, col: str) -> float:
    w = grp["n_events"].astype(float)
    v = grp[col].astype(float)
    if w.sum() <= 0:
        return float(v.mean())
    return float(np.average(v, weights=w))


def aggregate_pseudo_ladder_summary(fold_df: pd.DataFrame) -> pd.DataFrame:
    """Mean/std and event-weighted top-1 by experiment and training size."""
    if fold_df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for (exp_id, k), grp in fold_df.groupby(["experiment_id", "train_movie_count"], sort=True):
        rows.append(
            {
                "experiment_id": exp_id,
                "label": EXPERIMENT_LABELS.get(str(exp_id), str(exp_id)),
                "train_movie_count": int(k),
                "n_folds": int(len(grp)),
                "total_validation_events": int(grp["n_events"].astype(float).sum()),
                "mean_top1": float(grp["top1_accuracy"].mean()),
                "std_top1": float(grp["top1_accuracy"].std(ddof=0)) if len(grp) > 1 else 0.0,
                "event_weighted_top1": _event_weighted_mean(grp, "top1_accuracy"),
                "mean_top2": float(grp["top2_accuracy"].mean()),
                "event_weighted_top2": _event_weighted_mean(grp, "top2_accuracy"),
            }
        )
    return pd.DataFrame(rows).sort_values(["experiment_id", "train_movie_count"])


def _fold_key(df: pd.DataFrame) -> pd.Series:
    return df["train_movies"].astype(str) + "|" + df["validation_movies"].astype(str)


def build_relative_to_teacher_tables(fold_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-fold and aggregated accuracy delta vs teacher on the same split."""
    teacher = fold_df.loc[fold_df["experiment_id"] == "equal_energy_teacher"].copy()
    if teacher.empty:
        return pd.DataFrame(), pd.DataFrame()
    teacher = teacher.assign(_fold_key=_fold_key(teacher))
    t_map = teacher.set_index("_fold_key")["top1_accuracy"].to_dict()

    fold_rows: list[dict[str, Any]] = []
    for exp_id in PLOT_ORDER:
        if exp_id == "equal_energy_teacher":
            continue
        sub = fold_df.loc[fold_df["experiment_id"] == exp_id].copy()
        sub["_fold_key"] = _fold_key(sub)
        for _, row in sub.iterrows():
            t_acc = float(t_map.get(row["_fold_key"], np.nan))
            acc = float(row["top1_accuracy"])
            if not np.isfinite(t_acc):
                continue
            fold_rows.append(
                {
                    "experiment_id": exp_id,
                    "label": EXPERIMENT_LABELS.get(exp_id, exp_id),
                    "train_movie_count": int(row["train_movie_count"]),
                    "top1_accuracy": acc,
                    "teacher_top1": t_acc,
                    "delta_top1": acc - t_acc,
                    "relative_gain": (acc - t_acc) / t_acc if t_acc > 0 else np.nan,
                    "n_events": int(row["n_events"]),
                }
            )
    rel_fold = pd.DataFrame(fold_rows)
    if rel_fold.empty:
        return rel_fold, pd.DataFrame()

    agg_rows: list[dict[str, Any]] = []
    for (exp_id, k), grp in rel_fold.groupby(["experiment_id", "train_movie_count"], sort=True):
        w = grp["n_events"].astype(float)
        agg_rows.append(
            {
                "experiment_id": exp_id,
                "label": EXPERIMENT_LABELS.get(str(exp_id), str(exp_id)),
                "train_movie_count": int(k),
                "n_folds": int(len(grp)),
                "mean_delta_top1": float(grp["delta_top1"].mean()),
                "std_delta_top1": float(grp["delta_top1"].std(ddof=0)) if len(grp) > 1 else 0.0,
                "event_weighted_delta_top1": float(np.average(grp["delta_top1"], weights=w)),
                "std_relative_gain": float(grp["relative_gain"].std(ddof=0)) if len(grp) > 1 else 0.0,
                "mean_relative_gain_pct": 100.0 * float(grp["relative_gain"].mean()),
                "event_weighted_relative_gain_pct": 100.0
                * float(np.average(grp["relative_gain"], weights=w)),
            }
        )
    return rel_fold, pd.DataFrame(agg_rows).sort_values(["experiment_id", "train_movie_count"])


def plot_pseudo_ladder_training_curves(
    fold_df: pd.DataFrame,
    *,
    out_dir: Path,
    title: str = "Held-out top-1 vs training movie count",
) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = aggregate_pseudo_ladder_summary(fold_df)
    agg.to_csv(out_dir / "training_size_generalization_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    for exp_id in PLOT_ORDER:
        grp = agg.loc[agg["experiment_id"] == exp_id]
        if grp.empty:
            continue
        raw = fold_df.loc[fold_df["experiment_id"] == exp_id]
        color = EXPERIMENT_COLORS.get(exp_id)
        marker = EXPERIMENT_MARKERS.get(exp_id, "o")
        label = EXPERIMENT_LABELS.get(exp_id, exp_id)
        ax.scatter(
            raw["train_movie_count"],
            raw["top1_accuracy"],
            s=20,
            alpha=0.2,
            color=color,
            linewidths=0,
            zorder=1,
        )
        ax.errorbar(
            grp["train_movie_count"],
            grp["event_weighted_top1"],
            yerr=grp["std_top1"],
            label=label,
            color=color,
            marker=marker,
            markersize=7,
            linewidth=2.0,
            capsize=4,
            zorder=3,
        )

    tick_counts = agg.groupby("train_movie_count")["n_folds"].max().to_dict()
    ax.set_xticks(sorted(agg["train_movie_count"].unique()))
    ax.set_xticklabels(
        [f"{int(t)}\n({tick_counts.get(int(t), '')} folds)" for t in sorted(agg["train_movie_count"].unique())]
    )
    ax.set_xlabel("Training movies")
    ax.set_ylabel("Held-out top-1 accuracy (manual events only)")
    ax.set_title(title)
    ax.set_ylim(0.65, 1.0)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", framealpha=0.9)
    fig.text(
        0.01,
        0.01,
        "Lines: event-weighted mean top-1; error bars: std across folds; faint points: individual folds.",
        fontsize=8.5,
        color="#333333",
    )
    png = out_dir / "training_size_generalization.png"
    fig.savefig(png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {"png": png, "csv": out_dir / "training_size_generalization_curve.csv"}


def plot_pseudo_ladder_relative_accuracy(
    fold_df: pd.DataFrame,
    *,
    out_dir: Path,
    title: str = "Accuracy gain vs equal-energy teacher",
) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rel_fold, rel_agg = build_relative_to_teacher_tables(fold_df)
    if rel_agg.empty:
        raise ValueError("No teacher baseline rows found for relative accuracy plot.")
    rel_fold.to_csv(out_dir / "relative_accuracy_per_fold.csv", index=False)
    rel_agg.to_csv(out_dir / "relative_accuracy_by_train_size.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")

    # Absolute delta (pp)
    ax = axes[0]
    for exp_id in PLOT_ORDER:
        if exp_id == "equal_energy_teacher":
            continue
        grp = rel_agg.loc[rel_agg["experiment_id"] == exp_id]
        raw = rel_fold.loc[rel_fold["experiment_id"] == exp_id]
        if grp.empty:
            continue
        color = EXPERIMENT_COLORS.get(exp_id)
        marker = EXPERIMENT_MARKERS.get(exp_id, "o")
        ax.scatter(raw["train_movie_count"], 100 * raw["delta_top1"], s=20, alpha=0.2, color=color, linewidths=0)
        ax.errorbar(
            grp["train_movie_count"],
            100 * grp["event_weighted_delta_top1"],
            yerr=100 * grp["std_delta_top1"],
            label=EXPERIMENT_LABELS.get(exp_id, exp_id),
            color=color,
            marker=marker,
            capsize=4,
            linewidth=2.0,
        )
    ax.axhline(0, color="#444444", linewidth=1, linestyle="--")
    ax.set_xlabel("Training movies")
    ax.set_ylabel("Δ top-1 vs teacher (percentage points)")
    ax.set_title("Absolute gain over teacher")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(loc="best", fontsize=8)

    # Relative percent gain
    ax = axes[1]
    for exp_id in PLOT_ORDER:
        if exp_id == "equal_energy_teacher":
            continue
        grp = rel_agg.loc[rel_agg["experiment_id"] == exp_id]
        raw = rel_fold.loc[rel_fold["experiment_id"] == exp_id]
        if grp.empty:
            continue
        color = EXPERIMENT_COLORS.get(exp_id)
        marker = EXPERIMENT_MARKERS.get(exp_id, "o")
        ax.scatter(
            raw["train_movie_count"],
            100 * raw["relative_gain"],
            s=20,
            alpha=0.2,
            color=color,
            linewidths=0,
        )
        ax.errorbar(
            grp["train_movie_count"],
            grp["event_weighted_relative_gain_pct"],
            yerr=100 * grp["std_relative_gain"],
            label=EXPERIMENT_LABELS.get(exp_id, exp_id),
            color=color,
            marker=marker,
            capsize=4,
            linewidth=2.0,
        )
    ax.axhline(0, color="#444444", linewidth=1, linestyle="--")
    ax.set_xlabel("Training movies")
    ax.set_ylabel("Relative gain vs teacher (%)")
    ax.set_title("Relative improvement over teacher")
    ax.grid(True, alpha=0.25, linestyle="--")

    fig.suptitle(title, fontsize=12)
    png = out_dir / "training_size_relative_accuracy.png"
    fig.savefig(png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {
        "png": png,
        "relative_csv": out_dir / "relative_accuracy_by_train_size.csv",
        "relative_fold_csv": out_dir / "relative_accuracy_per_fold.csv",
    }


def plot_pseudo_ladder_generalization(
    fold_summary_csv: Path,
    *,
    out_dir: Path | None = None,
    title_prefix: str = "",
) -> dict[str, Path]:
    fold_df = pd.read_csv(fold_summary_csv)
    out_dir = Path(out_dir) if out_dir is not None else Path(fold_summary_csv).parent
    prefix = f"{title_prefix} — " if title_prefix else ""
    paths = {}
    paths.update(
        plot_pseudo_ladder_training_curves(
            fold_df,
            out_dir=out_dir,
            title=f"{prefix}Held-out top-1 vs training movie count",
        )
    )
    paths.update(
        plot_pseudo_ladder_relative_accuracy(
            fold_df,
            out_dir=out_dir,
            title=f"{prefix}Accuracy change vs equal-energy teacher",
        )
    )
    return paths
