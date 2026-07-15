"""Plots for self-supervised track reliability experiment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GT_COLOR = "#2166AC"
PRED_COLOR = "#E67E22"
BIO_COLOR = "#2CA02C"

VALIDATION_COHORT_ORDER = (
    "all_labelled",
    "high_quality_labelled",
    "bio_interesting_labelled",
    "bio_interesting_only_labelled",
    "analysis_ready_labelled",
    "excluded_labelled",
)
VALIDATION_COHORT_COLORS = {
    "all_labelled": GT_COLOR,
    "high_quality_labelled": PRED_COLOR,
    "bio_interesting_labelled": "#9ACD32",
    "bio_interesting_only_labelled": "#DAA520",
    "analysis_ready_labelled": BIO_COLOR,
    "excluded_labelled": "#CCCCCC",
}

SELECTION_TIER_COLORS = {
    "analysis_ready": BIO_COLOR,
    "high_quality": PRED_COLOR,
    "bio_quality_partial": "#FFB347",
    "bio_interesting_only": "#9ACD32",
    "reliable_only": PRED_COLOR,
    "excluded": "#CCCCCC",
}

NORMALIZED_METRIC_SPECS: tuple[tuple[str, str], ...] = (
    ("norm_length_score", "Relative lifespan (norm)"),
    ("norm_budding_span", "Budding span / movie max"),
    ("norm_stability_score", "Budding stability (norm)"),
    ("norm_freq_score_raw", "Budding rate (norm, raw)"),
    ("norm_budding_rate_reliability", "Rate reliability (short-track discount)"),
    ("norm_freq_score", "Budding rate (norm, reliable)"),
    ("track_quality_score", "Track quality score"),
    ("bio_interest_score", "Bio-interest score"),
    ("health_score", "Health score"),
)


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_experiment_dashboard(
    tracks: pd.DataFrame,
    *,
    summary: dict[str, Any],
    model_name: str,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = tracks.copy()

    # --- Figure 1: selection landscape ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    ax = axes[0, 0]
    colors = df["selection_tier"].map(SELECTION_TIER_COLORS).fillna("#CCCCCC")
    ax.scatter(
        df["relative_track_lifespan"].fillna(0) if "relative_track_lifespan" in df.columns else df["track_duration_h"].fillna(0),
        (df["pred_buds_per_hour_reliable"] if "pred_buds_per_hour_reliable" in df.columns else df["pred_buds_per_hour"]).fillna(0),
        c=colors,
        s=35 + 8 * df["n_pred_events"].fillna(0),
        alpha=0.8,
        edgecolors="white",
        linewidths=0.3,
    )
    ax.set_xlabel("Relative track lifespan (cell / movie max)" if "relative_track_lifespan" in df.columns else "Track duration (h)")
    ax.set_ylabel("Predicted buds per hour (duration-adjusted)")
    ax.set_title("Long × frequent budding (size = n buds)")
    from matplotlib.lines import Line2D

    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor=BIO_COLOR, label="Analysis ready"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=PRED_COLOR, label="High quality"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFB347", label="Bio+quality partial"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#9ACD32", label="Bio only"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#CCC", label="Excluded"),
        ],
        fontsize=7,
        loc="upper right",
    )

    ax = axes[0, 1]
    ax.scatter(
        df.get("track_quality_score", df["health_score"]),
        df["bio_interest_score"],
        c=df["include_in_analysis"].map({True: BIO_COLOR, False: "#CCC"}),
        s=40,
        alpha=0.85,
    )
    ax.set_xlabel("Track quality score (margin / stability)")
    ax.set_ylabel("Bio-interest score (length / budding)")
    ax.set_title("Selection space")

    ax = axes[1, 0]
    tiers = ["all_predicted_mothers", "high_quality", "bio_interesting", "analysis_ready"]
    cohorts = summary.get("label_free_cohorts", {})
    x = np.arange(len(tiers))
    widths = [cohorts.get(t, {}).get("n_tracks", 0) for t in tiers]
    ax.bar(x, widths, color=[GT_COLOR, PRED_COLOR, "#9ACD32", BIO_COLOR])
    ax.set_xticks(x)
    ax.set_xticklabels(["All", "High\nquality", "Bio\ninteresting", "Analysis\nready"], fontsize=8)
    ax.set_ylabel("Mother tracks")
    ax.set_title("Label-free cohort sizes")
    for i, v in enumerate(widths):
        ax.text(i, v + 1, str(v), ha="center", fontsize=9)

    ax = axes[1, 1]
    val = summary.get("validation_only", {})
    if val:
        names = [n for n in VALIDATION_COHORT_ORDER if n in val]
        f1s = [val[k].get("mean_track_f1", float("nan")) for k in names]
        colors = [VALIDATION_COHORT_COLORS.get(k, "#888") for k in names]
        ax.bar(np.arange(len(names)), f1s, color=colors)
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=6)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Mean track F1 (validation only)")
        ax.set_title("Manual-label validation (not used in selection)")
        for i, v in enumerate(f1s):
            if np.isfinite(v):
                ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No manual validation", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()

    fig.suptitle(f"Self-supervised track selection — {model_name}", fontsize=13, y=1.01)
    _save(fig, out_dir / "selection_dashboard.png")

    # --- Figure 2: stability vs duration for analysis-ready ---
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ready = df.loc[df["include_in_analysis"]]
    other = df.loc[~df["include_in_analysis"]]
    ax2.scatter(
        other["pred_halflife_cv"].fillna(0.5),
        (other["relative_track_lifespan"] if "relative_track_lifespan" in other.columns else other["track_duration_h"]).fillna(0),
        c="#DDD",
        s=30,
        label="Excluded",
        alpha=0.7,
    )
    ax2.scatter(
        ready["pred_halflife_cv"].fillna(0.5),
        (ready["relative_track_lifespan"] if "relative_track_lifespan" in ready.columns else ready["track_duration_h"]).fillna(0),
        c=BIO_COLOR,
        s=50,
        label="Analysis ready",
        alpha=0.9,
        edgecolors="white",
    )
    ax2.axvline(0.35, color="#888", ls=":", lw=1, label="CV=0.35 stability")
    ax2.set_xlabel("Predicted budding halflife CV (lower = more stable)")
    ax2.set_ylabel("Relative track lifespan" if "relative_track_lifespan" in df.columns else "Track duration (h)")
    ax2.set_title("Stable, long tracks selected for biological analysis")
    ax2.legend(loc="upper right")
    _save(fig2, out_dir / "stable_long_tracks.png")

    # --- Figure 3: top analysis-ready tracks table as horizontal bar ---
    if not ready.empty:
        top = ready.sort_values("bio_interest_score", ascending=False).head(15)
        fig3, ax3 = plt.subplots(figsize=(9, 6))
        labels = top["mother_label"] if "mother_label" in top.columns else top.apply(
            lambda r: f"{r['movie']} cell {int(r['mother_cell_id'])}", axis=1
        )
        y = np.arange(len(top))
        ax3.barh(y, top["bio_interest_score"], color=BIO_COLOR, alpha=0.85)
        ax3.set_yticks(y)
        ax3.set_yticklabels(labels, fontsize=8)
        ax3.invert_yaxis()
        ax3.set_xlabel("Bio-interest score")
        ax3.set_title("Top analysis-ready mother tracks (label-free ranking)")
        dur = top["relative_track_lifespan"].fillna(0).to_numpy() if "relative_track_lifespan" in top.columns else top["track_duration_h"].fillna(0).to_numpy()
        nb = top["n_pred_events"].fillna(0).astype(int).to_numpy()
        cv = top["pred_halflife_cv"].fillna(float("nan"))
        for i, (d, n, c) in enumerate(zip(dur, nb, cv)):
            cv_s = f"{c:.2f}" if np.isfinite(c) else "n/a"
            dur_s = f"rel={d:.2f}" if "relative_track_lifespan" in top.columns else f"{d:.1f}h"
            ax3.text(top["bio_interest_score"].iloc[i] + 0.01, i, f"{dur_s}, {n} buds, CV={cv_s}", va="center", fontsize=7)
        _save(fig3, out_dir / "top_analysis_ready_tracks.png")

    plot_normalized_metrics_spread(df, model_name=model_name, out_dir=out_dir)
    plot_quality_bio_separation(df, summary=summary, model_name=model_name, out_dir=out_dir)


def plot_quality_bio_separation(
    tracks: pd.DataFrame,
    *,
    summary: dict[str, Any],
    model_name: str,
    out_dir: Path,
) -> None:
    """Dual-axis separation: quality (accuracy proxy) vs bio-interest; validation overlay."""
    df = tracks.copy()
    if "track_quality_score" not in df.columns:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    tiers = df.get("selection_tier", pd.Series("excluded", index=df.index)).astype(str)
    colors = tiers.map(SELECTION_TIER_COLORS).fillna("#CCCCCC")
    ax.scatter(
        df["track_quality_score"],
        df["bio_interest_score"],
        c=colors,
        s=32 + 6 * df.get("n_pred_events", 1).fillna(1),
        alpha=0.85,
        edgecolors="white",
        linewidths=0.25,
    )
    q_thr = float(df["track_quality_score"].quantile(0.35))
    b_thr = float(df["bio_interest_score"].quantile(0.60))
    ax.axvline(q_thr, color=PRED_COLOR, ls=":", lw=1, alpha=0.8)
    ax.axhline(b_thr, color="#9ACD32", ls=":", lw=1, alpha=0.8)
    ax.set_xlabel("Track quality score")
    ax.set_ylabel("Bio-interest score")
    ax.set_title("Dual-axis selection (label-free)")

    ax = axes[1]
    labelled = df.loc[df.get("has_manual_gt", False) == True] if "has_manual_gt" in df.columns else pd.DataFrame()
    if not labelled.empty and "track_f1" in labelled.columns:
        good = labelled["track_f1"].astype(float) >= 0.9
        ax.scatter(
            labelled.loc[~good, "track_quality_score"],
            labelled.loc[~good, "bio_interest_score"],
            c="#CCC",
            s=35,
            alpha=0.7,
            label=f"F1 < 0.9 (n={int((~good).sum())})",
        )
        ax.scatter(
            labelled.loc[good, "track_quality_score"],
            labelled.loc[good, "bio_interest_score"],
            c=GT_COLOR,
            s=45,
            alpha=0.9,
            edgecolors="white",
            linewidths=0.3,
            label=f"F1 ≥ 0.9 (n={int(good.sum())})",
        )
        ax.axvline(q_thr, color=PRED_COLOR, ls=":", lw=1, alpha=0.8)
        ax.axhline(b_thr, color="#9ACD32", ls=":", lw=1, alpha=0.8)
        ax.legend(fontsize=8, loc="upper left")
        ax.set_title("Validation: good vs bad tracks")
    else:
        ax.text(0.5, 0.5, "No manual validation", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    ax.set_xlabel("Track quality score")
    ax.set_ylabel("Bio-interest score")

    disc = summary.get("discrimination_auc_proxy", {})
    if disc:
        top = sorted(disc.items(), key=lambda kv: kv[1], reverse=True)[:3]
        note = "  ".join(f"{k.split('_')[0]}={v:.2f}" for k, v in top)
        fig.text(0.5, 0.01, f"AUC proxy (validation): {note}", ha="center", fontsize=8)

    fig.suptitle(f"Quality vs bio separation — {model_name}", fontsize=12)
    fig.tight_layout()
    _save(fig, out_dir / "quality_bio_separation.png")


def _tier_colors(df: pd.DataFrame) -> np.ndarray:
    tiers = df.get("selection_tier", pd.Series("excluded", index=df.index)).astype(str)
    return tiers.map(SELECTION_TIER_COLORS).fillna("#CCCCCC").to_numpy()


def plot_normalized_metrics_spread(
    tracks: pd.DataFrame,
    *,
    model_name: str,
    out_dir: Path,
) -> None:
    """Histograms and scatter panels for normalized track metric components."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = tracks.copy()
    metrics = [(col, label) for col, label in NORMALIZED_METRIC_SPECS if col in df.columns]
    if not metrics:
        return

    colors = _tier_colors(df)

    # --- Histogram grid ---
    n_metrics = len(metrics)
    n_cols = 4
    n_rows = int(np.ceil(n_metrics / n_cols))
    fig_hist, axes = plt.subplots(n_rows, n_cols, figsize=(3.6 * n_cols, 2.8 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, (col, label) in zip(axes_flat, metrics):
        for tier, color in SELECTION_TIER_COLORS.items():
            sub = df.loc[df.get("selection_tier", "") == tier, col].astype(float).dropna()
            if len(sub):
                ax.hist(
                    sub,
                    bins=15,
                    color=color,
                    alpha=0.55,
                    edgecolor="white",
                    linewidth=0.3,
                    density=True,
                )
        ax.set_xlim(0, 1.05)
        ax.set_title(label, fontsize=9)
        ax.set_ylabel("Density", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes_flat[len(metrics) :]:
        ax.set_axis_off()

    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], color=c, lw=6, label=t.replace("_", " "))
        for t, c in SELECTION_TIER_COLORS.items()
    ]
    fig_hist.legend(handles=handles, fontsize=7, loc="lower center", ncol=4, frameon=False)
    fig_hist.suptitle(f"Normalized track metrics — distributions ({model_name})", fontsize=12, y=1.02)
    fig_hist.tight_layout()
    _save(fig_hist, out_dir / "normalized_metrics_histograms.png")

    # --- Key pairwise scatters ---
    scatter_pairs: tuple[tuple[str, str, str], ...] = (
        ("norm_length_score", "norm_stability_score", "Lifespan vs stability"),
        ("norm_length_score", "norm_freq_score", "Lifespan vs reliable budding rate"),
        ("norm_budding_rate_reliability", "norm_freq_score_raw", "Rate reliability vs raw rate"),
        ("norm_stability_score", "norm_freq_score", "Stability vs reliable budding rate"),
        ("track_quality_score", "bio_interest_score", "Quality vs bio-interest"),
        ("track_quality_score", "norm_stability_score", "Quality vs stability"),
    )
    pairs = [(x, y, title) for x, y, title in scatter_pairs if x in df.columns and y in df.columns]
    if not pairs:
        return

    n_pairs = len(pairs)
    n_cols = 3
    n_rows = int(np.ceil(n_pairs / n_cols))
    fig_sc, axes_sc = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.8 * n_rows))
    axes_sc_flat = np.atleast_1d(axes_sc).ravel()
    label_map = dict(metrics)

    for ax, (xcol, ycol, title) in zip(axes_sc_flat, pairs):
        x = df[xcol].astype(float)
        y = df[ycol].astype(float)
        sizes = 28 + 6 * df.get("n_pred_events", pd.Series(1, index=df.index)).fillna(1)
        ax.scatter(x, y, c=colors, s=sizes, alpha=0.82, edgecolors="white", linewidths=0.25)
        ax.set_xlabel(label_map.get(xcol, xcol), fontsize=8)
        ax.set_ylabel(label_map.get(ycol, ycol), fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_xlim(-0.02, 1.05)
        ax.set_ylim(-0.02, 1.05)
        ax.tick_params(labelsize=7)
        if xcol == "norm_length_score":
            ax.axvline(0.35, color="#888", ls=":", lw=0.8)
        if ycol == "norm_stability_score" or xcol == "norm_stability_score":
            ax.axhline(0.65, color="#888", ls=":", lw=0.8)

    for ax in axes_sc_flat[len(pairs) :]:
        ax.set_axis_off()

    fig_sc.legend(handles=handles, fontsize=7, loc="lower center", ncol=4, frameon=False)
    fig_sc.suptitle(f"Normalized track metrics — scatter ({model_name})", fontsize=12, y=1.02)
    fig_sc.tight_layout()
    _save(fig_sc, out_dir / "normalized_metrics_scatter.png")


def write_report_md(summary: dict[str, Any], out: Path) -> None:
    lines = [
        "# Self-supervised track reliability experiment",
        "",
        f"**Model:** {summary.get('model', '?')}",
        "",
        "Manual labels are **not** used for selection — validation block only.",
        "",
        "## Label-free cohorts",
        "",
    ]
    for name, stats in summary.get("label_free_cohorts", {}).items():
        lines.append(f"### {name}")
        lines.append(f"- n tracks: {stats.get('n_tracks', 0)}")
        lines.append(f"- median duration (h): {stats.get('median_track_duration_h', float('nan')):.2f}")
        if stats.get("median_relative_lifespan") is not None and np.isfinite(stats.get("median_relative_lifespan", float('nan'))):
            lines.append(f"- median relative lifespan: {stats.get('median_relative_lifespan', float('nan')):.1%}")
        lines.append(f"- median n buds: {stats.get('median_n_pred_buds', float('nan')):.1f}")
        lines.append(f"- median buds/h: {stats.get('median_buds_per_hour', float('nan')):.3f}")
        lines.append(f"- frac stable budding: {stats.get('frac_stable_budding', float('nan')):.1%}")
        lines.append("")

    lines.extend(["## Validation only (manual GT)", ""])
    disc = summary.get("discrimination_auc_proxy", {})
    if disc:
        lines.append("### Score separation (AUC proxy for F1 ≥ 0.9)")
        for k, v in sorted(disc.items(), key=lambda kv: kv[1], reverse=True):
            lines.append(f"- {k}: {v:.3f}")
        lines.append("")
    for name, stats in summary.get("validation_only", {}).items():
        lines.append(
            f"- **{name}**: n={stats.get('n_tracks')}, "
            f"mean F1={stats.get('mean_track_f1', float('nan')):.3f}, "
            f"perfect={stats.get('frac_perfect_rp', float('nan')):.1%}"
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
