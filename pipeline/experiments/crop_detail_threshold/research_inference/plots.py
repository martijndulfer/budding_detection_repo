"""Plots for research inference outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from pipeline.experiments.crop_detail_threshold.research_inference.metrics import (
    INTER_BUD_COL_BIRTH_TO_BIRTH_H,
    INTER_BUD_COL_END_TO_BEGIN_H,
    LITERATURE_INTER_BUD_MAX_H,
    LITERATURE_INTER_BUD_MIN_H,
)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_budding_events_over_time(event_summary: pd.DataFrame, out: Path) -> None:
    if event_summary.empty or "t_birth" not in event_summary.columns:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    for movie, g in event_summary.groupby("movie"):
        counts = g.groupby("t_birth").size().sort_index()
        ax.plot(counts.index, counts.values, marker="o", label=str(movie))
    ax.set_xlabel("Frame (t_birth)")
    ax.set_ylabel("Budding events assigned")
    ax.set_title("Budding events over time")
    ax.legend(fontsize=8, ncol=2)
    _save(fig, out)


def plot_histogram(series: pd.Series, *, title: str, xlabel: str, out: Path) -> None:
    if series.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(series.dropna(), bins=30, color="#4477AA", edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    _save(fig, out)


def _plot_interval_histogram(
    series: pd.Series,
    *,
    title: str,
    out: Path,
    show_literature_band: bool = True,
) -> None:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(s, bins=30, color="#4477AA", edgecolor="white", alpha=0.85)
    if show_literature_band:
        ax.axvspan(LITERATURE_INTER_BUD_MIN_H, LITERATURE_INTER_BUD_MAX_H, color="#88CCEE", alpha=0.25, label="Literature 90–100 min")
        ax.axvline(LITERATURE_INTER_BUD_MIN_H, color="#44AA99", ls="--", lw=1)
        ax.axvline(LITERATURE_INTER_BUD_MAX_H, color="#44AA99", ls="--", lw=1)
    med = float(s.median())
    mean = float(s.mean())
    ax.axvline(med, color="#CC6677", ls="-", lw=1.5, label=f"Median {med:.2f} h")
    ax.axvline(mean, color="#DDCC77", ls=":", lw=1.5, label=f"Mean {mean:.2f} h")
    ax.set_title(title)
    ax.set_xlabel("Interval (h)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
    _save(fig, out)


def plot_inter_budding_interval_histograms(intervals: pd.DataFrame, out_dir: Path) -> None:
    """Birth-to-birth and end-to-begin inter-budding interval histograms."""
    if intervals.empty:
        return
    bb_col = INTER_BUD_COL_BIRTH_TO_BIRTH_H if INTER_BUD_COL_BIRTH_TO_BIRTH_H in intervals.columns else "inter_budding_interval_h"
    if bb_col in intervals.columns:
        _plot_interval_histogram(
            intervals[bb_col],
            title="Inter-budding interval (birth to birth)",
            out=out_dir / "inter_budding_interval_birth_to_birth_histogram.png",
        )
    eb_col = INTER_BUD_COL_END_TO_BEGIN_H
    if eb_col in intervals.columns and intervals[eb_col].notna().any():
        _plot_interval_histogram(
            intervals[eb_col],
            title="Inter-budding gap (prev bud end → next bud birth)",
            out=out_dir / "inter_budding_interval_end_to_begin_histogram.png",
        )
    # Backward-compatible single plot name (birth-to-birth).
    if bb_col in intervals.columns:
        _plot_interval_histogram(
            intervals[bb_col],
            title="Inter-budding interval (birth to birth)",
            out=out_dir / "inter_budding_duration_histogram.png",
        )


def plot_confidence_vs_assignment_count(event_summary: pd.DataFrame, out: Path) -> None:
    if event_summary.empty:
        return
    counts = (
        event_summary.groupby(["movie", "predicted_mother_cell_id"])
        .cumcount()
        .rename("event_index_per_mother")
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(
        event_summary["mother_assignment_margin"],
        counts,
        alpha=0.5,
        s=12,
    )
    ax.set_xlabel("Assignment margin")
    ax.set_ylabel("Event index per mother track")
    ax.set_title("Confidence vs assignment count")
    _save(fig, out)


def write_all_plots(
    *,
    out_dir: Path,
    event_summary: pd.DataFrame,
    cell_tracks: pd.DataFrame,
    intervals: pd.DataFrame,
) -> None:
    plot_budding_events_over_time(event_summary, out_dir / "budding_events_over_time.png")
    if not cell_tracks.empty:
        plot_histogram(
            cell_tracks["track_duration_h"],
            title="Cell track duration",
            xlabel="Duration (h)",
            out=out_dir / "cell_track_duration_histogram.png",
        )
    if not event_summary.empty:
        counts = event_summary.groupby(["movie", "predicted_mother_cell_id"]).size()
        plot_histogram(counts, title="Buds per cell (mother)", xlabel="n budding events", out=out_dir / "n_buds_per_cell_histogram.png")
    plot_inter_budding_interval_histograms(intervals, out_dir)
    plot_confidence_vs_assignment_count(event_summary, out_dir / "confidence_vs_assignment_count.png")
