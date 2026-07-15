"""Shared margin calibration and per-confidence-bin accuracy reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mother_assignment.models.evaluate import margin_calibration_table

from .track_metrics import add_event_margins, add_event_margins_all_events

CONFIDENCE_BIN_EDGES = (-np.inf, 0.5, 1.5, 2.5, np.inf)
CONFIDENCE_BIN_LABELS = ("low", "medium", "high", "very_high")

_MARGIN_COLUMNS = (
    "top1_minus_top2_margin",
    "margin_top1_top2",
)
_CORRECT_COLUMNS = (
    "top1_correct",
    "is_correct",
)


def _first_col(df: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    for name in names:
        if name in df.columns:
            return name
    return None


def assign_confidence_bin(margin: pd.Series) -> pd.Categorical:
    return pd.cut(
        margin.astype(float),
        bins=list(CONFIDENCE_BIN_EDGES),
        labels=list(CONFIDENCE_BIN_LABELS),
    )


def events_from_candidate_predictions(candidate_pred: pd.DataFrame) -> pd.DataFrame:
    """Labelled event-level margin table from ranked candidate predictions."""
    if candidate_pred.empty:
        return pd.DataFrame()
    if "event_has_manual" in candidate_pred.columns and int(
        pd.to_numeric(candidate_pred["event_has_manual"], errors="coerce").fillna(0).sum()
    ) > 0:
        events = add_event_margins(candidate_pred)
        if not events.empty:
            events = events.rename(
                columns={
                    "margin_top1_top2": "top1_minus_top2_margin",
                    "top1_correct": "is_correct",
                }
            )
            if "confidence_bin" not in events.columns:
                events["confidence_bin"] = assign_confidence_bin(events["top1_minus_top2_margin"])
            return events
    return pd.DataFrame()


def events_from_eval_table(eval_df: pd.DataFrame) -> pd.DataFrame:
    """Event-level margin rows from Step-8 scored evaluation table."""
    if eval_df.empty:
        return pd.DataFrame()
    margin_col = _first_col(eval_df, _MARGIN_COLUMNS)
    if margin_col is None:
        return pd.DataFrame()
    correct_col = _first_col(eval_df, _CORRECT_COLUMNS)
    work = eval_df.copy()
    out = work[["movie", "event_id", margin_col]].copy()
    out = out.rename(columns={margin_col: "top1_minus_top2_margin"})
    if correct_col is not None:
        out["is_correct"] = pd.to_numeric(work[correct_col], errors="coerce")
    if "confidence_bin" in work.columns:
        out["confidence_bin"] = work["confidence_bin"]
    else:
        out["confidence_bin"] = assign_confidence_bin(out["top1_minus_top2_margin"])
    if "predicted_mother_cell_id" in work.columns:
        out["predicted_mother_cell_id"] = work["predicted_mother_cell_id"]
    return out.drop_duplicates(subset=["movie", "event_id"], keep="first")


def resolve_labelled_events(
    *,
    candidate_pred: pd.DataFrame | None = None,
    event_pred: pd.DataFrame | None = None,
    eval_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Pick the best available labelled event-margin table."""
    for source in (
        event_pred,
        events_from_candidate_predictions(candidate_pred) if candidate_pred is not None else None,
        events_from_eval_table(eval_df) if eval_df is not None else None,
    ):
        if source is not None and not source.empty:
            if "is_correct" in source.columns and source["is_correct"].notna().any():
                return source
    for source in (
        event_pred,
        events_from_candidate_predictions(candidate_pred) if candidate_pred is not None else None,
        events_from_eval_table(eval_df) if eval_df is not None else None,
    ):
        if source is not None and not source.empty:
            return source
    return pd.DataFrame()


def margin_calibration_curve(
    candidate_pred: pd.DataFrame | None = None,
    *,
    events: pd.DataFrame | None = None,
    thresholds: list[float] | np.ndarray | None = None,
) -> pd.DataFrame:
    """Accuracy and coverage vs top1−top2 margin threshold."""
    if candidate_pred is not None and not candidate_pred.empty:
        if "event_has_manual" in candidate_pred.columns:
            return margin_calibration_table(candidate_pred, thresholds=thresholds)
    events = events if events is not None else pd.DataFrame()
    if events.empty:
        return pd.DataFrame()

    margin_col = _first_col(events, _MARGIN_COLUMNS) or "top1_minus_top2_margin"
    correct_col = _first_col(events, _CORRECT_COLUMNS)
    if correct_col is None:
        return pd.DataFrame()

    ev = events.dropna(subset=[margin_col, correct_col]).copy()
    if ev.empty:
        return pd.DataFrame()

    n_total = len(ev)
    if thresholds is None:
        margins = ev[margin_col].astype(float)
        if float(margins.median()) < 1.0:
            thresholds = np.linspace(0.0, float(margins.quantile(0.99)), 21)
        else:
            thresholds = np.linspace(0.0, 2.0, 21)

    rows: list[dict[str, float | int]] = []
    for thr in thresholds:
        selected = ev[ev[margin_col].astype(float) >= float(thr)]
        rows.append(
            {
                "margin_threshold": float(thr),
                "n_auto_assigned": int(len(selected)),
                "coverage": float(len(selected) / n_total) if n_total else float("nan"),
                "manual_review_fraction": float(1.0 - len(selected) / n_total) if n_total else float("nan"),
                "top1_accuracy": float(selected[correct_col].astype(float).mean())
                if len(selected)
                else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def per_confidence_bin_accuracy(events: pd.DataFrame) -> pd.DataFrame:
    """Top-1 accuracy and margin summary for each confidence bin."""
    if events.empty:
        return pd.DataFrame()
    margin_col = _first_col(events, _MARGIN_COLUMNS)
    correct_col = _first_col(events, _CORRECT_COLUMNS)
    if margin_col is None or correct_col is None:
        return pd.DataFrame()

    work = events.copy()
    if "confidence_bin" not in work.columns:
        work["confidence_bin"] = assign_confidence_bin(work[margin_col])

    rows: list[dict[str, Any]] = []
    for bin_name, group in work.groupby("confidence_bin", observed=False):
        correct = pd.to_numeric(group[correct_col], errors="coerce")
        scored = correct.notna()
        rows.append(
            {
                "confidence_bin": str(bin_name),
                "n_events": int(len(group)),
                "n_scored": int(scored.sum()),
                "top1_accuracy": float(correct[scored].mean()) if scored.any() else float("nan"),
                "margin_mean": float(group[margin_col].astype(float).mean()) if len(group) else float("nan"),
                "margin_median": float(group[margin_col].astype(float).median()) if len(group) else float("nan"),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    order = {label: i for i, label in enumerate(CONFIDENCE_BIN_LABELS)}
    out["_order"] = out["confidence_bin"].map(order)
    return out.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)


def confidence_margin_stats(events: pd.DataFrame) -> pd.DataFrame:
    margin_col = _first_col(events, _MARGIN_COLUMNS)
    if events.empty or margin_col is None:
        return pd.DataFrame()
    m = events[margin_col].astype(float)
    return pd.DataFrame(
        [
            {
                "mean": float(m.mean()),
                "median": float(m.median()),
                "std": float(m.std()),
                "q10": float(m.quantile(0.10)),
                "q25": float(m.quantile(0.25)),
                "q75": float(m.quantile(0.75)),
                "q90": float(m.quantile(0.90)),
            }
        ]
    )


def plot_margin_calibration_curve(
    calibration: pd.DataFrame,
    out_png: Path,
    *,
    title: str = "Accuracy vs margin threshold",
    dpi: int = 300,
) -> None:
    if calibration.empty:
        return
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(
        calibration["margin_threshold"],
        calibration["top1_accuracy"],
        marker="o",
        color="#0072B2",
        label="Top-1 accuracy",
    )
    ax1.set_xlabel("Minimum top1 − top2 margin")
    ax1.set_ylabel("Top-1 accuracy")
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(
        calibration["margin_threshold"],
        calibration["coverage"],
        marker="s",
        color="#D55E00",
        alpha=0.8,
        label="Coverage",
    )
    ax2.set_ylabel("Coverage (fraction auto-assigned)")
    ax2.set_ylim(0.0, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right")
    ax1.set_title(title)

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_per_confidence_bin_accuracy(
    per_bin: pd.DataFrame,
    out_png: Path,
    *,
    title: str = "Accuracy by confidence bin",
    dpi: int = 300,
) -> None:
    if per_bin.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(per_bin))
    ax.bar(x, per_bin["top1_accuracy"].astype(float), color="#56B4E9", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(per_bin["confidence_bin"].astype(str))
    ax.set_ylabel("Top-1 accuracy")
    ax.set_xlabel("Confidence bin (top1 − top2 margin)")
    ax.set_ylim(0.0, 1.05)
    for i, row in per_bin.iterrows():
        ax.text(
            int(i),
            float(row["top1_accuracy"]) + 0.02,
            f"n={int(row['n_events'])}",
            ha="center",
            fontsize=8,
        )
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_margin_calibration_artifacts(
    out_dir: Path,
    *,
    candidate_pred: pd.DataFrame | None = None,
    event_pred: pd.DataFrame | None = None,
    eval_df: pd.DataFrame | None = None,
    meta: Mapping[str, Any] | None = None,
    title_prefix: str = "",
    dpi: int = 300,
    write_plots: bool = True,
) -> dict[str, str]:
    """Write margin calibration CSVs/plots and per-confidence-bin accuracy."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(meta or {})

    events = resolve_labelled_events(
        candidate_pred=candidate_pred,
        event_pred=event_pred,
        eval_df=eval_df,
    )
    written: dict[str, str] = {}
    if events.empty:
        return written

    events_path = out_dir / "event_margin_confidence.csv"
    events.to_csv(events_path, index=False)
    written["event_margin_confidence_csv"] = str(events_path)

    stats = confidence_margin_stats(events)
    if not stats.empty:
        stats = stats.assign(**meta)
        stats_path = out_dir / "confidence_margin_stats.csv"
        stats.to_csv(stats_path, index=False)
        written["confidence_margin_stats_csv"] = str(stats_path)

    calibration = margin_calibration_curve(candidate_pred=candidate_pred, events=events)
    if not calibration.empty:
        calibration = calibration.assign(**meta)
        cal_path = out_dir / "margin_calibration.csv"
        calibration.to_csv(cal_path, index=False)
        written["margin_calibration_csv"] = str(cal_path)
        if write_plots:
            plot_margin_calibration_curve(
                calibration,
                out_dir / "margin_calibration.png",
                title=f"{title_prefix} accuracy vs margin threshold".strip(),
                dpi=dpi,
            )
            written["margin_calibration_png"] = str(out_dir / "margin_calibration.png")

    per_bin = per_confidence_bin_accuracy(events)
    if not per_bin.empty:
        per_bin = per_bin.assign(**meta)
        per_bin_path = out_dir / "per_confidence_bin_accuracy.csv"
        per_bin.to_csv(per_bin_path, index=False)
        written["per_confidence_bin_accuracy_csv"] = str(per_bin_path)
        if write_plots:
            plot_per_confidence_bin_accuracy(
                per_bin,
                out_dir / "per_confidence_bin_accuracy.png",
                title=f"{title_prefix} accuracy by confidence bin".strip(),
                dpi=dpi,
            )
            written["per_confidence_bin_accuracy_png"] = str(out_dir / "per_confidence_bin_accuracy.png")

    return written
