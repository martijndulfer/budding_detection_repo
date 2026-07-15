"""TP/FP size-distribution analysis and adaptive postfilter reference stats."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from pipeline.bud_event_labels import export_labeled_events_for_trial

logger = logging.getLogger(__name__)

SIZE_COLUMNS = ("mean_area", "min_area", "area_cv", "duration", "mean_velocity")


def export_event_labels(
    *,
    trial_dir: str | Path,
    movies: Sequence[str],
    manual_buds_by_movie: Mapping[str, Path],
    max_dist: float = 10.0,
    max_dt: float = 10.0,
) -> pd.DataFrame:
    """Write ``pipeline_event_labels.csv`` under ``trial_dir``."""
    trial_dir = Path(trial_dir)
    labels = export_labeled_events_for_trial(
        trial_dir=trial_dir,
        movies=list(movies),
        max_dist=max_dist,
        max_dt=max_dt,
        manual_buds_by_movie=dict(manual_buds_by_movie),
    )
    if labels.empty:
        logger.warning("No labeled events exported for %s", trial_dir)
        return labels
    out_csv = trial_dir / "pipeline_event_labels.csv"
    labels.to_csv(out_csv, index=False)
    logger.info("Wrote %d labeled events to %s", len(labels), out_csv)
    return labels


def _histogram_summary(series: pd.Series, *, bins: int = 12) -> list[dict[str, Any]]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return []
    counts, edges = np.histogram(values.to_numpy(), bins=bins)
    rows: list[dict[str, Any]] = []
    for count, left, right in zip(counts, edges[:-1], edges[1:]):
        rows.append(
            {
                "bin_left": float(left),
                "bin_right": float(right),
                "count": int(count),
            }
        )
    return rows


def compute_tp_size_reference(labels: pd.DataFrame) -> dict[str, Any]:
    """Aggregate TP size reference stats used for adaptive ``min_mean_area``."""
    if labels.empty or "label" not in labels.columns:
        return {
            "n_tp": 0,
            "n_fp": 0,
            "median_mean_area": float("nan"),
            "mean_mean_area": float("nan"),
            "p25_mean_area": float("nan"),
            "p75_mean_area": float("nan"),
            "global_detection_mean_area": float("nan"),
        }

    tp = labels[labels["label"] == "tp"].copy()
    fp = labels[labels["label"] == "fp"].copy()
    tp_mean_area = pd.to_numeric(tp.get("mean_area"), errors="coerce").dropna()

    return {
        "n_tp": int(len(tp)),
        "n_fp": int(len(fp)),
        "median_mean_area": float(tp_mean_area.median()) if not tp_mean_area.empty else float("nan"),
        "mean_mean_area": float(tp_mean_area.mean()) if not tp_mean_area.empty else float("nan"),
        "p25_mean_area": float(tp_mean_area.quantile(0.25)) if not tp_mean_area.empty else float("nan"),
        "p75_mean_area": float(tp_mean_area.quantile(0.75)) if not tp_mean_area.empty else float("nan"),
        "global_detection_mean_area": float(
            pd.to_numeric(labels.get("mean_area"), errors="coerce").mean()
        ),
    }


def analyze_and_write_size_report(
    *,
    trial_dir: str | Path,
    movies: Sequence[str],
    manual_buds_by_movie: Mapping[str, Path],
    max_dist: float = 10.0,
    max_dt: float = 10.0,
) -> dict[str, Any]:
    """Export labels, write histogram tables, and return TP reference stats."""
    trial_dir = Path(trial_dir)
    labels = export_event_labels(
        trial_dir=trial_dir,
        movies=movies,
        manual_buds_by_movie=manual_buds_by_movie,
        max_dist=max_dist,
        max_dt=max_dt,
    )
    reference = compute_tp_size_reference(labels)

    hist_rows: list[dict[str, Any]] = []
    if not labels.empty:
        for label in ("tp", "fp"):
            subset = labels[labels["label"] == label]
            for col in SIZE_COLUMNS:
                if col not in subset.columns:
                    continue
                for row in _histogram_summary(subset[col]):
                    hist_rows.append({"label": label, "metric": col, **row})

    hist_df = pd.DataFrame(hist_rows)
    hist_csv = trial_dir / "size_distribution_histogram.csv"
    hist_df.to_csv(hist_csv, index=False)

    summary_rows: list[dict[str, Any]] = []
    if not labels.empty:
        for label in ("tp", "fp"):
            subset = labels[labels["label"] == label]
            for col in SIZE_COLUMNS:
                if col not in subset.columns:
                    continue
                series = pd.to_numeric(subset[col], errors="coerce").dropna()
                if series.empty:
                    continue
                summary_rows.append(
                    {
                        "label": label,
                        "metric": col,
                        "count": int(len(series)),
                        "mean": float(series.mean()),
                        "median": float(series.median()),
                        "p25": float(series.quantile(0.25)),
                        "p75": float(series.quantile(0.75)),
                    }
                )

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = trial_dir / "size_distribution_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    payload = {
        "trial_dir": str(trial_dir),
        "reference": reference,
        "summary_csv": str(summary_csv),
        "histogram_csv": str(hist_csv),
        "labels_csv": str(trial_dir / "pipeline_event_labels.csv"),
    }
    (trial_dir / "size_analysis.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    logger.info(
        "Size analysis: TP=%d FP=%d | TP median mean_area=%.1f p25=%.1f",
        reference["n_tp"],
        reference["n_fp"],
        reference.get("median_mean_area", float("nan")),
        reference.get("p25_mean_area", float("nan")),
    )
    if not summary_df.empty:
        logger.info("Wrote %s and %s", summary_csv, hist_csv)
        for metric in ("mean_area", "area_cv", "duration"):
            sub = summary_df[summary_df["metric"] == metric]
            if sub.empty:
                continue
            lines = []
            for _, row in sub.iterrows():
                lines.append(f"{row['label']} median={row['median']:.2f}")
            logger.info("  %s: %s", metric, ", ".join(lines))

    return payload
