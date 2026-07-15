#!/usr/bin/env python3
"""Summarize bud track length and stability metrics from eval annotation artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.bud_event_labels import export_pipeline_event_labels
from pipeline.metrics import event_features
from pipeline.validation_paths import resolve_manual_bud_events_csv


TRACK_METRIC_COLUMNS = (
    "duration",
    "n",
    "density",
    "max_gap",
    "area_cv",
    "mean_velocity",
    "mean_area",
)


def _safe_read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def summarize_eval_dir(
    eval_dir: str | Path,
    *,
    movie: str | None = None,
    max_dist: float = 10.0,
    max_dt: float = 10.0,
) -> dict[str, pd.DataFrame]:
    """Build per-event and aggregate track-quality tables for one eval directory."""
    eval_dir = Path(eval_dir)
    movie_name = movie or eval_dir.name.replace("eval_", "")
    ann_dir = eval_dir / "annotations"
    regions_csv = ann_dir / "regions.csv"
    budding_csv = ann_dir / "budding_annotations.csv"
    if not regions_csv.exists():
        raise FileNotFoundError(f"Missing regions.csv: {regions_csv}")

    regions = pd.read_csv(regions_csv)
    feats = event_features(regions)
    feats.insert(0, "movie", movie_name)

    pre_regions_csv = ann_dir / "regions_pre_postfilter.csv"
    pre_feats = event_features(pd.read_csv(pre_regions_csv)) if pre_regions_csv.exists() else None

    postfilter_meta = _safe_read_json(ann_dir / "postfilter_applied.json")

    labeled = pd.DataFrame()
    manual_csv = resolve_manual_bud_events_csv(eval_dir)
    if manual_csv.exists() and budding_csv.exists():
        labeled = export_pipeline_event_labels(
            manual_csv=manual_csv,
            pipeline_events_csv=budding_csv,
            regions_csv=regions_csv,
            movie=movie_name,
            max_dist=max_dist,
            max_dt=max_dt,
        )

    summary_rows: list[dict[str, Any]] = []
    for scope, frame in (
        ("all_events", feats),
        ("tp", labeled[labeled["label"] == "tp"] if not labeled.empty and "label" in labeled.columns else pd.DataFrame()),
        ("fp", labeled[labeled["label"] == "fp"] if not labeled.empty and "label" in labeled.columns else pd.DataFrame()),
    ):
        if frame.empty:
            continue
        row: dict[str, Any] = {
            "movie": movie_name,
            "scope": scope,
            "n_events": int(len(frame)),
        }
        for col in TRACK_METRIC_COLUMNS:
            if col in frame.columns:
                series = pd.to_numeric(frame[col], errors="coerce")
                row[f"{col}_mean"] = float(series.mean()) if series.notna().any() else float("nan")
                row[f"{col}_median"] = float(series.median()) if series.notna().any() else float("nan")
        summary_rows.append(row)

    if pre_feats is not None and not pre_feats.empty:
        delta_row: dict[str, Any] = {
            "movie": movie_name,
            "scope": "delta_postfilter_mean",
            "n_events": int(len(feats)),
        }
        for col in TRACK_METRIC_COLUMNS:
            if col in pre_feats.columns and col in feats.columns:
                delta_row[f"{col}_mean"] = float(feats[col].mean() - pre_feats[col].mean())
                delta_row[f"{col}_median"] = float(feats[col].median() - pre_feats[col].median())
        summary_rows.append(delta_row)

    if postfilter_meta:
        summary_rows.append(
            {
                "movie": movie_name,
                "scope": "postfilter_counts",
                "n_events": int(postfilter_meta.get("n_events_after", 0)),
                "n_events_before": int(postfilter_meta.get("n_events_before", 0)),
                "n_regions_before": int(postfilter_meta.get("n_regions_before", 0)),
                "n_regions_after": int(postfilter_meta.get("n_regions_after", 0)),
            }
        )

    return {
        "events": feats,
        "labeled_events": labeled,
        "summary": pd.DataFrame(summary_rows),
    }


def write_track_quality_report(
    eval_dirs: list[Path],
    out_dir: Path,
    *,
    max_dist: float = 10.0,
    max_dt: float = 10.0,
) -> Path:
    """Write combined CSV summaries under ``out_dir`` and return the summary CSV path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    event_parts: list[pd.DataFrame] = []
    labeled_parts: list[pd.DataFrame] = []
    summary_parts: list[pd.DataFrame] = []

    for eval_dir in eval_dirs:
        tables = summarize_eval_dir(eval_dir, max_dist=max_dist, max_dt=max_dt)
        event_parts.append(tables["events"])
        if not tables["labeled_events"].empty:
            labeled_parts.append(tables["labeled_events"])
        summary_parts.append(tables["summary"])

    events_csv = out_dir / "track_features_per_event.csv"
    summary_csv = out_dir / "track_quality_summary.csv"
    pd.concat(event_parts, ignore_index=True).to_csv(events_csv, index=False)
    pd.concat(summary_parts, ignore_index=True).to_csv(summary_csv, index=False)
    if labeled_parts:
        pd.concat(labeled_parts, ignore_index=True).to_csv(
            out_dir / "track_features_labeled_tp_fp.csv",
            index=False,
        )

    lines = ["# Bud track quality summary", ""]
    summary_df = pd.concat(summary_parts, ignore_index=True)
    for movie in sorted(summary_df["movie"].astype(str).unique()):
        lines.append(f"## {movie}")
        sub = summary_df[summary_df["movie"] == movie]
        for _, row in sub.iterrows():
            scope = row.get("scope", "")
            if scope == "postfilter_counts":
                lines.append(
                    f"- postfilter events: {row.get('n_events_before', 'n/a')} -> {row.get('n_events', 'n/a')}"
                )
                continue
            metric_bits = []
            for col in TRACK_METRIC_COLUMNS:
                mean_key = f"{col}_mean"
                if mean_key in row and pd.notna(row[mean_key]):
                    metric_bits.append(f"{col}={row[mean_key]:.3f}")
            lines.append(f"- {scope}: n={row.get('n_events', 'n/a')} " + ", ".join(metric_bits))
        lines.append("")
    (out_dir / "track_quality_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return summary_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize bud track length/stability metrics from eval dirs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--eval-dir", action="append", required=True, dest="eval_dirs")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-dist", type=float, default=10.0)
    parser.add_argument("--max-dt", type=float, default=10.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_csv = write_track_quality_report(
        [Path(p) for p in args.eval_dirs],
        args.out,
        max_dist=args.max_dist,
        max_dt=args.max_dt,
    )
    print(summary_csv)


if __name__ == "__main__":
    main()
