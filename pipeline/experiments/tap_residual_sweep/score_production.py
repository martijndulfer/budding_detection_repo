"""Bud-annotation scoring for TAP sweep trials (TP/FP/recall/precision + track metrics)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from pipeline.bud_event_labels import export_pipeline_event_labels
from pipeline.compare_annotations_to_tracks import compare_bud_matches
from pipeline.metrics import event_features
from pipeline.validation_paths import (
    resolve_centroid_anchor_training_csv,
    resolve_manual_bud_events_csv,
)

logger = logging.getLogger(__name__)

TRACK_METRIC_COLUMNS = (
    "duration",
    "n",
    "density",
    "max_gap",
    "mean_area",
    "min_area",
    "max_area",
    "area_cv",
    "mean_velocity",
)


def build_candidates_from_regions(
    regions_csv: str | Path,
    *,
    movie: str,
    output_csv: str | Path | None = None,
) -> Path:
    """One candidate row per tracked ``event_id`` in trial ``regions.csv``."""
    regions_csv = Path(regions_csv)
    regions = pd.read_csv(regions_csv)
    if "event_id" not in regions.columns:
        raise ValueError(f"{regions_csv} missing event_id column")

    event_ids = sorted(int(x) for x in regions["event_id"].dropna().astype(int).unique())
    rows: list[dict[str, Any]] = []
    for event_id in event_ids:
        sub = regions.loc[regions["event_id"].astype(int) == event_id]
        t_birth = int(pd.to_numeric(sub["frame"], errors="coerce").min())
        rows.append({"movie": str(movie), "event_id": int(event_id), "t_birth": t_birth})

    out = Path(output_csv) if output_csv is not None else (
        regions_csv.parent.parent / "lineages" / "sweep_candidates.csv"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def _event_features_with_max_area(regions: pd.DataFrame) -> pd.DataFrame:
    feats = event_features(regions)
    max_area = (
        regions.groupby("event_id", sort=False)["area"]
        .max()
        .reset_index(name="max_area")
    )
    return feats.merge(max_area, on="event_id", how="left")


def summarize_track_metrics(
    regions_csv: str | Path,
    *,
    movie: str,
    labeled_events: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Aggregate track duration, gaps, and size metrics for all/TP/FP events."""
    regions = pd.read_csv(regions_csv)
    feats = _event_features_with_max_area(regions)
    feats.insert(0, "movie", movie)

    out: dict[str, Any] = {"movie": movie, "n_tracked_events": int(len(feats))}
    scopes: dict[str, pd.DataFrame] = {"all": feats}

    if labeled_events is not None and not labeled_events.empty and "label" in labeled_events.columns:
        label_map = labeled_events.set_index("event_id")["label"].to_dict()
        feats = feats.copy()
        feats["label"] = feats["event_id"].map(label_map)
        scopes["tp"] = feats[feats["label"] == "tp"]
        scopes["fp"] = feats[feats["label"] == "fp"]

    for scope, frame in scopes.items():
        if frame.empty:
            continue
        prefix = f"track_{scope}"
        out[f"{prefix}_n"] = int(len(frame))
        for col in TRACK_METRIC_COLUMNS:
            if col not in frame.columns:
                continue
            series = pd.to_numeric(frame[col], errors="coerce")
            out[f"{prefix}_{col}_mean"] = float(series.mean()) if series.notna().any() else float("nan")
            out[f"{prefix}_{col}_median"] = float(series.median()) if series.notna().any() else float("nan")
    return out


def score_trial_movie_production_comparable(
    *,
    movie: str,
    production_eval_dir: str | Path,
    trial_movie_dir: str | Path,
    max_dist: float = 10.0,
    max_dt: float = 10.0,
    export_labels: bool = False,
    bud_regions_csv: str | Path | None = None,
    bud_masks_npz: str | Path | None = None,
) -> dict[str, Any]:
    """
    Score trial bud extraction against propagated manual ROI anchors.

    Uses production anchors/exclusions and trial ``regions.csv`` + detection masks.
    """
    production_eval_dir = Path(production_eval_dir)
    trial_movie_dir = Path(trial_movie_dir)

    pipeline_csv = trial_movie_dir / "annotations" / "budding_annotations.csv"
    regions_path = Path(bud_regions_csv) if bud_regions_csv else trial_movie_dir / "annotations" / "regions.csv"
    masks_path = Path(bud_masks_npz) if bud_masks_npz else (
        trial_movie_dir / "budding_regions" / "budding_regions_detection_masks.npz"
    )

    for path in (pipeline_csv, regions_path, masks_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing trial artifact for scoring: {path}")

    anchors_csv = resolve_centroid_anchor_training_csv(production_eval_dir)
    if anchors_csv is None or not anchors_csv.is_file():
        raise FileNotFoundError(
            f"Production anchors missing for {movie}: {production_eval_dir / 'validation'}"
        )

    candidates_csv = build_candidates_from_regions(
        regions_path,
        movie=movie,
        output_csv=trial_movie_dir / "lineages" / "sweep_candidates.csv",
    )
    manual_csv = resolve_manual_bud_events_csv(production_eval_dir)

    _, summary = compare_bud_matches(
        movie=movie,
        pipeline_events_csv=pipeline_csv,
        manual_buds_csv=manual_csv if manual_csv.is_file() else None,
        eval_dir=production_eval_dir,
        anchors_csv=anchors_csv,
        candidates_csv=candidates_csv,
        bud_regions_csv=regions_path,
        bud_masks_npz=masks_path,
        max_dist=max_dist,
        max_dt=max_dt,
    )

    labeled = export_pipeline_event_labels(
        manual_csv=manual_csv,
        pipeline_events_csv=pipeline_csv,
        regions_csv=regions_path,
        movie=movie,
        max_dist=max_dist,
        max_dt=max_dt,
        production_eval_dir=production_eval_dir,
        trial_movie_dir=trial_movie_dir,
    )
    if export_labels:
        labeled.to_csv(trial_movie_dir / "pipeline_event_labels.csv", index=False)

    track_summary = summarize_track_metrics(regions_path, movie=movie, labeled_events=labeled)
    summary.update(track_summary)
    summary["movie"] = movie
    summary["scoring_mode"] = "bud_annotation_canonical"
    summary["trial_movie_dir"] = str(trial_movie_dir)
    summary["production_eval_dir"] = str(production_eval_dir)
    summary["sweep_candidates_csv"] = str(candidates_csv)
    return summary


def _aggregate_track_metrics(per_movie: list[Mapping[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in TRACK_METRIC_COLUMNS:
        vals = [
            float(row[f"track_all_{key}_mean"])
            for row in per_movie
            if f"track_all_{key}_mean" in row and pd.notna(row[f"track_all_{key}_mean"])
        ]
        if vals:
            out[f"track_all_{key}_mean_macro"] = sum(vals) / len(vals)
    return out


def score_trial_dir_cross_movie(
    *,
    trial_dir: str | Path,
    movie_specs: list,
    max_dist: float = 10.0,
    max_dt: float = 10.0,
    export_labels: bool = False,
) -> dict[str, Any]:
    """Score all movies under one trial directory and aggregate."""
    from pipeline.bud_preprocess_optimization import cross_movie_metrics

    trial_dir = Path(trial_dir)
    per_movie: list[dict[str, Any]] = []
    label_parts: list[pd.DataFrame] = []

    for movie in movie_specs:
        trial_movie_dir = trial_dir / movie.name
        if not trial_movie_dir.is_dir():
            raise FileNotFoundError(f"Missing trial movie dir: {trial_movie_dir}")
        logger.info("Scoring %s / %s", trial_dir.name, movie.name)
        summary = score_trial_movie_production_comparable(
            movie=movie.name,
            production_eval_dir=movie.eval_dir,
            trial_movie_dir=trial_movie_dir,
            max_dist=max_dist,
            max_dt=max_dt,
            export_labels=export_labels,
        )
        per_movie.append(summary)
        labels_path = trial_movie_dir / "pipeline_event_labels.csv"
        if labels_path.is_file():
            label_parts.append(pd.read_csv(labels_path))

    if export_labels and label_parts:
        pd.concat(label_parts, ignore_index=True).to_csv(
            trial_dir / "pipeline_event_labels.csv",
            index=False,
        )

    aggregate = cross_movie_metrics(per_movie)
    return {
        "trial_dir": str(trial_dir),
        "aggregate": aggregate,
        "per_movie": per_movie,
        "track_aggregate": _aggregate_track_metrics(per_movie),
        "scoring_mode": "bud_annotation_canonical",
    }


def trial_row_from_payload(trial_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Flatten cross-movie scoring payload into a trials.csv row."""
    aggregate = payload["aggregate"]
    row: dict[str, Any] = {
        "trial_dir": str(trial_dir),
        "scoring_mode": payload.get("scoring_mode", "bud_annotation_canonical"),
    }
    metrics_path = trial_dir / "trial_metrics.json"
    if metrics_path.is_file():
        try:
            old = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            old = {}
        for key, value in old.items():
            if key not in row and not str(key).startswith("mov") and not str(key).startswith("track_"):
                row[key] = value

    row.update(
        {
            "R_macro": float(aggregate["R_macro"]),
            "P_macro": float(aggregate["P_macro"]),
            "R_micro": float(aggregate["R_micro"]),
            "P_micro": float(aggregate["P_micro"]),
            "R_min": float(aggregate["R_min"]),
            "P_min": float(aggregate["P_min"]),
            "true_positives": int(aggregate["true_positives"]),
            "false_negatives": int(aggregate["false_negatives"]),
            "false_positives": int(aggregate["false_positives"]),
        }
    )
    for movie_summary in aggregate["per_movie"]:
        movie = str(movie_summary["movie"])
        row[f"{movie}_recall"] = float(movie_summary["recall"])
        row[f"{movie}_precision"] = float(movie_summary["precision"])
        row[f"{movie}_fp"] = int(movie_summary["false_positives"])
        row[f"{movie}_tp"] = int(movie_summary["true_positives"])
        row[f"{movie}_fn"] = int(movie_summary["false_negatives"])
        row[f"{movie}_n_pipeline_events"] = int(movie_summary.get("n_pipeline_events", 0))
        for col in TRACK_METRIC_COLUMNS:
            key = f"track_all_{col}_mean"
            if key in movie_summary:
                row[f"{movie}_{key}"] = float(movie_summary[key])

    for key, value in payload.get("track_aggregate", {}).items():
        row[key] = float(value)
    return row
