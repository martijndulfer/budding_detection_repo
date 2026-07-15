"""Derive TP/FP labels for pipeline budding events from manual validation matches."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .compare_annotations_to_tracks import compare_bud_matches, tp_event_ids_from_matches
from .metrics import event_features


def export_pipeline_event_labels(
    *,
    manual_csv: str | Path,
    pipeline_events_csv: str | Path,
    regions_csv: str | Path,
    movie: str,
    max_dist: float = 10.0,
    max_dt: float = 10.0,
    eval_dir: str | Path | None = None,
    production_eval_dir: str | Path | None = None,
    trial_movie_dir: str | Path | None = None,
) -> pd.DataFrame:
    """
    Label each pipeline budding event as TP or FP using spatial manual matching.

    When ``eval_dir`` contains propagated ROI anchors and lineage candidates, uses
    the canonical one-to-one matcher; otherwise falls back to legacy static points.

    Returns one row per pipeline ``event_id`` with track features and match metadata.
    """
    pipeline_path = Path(pipeline_events_csv)
    regions_path = Path(regions_csv)
    if not pipeline_path.exists():
        raise FileNotFoundError(f"Pipeline budding events not found: {pipeline_path}")
    if not regions_path.exists():
        raise FileNotFoundError(f"Regions CSV not found: {regions_path}")

    pipeline_df = pd.read_csv(pipeline_path).copy()
    if "event_id" not in pipeline_df.columns:
        raise ValueError(f"{pipeline_path} missing event_id column")

    if pipeline_df.empty:
        return pd.DataFrame(columns=["movie", "event_id", "label", "is_true_bud"])

    if production_eval_dir is not None and trial_movie_dir is not None:
        from pipeline.experiments.tap_residual_sweep.score_production import build_candidates_from_regions
        from pipeline.validation_paths import resolve_centroid_anchor_training_csv

        trial_root = Path(trial_movie_dir)
        prod_eval = Path(production_eval_dir)
        regions_path = Path(regions_csv)
        masks_npz = trial_root / "budding_regions" / "budding_regions_detection_masks.npz"
        anchors_csv = resolve_centroid_anchor_training_csv(prod_eval)
        candidates_csv = build_candidates_from_regions(
            regions_path,
            movie=movie,
            output_csv=trial_root / "lineages" / "sweep_candidates.csv",
        )
        matches_df, summary = compare_bud_matches(
            movie=movie,
            pipeline_events_csv=pipeline_path,
            manual_buds_csv=manual_csv,
            eval_dir=prod_eval,
            anchors_csv=anchors_csv,
            candidates_csv=candidates_csv,
            bud_regions_csv=regions_path,
            bud_masks_npz=masks_npz if masks_npz.is_file() else None,
            max_dist=max_dist,
            max_dt=max_dt,
        )
    else:
        resolved_eval_dir = Path(eval_dir) if eval_dir is not None else pipeline_path.parent.parent
        matches_df, summary = compare_bud_matches(
            movie=movie,
            pipeline_events_csv=pipeline_path,
            manual_buds_csv=manual_csv,
            eval_dir=resolved_eval_dir if resolved_eval_dir.exists() else None,
            max_dist=max_dist,
            max_dt=max_dt,
        )
    tp_ids = tp_event_ids_from_matches(matches_df, summary)

    regions = pd.read_csv(regions_path).copy()
    if "event_id" not in regions.columns:
        raise ValueError(f"{regions_path} missing event_id column")
    feats = event_features(regions)

    rows: list[dict[str, Any]] = []
    for event_id in sorted(pipeline_df["event_id"].astype(int).unique()):
        event_id = int(event_id)
        label = "tp" if event_id in tp_ids else "fp"
        feat_row = feats.loc[feats["event_id"] == event_id]
        base = pipeline_df.loc[pipeline_df["event_id"].astype(int) == event_id].iloc[0].to_dict()
        out: dict[str, Any] = {
            "movie": movie,
            "event_id": event_id,
            "label": label,
            "is_true_bud": int(label == "tp"),
            "bud_match_matcher": summary.get("matcher"),
        }
        for col in ("min_frame", "max_frame", "duration", "n", "max_gap", "x", "y", "mean_area"):
            if col in base:
                out[f"pipeline_{col}"] = base[col]
        if not feat_row.empty:
            for col in (
                "duration",
                "density",
                "mean_velocity",
                "area_cv",
                "mean_area",
                "min_area",
                "max_gap",
                "n",
            ):
                if col in feat_row.columns:
                    out[col] = float(feat_row.iloc[0][col])
        rows.append(out)

    return pd.DataFrame(rows)


def export_labeled_events_for_trial(
    *,
    trial_dir: str | Path,
    movies: list[str],
    max_dist: float = 10.0,
    max_dt: float = 10.0,
    manual_buds_by_movie: dict[str, Path] | None = None,
    production_eval_by_movie: dict[str, Path] | None = None,
) -> pd.DataFrame:
    """Build a combined TP/FP feature table for all movies under a sweep trial directory."""
    trial_dir = Path(trial_dir)
    parts: list[pd.DataFrame] = []
    for movie in movies:
        movie_dir = trial_dir / movie
        pipeline_csv = movie_dir / "annotations" / "budding_annotations.csv"
        regions_csv = movie_dir / "annotations" / "regions.csv"
        if not pipeline_csv.exists() or not regions_csv.exists():
            continue
        manual_csv = (
            manual_buds_by_movie[movie]
            if manual_buds_by_movie and movie in manual_buds_by_movie
            else movie_dir / "validation" / "early_manual_buds.csv"
        )
        if not Path(manual_csv).exists() and not (movie_dir / "validation" / "bud_mother_rois_propagated_long.csv").exists():
            continue
        prod_eval = (
            production_eval_by_movie[movie]
            if production_eval_by_movie and movie in production_eval_by_movie
            else None
        )
        parts.append(
            export_pipeline_event_labels(
                manual_csv=manual_csv,
                pipeline_events_csv=pipeline_csv,
                regions_csv=regions_csv,
                movie=movie,
                max_dist=max_dist,
                max_dt=max_dt,
                eval_dir=movie_dir if prod_eval is None else None,
                production_eval_dir=prod_eval,
                trial_movie_dir=movie_dir if prod_eval is not None else None,
            )
        )
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)
