#!/usr/bin/env python3
"""Apply centroid-anchor labels to multi-movie interpretable candidate tables."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from pipeline.validation_paths import resolve_centroid_anchor_training_csv

from pipeline.lineages.mother_assignment.models.data import (
    aggregate_anchor_recall_counts,
    candidate_recall_from_batch_summary,
)
from .label_candidates_from_centroid_anchors import (
    CENTROID_ANCHOR_LABEL_DEFAULTS,
    label_candidates_from_centroid_anchors,
)

logger = logging.getLogger(__name__)

DEFAULT_LABEL_PARAMS: dict[str, Any] = {
    "enabled": True,
    "shared_anchors_csv": None,
    **CENTROID_ANCHOR_LABEL_DEFAULTS,
    "require_all_movies_anchored": False,
}


def _expand_path(path: str | Path | None) -> Path | None:
    """Expand user/env markers in an optional path and return a ``Path``."""
    if path is None:
        return None
    text = os.path.expanduser(os.path.expandvars(str(path)))
    return Path(text)


def merged_centroid_label_params(cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge ``centroid_anchor_labelling`` settings from an experiments config."""
    merged = dict(DEFAULT_LABEL_PARAMS)
    if cfg is None:
        return merged
    section = cfg.get("centroid_anchor_labelling", {}) or {}
    for key, value in section.items():
        if key in merged:
            merged[key] = value
    return merged


def resolve_movie_anchor_csv(
    *,
    movie: str,
    eval_dir: str | Path | None = None,
    shared_anchors_csv: str | Path | None = None,
    per_movie_anchors_csv: str | Path | None = None,
) -> Path | None:
    """Resolve the anchor CSV for one movie.

    Priority:
    1. ``per_movie_anchors_csv`` when it exists
    2. ``/scratch/$USER/data/yeast/mov_{nr}/bud_mother_rois_propagated_long.csv`` (preferred)
    3. Legacy ``eval_dir/validation/`` when present
    4. ``shared_anchors_csv`` when it exists (filtered by ``movie`` during labelling)
    """
    per_movie = _expand_path(per_movie_anchors_csv)
    if per_movie is not None and per_movie.exists():
        return per_movie

    if eval_dir is not None:
        found = resolve_centroid_anchor_training_csv(eval_dir)
        if found is not None:
            return found

    shared = _expand_path(shared_anchors_csv)
    if shared is not None and shared.exists():
        return shared

    return None


def _load_movies_from_sources(
    *,
    config_path: Path | None,
    manifest_path: Path | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Load movie metadata from config or manifest JSON sources."""
    cfg: dict[str, Any] | None = None
    if config_path is not None:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        movies = cfg.get("raw_movies", {}) or {}
        if movies:
            return dict(movies), cfg

    if manifest_path is not None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        movies = manifest.get("movies", {}) or {}
        if movies:
            return dict(movies), cfg

    raise ValueError("Provide --config with raw_movies or --manifest with movies")


def apply_centroid_labels_across_movies(
    *,
    candidates_csv: str | Path,
    movies: Mapping[str, Mapping[str, Any]],
    out_csv: str | Path,
    label_params: Mapping[str, Any] | None = None,
    shared_anchors_csv: str | Path | None = None,
    diagnostics_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Label each movie's candidate rows from centroid anchors and write one combined CSV."""
    params = dict(DEFAULT_LABEL_PARAMS)
    if label_params:
        params.update(label_params)

    shared = _expand_path(shared_anchors_csv) or _expand_path(params.get("shared_anchors_csv"))
    candidates_path = Path(candidates_csv)
    if not candidates_path.exists():
        raise FileNotFoundError(f"Candidate table not found: {candidates_path}")

    full = pd.read_csv(candidates_path)
    if "movie" not in full.columns:
        raise ValueError(f"Candidate table missing movie column: {candidates_path}")

    out_path = Path(out_csv)
    diag_root = Path(diagnostics_dir) if diagnostics_dir is not None else out_path.parent / "centroid_anchor_labelling"
    diag_root.mkdir(parents=True, exist_ok=True)

    labelled_parts: list[pd.DataFrame] = []
    movie_summaries: dict[str, Any] = {}
    missing_anchor_movies: list[str] = []

    for movie, entry in sorted(movies.items()):
        movie_candidates = full.loc[full["movie"].astype(str) == str(movie)].copy()
        if movie_candidates.empty:
            logger.warning("No candidate rows for movie %s; skipping anchor labelling", movie)
            continue

        per_movie_csv = diag_root / f"{movie}_candidates_unlabelled.csv"
        movie_candidates.to_csv(per_movie_csv, index=False)

        anchor_csv = resolve_movie_anchor_csv(
            movie=str(movie),
            eval_dir=entry.get("eval_dir"),
            shared_anchors_csv=shared,
            per_movie_anchors_csv=entry.get("anchors_csv"),
        )
        if anchor_csv is None:
            missing_anchor_movies.append(str(movie))
            logger.warning("No centroid anchor CSV for movie %s; keeping unlabelled rows", movie)
            labelled_parts.append(movie_candidates)
            continue

        movie_out = diag_root / f"{movie}_candidates_anchor_labelled.csv"
        summary = label_candidates_from_centroid_anchors(
            anchors_csv=anchor_csv,
            candidates_csv=per_movie_csv,
            bud_regions_csv=entry["bud_regions_csv"],
            bud_masks_npz=entry["bud_masks_npz"],
            cell_regions_csv=entry["cell_regions_csv"],
            cell_masks_npz=entry["cell_masks_npz"],
            out_csv=movie_out,
            movie=str(movie),
            bud_match_radius_px=float(params["bud_match_radius_px"]),
            mother_match_radius_px=float(params["mother_match_radius_px"]),
            temporal_tolerance_frames=int(params["temporal_tolerance_frames"]),
            segmentation_frame_offset=int(params["segmentation_frame_offset"]),
            drop_unmatched_anchors=bool(params["drop_unmatched_anchors"]),
            require_mother_within_radius=bool(params["require_mother_within_radius"]),
            min_mother_roi_overlap_fraction_cell=float(
                params["min_mother_roi_overlap_fraction_cell"]
            ),
            min_mother_roi_overlap_fraction_roi=float(
                params["min_mother_roi_overlap_fraction_roi"]
            ),
            mother_overlap_scan_propagated_frames=bool(
                params["mother_overlap_scan_propagated_frames"]
            ),
        )
        movie_summaries[str(movie)] = summary
        labelled_parts.append(pd.read_csv(movie_out))

    if params.get("require_all_movies_anchored") and missing_anchor_movies:
        raise RuntimeError(
            "Centroid anchor labelling required for all movies but missing for: "
            + ", ".join(missing_anchor_movies)
        )

    if not labelled_parts:
        raise RuntimeError("No labelled candidate rows were produced")

    combined = pd.concat(labelled_parts, ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False)

    batch_summary = {
        "candidates_csv": str(candidates_path),
        "out_csv": str(out_path),
        "diagnostics_dir": str(diag_root),
        "shared_anchors_csv": str(shared) if shared is not None else None,
        "n_movies_requested": len(movies),
        "n_movies_labelled": len(movie_summaries),
        "n_movies_missing_anchors": len(missing_anchor_movies),
        "missing_anchor_movies": missing_anchor_movies,
        "n_candidate_rows_out": len(combined),
        "params": params,
        "movies": movie_summaries,
    }
    anchor_counts = aggregate_anchor_recall_counts(movie_summaries)
    batch_summary.update(anchor_counts)
    batch_summary["candidate_recall"] = candidate_recall_from_batch_summary(batch_summary)
    summary_path = diag_root / "batch_summary.json"
    summary_path.write_text(json.dumps(batch_summary, indent=2), encoding="utf-8")
    batch_summary["batch_summary_json"] = str(summary_path)

    logger.info(
        "Wrote %d labelled candidate rows to %s (%d/%d movies anchored)",
        len(combined),
        out_path,
        len(movie_summaries),
        len(movies),
    )
    return batch_summary


def apply_from_experiments_config(
    *,
    config_path: str | Path,
    candidates_csv: str | Path,
    out_csv: str | Path,
    manifest_path: str | Path | None = None,
    shared_anchors_csv: str | Path | None = None,
    diagnostics_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load movies from config/manifest and apply centroid labels."""
    cfg_path = Path(config_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    movies, _ = _load_movies_from_sources(
        config_path=cfg_path,
        manifest_path=Path(manifest_path) if manifest_path is not None else None,
    )
    params = merged_centroid_label_params(cfg)
    shared = shared_anchors_csv or params.get("shared_anchors_csv")
    return apply_centroid_labels_across_movies(
        candidates_csv=candidates_csv,
        movies=movies,
        out_csv=out_csv,
        label_params=params,
        shared_anchors_csv=shared,
        diagnostics_dir=diagnostics_dir,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Build and parse CLI arguments for multi-movie centroid-anchor labelling."""
    parser = argparse.ArgumentParser(
        description="Apply centroid-anchor labels to a multi-movie interpretable_candidates.csv table.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=None, help="Experiments JSON with raw_movies")
    parser.add_argument("--manifest", type=Path, default=None, help="LOMO manifest JSON with movies")
    parser.add_argument("--candidates", required=True, type=Path, help="interpretable_candidates.csv")
    parser.add_argument("--out", required=True, type=Path, help="Combined labelled candidate CSV")
    parser.add_argument("--shared-anchors", type=Path, default=None, help="Shared multi-movie anchor CSV")
    parser.add_argument("--diagnostics-dir", type=Path, default=None, help="Per-movie labelling diagnostics")
    parser.add_argument("--bud-match-radius-px", type=float, default=None)
    parser.add_argument("--mother-match-radius-px", type=float, default=None)
    parser.add_argument("--temporal-tolerance-frames", type=int, default=None)
    parser.add_argument("--segmentation-frame-offset", type=int, default=None)
    parser.add_argument("--drop-unmatched-anchors", action="store_true")
    parser.add_argument("--no-require-mother-within-radius", action="store_true")
    parser.add_argument("--require-all-movies-anchored", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint that applies centroid-anchor labels across configured movies."""
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.config is None and args.manifest is None:
        raise SystemExit("Provide --config and/or --manifest")

    cfg: dict[str, Any] | None = None
    if args.config is not None:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
    movies, _ = _load_movies_from_sources(
        config_path=args.config,
        manifest_path=args.manifest,
    )
    params = merged_centroid_label_params(cfg)
    if args.shared_anchors is not None:
        params["shared_anchors_csv"] = str(args.shared_anchors)
    if args.bud_match_radius_px is not None:
        params["bud_match_radius_px"] = args.bud_match_radius_px
    if args.mother_match_radius_px is not None:
        params["mother_match_radius_px"] = args.mother_match_radius_px
    if args.temporal_tolerance_frames is not None:
        params["temporal_tolerance_frames"] = args.temporal_tolerance_frames
    if args.segmentation_frame_offset is not None:
        params["segmentation_frame_offset"] = args.segmentation_frame_offset
    if args.drop_unmatched_anchors:
        params["drop_unmatched_anchors"] = True
    if args.no_require_mother_within_radius:
        params["require_mother_within_radius"] = False
    if args.require_all_movies_anchored:
        params["require_all_movies_anchored"] = True

    apply_centroid_labels_across_movies(
        candidates_csv=args.candidates,
        movies=movies,
        out_csv=args.out,
        label_params=params,
        shared_anchors_csv=args.shared_anchors or params.get("shared_anchors_csv"),
        diagnostics_dir=args.diagnostics_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
