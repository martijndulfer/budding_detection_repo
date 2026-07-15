"""Build merged-track candidate tables (same-cell + ambiguous handoff stitches)."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from pipeline.config import load_pipeline_config
from pipeline.experiments.crop_detail_threshold.build_labelled_candidates import (
    build_interpretable_config_for_movie,
    movie_entry_from_eval_dir,
)
from pipeline.experiments.crop_detail_threshold.track_stitching.apply_split_merges import (
    DEFAULT_MERGE_CLASSES,
    apply_split_track_merges,
    compute_movie_split_predictions,
)
from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.track_split_prediction import (
    SplitPredictionConfig,
)
from pipeline.lineages.mother_assignment.features import interpretable_v2 as iv2
from pipeline.lineages.mother_assignment.features.apply_centroid_anchor_labels_batch import (
    apply_centroid_labels_across_movies,
)
from pipeline.paths import expand_path

from .config import ThesisResultsConfig

logger = logging.getLogger(__name__)


def _movie_config_path(config_dir: Path, delta_pattern: str, movie: str) -> Path:
    return config_dir / f"pipeline_config_{delta_pattern}_{movie}.yaml"


def _movie_stem(config_path: Path) -> str:
    config = load_pipeline_config(config_path)
    input_data = expand_path(config.input_data)
    return Path(input_data).stem.replace(".", "_")


def _resolve_source_eval_dir(
    cfg: ThesisResultsConfig,
    *,
    crop_detail: str,
    movie_stem: str,
) -> Path:
    """Prefer crop-run eval trees; fall back to production segmentation eval."""
    crop_run = expand_path(cfg.data.crop_run_root) if cfg.data.crop_run_root else None
    if crop_run is not None:
        crop_eval = Path(crop_run) / crop_detail / f"eval_{movie_stem}"
        if (crop_eval / "segmentation" / "regions.csv").is_file():
            return crop_eval
    production = expand_path(cfg.data.production_experiment_dir)
    if production is None:
        raise FileNotFoundError("production_experiment_dir is required to build merged candidates")
    prod_eval = Path(production) / f"eval_{movie_stem}"
    if not (prod_eval / "segmentation" / "regions.csv").is_file():
        raise FileNotFoundError(f"Missing production cell regions for {movie_stem}: {prod_eval}")
    return prod_eval


def _baseline_cell_regions_path(eval_dir: Path) -> Path:
    unstitched = eval_dir / "segmentation" / "regions_unstitched.csv"
    if unstitched.is_file():
        return unstitched
    return eval_dir / "segmentation" / "regions.csv"


def _stage_merged_eval_dir(
    *,
    source_eval_dir: Path,
    staged_eval_dir: Path,
    movie: str,
    merge_classes: tuple[str, ...],
) -> tuple[Path, pd.DataFrame]:
    """Write stitched cell regions into a minimal eval tree for feature extraction."""
    staged_eval_dir.mkdir(parents=True, exist_ok=True)
    seg_dir = staged_eval_dir / "segmentation"
    seg_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = staged_eval_dir / "annotations"
    bud_dir = staged_eval_dir / "budding_regions"
    for sub, src_sub in (
        (ann_dir, source_eval_dir / "annotations"),
        (bud_dir, source_eval_dir / "budding_regions"),
    ):
        if src_sub.is_dir() and not sub.exists():
            sub.symlink_to(src_sub.resolve(), target_is_directory=True)

    regions_path = _baseline_cell_regions_path(source_eval_dir)
    baseline_regions = pd.read_csv(regions_path, low_memory=False)
    masks_npz = source_eval_dir / "segmentation" / "cell_detection_masks.npz"
    _, top_preds = compute_movie_split_predictions(
        baseline_regions,
        movie=movie,
        masks_npz=masks_npz,
        cfg=SplitPredictionConfig(),
    )
    stitched_regions, applied = apply_split_track_merges(
        baseline_regions,
        top_preds,
        merge_classes=merge_classes,
        condition_name="merged",
    )
    stitched_path = seg_dir / "regions.csv"
    stitched_regions.to_csv(stitched_path, index=False)
    if not (seg_dir / "cell_detection_masks.npz").exists() and masks_npz.is_file():
        (seg_dir / "cell_detection_masks.npz").symlink_to(masks_npz.resolve())
    return stitched_path, applied


def build_merged_candidates_if_missing(
    cfg: ThesisResultsConfig,
    *,
    crop_detail: str,
    crop_root: Path,
    merge_classes: tuple[str, ...] = DEFAULT_MERGE_CLASSES,
    out_dir: Path | None = None,
    force_rebuild: bool = False,
    required_feature_sets: tuple[str, ...] = (),
) -> Optional[Path]:
    """Build ``features_merged/candidates_labelled.csv`` when absent or stale."""
    from mother_assignment.models.derivative_features import candidates_missing_derivatives

    out_dir = Path(out_dir) if out_dir is not None else Path(crop_root) / "features_merged"
    out_csv = out_dir / "candidates_labelled.csv"
    if out_csv.is_file() and out_csv.stat().st_size > 0 and not force_rebuild:
        if not required_feature_sets or not candidates_missing_derivatives(
            out_csv, *required_feature_sets
        ):
            return out_csv

    production = expand_path(cfg.data.production_experiment_dir)
    if production is None:
        logger.warning("Cannot build merged candidates without production_experiment_dir")
        return None

    config_dir = Path(cfg.data.config_dir)
    delta = cfg.data.delta_pattern
    movie_config_paths = {m: _movie_config_path(config_dir, delta, m) for m in cfg.data.movies}
    staging_root = out_dir / "staging"
    if staging_root.is_dir():
        shutil.rmtree(staging_root)
    staging_root.mkdir(parents=True, exist_ok=True)

    eval_dirs: Dict[str, Path] = {}
    stitch_rows = []
    for movie in cfg.data.movies:
        config_path = movie_config_paths[movie]
        movie_stem = _movie_stem(config_path)
        source_eval = _resolve_source_eval_dir(cfg, crop_detail=crop_detail, movie_stem=movie_stem)
        staged_eval = staging_root / f"eval_{movie_stem}"
        _, applied = _stage_merged_eval_dir(
            source_eval_dir=source_eval,
            staged_eval_dir=staged_eval,
            movie=movie,
            merge_classes=merge_classes,
        )
        eval_dirs[movie_stem] = staged_eval
        stitch_rows.append(
            {
                "movie": movie,
                "source_eval_dir": str(source_eval.resolve()),
                "staged_eval_dir": str(staged_eval.resolve()),
                "n_merge_links": int(len(applied)),
                "merge_classes": list(merge_classes),
            }
        )

    unlabelled_parts = []
    label_movies: Dict[str, dict] = {}
    for movie in cfg.data.movies:
        config = load_pipeline_config(movie_config_paths[movie])
        movie_stem = _movie_stem(movie_config_paths[movie])
        eval_dir = eval_dirs[movie_stem]
        exp_cfg = build_interpretable_config_for_movie(
            config=config,
            eval_dir=eval_dir,
            movie_stem=movie_stem,
            experiment_dir=production,
        )
        unlabelled_parts.append(iv2.build_feature_tables_from_config(exp_cfg, movies=[movie_stem]))
        label_movies[movie_stem] = movie_entry_from_eval_dir(eval_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    unlabelled = pd.concat(unlabelled_parts, ignore_index=True)
    unlabelled_path = out_dir / "candidates_unlabelled.csv"
    unlabelled.to_csv(unlabelled_path, index=False)
    apply_centroid_labels_across_movies(
        candidates_csv=unlabelled_path,
        movies=label_movies,
        out_csv=out_csv,
        diagnostics_dir=out_dir / "centroid_anchor_labelling",
    )
    (out_dir / "merge_build_summary.json").write_text(
        json.dumps(
            {
                "crop_detail": crop_detail,
                "merge_classes": list(merge_classes),
                "movies": stitch_rows,
                "n_rows": int(len(pd.read_csv(out_csv))),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info(
        "Built merged candidates for %s: %s (%d rows)",
        crop_detail,
        out_csv,
        len(pd.read_csv(out_csv)),
    )
    return out_csv if out_csv.is_file() else None


def _write_combined_cell_regions(
    parts: list[pd.DataFrame],
    out: Path,
    *,
    force: bool = False,
) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    if force or not out.is_file():
        pd.concat(parts, ignore_index=True).to_csv(out, index=False)
    return out


def _movie_from_staging_regions_path(path: Path) -> str:
    stem = path.parent.parent.name
    return stem.removeprefix("eval_") if stem.startswith("eval_") else stem


def _merged_cell_regions_from_staging(staging_root: Path, cache_all: Path) -> Optional[Path]:
    stitched_parts = sorted(staging_root.glob("*/segmentation/regions.csv"))
    if not stitched_parts:
        return None
    parts: list[pd.DataFrame] = []
    for path in stitched_parts:
        df = pd.read_csv(path, low_memory=False)
        if "movie" not in df.columns:
            df["movie"] = _movie_from_staging_regions_path(path)
        parts.append(df)
    force = cache_all.is_file() and "movie" not in pd.read_csv(cache_all, nrows=0).columns
    return _write_combined_cell_regions(parts, cache_all, force=force)


def resolve_cell_regions_csv(
    cfg: ThesisResultsConfig,
    *,
    crop_detail: str,
    crop_root: Path,
    track_version: str,
    crop_run_root: Path | None = None,
    features_build_dir: Path | None = None,
) -> Optional[Path]:
    """Return a combined cell-regions table for track metrics."""
    if crop_run_root is None and cfg.data.crop_run_root:
        expanded = expand_path(cfg.data.crop_run_root)
        crop_run_root = Path(expanded) if expanded else None
    cache_root = (Path(crop_run_root) / crop_detail) if crop_run_root is not None else Path(crop_root)

    if track_version == "merged":
        if features_build_dir is not None:
            built_staging = (
                Path(features_build_dir)
                / crop_detail
                / "merged"
                / "features_merged"
                / "staging"
            )
            merged_all = cache_root / "features_merged" / "cell_regions_all.csv"
            found = _merged_cell_regions_from_staging(built_staging, merged_all)
            if found is not None:
                return found
            if merged_all.is_file() and "movie" in pd.read_csv(merged_all, nrows=0).columns:
                return merged_all

        merged_all = cache_root / "features_merged" / "cell_regions_all.csv"
        if merged_all.is_file() and "movie" in pd.read_csv(merged_all, nrows=0).columns:
            return merged_all
        found = _merged_cell_regions_from_staging(
            cache_root / "features_merged" / "staging",
            merged_all,
        )
        if found is not None:
            return found
        if merged_all.is_file():
            return merged_all

    if crop_run_root is not None:
        approach_dir = Path(crop_run_root) / crop_detail
        parts: list[pd.DataFrame] = []
        for movie in cfg.data.movies:
            stem = _movie_stem(_movie_config_path(Path(cfg.data.config_dir), cfg.data.delta_pattern, movie))
            eval_dir = approach_dir / f"eval_{stem}"
            regions = _baseline_cell_regions_path(eval_dir)
            if not regions.is_file():
                continue
            df = pd.read_csv(regions, low_memory=False)
            if "movie" not in df.columns:
                df["movie"] = movie
            parts.append(df)
        if parts:
            return _write_combined_cell_regions(parts, approach_dir / "features" / "cell_regions_all.csv")

    tv = cfg.data.track_versions.get(track_version)
    if tv is not None and tv.cell_regions_glob:
        from .discovery import _glob_one

        found = _glob_one(tv.cell_regions_glob, root=crop_root)
        if found is not None:
            return found

    production = expand_path(cfg.data.production_experiment_dir)
    if production is None:
        return None
    config_dir = Path(cfg.data.config_dir)
    delta = cfg.data.delta_pattern
    parts = []
    for movie in cfg.data.movies:
        stem = _movie_stem(_movie_config_path(config_dir, delta, movie))
        eval_dir = Path(production) / f"eval_{stem}"
        regions = _baseline_cell_regions_path(eval_dir)
        if not regions.is_file():
            continue
        df = pd.read_csv(regions, low_memory=False)
        if "movie" not in df.columns:
            df["movie"] = movie
        parts.append(df)
    if not parts:
        return None
    return _write_combined_cell_regions(parts, cache_root / "features" / "cell_regions_all.csv")
