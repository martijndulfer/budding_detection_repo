"""Build labelled thesis_final_13 candidate tables from crop-detail eval dirs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.config import PipelineConfig, load_pipeline_config
from pipeline.lineages.mother_assignment.features.apply_centroid_anchor_labels_batch import (
    apply_centroid_labels_across_movies,
)
from pipeline.lineages.mother_assignment.features import interpretable_v2 as iv2
from pipeline.paths import expand_path
from pipeline.step0_preprocess_segmentation_movie import resolve_segmentation_image_movie


def _expand(p: str | Path) -> str:
    return str(Path(os.path.expandvars(os.path.expanduser(str(p)))))


def movie_entry_from_eval_dir(eval_dir: Path) -> dict[str, Any]:
    """Paths required for centroid-anchor labelling on one eval tree."""
    eval_dir = Path(eval_dir)
    return {
        "eval_dir": str(eval_dir.resolve()),
        "bud_regions_csv": _expand(eval_dir / "annotations" / "regions.csv"),
        "bud_masks_npz": _expand(eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"),
        "cell_regions_csv": _expand(eval_dir / "segmentation" / "regions.csv"),
        "cell_masks_npz": _expand(eval_dir / "segmentation" / "cell_detection_masks.npz"),
    }


def build_interpretable_config_for_movie(
    *,
    config: PipelineConfig,
    eval_dir: Path,
    movie_stem: str,
    candidate_generation_overrides: dict[str, Any] | None = None,
    experiment_dir: str | Path | None = None,
) -> dict[str, Any]:
    image_movie = _expand(
        resolve_segmentation_image_movie(config, experiment_dir=experiment_dir)
    )
    movie_cfg = {
        "bud_regions_csv": _expand(eval_dir / "annotations" / "regions.csv"),
        "bud_masks_npz": _expand(eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"),
        "cell_regions_csv": _expand(eval_dir / "segmentation" / "regions.csv"),
        "cell_masks_npz": _expand(eval_dir / "segmentation" / "cell_detection_masks.npz"),
        "image_movie_tif": image_movie,
    }
    candidate_generation = {
        "mode": str(config.lineage.candidate_generation_mode),
        "max_candidates": int(config.lineage.max_final_candidates),
        "min_age_frames": int(config.lineage.min_mother_cell_age_frames),
        "mother_birth_frames": int(config.lineage.mother_birth_frames),
        "candidate_frame_pad": int(config.lineage.candidate_frame_pad),
        "mother_candidate_band_dilation_iters": int(config.lineage.mother_candidate_band_dilation_iters),
        "mother_candidate_band_scale_from_bud_equivalent_radius": bool(
            config.lineage.mother_candidate_band_scale_from_bud_equivalent_radius
        ),
        "mother_candidate_band_width_radii": float(
            getattr(config.lineage, "mother_candidate_band_width_radii", 1.0)
        ),
        "mother_candidate_band_dilation_cap_iters": int(
            config.lineage.mother_candidate_band_dilation_cap_iters
        ),
        "bud_motion_future_frames": int(config.lineage.bud_motion_future_frames),
    }
    if candidate_generation_overrides:
        candidate_generation.update(candidate_generation_overrides)
    return {
        "seed": config.seed,
        "manual_event_col": "event_id",
        "manual_mother_col": "manual_mother_cell_id",
        "manual_duplicate_keep": "last",
        "image_channel_index": int(config.lineage.mother_image_channel_index),
        "raw_movies": {movie_stem: movie_cfg},
        "candidate_generation": candidate_generation,
        "feature_build": {"drop_missing_manual_candidates": False, "verbose_candidate_recall": True},
        "interpretable_features": {"force_include_manual_mother": False},
    }


def build_labelled_candidates_for_eval_dirs(
    *,
    eval_dirs_by_stem: dict[str, Path],
    movies: list[str],
    movie_config_paths: dict[str, Path],
    out_dir: Path,
    candidate_generation_overrides: dict[str, Any] | None = None,
    experiment_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Build and label candidates from explicit ``eval_mov*`` directories."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parts: list[pd.DataFrame] = []
    label_movies: dict[str, dict[str, Any]] = {}
    for movie in movies:
        config_path = movie_config_paths[movie]
        config = load_pipeline_config(config_path)
        movie_stem = Path(expand_path(config.input_data)).stem.replace(".", "_")
        eval_dir = Path(eval_dirs_by_stem[movie_stem])
        if not (eval_dir / "annotations" / "regions.csv").is_file():
            raise FileNotFoundError(f"Missing regions for {movie}: {eval_dir}")

        exp_cfg = build_interpretable_config_for_movie(
            config=config,
            eval_dir=eval_dir,
            movie_stem=movie_stem,
            candidate_generation_overrides=candidate_generation_overrides,
            experiment_dir=experiment_dir,
        )
        movie_df = iv2.build_feature_tables_from_config(exp_cfg, movies=[movie_stem])
        parts.append(movie_df)
        label_movies[movie_stem] = movie_entry_from_eval_dir(eval_dir)

    unlabelled = pd.concat(parts, ignore_index=True)
    unlabelled_path = out_dir / "candidates_unlabelled.csv"
    unlabelled.to_csv(unlabelled_path, index=False)

    labelled_path = out_dir / "candidates_labelled.csv"
    apply_centroid_labels_across_movies(
        candidates_csv=unlabelled_path,
        movies=label_movies,
        out_csv=labelled_path,
        diagnostics_dir=out_dir / "centroid_anchor_labelling",
    )
    return pd.read_csv(labelled_path)


def relabel_unlabelled_candidates_for_run(
    *,
    run_name: str,
    crop_run_root: Path,
    movies: list[str],
    movie_config_paths: dict[str, Path],
    unlabelled_csv: Path,
    out_dir: Path,
) -> pd.DataFrame:
    """Re-apply centroid anchors to an existing unlabelled candidate table."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    label_movies: dict[str, dict[str, Any]] = {}
    for movie in movies:
        config_path = movie_config_paths[movie]
        config = load_pipeline_config(config_path)
        movie_stem = Path(expand_path(config.input_data)).stem.replace(".", "_")
        eval_dir = Path(crop_run_root) / run_name / f"eval_{movie_stem}"
        label_movies[movie_stem] = movie_entry_from_eval_dir(eval_dir)

    unlabelled_path = out_dir / "candidates_unlabelled.csv"
    if Path(unlabelled_csv).resolve() != unlabelled_path.resolve():
        pd.read_csv(unlabelled_csv).to_csv(unlabelled_path, index=False)

    labelled_path = out_dir / "candidates_labelled.csv"
    apply_centroid_labels_across_movies(
        candidates_csv=unlabelled_path,
        movies=label_movies,
        out_csv=labelled_path,
        diagnostics_dir=out_dir / "centroid_anchor_labelling",
    )
    return pd.read_csv(labelled_path)


def build_labelled_candidates_for_run(
    *,
    run_name: str,
    crop_run_root: Path,
    movies: list[str],
    movie_config_paths: dict[str, Path],
    out_dir: Path,
    candidate_generation_overrides: dict[str, Any] | None = None,
    experiment_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Build and label a multi-movie candidate table for one threshold approach."""
    eval_dirs = {}
    for movie in movies:
        config_path = movie_config_paths[movie]
        config = load_pipeline_config(config_path)
        movie_stem = Path(expand_path(config.input_data)).stem.replace(".", "_")
        eval_dirs[movie_stem] = Path(crop_run_root) / run_name / f"eval_{movie_stem}"
    return build_labelled_candidates_for_eval_dirs(
        eval_dirs_by_stem=eval_dirs,
        movies=movies,
        movie_config_paths=movie_config_paths,
        out_dir=out_dir,
        candidate_generation_overrides=candidate_generation_overrides,
        experiment_dir=experiment_dir,
    )
