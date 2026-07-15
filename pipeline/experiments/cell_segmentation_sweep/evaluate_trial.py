"""Evaluate one cell segmentation sweep trial across movies."""

from __future__ import annotations

import json
import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from pipeline.bud_preprocess_optimization import MovieEvalSpec, build_movie_eval_spec, validate_movie_specs
from pipeline.paths import expand_path
from pipeline.config import CellTrackingConfig, CellposeConfig, PipelineConfig
from pipeline.experiments.bud_detection_sweep.evaluate_trial import resolve_movies
from pipeline.experiments.cell_segmentation_sweep.config import build_trial_config_dict, write_trial_config
from pipeline.experiments.cell_segmentation_sweep.frame_coverage import (
    aggregate_cross_movie_metrics,
    aggregate_frame_coverage,
    initial_candidate_recall,
)
from pipeline.experiments.cell_segmentation_sweep.objective import compute_objective
from pipeline.lineages.mother_assignment.features.interpretable_v2 import (
    build_candidate_feature_table,
    load_movie_data,
    merged_interpretable_config,
)
from pipeline.step_cache import save_step_run_config, step_cache_is_valid
from pipeline.step4_segment_cells import segment_cells_cellpose
from pipeline.validation_paths import resolve_manual_mother_training_csv

logger = logging.getLogger(__name__)

DEFAULT_EXPERIMENTS_CFG = Path("pipeline/lineages/mother_assignment/experiments_config.json")


def _load_experiments_cfg(path: str | Path | None) -> dict[str, Any]:
    """Load mother-assignment experiments config used for trial scoring features."""
    cfg_path = Path(path or DEFAULT_EXPERIMENTS_CFG)
    with cfg_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _build_movie_feature_cfg(
    movie: MovieEvalSpec,
    *,
    trial_seg_dir: Path,
    experiments_cfg: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build per-movie feature config/raw path bundle for candidate-table generation."""
    eval_dir = movie.eval_dir
    manual_csv = resolve_manual_mother_training_csv(eval_dir)
    if not manual_csv.is_file():
        raise FileNotFoundError(
            f"Missing ROI anchor CSV for {movie.name} under {eval_dir / 'validation'} "
            "(expected bud_mother_rois_propagated_long.csv or anchored_mother_roi_long.csv)."
        )
    image_movie = expand_path(
        movie.pipeline_config.input_data_segmentation or movie.input_movie
    )

    raw_movies = {
        movie.name: {
            "bud_regions_csv": str(eval_dir / "annotations" / "regions.csv"),
            "bud_masks_npz": str(eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"),
            "cell_regions_csv": str(trial_seg_dir / "regions.csv"),
            "cell_masks_npz": str(trial_seg_dir / "cell_detection_masks.npz"),
            "manual_csv": str(manual_csv),
            "image_movie_tif": str(image_movie),
        }
    }

    cfg = dict(experiments_cfg)
    cfg["raw_movies"] = raw_movies
    cfg.setdefault("interpretable_features", {})
    cfg["interpretable_features"] = {
        **dict(cfg.get("interpretable_features", {})),
        "force_include_manual_mother": False,
    }
    return cfg, raw_movies[movie.name]


def _run_cell_seg_for_movie(
    movie: MovieEvalSpec,
    *,
    trial_movie_dir: Path,
    cellpose: CellposeConfig,
    cell_tracking: CellTrackingConfig,
    cellpose_model_path: str | Path | None,
) -> Path:
    """Run Step-4 Cellpose segmentation for one movie and return segmentation dir."""
    trial_movie_dir.mkdir(parents=True, exist_ok=True)
    seg_dir = trial_movie_dir / "segmentation"
    if seg_dir.exists():
        shutil.rmtree(seg_dir)

    budding_npy = movie.eval_dir / "budding_regions" / "budding_regions.npy"
    if not budding_npy.is_file():
        raise FileNotFoundError(
            f"Missing frozen budding_regions.npy for {movie.name}: {budding_npy}. "
            "Run ensure_frozen_bud_preprocess first."
        )

    budding_regions = np.load(budding_npy)
    input_segmentation = expand_path(
        movie.pipeline_config.input_data_segmentation or movie.input_movie
    )

    segment_cells_cellpose(
        input_images=input_segmentation,
        model_path=cellpose_model_path,
        output_path=seg_dir,
        model_type=cellpose.model_type,
        use_gpu=cellpose.use_gpu,
        diameter=cellpose.diameter,
        channel_index=cellpose.channel_index,
        segment_min_size=cellpose.segment_min_size,
        keep_max_size=cellpose.keep_max_size,
        cellprob_threshold=cellpose.cellprob_threshold,
        flow_threshold=cellpose.flow_threshold,
        save_masks=True,
        save_dataframe=True,
        seed=cellpose.seed,
        frame_parallel_workers=cellpose.frame_parallel_workers,
        cell_tracking=cell_tracking,
        budding_regions=budding_regions,
        bud_roi_resegment=cellpose.bud_roi_resegment,
        bud_roi_dilation=cellpose.bud_roi_dilation,
        bud_roi_padding=cellpose.bud_roi_padding,
        bud_roi_diameter=cellpose.bud_roi_diameter,
        bud_roi_min_size=cellpose.bud_roi_min_size,
        bud_roi_max_new_area=cellpose.bud_roi_max_new_area,
        bud_roi_require_centroid_in_bud=cellpose.bud_roi_require_centroid_in_bud,
        mother_roi_resegment=cellpose.mother_roi_resegment,
        mother_roi_padding=cellpose.mother_roi_padding,
        mother_roi_bud_dilation=cellpose.mother_roi_bud_dilation,
        mother_roi_diameter=cellpose.mother_roi_diameter,
        mother_roi_min_size=cellpose.mother_roi_min_size,
        mother_roi_min_area=cellpose.mother_roi_min_area,
        mother_roi_max_area=cellpose.mother_roi_max_area,
        mother_roi_min_halo_overlap=cellpose.mother_roi_min_halo_overlap,
        mother_roi_max_existing_overlap=cellpose.mother_roi_max_existing_overlap,
    )
    return seg_dir


def evaluate_movie_cell_seg_trial(
    movie: MovieEvalSpec,
    *,
    trial_dir: Path,
    pipeline_config: PipelineConfig,
    experiments_cfg: Mapping[str, Any],
    cellpose_model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run Step 4 for one movie and score candidate recall + frame coverage."""
    trial_movie_dir = trial_dir / movie.name
    seg_dir = _run_cell_seg_for_movie(
        movie,
        trial_movie_dir=trial_movie_dir,
        cellpose=pipeline_config.cellpose,
        cell_tracking=pipeline_config.cell_tracking,
        cellpose_model_path=cellpose_model_path,
    )

    feature_cfg, movie_paths = _build_movie_feature_cfg(
        movie,
        trial_seg_dir=seg_dir,
        experiments_cfg=experiments_cfg,
    )
    interp_cfg = merged_interpretable_config(feature_cfg)
    data = load_movie_data(movie.name, movie_paths, feature_cfg)
    candidates = build_candidate_feature_table(data, feature_cfg, interp_cfg)

    cell_regions = pd.read_csv(seg_dir / "regions.csv")
    mother_birth_frames = int(
        feature_cfg.get("candidate_generation", {}).get(
            "mother_birth_frames",
            pipeline_config.lineage.mother_birth_frames,
        )
    )

    recall_stats = initial_candidate_recall(candidates)
    coverage_stats = aggregate_frame_coverage(
        candidates,
        cell_regions,
        mother_birth_frames=mother_birth_frames,
    )

    return {
        "movie": movie.name,
        "eval_dir": str(movie.eval_dir),
        "trial_seg_dir": str(seg_dir),
        **recall_stats,
        **{k: v for k, v in coverage_stats.items() if k != "per_event"},
        "n_cell_regions": int(len(cell_regions)),
    }


def _evaluate_movie_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Process-pool wrapper for evaluating one movie in parallel workers."""
    movie = payload["movie_spec"]
    config_dict = payload["config_dict"]
    pipeline_config = PipelineConfig.from_dict(config_dict)
    return evaluate_movie_cell_seg_trial(
        movie,
        trial_dir=Path(payload["trial_dir"]),
        pipeline_config=pipeline_config,
        experiments_cfg=payload["experiments_cfg"],
        cellpose_model_path=payload.get("cellpose_model_path"),
    )


def _maybe_cleanup_trial_dir(trial_dir: Path, *, keep_artifacts: bool) -> None:
    """Remove per-trial segmentation artifacts when retention is not requested."""
    if keep_artifacts:
        return
    for movie_dir in trial_dir.iterdir():
        if not movie_dir.is_dir():
            continue
        seg = movie_dir / "segmentation"
        if seg.exists():
            shutil.rmtree(seg, ignore_errors=True)


def evaluate_trial(
    *,
    movies: Sequence[MovieEvalSpec],
    base_config_dict: Mapping[str, Any],
    trial_params: Mapping[str, Any],
    trial_dir: str | Path,
    experiments_cfg_path: str | Path | None = None,
    cellpose_model_path: str | Path | None = None,
    movie_parallel_workers: int = 1,
    keep_artifacts: bool = True,
) -> dict[str, Any]:
    """Run one cell-seg trial and return compact metrics."""
    validate_movie_specs(movies)
    trial_dir = Path(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)
    trial_metrics_path = trial_dir / "trial_metrics.json"
    trial_cfg_path = trial_dir / "run_config.yaml"
    trial_cache_payload = {
        "movies": [m.name for m in movies],
        "movie_eval_dirs": {m.name: str(m.eval_dir) for m in movies},
        "trial_params": dict(trial_params),
        "cellpose_model_path": str(cellpose_model_path) if cellpose_model_path else None,
        "movie_parallel_workers": int(movie_parallel_workers),
        "keep_artifacts": bool(keep_artifacts),
    }
    if step_cache_is_valid(
        outputs=[trial_metrics_path],
        config_path=trial_cfg_path,
        current_payload=trial_cache_payload,
    ):
        with trial_metrics_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    config_path = write_trial_config(base_config_dict, trial_params, trial_dir / "trial_config.json")
    resolved = build_trial_config_dict(
        base_config_dict,
        cellpose=trial_params.get("cellpose"),
        cell_tracking=trial_params.get("cell_tracking"),
    )
    pipeline_config = PipelineConfig.from_dict(resolved)
    experiments_cfg = _load_experiments_cfg(experiments_cfg_path)

    t0 = time.perf_counter()
    movie_workers = max(1, min(int(movie_parallel_workers), len(movies)))
    per_movie: list[dict[str, Any]] = []

    worker_payload = {
        "config_dict": resolved,
        "experiments_cfg": experiments_cfg,
        "cellpose_model_path": str(cellpose_model_path) if cellpose_model_path else None,
    }

    if movie_workers == 1 or len(movies) == 1:
        for movie in movies:
            per_movie.append(
                evaluate_movie_cell_seg_trial(
                    movie,
                    trial_dir=trial_dir,
                    pipeline_config=pipeline_config,
                    experiments_cfg=experiments_cfg,
                    cellpose_model_path=cellpose_model_path,
                )
            )
    else:
        # Process pool requires picklable movie specs; rebuild from paths in payload.
        futures = {}
        with ProcessPoolExecutor(max_workers=movie_workers) as pool:
            for movie in movies:
                payload = {
                    **worker_payload,
                    "movie_spec": movie,
                    "trial_dir": str(trial_dir),
                }
                futures[pool.submit(_evaluate_movie_worker, payload)] = movie.name
            for future in as_completed(futures):
                per_movie.append(future.result())

    per_movie.sort(key=lambda row: row["movie"])
    aggregate = aggregate_cross_movie_metrics(per_movie)
    obj = compute_objective(aggregate)
    runtime_seconds = time.perf_counter() - t0

    result = {
        "trial_dir": str(trial_dir),
        "trial_config": str(config_path),
        "aggregate": aggregate,
        "per_movie": per_movie,
        "cellpose": asdict(pipeline_config.cellpose),
        "cell_tracking": asdict(pipeline_config.cell_tracking),
        "param_overrides": trial_params,
        "runtime_seconds": runtime_seconds,
        **obj,
    }
    with trial_metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    save_step_run_config(trial_cfg_path, trial_cache_payload)

    _maybe_cleanup_trial_dir(trial_dir, keep_artifacts=keep_artifacts)
    return result


__all__ = [
    "evaluate_trial",
    "evaluate_movie_cell_seg_trial",
    "resolve_movies",
    "build_movie_eval_spec",
]
