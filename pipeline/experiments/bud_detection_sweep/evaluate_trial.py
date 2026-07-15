"""Evaluate one bud detection sweep trial across movies."""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.bud_preprocess_optimization import (
    MovieEvalSpec,
    build_movie_eval_spec,
    evaluate_cross_movie_preprocess_trial,
    validate_movie_specs,
)
from pipeline.config import AnnotationConfig, FeaturePreprocessConfig, PipelineConfig
from pipeline.experiments.bud_detection_sweep.config import (
    build_trial_config_dict,
    pipeline_config_from_dict,
    write_trial_config,
)
from pipeline.experiments.bud_detection_sweep.objective import compute_objective, reference_event_count
from pipeline.step_cache import save_step_run_config, step_cache_is_valid

logger = logging.getLogger(__name__)


def resolve_movies(
    *,
    experiment_dir: str | Path,
    movie_names: Sequence[str],
    movie_config_dir: str | Path,
    config_name_pattern: str = "pipeline_config_delta_1_{movie}.yaml",
) -> list[MovieEvalSpec]:
    """Resolve movie YAML configs into ``MovieEvalSpec`` entries for trial evaluation."""
    movie_config_dir = Path(movie_config_dir)
    movies: list[MovieEvalSpec] = []
    for name in movie_names:
        cfg_path = movie_config_dir / config_name_pattern.format(movie=name)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Movie config not found: {cfg_path}")
        movies.append(
            build_movie_eval_spec(
                movie_config_path=cfg_path,
                experiment_dir=experiment_dir,
                name=name,
            )
        )
    return movies


def _maybe_cleanup_trial_dir(trial_dir: Path, *, keep_artifacts: bool) -> None:
    """Delete heavy per-movie artifacts unless ``keep_artifacts`` is enabled."""
    if keep_artifacts:
        return
    for movie_dir in trial_dir.iterdir():
        if not movie_dir.is_dir():
            continue
        for heavy in ("budding_regions", "annotations"):
            path = movie_dir / heavy
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)


def evaluate_trial(
    *,
    movies: Sequence[MovieEvalSpec],
    base_config_dict: Mapping[str, Any],
    trial_params: Mapping[str, Any],
    trial_dir: str | Path,
    pipeline_config: PipelineConfig,
    seed: int = 42,
    max_dist: float = 10.0,
    max_dt: float = 10.0,
    parallel_workers: int | None = None,
    movie_parallel_workers: int = 1,
    keep_artifacts: bool = False,
    save_visualizations: bool = False,
    save_preprocess_tiff: bool = True,
    screen_frame_stride: int = 1,
    max_events_per_movie: int | None = None,
) -> dict[str, Any]:
    """Run one trial and return compact metrics."""
    validate_movie_specs(movies)
    trial_dir = Path(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)
    trial_metrics_path = trial_dir / "trial_metrics.json"
    trial_cfg_path = trial_dir / "run_config.yaml"
    trial_cache_payload = {
        "movies": [m.name for m in movies],
        "movie_eval_dirs": {m.name: str(m.eval_dir) for m in movies},
        "trial_params": dict(trial_params),
        "seed": int(seed),
        "max_dist": float(max_dist),
        "max_dt": float(max_dt),
        "parallel_workers": int(parallel_workers) if parallel_workers is not None else None,
        "movie_parallel_workers": int(movie_parallel_workers),
        "screen_frame_stride": int(screen_frame_stride),
        "save_preprocess_tiff": bool(save_preprocess_tiff),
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
        feature_preprocess=trial_params.get("feature_preprocess"),
        annotation=trial_params.get("annotation"),
    )
    _ = pipeline_config_from_dict(resolved)  # validate

    t0 = time.perf_counter()
    payload = evaluate_cross_movie_preprocess_trial(
        movies=movies,
        base_feature_preprocess=pipeline_config.feature_preprocess,
        annotation=pipeline_config.annotation,
        trial_dir=trial_dir,
        param_overrides={
            "feature_preprocess": dict(trial_params.get("feature_preprocess", {})),
            "annotation": dict(trial_params.get("annotation", {})),
        },
        seed=seed,
        max_dist=max_dist,
        max_dt=max_dt,
        save_visualizations=save_visualizations,
        parallel_workers=parallel_workers,
        movie_parallel_workers=movie_parallel_workers,
        screen_frame_stride=screen_frame_stride,
        save_preprocess_tiff=save_preprocess_tiff,
    )
    runtime_seconds = time.perf_counter() - t0

    if max_events_per_movie is not None:
        for row in payload["per_movie"]:
            row["max_events_per_movie_limit"] = max_events_per_movie

    aggregate = payload["aggregate"]
    obj = compute_objective(
        aggregate,
        reference_events_total=reference_event_count(payload["per_movie"]),
    )

    result = {
        "trial_dir": str(trial_dir),
        "trial_config": str(config_path),
        "aggregate": aggregate,
        "per_movie": payload["per_movie"],
        "feature_preprocess": payload["feature_preprocess"],
        "annotation": payload.get("annotation"),
        "param_overrides": trial_params,
        "runtime_seconds": runtime_seconds,
        **obj,
    }
    with trial_metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    save_step_run_config(trial_cfg_path, trial_cache_payload)

    _maybe_cleanup_trial_dir(trial_dir, keep_artifacts=keep_artifacts)
    return result
