"""Cross-movie budding preprocess evaluation for parameter search."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .compare_annotations_to_tracks import compare_bud_matches
from .config import AnnotationConfig, FeaturePreprocessConfig, PipelineConfig, load_pipeline_config
from .paths import expand_path
from .step3_preprocess_features import preprocess_budding_features
from .step5_annotate_budding_tracks import annotate_budding_cells
from .validation_paths import resolve_manual_bud_events_csv

logger = logging.getLogger(__name__)

DEFAULT_SEARCH_BOUNDS: dict[str, tuple[float, float] | tuple[int, int]] = {
    "threshold_value": (0.45, 0.95),
    "tophat_size": (20, 60),
    "pmax": (95.0, 99.9),
    "min_region_area": (15, 80),
    "min_circularity": (0.25, 0.70),
}


@dataclass(frozen=True)
class MovieEvalSpec:
    """Paths and metadata for one labeled movie in a cross-movie study."""

    name: str
    eval_dir: Path
    features_npz: Path
    manual_buds_csv: Path
    input_movie: Path
    pipeline_config: PipelineConfig


def _input_stem_from_config(config: PipelineConfig) -> str:
    """Return normalized ``eval_<stem>`` movie token from ``config.input_data``."""
    if not config.input_data:
        raise ValueError("Movie config must set input_data")
    return Path(config.input_data).stem.replace(".", "_")


def expand_pipeline_config_paths(config: PipelineConfig) -> PipelineConfig:
    """Expand ``$USER`` / env vars in paths used by segmentation and eval dirs."""
    input_data = expand_path(config.input_data) if config.input_data else None
    input_data_segmentation = (
        expand_path(config.input_data_segmentation) if config.input_data_segmentation else None
    )
    base_output_dir = expand_path(config.base_output_dir) if config.base_output_dir else None
    tarrow = config.tarrow
    if tarrow.experiment_dir:
        tarrow = replace(tarrow, experiment_dir=expand_path(tarrow.experiment_dir))
    lineage = config.lineage
    mother_movie = lineage.mother_image_movie
    if mother_movie:
        lineage = replace(lineage, mother_image_movie=expand_path(mother_movie))
    return replace(
        config,
        input_data=input_data,
        input_data_segmentation=input_data_segmentation,
        base_output_dir=base_output_dir,
        tarrow=tarrow,
        lineage=lineage,
    )


def build_movie_eval_spec(
    *,
    movie_config_path: str | Path,
    experiment_dir: str | Path,
    name: str | None = None,
) -> MovieEvalSpec:
    """Resolve cached feature paths and manual labels for one movie."""
    config = expand_pipeline_config_paths(load_pipeline_config(movie_config_path))
    experiment_dir = expand_path(experiment_dir)
    if experiment_dir is None:
        raise ValueError("experiment_dir must be set")

    stem = _input_stem_from_config(config)
    movie_name = name or stem
    eval_dir = Path(experiment_dir) / f"eval_{stem}"
    features_npz = eval_dir / "features" / "extracted_features.npz"
    manual_buds_csv = resolve_manual_bud_events_csv(eval_dir)
    input_movie = expand_path(config.input_data)
    if input_movie is None:
        raise ValueError(f"input_data missing for {movie_config_path}")

    return MovieEvalSpec(
        name=movie_name,
        eval_dir=eval_dir,
        features_npz=features_npz,
        manual_buds_csv=manual_buds_csv,
        input_movie=input_movie,
        pipeline_config=config,
    )


def validate_movie_specs(movies: Sequence[MovieEvalSpec]) -> None:
    """Fail fast when cached inputs required for Mode-A search are missing."""
    missing: list[str] = []
    for movie in movies:
        if not movie.features_npz.is_file():
            missing.append(f"{movie.name}: features {movie.features_npz}")
        if not movie.manual_buds_csv.is_file():
            missing.append(f"{movie.name}: manual labels {movie.manual_buds_csv}")
        if not movie.input_movie.is_file():
            missing.append(f"{movie.name}: input movie {movie.input_movie}")
    if missing:
        raise FileNotFoundError(
            "Missing required inputs for cross-movie optimization:\n  "
            + "\n  ".join(missing)
        )


def apply_preprocess_overrides(
    base: FeaturePreprocessConfig,
    overrides: Mapping[str, Any],
) -> FeaturePreprocessConfig:
    """Return a copy of ``base`` with trial overrides applied."""
    allowed = {field.name for field in FeaturePreprocessConfig.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    unknown = sorted(set(overrides) - allowed)
    if unknown:
        raise ValueError(f"Unknown feature_preprocess overrides: {unknown}")
    return replace(base, **dict(overrides))


def apply_annotation_overrides(
    base: AnnotationConfig,
    overrides: Mapping[str, Any],
) -> AnnotationConfig:
    """Return a copy of ``base`` with trial overrides applied."""
    allowed = {field.name for field in AnnotationConfig.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    unknown = sorted(set(overrides) - allowed)
    if unknown:
        raise ValueError(f"Unknown annotation overrides: {unknown}")
    return replace(base, **dict(overrides))


def cross_movie_metrics(per_movie: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-movie Step 8 summaries into macro/micro and worst-movie stats."""
    if not per_movie:
        raise ValueError("per_movie must contain at least one movie summary")

    recalls = [float(m["recall"]) for m in per_movie]
    precisions = [float(m["precision"]) for m in per_movie]
    tp = sum(int(m["true_positives"]) for m in per_movie)
    fn = sum(int(m["false_negatives"]) for m in per_movie)
    fp = sum(int(m["false_positives"]) for m in per_movie)

    r_macro = sum(recalls) / len(recalls)
    p_macro = sum(precisions) / len(precisions)
    r_micro = tp / (tp + fn) if (tp + fn) else float("nan")
    p_micro = tp / (tp + fp) if (tp + fp) else float("nan")

    return {
        "n_movies": len(per_movie),
        "R_macro": r_macro,
        "P_macro": p_macro,
        "R_micro": r_micro,
        "P_micro": p_micro,
        "R_min": min(recalls),
        "P_min": min(precisions),
        "true_positives": tp,
        "false_negatives": fn,
        "false_positives": fp,
        "per_movie": list(per_movie),
    }


def _compare_or_zero_summary(
    *,
    manual_csv: Path,
    pipeline_events_csv: Path,
    max_dist: float,
    max_dt: float,
    movie: str,
    eval_dir: Path | None = None,
    trial_movie_dir: Path | None = None,
    production_eval_dir: Path | None = None,
) -> dict[str, Any]:
    """Run bud comparison, returning a zero-scored fallback summary on hard failure."""
    try:
        if trial_movie_dir is not None and production_eval_dir is not None:
            from pipeline.experiments.tap_residual_sweep.score_production import (
                score_trial_movie_production_comparable,
            )

            summary = score_trial_movie_production_comparable(
                movie=movie,
                production_eval_dir=production_eval_dir,
                trial_movie_dir=trial_movie_dir,
                max_dist=max_dist,
                max_dt=max_dt,
            )
        else:
            _, summary = compare_bud_matches(
                movie=movie,
                pipeline_events_csv=pipeline_events_csv,
                manual_buds_csv=manual_csv,
                eval_dir=eval_dir,
                max_dist=max_dist,
                max_dt=max_dt,
            )
    except ValueError as exc:
        logger.warning("Movie %s comparison failed (%s); scoring as zero recall/precision", movie, exc)
        from .compare_annotations_to_tracks import _load_manual_bud_points

        n_manual = 0
        if manual_csv.exists():
            points_manual, _ = _load_manual_bud_points(manual_csv)
            n_manual = len(points_manual)
        summary = {
            "manual_buds_csv": str(manual_csv),
            "pipeline_bud_events_csv": str(pipeline_events_csv),
            "max_match_dist": float(max_dist),
            "max_match_dt": float(max_dt),
            "n_manual_events": int(n_manual),
            "n_pipeline_events": 0,
            "true_positives": 0,
            "false_negatives": int(n_manual),
            "false_positives": 0,
            "recall": 0.0 if n_manual else float("nan"),
            "precision": 0.0,
            "detection_rate_percent": 0.0,
            "mean_distance_matched": float("nan"),
            "std_distance_matched": float("nan"),
            "mean_frame_distance_matched": float("nan"),
            "error": str(exc),
        }
    summary["movie"] = movie
    return summary


def _init_movie_worker() -> None:
    """Limit BLAS/thread pools inside cross-movie worker processes."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def _filter_manual_buds_for_screen_stride(
    manual_csv: Path,
    *,
    screen_frame_stride: int,
) -> Path:
    """Keep manual labels on frames retained by screening stride (1-based ``t``)."""
    if screen_frame_stride <= 1:
        return manual_csv

    import pandas as pd

    from .compare_annotations_to_tracks import _first_existing, _resolve_manual_bud_event_column

    df = pd.read_csv(manual_csv).copy()
    event_col = _resolve_manual_bud_event_column(df)
    if event_col is None:
        return manual_csv
    t_col = _first_existing(df, ["t", "frame", "min_frame", "birth_frame"])
    if t_col is None:
        return manual_csv

    frames = pd.to_numeric(df[t_col], errors="coerce")
    keep = frames.notna() & (((frames.astype(int) - 1) % screen_frame_stride) == 0)
    filtered = df.loc[keep].copy()
    if filtered.empty:
        return manual_csv

    handle = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False)
    filtered.to_csv(handle.name, index=False)
    return Path(handle.name)


def evaluate_movie_preprocess_trial(
    *,
    movie: MovieEvalSpec,
    feature_preprocess: FeaturePreprocessConfig,
    annotation: AnnotationConfig,
    output_dir: str | Path,
    seed: int,
    max_dist: float,
    max_dt: float,
    save_visualizations: bool = False,
    parallel_workers: int | None = None,
    screen_frame_stride: int = 1,
    save_preprocess_tiff: bool = True,
) -> dict[str, Any]:
    """Run preprocess -> annotate -> compare for one movie and trial output dir."""
    output_dir = Path(output_dir)
    budding_dir = output_dir / "budding_regions"
    annotation_dir = output_dir / "annotations"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    budding_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)

    fp_cfg = feature_preprocess
    if parallel_workers is not None:
        fp_cfg = replace(feature_preprocess, stage1_parallel_workers=parallel_workers)

    preprocess_budding_features(
        input_features=movie.features_npz,
        feature_channel=fp_cfg.feature_channel,
        output_path=budding_dir,
        config=fp_cfg,
        save_visualizations=save_visualizations,
        save_preprocess_tiff=save_preprocess_tiff,
        screen_frame_stride=screen_frame_stride,
        seed=seed,
    )

    budding_npy = budding_dir / "budding_regions.npy"
    annotate_budding_cells(
        budding_regions=budding_npy,
        input_movie=movie.input_movie,
        output_path=annotation_dir,
        config=annotation,
        seed=seed,
        save_visualizations=save_visualizations,
    )

    pipeline_csv = annotation_dir / "budding_annotations.csv"
    manual_csv = _filter_manual_buds_for_screen_stride(
        movie.manual_buds_csv,
        screen_frame_stride=screen_frame_stride,
    )
    try:
        summary = _compare_or_zero_summary(
            manual_csv=manual_csv,
            pipeline_events_csv=pipeline_csv,
            max_dist=max_dist,
            max_dt=max_dt,
            movie=movie.name,
            eval_dir=movie.eval_dir,
            trial_movie_dir=output_dir,
            production_eval_dir=movie.eval_dir,
        )
    finally:
        if manual_csv != movie.manual_buds_csv:
            manual_csv.unlink(missing_ok=True)
    if screen_frame_stride > 1:
        summary["screen_frame_stride"] = int(screen_frame_stride)
    return summary


def evaluate_cross_movie_preprocess_trial(
    *,
    movies: Sequence[MovieEvalSpec],
    base_feature_preprocess: FeaturePreprocessConfig,
    annotation: AnnotationConfig,
    trial_dir: str | Path,
    param_overrides: Mapping[str, Any],
    seed: int,
    max_dist: float = 10.0,
    max_dt: float = 10.0,
    save_visualizations: bool = False,
    parallel_workers: int | None = None,
    movie_parallel_workers: int = 1,
    screen_frame_stride: int = 1,
    save_preprocess_tiff: bool = True,
) -> dict[str, Any]:
    """Evaluate one shared preprocess parameter set across all movies."""
    validate_movie_specs(movies)
    trial_dir = Path(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)

    feature_keys = {f.name for f in FeaturePreprocessConfig.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    annotation_keys = {f.name for f in AnnotationConfig.__dataclass_fields__.values()}  # type: ignore[attr-defined]

    fp_overrides = dict(param_overrides.get("feature_preprocess", {}))
    fp_overrides.update(param_overrides.get("bud_extraction", {}))
    ann_overrides = dict(param_overrides.get("annotation", {}))
    ann_overrides.update(param_overrides.get("bud_tracking", {}))
    for key, value in param_overrides.items():
        if key in feature_keys:
            fp_overrides[key] = value
        elif key in annotation_keys:
            ann_overrides[key] = value

    feature_preprocess = apply_preprocess_overrides(base_feature_preprocess, fp_overrides)
    annotation = apply_annotation_overrides(annotation, ann_overrides) if ann_overrides else annotation

    movie_workers = max(1, min(int(movie_parallel_workers), len(movies)))
    shared_kwargs = {
        "feature_preprocess": feature_preprocess,
        "annotation": annotation,
        "seed": seed,
        "max_dist": max_dist,
        "max_dt": max_dt,
        "save_visualizations": save_visualizations,
        "parallel_workers": parallel_workers,
        "screen_frame_stride": screen_frame_stride,
        "save_preprocess_tiff": save_preprocess_tiff,
    }

    per_movie: list[dict[str, Any]] = []
    if movie_workers <= 1 or len(movies) <= 1:
        for movie in movies:
            per_movie.append(
                evaluate_movie_preprocess_trial(
                    movie=movie,
                    output_dir=trial_dir / movie.name,
                    **shared_kwargs,
                )
            )
    else:
        logger.info(
            "Evaluating %d movies in parallel (movie_parallel_workers=%d)",
            len(movies),
            movie_workers,
        )
        futures: dict[Any, str] = {}
        with ProcessPoolExecutor(max_workers=movie_workers, initializer=_init_movie_worker) as pool:
            for movie in movies:
                future = pool.submit(
                    evaluate_movie_preprocess_trial,
                    movie=movie,
                    output_dir=trial_dir / movie.name,
                    **shared_kwargs,
                )
                futures[future] = movie.name
            for future in as_completed(futures):
                per_movie.append(future.result())

        order = {movie.name: idx for idx, movie in enumerate(movies)}
        per_movie.sort(key=lambda row: order.get(str(row.get("movie")), 10_000))

    aggregate = cross_movie_metrics(per_movie)
    payload = {
        "param_overrides": dict(param_overrides),
        "feature_preprocess": asdict(feature_preprocess),
        "annotation": asdict(annotation),
        "aggregate": aggregate,
        "per_movie": per_movie,
        "movie_parallel_workers": movie_workers,
        "screen_frame_stride": int(screen_frame_stride),
    }
    summary_path = trial_dir / "cross_movie_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return payload


def suggest_preprocess_params(
    trial: Any,
    base: FeaturePreprocessConfig,
    bounds: Mapping[str, tuple[float, float] | tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Sample preprocess overrides from Optuna ``trial`` within ``bounds``."""
    bounds = dict(bounds or DEFAULT_SEARCH_BOUNDS)
    params: dict[str, Any] = {}

    if "threshold_value" in bounds:
        lo, hi = bounds["threshold_value"]
        params["threshold_value"] = trial.suggest_float("threshold_value", lo, hi)
    if "tophat_size" in bounds:
        lo, hi = bounds["tophat_size"]
        params["tophat_size"] = trial.suggest_int("tophat_size", int(lo), int(hi))
    if "pmax" in bounds:
        lo, hi = bounds["pmax"]
        params["pmax"] = trial.suggest_float("pmax", lo, hi)
    if "min_region_area" in bounds:
        lo, hi = bounds["min_region_area"]
        params["min_region_area"] = trial.suggest_int("min_region_area", int(lo), int(hi))
    if "min_circularity" in bounds:
        lo, hi = bounds["min_circularity"]
        params["min_circularity"] = trial.suggest_float("min_circularity", lo, hi)

    # Keep fixed fields visible in trial artifacts for reproducibility.
    params.setdefault("feature_channel", base.feature_channel)
    params.setdefault("pmin", base.pmin)
    params.setdefault("fill_holes", base.fill_holes)
    params.setdefault("max_region_area", base.max_region_area)
    return params


def select_recommended_trial(
    trials: Iterable[Any],
    *,
    min_r_min: float | None = 0.65,
    min_p_macro: float | None = 0.65,
    objective: str = "r_min",
) -> Any | None:
    """
    Pick one trial from a multi-objective study using simple guardrails.

    Default: among trials with ``R_min >= min_r_min`` and ``P_macro >= min_p_macro``,
    maximize ``R_min``; if none qualify, maximize ``R_macro + P_macro``.
    """
    candidates = list(trials)
    if not candidates:
        return None

    def _attrs(trial: Any) -> tuple[float, float, float, float]:
        return (
            float(trial.user_attrs.get("R_macro", float("-inf"))),
            float(trial.user_attrs.get("P_macro", float("-inf"))),
            float(trial.user_attrs.get("R_min", float("-inf"))),
            float(trial.user_attrs.get("P_min", float("-inf"))),
        )

    filtered = candidates
    if min_r_min is not None:
        filtered = [t for t in filtered if float(t.user_attrs.get("R_min", -1.0)) >= min_r_min]
    if min_p_macro is not None:
        filtered = [t for t in filtered if float(t.user_attrs.get("P_macro", -1.0)) >= min_p_macro]

    pool = filtered or candidates
    if objective == "r_min":
        return max(pool, key=lambda t: (_attrs(t)[2], _attrs(t)[0], _attrs(t)[1]))
    if objective == "balanced":
        return max(pool, key=lambda t: (_attrs(t)[0] + _attrs(t)[1], _attrs(t)[2]))
    raise ValueError(f"Unknown objective selector: {objective}")
