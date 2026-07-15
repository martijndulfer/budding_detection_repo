#!/usr/bin/env python3
"""
Resolve inputs for mother-assignment phase SLURM scripts.

Run settings (movies, crop_otsu approach, LOMO training, inference model, etc.)
are loaded from ``pipeline_config_{delta_pattern}_base.yaml`` and per-movie
configs. Environment variables override YAML when set at submit time.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from pipeline.config import load_pipeline_config
from pipeline.experiments.crop_detail_threshold.phase_slurm_config import (
    DEFAULT_CONFIG_DIR,
    DEFAULT_DELTA_PATTERN,
    PhaseRunSettings,
    load_phase_run_settings,
    verify_phase_defaults,
)
from pipeline.experiments.crop_detail_threshold.run_lomo import (
    _build_labelled_for_approach,
    _movie_config_path,
)
from pipeline.paths import expand_path

logger = logging.getLogger(__name__)


@dataclass
class PhaseManifest:
    movies: list[str]
    config_dir: str
    delta_pattern: str
    base_config_path: str
    movie_paths: dict[str, dict[str, str]]
    approach: str
    crop_run_root: str
    production_experiment_dir: str
    labelled_csv: str | None
    tap_model_path: str | None
    tap_train_movie: str | None
    created_crop_run: bool
    created_labelled: bool
    seed: int
    training_scheme: str
    models: str
    inference_model: str
    feature_set: str
    normalized_feature_set: str

    def write(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")


def _expand(path: str | Path) -> Path:
    return Path(expand_path(str(path)))


def _default_scratch_root() -> Path:
    user = os.environ.get("USER", os.environ.get("LOGNAME", ""))
    return Path(f"/scratch/{user}/runtime_data/yeast")


def movie_paths_from_configs(
    *,
    movies: list[str],
    config_dir: Path,
    delta_pattern: str,
    experiment_dir: str | Path | None = None,
) -> dict[str, dict[str, str]]:
    from pipeline.step0_preprocess_segmentation_movie import resolve_segmentation_image_movie

    paths: dict[str, dict[str, str]] = {}
    for movie in movies:
        cfg_path = _movie_config_path(config_dir, delta_pattern, movie)
        config = load_pipeline_config(cfg_path)
        if not config.input_data:
            raise ValueError(f"input_data missing in {cfg_path}")
        edge_path = resolve_segmentation_image_movie(config, experiment_dir=experiment_dir)
        paths[movie] = {
            "config": str(cfg_path.resolve()),
            "input_data": str(_expand(config.input_data)),
            "input_data_segmentation": str(_expand(edge_path)),
            "mother_image_movie": str(
                _expand(config.lineage.mother_image_movie or edge_path)
            ),
        }
    return paths


def validate_movie_inputs(
    *,
    movies: list[str],
    config_dir: Path,
    delta_pattern: str,
) -> dict[str, dict[str, str]]:
    if not movies:
        raise ValueError("No movies resolved (set MOVIES or add pipeline_config_*_mov*.yaml)")
    movie_paths = movie_paths_from_configs(
        movies=movies,
        config_dir=config_dir,
        delta_pattern=delta_pattern,
    )
    missing: list[str] = []
    for movie, paths in movie_paths.items():
        raw = Path(paths["input_data"])
        edge = Path(paths["input_data_segmentation"])
        if not raw.is_file():
            missing.append(f"{movie} input_data: {raw} (config: {paths['config']})")
        if not edge.is_file():
            missing.append(
                f"{movie} input_data_segmentation: {edge} (config: {paths['config']})"
            )
    if missing:
        raise FileNotFoundError(
            "Missing movie stacks referenced by pipeline configs. "
            "Edit the per-movie YAML paths or place files at the configured locations:\n  "
            + "\n  ".join(missing)
        )
    return movie_paths


def _has_crop_eval_dirs(root: Path, approach: str, movies: list[str]) -> bool:
    base = root / approach
    if not base.is_dir():
        return False
    for movie in movies:
        eval_dir = base / f"eval_{movie}"
        if not (eval_dir / "segmentation" / "regions.csv").is_file():
            return False
    return True


def _classify_tap_path(path: Path, movies: list[str], approach: str) -> str:
    path = _expand(path)
    if _has_crop_eval_dirs(path, approach, movies):
        return "crop_run_root"
    labelled = path / approach / "features" / "candidates_labelled.csv"
    if labelled.is_file():
        return "lomo_features"
    if any(path.glob("eval_mov*")) or any(path.glob("eval_*")):
        return "experiment_dir"
    if (path / "comparison_summary.csv").is_file():
        return "crop_run_root"
    raise FileNotFoundError(
        f"TAP_MODEL_PATH is not a recognized crop run, LOMO feature dir, or experiment dir: {path}"
    )


def _movie_config_paths(
    movies: list[str],
    config_dir: Path,
    delta_pattern: str,
) -> dict[str, Path]:
    return {movie: _movie_config_path(config_dir, delta_pattern, movie) for movie in movies}


def _run_crop_detail_threshold(
    *,
    movies: list[str],
    experiment_dir: Path,
    out_root: Path,
    config_dir: Path,
    delta_pattern: str,
    approach: str,
) -> Path:
    from pipeline.experiments.crop_detail_threshold.run import run_all_approaches

    out_root = _expand(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Running crop-detail threshold (TAP baseline + %s) → %s",
        approach,
        out_root,
    )
    run_all_approaches(
        config_dir=config_dir,
        delta_pattern=delta_pattern,
        movies=movies,
        experiment_dir=_expand(experiment_dir),
        out_root=out_root,
        approaches=[approach],
    )
    return out_root


def _read_crop_run_from_lomo_manifest(lomo_root: Path) -> Path | None:
    for name in ("run_manifest.json", "manifest.json", "lomo_config.yaml"):
        manifest = lomo_root / name
        if not manifest.is_file():
            continue
        if manifest.suffix in {".yaml", ".yml"}:
            import yaml

            data = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
        else:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        for key in ("crop_run_root", "CROP_RUN_ROOT"):
            if data.get(key):
                return _expand(data[key])
    return None


def ensure_labelled_features(
    *,
    crop_run_root: Path,
    production_experiment_dir: Path,
    movies: list[str],
    out_dir: Path,
    config_dir: Path,
    delta_pattern: str,
    approach: str,
) -> Path:
    out_dir = _expand(out_dir)
    labelled_path = out_dir / "features" / "candidates_labelled.csv"
    if labelled_path.is_file():
        logger.info("Reusing labelled features: %s", labelled_path)
        return labelled_path

    movie_cfgs = _movie_config_paths(movies, config_dir, delta_pattern)
    logger.info("Building labelled candidate features → %s", out_dir / "features")
    _build_labelled_for_approach(
        approach=approach,
        crop_run_root=_expand(crop_run_root),
        production_experiment_dir=_expand(production_experiment_dir),
        movies=movies,
        movie_config_paths=movie_cfgs,
        out_dir=out_dir / "features",
    )
    if not labelled_path.is_file():
        raise FileNotFoundError(f"Failed to build labelled features at {labelled_path}")
    return labelled_path


def _resolve_tap_inputs(
    *,
    settings: PhaseRunSettings,
    tap_model_path: Path | None,
    tap_train_movie: str | None,
) -> tuple[Path | None, str | None]:
    path = tap_model_path
    if path is None and settings.tap_crop_run_root:
        path = Path(settings.tap_crop_run_root)
    train_movie = tap_train_movie or settings.tap_train_movie
    return path, train_movie


def prepare_phase_inputs(
    *,
    settings: PhaseRunSettings,
    tap_model_path: Path | None,
    tap_train_movie: str | None,
    scratch_root: Path,
    job_id: str,
    phase: str,
    labelled_out_root: Path | None = None,
    crop_run_root_override: Path | None = None,
) -> PhaseManifest:
    movies = list(settings.movies)
    config_dir = Path(settings.config_dir)
    delta_pattern = settings.delta_pattern
    approach = settings.approach

    movie_paths = validate_movie_inputs(
        movies=movies,
        config_dir=config_dir,
        delta_pattern=delta_pattern,
    )

    tap_path, tap_train_movie = _resolve_tap_inputs(
        settings=settings,
        tap_model_path=tap_model_path,
        tap_train_movie=tap_train_movie,
    )

    if tap_path is None and not tap_train_movie:
        raise ValueError(
            "No crop/TAP data source. Set mother_assignment.tap_crop_run_root or "
            "mother_assignment.tap_train_movie in the base YAML, or pass "
            "TAP_MODEL_PATH / TAP_TRAIN_MOVIE at submit time."
        )
    if tap_train_movie and tap_train_movie not in movies:
        raise ValueError(f"TAP_TRAIN_MOVIE={tap_train_movie!r} must be one of MOVIES={movies}")

    production_experiment_dir = _expand(settings.production_experiment_dir)
    crop_run_root: Path | None = None
    labelled_csv: Path | None = None
    created_crop_run = False
    created_labelled = False

    if tap_path is not None:
        tap_path = _expand(tap_path)
        kind = _classify_tap_path(tap_path, movies, approach)
        if kind == "crop_run_root":
            crop_run_root = tap_path
        elif kind == "lomo_features":
            labelled_csv = tap_path / approach / "features" / "candidates_labelled.csv"
            crop_run_root = crop_run_root_override or _read_crop_run_from_lomo_manifest(tap_path)
            if crop_run_root is None:
                raise ValueError(
                    f"TAP_MODEL_PATH points to LOMO features but crop_run_root is unknown: {tap_path}. "
                    "Set mother_assignment.tap_crop_run_root / CROP_RUN_ROOT or point TAP_MODEL_PATH "
                    "at the crop-detail run directory."
                )
        elif kind == "experiment_dir":
            production_experiment_dir = tap_path
    else:
        tap_train_movie = str(tap_train_movie)

    if crop_run_root is None:
        auto_out = _expand(scratch_root) / "crop_detail_threshold" / f"phase_auto_{job_id}"
        crop_run_root = _run_crop_detail_threshold(
            movies=movies,
            experiment_dir=production_experiment_dir,
            out_root=auto_out,
            config_dir=config_dir,
            delta_pattern=delta_pattern,
            approach=approach,
        )
        created_crop_run = True

    if not _has_crop_eval_dirs(crop_run_root, approach, movies):
        raise FileNotFoundError(
            f"Crop run missing {approach}/eval_* for movies {movies}: {crop_run_root}"
        )

    if phase == "phase2":
        lomo_root = _expand(labelled_out_root) if labelled_out_root else (
            _expand(scratch_root) / "crop_detail_threshold" / f"phase_features_{job_id}"
        )
        if labelled_csv is None or not Path(labelled_csv).is_file():
            before = labelled_csv
            labelled_csv = ensure_labelled_features(
                crop_run_root=crop_run_root,
                production_experiment_dir=production_experiment_dir,
                movies=movies,
                out_dir=lomo_root,
                config_dir=config_dir,
                delta_pattern=delta_pattern,
                approach=approach,
            )
            created_labelled = before is None or not Path(before).is_file()

    return PhaseManifest(
        movies=movies,
        config_dir=str(config_dir.resolve()),
        delta_pattern=delta_pattern,
        base_config_path=settings.base_config_path,
        movie_paths=movie_paths,
        approach=approach,
        crop_run_root=str(_expand(crop_run_root)),
        production_experiment_dir=str(production_experiment_dir),
        labelled_csv=str(labelled_csv) if labelled_csv else None,
        tap_model_path=str(tap_path) if tap_path else None,
        tap_train_movie=tap_train_movie,
        created_crop_run=created_crop_run,
        created_labelled=created_labelled,
        seed=settings.seed,
        training_scheme=settings.training_scheme,
        models=settings.models,
        inference_model=settings.inference_model,
        feature_set=settings.feature_set,
        normalized_feature_set=settings.normalized_feature_set,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--movies", nargs="+", default=None)
    p.add_argument("--tap-model-path", type=Path, default=None)
    p.add_argument("--tap-train-movie", type=str, default=None)
    p.add_argument("--scratch-root", type=Path, default=None)
    p.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", "local"))
    p.add_argument("--phase", choices=("phase1", "phase2", "verify"), required=True)
    p.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    p.add_argument("--delta-pattern", default=DEFAULT_DELTA_PATTERN)
    p.add_argument("--labelled-out-root", type=Path, default=None)
    p.add_argument("--crop-run-root", type=Path, default=None)
    p.add_argument("--out-manifest", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    settings = load_phase_run_settings(
        config_dir=args.config_dir,
        delta_pattern=args.delta_pattern,
        movies=list(args.movies) if args.movies else None,
    )

    if args.phase == "verify":
        for line in verify_phase_defaults(settings):
            print(line)
        return 0

    if args.out_manifest is None:
        raise SystemExit("--out-manifest is required unless --phase verify")

    manifest = prepare_phase_inputs(
        settings=settings,
        tap_model_path=args.tap_model_path,
        tap_train_movie=args.tap_train_movie,
        scratch_root=args.scratch_root or _default_scratch_root(),
        job_id=str(args.job_id),
        phase=args.phase,
        labelled_out_root=args.labelled_out_root,
        crop_run_root_override=args.crop_run_root,
    )
    manifest.write(args.out_manifest)
    print(json.dumps(asdict(manifest), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
