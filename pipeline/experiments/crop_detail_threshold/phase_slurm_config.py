"""Load mother-assignment phase run settings from pipeline YAML configs."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from pipeline.config import load_pipeline_config
from pipeline.paths import expand_path

DEFAULT_DELTA_PATTERN = "delta_1"
DEFAULT_CONFIG_DIR = Path("configs")
DEFAULT_INFERENCE_MODEL = "pseudo_extra_trees_q50_ee6"
DEFAULT_TRAINING_SCHEME = "lomo"
DEFAULT_MODELS = "all"
DEFAULT_FEATURE_SET = "ee_teacher_curated6"
DEFAULT_NORMALIZED_FEATURE_SET = "ee_teacher_curated6_normalized"
DEFAULT_CROP_APPROACH = "crop_otsu"

_MOVIE_CONFIG_RE = re.compile(r"^pipeline_config_(?P<delta>[^_]+(?:_[^_]+)*)_(?P<movie>mov\d+)$")


@dataclass(frozen=True)
class PhaseRunSettings:
    config_dir: str
    delta_pattern: str
    base_config_path: str
    movies: list[str]
    approach: str
    production_experiment_dir: str
    seed: int
    training_scheme: str
    models: str
    inference_model: str
    feature_set: str
    normalized_feature_set: str
    tap_crop_run_root: str | None
    tap_train_movie: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _expand(path: str | Path) -> Path:
    return Path(expand_path(str(path)))


def base_config_path(config_dir: Path, delta_pattern: str) -> Path:
    path = Path(config_dir) / f"pipeline_config_{delta_pattern}_base.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Missing base pipeline config: {path}")
    return path


def discover_movies(*, config_dir: Path, delta_pattern: str) -> list[str]:
    movies: list[str] = []
    for path in sorted(Path(config_dir).glob(f"pipeline_config_{delta_pattern}_mov*.yaml")):
        match = _MOVIE_CONFIG_RE.match(path.stem)
        if match and match.group("delta") == delta_pattern:
            movies.append(match.group("movie"))

    def _sort_key(movie: str) -> tuple[int, str]:
        suffix = movie[3:] if movie.startswith("mov") else movie
        return (int(suffix) if suffix.isdigit() else 999, movie)

    movies = sorted(set(movies), key=_sort_key)
    if not movies:
        raise FileNotFoundError(
            f"No movie configs found matching pipeline_config_{delta_pattern}_mov*.yaml in {config_dir}"
        )
    return movies


def _mother_assignment_section(raw: dict[str, Any]) -> dict[str, Any]:
    section = raw.get("mother_assignment") or {}
    return section if isinstance(section, dict) else {}


def load_phase_run_settings(
    *,
    config_dir: Path = DEFAULT_CONFIG_DIR,
    delta_pattern: str = DEFAULT_DELTA_PATTERN,
    movies: list[str] | None = None,
) -> PhaseRunSettings:
    """Resolve phase defaults from base YAML (+ optional movie list override)."""
    config_dir = Path(config_dir)
    base_path = base_config_path(config_dir, delta_pattern)
    base = load_pipeline_config(base_path)
    raw = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
    ma = _mother_assignment_section(raw)

    resolved_movies = list(movies) if movies else discover_movies(
        config_dir=config_dir,
        delta_pattern=delta_pattern,
    )

    bud_mode = getattr(base.bud_extraction, "tap_residual_detail_crop_threshold_mode", "none")
    approach = str(ma.get("crop_detail_approach") or bud_mode or DEFAULT_CROP_APPROACH)
    if approach == "none":
        approach = DEFAULT_CROP_APPROACH

    experiment_dir = ma.get("production_experiment_dir") or getattr(
        base.tarrow, "experiment_dir", None
    )
    if not experiment_dir:
        raise ValueError(
            f"production experiment dir missing in {base_path} "
            "(set tarrow.experiment_dir or mother_assignment.production_experiment_dir)"
        )

    seed = int(ma.get("seed", base.seed))
    training_scheme = str(ma.get("training_scheme", DEFAULT_TRAINING_SCHEME))
    models = str(ma.get("models", DEFAULT_MODELS))
    inference_model = str(ma.get("inference_model", DEFAULT_INFERENCE_MODEL))
    feature_set = str(ma.get("feature_set", DEFAULT_FEATURE_SET))
    normalized_feature_set = str(
        ma.get("normalized_feature_set", DEFAULT_NORMALIZED_FEATURE_SET)
    )

    tap_crop_run_root = ma.get("tap_crop_run_root")
    tap_train_movie = ma.get("tap_train_movie")
    if tap_crop_run_root is not None:
        tap_crop_run_root = str(_expand(tap_crop_run_root))
    if tap_train_movie is not None:
        tap_train_movie = str(tap_train_movie)

    return PhaseRunSettings(
        config_dir=str(config_dir.resolve()),
        delta_pattern=delta_pattern,
        base_config_path=str(base_path.resolve()),
        movies=resolved_movies,
        approach=approach,
        production_experiment_dir=str(_expand(experiment_dir)),
        seed=seed,
        training_scheme=training_scheme,
        models=models,
        inference_model=inference_model,
        feature_set=feature_set,
        normalized_feature_set=normalized_feature_set,
        tap_crop_run_root=tap_crop_run_root,
        tap_train_movie=tap_train_movie,
    )


def verify_phase_defaults(settings: PhaseRunSettings) -> list[str]:
    """Return human-readable confirmation lines for expected defaults."""
    lines = [
        f"movies ({len(settings.movies)}): {' '.join(settings.movies)}",
        f"crop_detail_approach: {settings.approach} (expect {DEFAULT_CROP_APPROACH})",
        f"training_scheme: {settings.training_scheme} (expect {DEFAULT_TRAINING_SCHEME})",
        f"models: {settings.models} (expect {DEFAULT_MODELS})",
        f"inference_model: {settings.inference_model} (expect {DEFAULT_INFERENCE_MODEL})",
        f"production_experiment_dir: {settings.production_experiment_dir}",
        f"seed: {settings.seed}",
        f"feature_set: {settings.feature_set}",
        f"normalized_feature_set: {settings.normalized_feature_set} "
        f"(expect {DEFAULT_NORMALIZED_FEATURE_SET})",
    ]
    ok = (
        settings.approach == DEFAULT_CROP_APPROACH
        and settings.training_scheme == DEFAULT_TRAINING_SCHEME
        and settings.models == DEFAULT_MODELS
        and settings.inference_model == DEFAULT_INFERENCE_MODEL
        and len(settings.movies) >= 6
    )
    lines.append(f"defaults_ok: {ok}")
    return lines
