"""E2E single-movie configuration loaded from merged pipeline YAML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from pipeline.config import PipelineConfig, load_pipeline_config
from pipeline.paths import expand_path, generate_output_dir


@dataclass(frozen=True)
class E2eSingleMovieConfig:
    base_config_path: Path
    movie_config_path: Path
    pipeline: PipelineConfig
    movie: str
    movie_stem: str
    experiment_dir: Path
    eval_dir: Path
    out_root: Path
    delta_pattern: str
    tarrow_train: bool
    run_budseg: bool
    run_research_inference: bool
    run_lineage_pipeline: bool
    run_step8_validation: bool
    inference_model: str
    model_bundle_path: Path | None
    bundle_root: Path | None
    crop_detail_approach: str
    out_subdir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_config_path": str(self.base_config_path),
            "movie_config_path": str(self.movie_config_path),
            "movie": self.movie,
            "movie_stem": self.movie_stem,
            "experiment_dir": str(self.experiment_dir),
            "eval_dir": str(self.eval_dir),
            "out_root": str(self.out_root),
            "delta_pattern": self.delta_pattern,
            "tarrow_train": self.tarrow_train,
            "run_budseg": self.run_budseg,
            "run_research_inference": self.run_research_inference,
            "run_lineage_pipeline": self.run_lineage_pipeline,
            "run_step8_validation": self.run_step8_validation,
            "inference_model": self.inference_model,
            "model_bundle_path": str(self.model_bundle_path) if self.model_bundle_path else None,
            "bundle_root": str(self.bundle_root) if self.bundle_root else None,
            "crop_detail_approach": self.crop_detail_approach,
            "out_subdir": self.out_subdir,
            "bud_extraction_sigma": getattr(
                self.pipeline.bud_extraction, "tap_residual_blur_sigma", None
            ),
            "bud_extraction_detail_mode": getattr(
                self.pipeline.bud_extraction, "tap_residual_detail_crop_threshold_mode", None
            ),
        }


def _expand(path: str | Path) -> Path:
    return Path(expand_path(str(path)))


def _movie_stem_from_config(pipeline: PipelineConfig) -> str:
    if not pipeline.input_data:
        raise ValueError("movie config missing input_data")
    return Path(_expand(pipeline.input_data)).stem.replace(".", "_")


def _movie_name_from_stem(stem: str) -> str:
    return stem.replace("_", "") if stem.startswith("mov_") else stem


def _e2e_section(raw: dict[str, Any]) -> dict[str, Any]:
    section = raw.get("e2e_single_movie") or {}
    return section if isinstance(section, dict) else {}


def _resolve_experiment_dir(pipeline: PipelineConfig) -> Path:
    """Match experiment_dir resolution in main_budding_segmentation."""
    if pipeline.tarrow.train:
        if not pipeline.base_output_dir:
            raise ValueError("base_output_dir required when tarrow.train=true")
        return Path(
            generate_output_dir(
                _expand(pipeline.base_output_dir),
                pipeline.experiment_name,
            )
        )
    if not pipeline.tarrow.experiment_dir:
        raise ValueError("tarrow.experiment_dir required when tarrow.train=false")
    return _expand(pipeline.tarrow.experiment_dir)


def load_e2e_config(
    *,
    base_config_path: Path,
    movie_config_path: Path,
    out_root: Path | None = None,
    job_id: str = "local",
) -> E2eSingleMovieConfig:
    movie_config_path = Path(movie_config_path)
    base_config_path = Path(base_config_path)
    pipeline = load_pipeline_config(movie_config_path)
    raw = yaml.safe_load(movie_config_path.read_text(encoding="utf-8")) or {}
    e2e = _e2e_section(raw)

    movie_stem = _movie_stem_from_config(pipeline)
    movie = _movie_name_from_stem(movie_stem)
    experiment_dir = _resolve_experiment_dir(pipeline)

    subdir = str(e2e.get("out_subdir", "e2e_single_movie"))
    if not pipeline.base_output_dir:
        raise ValueError("base_output_dir must be set in config")
    resolved_out = out_root or (
        _expand(pipeline.base_output_dir) / subdir / f"{movie}_{job_id}"
    )

    bud_mode = getattr(pipeline.bud_extraction, "tap_residual_detail_crop_threshold_mode", "none")
    approach = str(e2e.get("crop_detail_approach") or bud_mode or "crop_otsu")
    if approach == "none":
        approach = "crop_otsu"

    bundle_path = e2e.get("model_bundle_path") or pipeline.lineage.model_bundle_path
    bundle_root = e2e.get("bundle_root") or pipeline.lineage.pretrained_bundles_dir

    return E2eSingleMovieConfig(
        base_config_path=base_config_path.resolve(),
        movie_config_path=movie_config_path.resolve(),
        pipeline=pipeline,
        movie=movie,
        movie_stem=movie_stem,
        experiment_dir=experiment_dir,
        eval_dir=experiment_dir / f"eval_{movie_stem}",
        out_root=Path(resolved_out),
        delta_pattern=str(e2e.get("delta_pattern", "e2e")),
        tarrow_train=bool(pipeline.tarrow.train),
        run_budseg=bool(e2e.get("run_budseg", True)),
        run_research_inference=bool(e2e.get("run_research_inference", True)),
        run_lineage_pipeline=bool(e2e.get("run_lineage_pipeline", False)),
        run_step8_validation=bool(e2e.get("run_step8_validation", True)),
        inference_model=str(e2e.get("inference_model", "pseudo_extra_trees_q50")),
        model_bundle_path=_expand(bundle_path) if bundle_path else None,
        bundle_root=_expand(bundle_root) if bundle_root else None,
        crop_detail_approach=approach,
        out_subdir=subdir,
    )
