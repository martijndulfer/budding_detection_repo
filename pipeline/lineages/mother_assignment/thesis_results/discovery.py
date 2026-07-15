"""Discover and optionally stage thesis-suite inputs."""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from pipeline.config import load_pipeline_config
from pipeline.paths import expand_path
from pipeline.step0_preprocess_segmentation_movie import resolve_segmentation_image_movie

from .config import ThesisResultsConfig, TrackVersionConfig
from .candidate_loading import (
    built_candidates_out_dir,
    built_candidates_path,
    suite_required_feature_sets,
)
from mother_assignment.models.derivative_features import candidates_missing_derivatives
from .merged_candidates import build_merged_candidates_if_missing, resolve_cell_regions_csv
from .symlinks import ensure_eval_symlinks, setup_crop_eval_dir

logger = logging.getLogger(__name__)

CANDIDATE_FALLBACK_NAMES = (
    "interpretable_candidates.csv",
    "candidates_labelled.csv",
    "interpretable_candidates_unlabelled.csv",
)


@dataclass(frozen=True)
class ConditionInputs:
    crop_detail: str
    track_version: str
    candidates_csv: Path
    bud_regions_csv: Optional[Path]
    cell_regions_csv: Optional[Path]
    crop_root: Path
    staged_candidates: Optional[Path] = None


def _glob_one(pattern: str, *, root: Path) -> Optional[Path]:
    resolved = pattern.replace("{root}", str(root))
    resolved = os.path.expandvars(os.path.expanduser(resolved))
    path = Path(resolved)
    if path.is_file():
        return path
    if any(ch in resolved for ch in "*?[]"):
        parent = path.parent if path.parent.is_dir() else root
        name = path.name
        matches = sorted(parent.glob(name))
        existing = [p for p in matches if p.is_file()]
        if existing:
            return max(existing, key=lambda p: p.stat().st_mtime)
    if not path.is_absolute():
        matches = sorted(root.rglob(path.name))
        existing = [p for p in matches if p.is_file()]
        if existing:
            return max(existing, key=lambda p: p.stat().st_mtime)
    return None


def _discover_candidates(
    crop_root: Path,
    tv: TrackVersionConfig,
    *,
    allow_fallback: bool = True,
) -> Optional[Path]:
    found = _glob_one(tv.candidates_glob, root=crop_root)
    if found is not None:
        return found
    if not allow_fallback:
        return None
    for name in CANDIDATE_FALLBACK_NAMES:
        for path in crop_root.rglob(name):
            if "unlabelled" in name or "labelled" in name or "interpretable" in name:
                return path
    return None


def _discover_regions(crop_root: Path, pattern: str) -> Optional[Path]:
    found = _glob_one(pattern, root=crop_root)
    if found is not None:
        return found
    return None


def _movie_config_path(config_dir: Path, delta_pattern: str, movie: str) -> Path:
    return config_dir / f"pipeline_config_{delta_pattern}_{movie}.yaml"


def _movie_stem(config_path: Path) -> str:
    config = load_pipeline_config(config_path)
    input_data = expand_path(config.input_data)
    return Path(input_data).stem.replace(".", "_")


def _maybe_build_candidates(
    *,
    cfg: ThesisResultsConfig,
    crop_detail: str,
    crop_root: Path,
    out_features_dir: Path,
    crop_run_root_override: Path | None = None,
) -> Optional[Path]:
    auto = cfg.data.build_candidates_if_missing or cfg.data.auto_build_upstream_if_missing
    if not auto:
        return None
    production = expand_path(cfg.data.production_experiment_dir)
    crop_run = crop_run_root_override or expand_path(cfg.data.crop_run_root)
    if production is None or crop_run is None:
        logger.warning("build_candidates requires production_experiment_dir and crop_run_root")
        return None

    from pipeline.experiments.crop_detail_threshold.build_labelled_candidates import (
        build_labelled_candidates_for_run,
    )

    config_dir = Path(cfg.data.config_dir)
    delta = cfg.data.delta_pattern
    movie_config_paths = {
        m: _movie_config_path(config_dir, delta, m) for m in cfg.data.movies
    }
    for movie in cfg.data.movies:
        stem = _movie_stem(movie_config_paths[movie])
        crop_eval = crop_run / crop_detail / f"eval_{stem}"
        prod_eval = production / f"eval_{stem}"
        if cfg.data.symlink_segmentation or cfg.data.symlink_tap_features:
            if cfg.data.symlink_segmentation:
                setup_crop_eval_dir(
                    crop_eval_dir=crop_eval,
                    production_eval_dir=prod_eval,
                    refresh_frozen=True,
                )
            else:
                ensure_eval_symlinks(
                    eval_dir=crop_eval,
                    production_eval_dir=prod_eval,
                    symlink_segmentation=False,
                    symlink_tap_features=cfg.data.symlink_tap_features,
                )

    out_features_dir.mkdir(parents=True, exist_ok=True)
    labelled = build_labelled_candidates_for_run(
        run_name=crop_detail,
        crop_run_root=crop_run,
        movies=cfg.data.movies,
        movie_config_paths=movie_config_paths,
        out_dir=out_features_dir,
        experiment_dir=production,
    )
    out_path = out_features_dir / "candidates_labelled.csv"
    labelled.to_csv(out_path, index=False)
    return out_path


def _should_rebuild_candidates(
    cfg: ThesisResultsConfig,
    candidates: Path | None,
    *,
    feature_sets: tuple[str, ...],
    force_rebuild: bool,
) -> bool:
    if force_rebuild:
        return True
    if candidates is None:
        return bool(cfg.data.build_candidates_if_missing or cfg.data.auto_build_upstream_if_missing)
    if not cfg.data.rebuild_candidates_if_deriv_missing:
        return False
    return candidates_missing_derivatives(candidates, *feature_sets)


def _build_candidates_for_track_version(
    cfg: ThesisResultsConfig,
    *,
    crop_detail: str,
    track_version: str,
    crop_root: Path,
    features_build_dir: Path,
    crop_run_root_override: Path | None = None,
) -> Optional[Path]:
    """Rebuild labelled candidates with inline derivative features."""
    tv = cfg.data.track_versions[track_version]
    out_dir = built_candidates_out_dir(
        features_build_dir, crop_detail=crop_detail, track_version=track_version
    )
    if tv.merge_split_classes:
        from .merged_candidates import build_merged_candidates_if_missing

        return build_merged_candidates_if_missing(
            cfg,
            crop_detail=crop_detail,
            crop_root=crop_root,
            merge_classes=tv.merge_split_classes,
            out_dir=out_dir,
            force_rebuild=True,
            required_feature_sets=suite_required_feature_sets(cfg),
        )
    return _maybe_build_candidates(
        cfg=cfg,
        crop_detail=crop_detail,
        crop_root=crop_root,
        out_features_dir=out_dir,
        crop_run_root_override=crop_run_root_override,
    )


def discover_condition_inputs(
    cfg: ThesisResultsConfig,
    *,
    crop_detail: str,
    track_version: str,
    features_build_dir: Optional[Path] = None,
    force_rebuild_upstream: bool = False,
    skip_upstream_build: bool = False,
) -> Optional[ConditionInputs]:
    roots = cfg.resolved_crop_roots()
    if crop_detail not in roots:
        logger.warning("Unknown crop_detail %s", crop_detail)
        return None
    crop_root = roots[crop_detail]
    tv = cfg.data.track_versions[track_version] if track_version in cfg.data.track_versions else None
    feature_sets = suite_required_feature_sets(cfg)
    built_path = (
        built_candidates_path(features_build_dir, crop_detail=crop_detail, track_version=track_version)
        if features_build_dir is not None
        else None
    )
    if skip_upstream_build:
        if tv is None:
            logger.warning("Unknown track_version %s", track_version)
            return None
        if built_path is None or not built_path.is_file():
            logger.warning(
                "verify-only: missing built candidates for %s / %s: %s",
                crop_detail,
                track_version,
                built_path,
            )
            return None
        candidates = built_path
    else:
        if features_build_dir is not None and crop_root.exists():
            from .upstream import ensure_upstream_for_crop_detail

            ensure_upstream_for_crop_detail(
                cfg,
                crop_detail=crop_detail,
                crop_root=crop_root,
                features_build_dir=features_build_dir,
                force_rebuild=force_rebuild_upstream,
            )
        elif not crop_root.exists():
            logger.warning("Crop root missing: %s", crop_root)
            if built_path is None or not built_path.is_file():
                return None
            logger.info(
                "Using experiment built_features for %s / %s: %s",
                crop_detail,
                track_version,
                built_path,
            )

        if tv is None:
            logger.warning("Unknown track_version %s", track_version)
            return None

        candidates = _discover_candidates(
            crop_root,
            tv,
            allow_fallback=not bool(tv.merge_split_classes),
        )
        if built_path is not None and built_path.is_file() and not _should_rebuild_candidates(
            cfg,
            built_path,
            feature_sets=feature_sets,
            force_rebuild=force_rebuild_upstream,
        ):
            candidates = built_path
        elif _should_rebuild_candidates(
            cfg,
            built_path if built_path is not None and built_path.is_file() else candidates,
            feature_sets=feature_sets,
            force_rebuild=force_rebuild_upstream,
        ):
            if features_build_dir is not None:
                crop_run = expand_path(cfg.data.crop_run_root)
                rebuilt = _build_candidates_for_track_version(
                    cfg,
                    crop_detail=crop_detail,
                    track_version=track_version,
                    crop_root=crop_root,
                    features_build_dir=features_build_dir,
                    crop_run_root_override=Path(crop_run) if crop_run is not None else None,
                )
                if rebuilt is not None:
                    candidates = rebuilt
        if candidates is None and tv.merge_split_classes:
            merge_out_dir = (
                built_candidates_out_dir(
                    features_build_dir, crop_detail=crop_detail, track_version=track_version
                )
                if features_build_dir is not None
                else crop_root / "features_merged"
            )
            candidates = build_merged_candidates_if_missing(
                cfg,
                crop_detail=crop_detail,
                crop_root=crop_root,
                merge_classes=tv.merge_split_classes,
                out_dir=merge_out_dir,
                force_rebuild=_should_rebuild_candidates(
                    cfg,
                    merge_out_dir / "candidates_labelled.csv",
                    feature_sets=feature_sets,
                    force_rebuild=force_rebuild_upstream,
                ),
                required_feature_sets=feature_sets,
            )
        if candidates is None and features_build_dir is not None:
            candidates = _build_candidates_for_track_version(
                cfg,
                crop_detail=crop_detail,
                track_version=track_version,
                crop_root=crop_root,
                features_build_dir=features_build_dir,
                crop_run_root_override=Path(expand_path(cfg.data.crop_run_root))
                if cfg.data.crop_run_root
                else None,
            )
        if candidates is None:
            logger.warning("No candidates for %s / %s under %s", crop_detail, track_version, crop_root)
            return None

    crop_run = (
        Path(expand_path(cfg.data.crop_run_root))
        if cfg.data.crop_run_root
        else None
    )
    cell_regions = resolve_cell_regions_csv(
        cfg,
        crop_detail=crop_detail,
        crop_root=crop_root,
        track_version=track_version,
        crop_run_root=crop_run,
        features_build_dir=features_build_dir,
    )
    if cell_regions is None and tv.cell_regions_glob:
        cell_regions = _discover_regions(crop_root, tv.cell_regions_glob)

    return ConditionInputs(
        crop_detail=crop_detail,
        track_version=track_version,
        candidates_csv=candidates,
        bud_regions_csv=_discover_regions(crop_root, tv.bud_regions_glob) if tv.bud_regions_glob else None,
        cell_regions_csv=cell_regions,
        crop_root=crop_root,
    )


def stage_input_file(
    src: Path,
    dst: Path,
    mode: str,
) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = src.resolve()
    if dst.exists() or dst.is_symlink():
        try:
            if dst.resolve() == src:
                return dst
        except OSError:
            pass
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "symlink":
        dst.symlink_to(src)
    else:
        return src
    return dst


def stage_condition_inputs(
    inputs: ConditionInputs,
    staged_dir: Path,
    mode: str,
) -> ConditionInputs:
    if mode == "none":
        return inputs
    key = f"{inputs.crop_detail}__{inputs.track_version}"
    cand_dst = staged_dir / f"{key}__candidates.csv"
    staged_candidates = stage_input_file(inputs.candidates_csv, cand_dst, mode)
    bud_dst = None
    cell_dst = None
    if inputs.bud_regions_csv is not None:
        bud_dst = stage_input_file(
            inputs.bud_regions_csv,
            staged_dir / f"{key}__bud_regions.csv",
            mode,
        )
    if inputs.cell_regions_csv is not None:
        cell_dst = stage_input_file(
            inputs.cell_regions_csv,
            staged_dir / f"{key}__cell_regions.csv",
            mode,
        )
    return ConditionInputs(
        crop_detail=inputs.crop_detail,
        track_version=inputs.track_version,
        candidates_csv=staged_candidates,
        bud_regions_csv=bud_dst or inputs.bud_regions_csv,
        cell_regions_csv=cell_dst or inputs.cell_regions_csv,
        crop_root=inputs.crop_root,
        staged_candidates=staged_candidates,
    )


def movie_paths_from_config(cfg: ThesisResultsConfig) -> Dict[str, Dict[str, str]]:
    config_dir = Path(cfg.data.config_dir)
    delta = cfg.data.delta_pattern
    production = expand_path(cfg.data.production_experiment_dir)
    paths: Dict[str, Dict[str, str]] = {}
    for movie in cfg.data.movies:
        cfg_path = _movie_config_path(config_dir, delta, movie)
        if not cfg_path.is_file():
            continue
        config = load_pipeline_config(cfg_path)
        edge = resolve_segmentation_image_movie(config, experiment_dir=production)
        paths[movie] = {
            "config": str(cfg_path.resolve()),
            "input_data": str(expand_path(config.input_data)),
            "input_data_segmentation": str(expand_path(edge)),
            "mother_image_movie": str(
                expand_path(config.lineage.mother_image_movie or edge)
            ),
        }
    return paths
