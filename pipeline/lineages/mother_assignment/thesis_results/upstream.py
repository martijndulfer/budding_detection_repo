"""Ensure crop-detail eval trees and candidate tables exist for thesis suite inputs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pipeline.paths import expand_path

from .config import ThesisResultsConfig
from .discovery import _discover_candidates, _movie_config_path, _movie_stem
from .symlinks import _has_segmentation, _has_tap_features, ensure_eval_symlinks, setup_crop_eval_dir

logger = logging.getLogger(__name__)


def _eval_has_budding(eval_dir: Path) -> bool:
    br = eval_dir / "budding_regions"
    return br.is_dir() and (
        (br / "budding_regions.npy").is_file() or (br / "regions.csv").is_file()
    )


def _eval_ready(eval_dir: Path, *, require_tap: bool) -> bool:
    seg_ok = _has_segmentation(eval_dir / "segmentation")
    tap_ok = not require_tap or _has_tap_features(eval_dir / "features")
    return seg_ok and tap_ok and _eval_has_budding(eval_dir)


def ensure_crop_eval_symlinks_for_approach(
    cfg: ThesisResultsConfig,
    *,
    crop_detail: str,
    crop_run_root: Path,
) -> dict[str, Any]:
    """Symlink production segmentation/TAP into crop-detail eval dirs when missing."""
    production = expand_path(cfg.data.production_experiment_dir)
    if production is None:
        return {"linked": [], "warnings": ["production_experiment_dir unset"]}

    production = Path(production)
    crop_run_root = Path(crop_run_root)
    config_dir = Path(cfg.data.config_dir)
    delta = cfg.data.delta_pattern
    linked: list[str] = []
    warnings: list[str] = []

    for movie in cfg.data.movies:
        cfg_path = _movie_config_path(config_dir, delta, movie)
        stem = _movie_stem(cfg_path)
        crop_eval = crop_run_root / crop_detail / f"eval_{stem}"
        prod_eval = production / f"eval_{stem}"
        crop_eval.mkdir(parents=True, exist_ok=True)

        if cfg.data.symlink_segmentation:
            result = setup_crop_eval_dir(
                crop_eval_dir=crop_eval,
                production_eval_dir=prod_eval,
                refresh_frozen=False,
            )
            linked.extend(result.get("linked", []))
        else:
            extra = ensure_eval_symlinks(
                eval_dir=crop_eval,
                production_eval_dir=prod_eval,
                symlink_segmentation=False,
                symlink_tap_features=cfg.data.symlink_tap_features,
            )
            linked.extend(extra.get("linked", []))
            warnings.extend(extra.get("warnings", []))

        if cfg.data.symlink_tap_features:
            extra = ensure_eval_symlinks(
                eval_dir=crop_eval,
                production_eval_dir=prod_eval,
                symlink_segmentation=False,
                symlink_tap_features=True,
            )
            linked.extend(extra.get("linked", []))
            warnings.extend(extra.get("warnings", []))

        if not _eval_ready(crop_eval, require_tap=cfg.data.symlink_tap_features):
            warnings.append(f"eval not ready after symlinks: {crop_eval}")

    return {"linked": linked, "warnings": warnings}


def ensure_crop_detail_run(
    cfg: ThesisResultsConfig,
    *,
    crop_detail: str,
    crop_run_root: Path,
    force: bool = False,
) -> Path:
    """Run crop-detail threshold for one approach when eval trees are missing."""
    from pipeline.experiments.crop_detail_threshold.approaches import APPROACH_PRESETS
    from pipeline.experiments.crop_detail_threshold.run import (
        BASELINE_SUBDIR,
        ensure_baselines,
        run_approach,
    )

    crop_run_root = Path(crop_run_root)
    approach_dir = crop_run_root / crop_detail
    is_baseline = crop_detail == BASELINE_SUBDIR
    production = Path(expand_path(cfg.data.production_experiment_dir))
    config_dir = Path(cfg.data.config_dir)
    delta = cfg.data.delta_pattern

    ready = True
    for movie in cfg.data.movies:
        stem = _movie_stem(_movie_config_path(config_dir, delta, movie))
        if not _eval_ready(approach_dir / f"eval_{stem}", require_tap=True):
            ready = False
            break

    if ready and not force:
        logger.info("Crop-detail eval trees present for %s under %s", crop_detail, approach_dir)
        return crop_run_root

    logger.info(
        "Running crop-detail threshold for %s → %s (force=%s)",
        crop_detail,
        crop_run_root,
        force,
    )
    crop_run_root.mkdir(parents=True, exist_ok=True)
    baselines = ensure_baselines(
        config_dir=config_dir,
        delta_pattern=delta,
        movies=list(cfg.data.movies),
        experiment_dir=production,
        out_root=crop_run_root,
        max_dist=10.0,
        max_dt=10.0,
    )
    if not is_baseline:
        if crop_detail not in APPROACH_PRESETS:
            raise KeyError(
                f"Unknown crop_detail approach {crop_detail!r}; "
                f"choose from {[BASELINE_SUBDIR, *sorted(APPROACH_PRESETS)]}"
            )
        run_approach(
            approach=crop_detail,
            config_dir=config_dir,
            delta_pattern=delta,
            movies=list(cfg.data.movies),
            experiment_dir=production,
            out_root=crop_run_root,
            baselines=baselines,
            max_dist=10.0,
            max_dt=10.0,
        )
    ensure_crop_eval_symlinks_for_approach(cfg, crop_detail=crop_detail, crop_run_root=crop_run_root)
    return crop_run_root


def should_build_upstream(
    cfg: ThesisResultsConfig,
    *,
    force_rebuild: bool = False,
) -> bool:
    if force_rebuild:
        return True
    if cfg.data.build_candidates_if_missing:
        return True
    return bool(cfg.data.auto_build_upstream_if_missing)


def ensure_upstream_for_crop_detail(
    cfg: ThesisResultsConfig,
    *,
    crop_detail: str,
    crop_root: Path,
    features_build_dir: Path,
    force_rebuild: bool = False,
) -> None:
    """
    Ensure crop-detail eval trees (via symlinks or crop-detail run) and rebuild
    candidate CSVs when missing or when ``force_rebuild`` is set.
    """
    if not should_build_upstream(cfg, force_rebuild=force_rebuild):
        return

    production = expand_path(cfg.data.production_experiment_dir)
    crop_run = expand_path(cfg.data.crop_run_root)
    if production is None:
        logger.warning(
            "Cannot auto-build upstream for %s: production_experiment_dir unset",
            crop_detail,
        )
        return

    if crop_run is None:
        crop_run = features_build_dir / "crop_run_auto"
        cfg_data_note = f"Using auto crop_run_root={crop_run}"
        logger.info(cfg_data_note)
    crop_run = Path(crop_run)

    ensure_crop_detail_run(cfg, crop_detail=crop_detail, crop_run_root=crop_run, force=force_rebuild)
    ensure_crop_eval_symlinks_for_approach(cfg, crop_detail=crop_detail, crop_run_root=crop_run)

    from .candidate_loading import suite_required_feature_sets
    from .discovery import _discover_candidates, _maybe_build_candidates
    from mother_assignment.models.derivative_features import candidates_missing_derivatives

    tv = next(iter(cfg.data.track_versions.values()))
    feature_sets = suite_required_feature_sets(cfg)
    existing = _discover_candidates(crop_root, tv, allow_fallback=True)
    built_unmerged = features_build_dir / crop_detail / "unmerged" / "features" / "candidates_labelled.csv"
    if built_unmerged.is_file():
        existing = built_unmerged
    needs_rebuild = force_rebuild or (
        cfg.data.rebuild_candidates_if_deriv_missing
        and existing is not None
        and candidates_missing_derivatives(existing, *feature_sets)
    )
    if existing is not None and not force_rebuild and not needs_rebuild:
        return

    built = _maybe_build_candidates(
        cfg=cfg,
        crop_detail=crop_detail,
        crop_root=crop_root,
        out_features_dir=features_build_dir / crop_detail / "unmerged" / "features",
        crop_run_root_override=crop_run,
    )
    if built is None:
        logger.warning("Upstream rebuild did not produce candidates for %s", crop_detail)
