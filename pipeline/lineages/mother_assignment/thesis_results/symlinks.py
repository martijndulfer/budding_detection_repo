"""Symlink frozen segmentation and TAP feature trees when they already exist."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

FROZEN_SUBDIRS = ("segmentation", "features")


def _symlink_path(src: Path, dst: Path) -> None:
    src = Path(src).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Missing symlink source: {src}")
    if dst.is_symlink():
        if dst.resolve() == src:
            return
        dst.unlink()
    elif dst.exists():
        if dst.is_dir():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src, target_is_directory=src.is_dir())


def _has_tap_features(features_dir: Path) -> bool:
    return (features_dir / "extracted_features.npz").is_file()


def _has_segmentation(segmentation_dir: Path) -> bool:
    return (segmentation_dir / "regions.csv").is_file() and (
        segmentation_dir / "cell_detection_masks.npz"
    ).is_file()


def _symlink_resolves_to(dst: Path, src: Path) -> bool:
    if not dst.is_symlink():
        return False
    try:
        return dst.resolve() == Path(src).resolve()
    except OSError:
        return False


def ensure_eval_symlinks(
    *,
    eval_dir: Path,
    production_eval_dir: Path | None,
    symlink_segmentation: bool = True,
    symlink_tap_features: bool = True,
) -> dict[str, Any]:
    """
    Symlink cell segmentation and/or TAP ``features/`` from production when missing.

    Does not regenerate segmentation or TArrow extraction when sources exist.
    """
    eval_dir = Path(eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    linked: list[str] = []
    skipped: list[str] = []
    warnings: list[str] = []

    if production_eval_dir is None:
        return {
            "eval_dir": str(eval_dir.resolve()),
            "linked": linked,
            "skipped": skipped,
            "warnings": ["no production_eval_dir; symlinks not attempted"],
        }

    production_eval_dir = Path(production_eval_dir).resolve()
    if not production_eval_dir.is_dir():
        warnings.append(f"production eval dir missing: {production_eval_dir}")
        return {
            "eval_dir": str(eval_dir.resolve()),
            "linked": linked,
            "skipped": skipped,
            "warnings": warnings,
        }

    if symlink_segmentation:
        dst = eval_dir / "segmentation"
        src = production_eval_dir / "segmentation"
        if _has_segmentation(dst) and _symlink_resolves_to(dst, src):
            skipped.append("segmentation")
        elif _has_segmentation(src):
            _symlink_path(src, dst)
            linked.append("segmentation")
            logger.info("Symlinked segmentation %s -> %s", src, dst)
        elif _has_segmentation(dst):
            warnings.append(f"segmentation present but not from production: {dst}")
        else:
            warnings.append(f"production segmentation incomplete: {src}")

    if symlink_tap_features:
        dst = eval_dir / "features"
        src = production_eval_dir / "features"
        if _has_tap_features(dst) and _symlink_resolves_to(dst, src):
            skipped.append("features")
        elif _has_tap_features(src):
            _symlink_path(src, dst)
            linked.append("features")
            logger.info("Symlinked TAP features %s -> %s", src, dst)
        elif _has_tap_features(dst):
            warnings.append(f"TAP features present but not from production: {dst}")
        else:
            warnings.append(f"production TAP features missing: {src}")

    return {
        "eval_dir": str(eval_dir.resolve()),
        "production_eval_dir": str(production_eval_dir),
        "linked": linked,
        "skipped": skipped,
        "warnings": warnings,
    }


def setup_crop_eval_dir(
    *,
    crop_eval_dir: Path,
    production_eval_dir: Path,
    refresh_frozen: bool = False,
) -> dict[str, Any]:
    """
    Prepare a crop-detail eval dir: production segmentation via lineage helper,
    plus TAP features symlink when absent.
    """
    from pipeline.experiments.crop_detail_threshold.setup_lineage_infer import (
        setup_eval_dir_for_lineage_infer,
    )

    result = setup_eval_dir_for_lineage_infer(
        eval_dir=crop_eval_dir,
        production_eval_dir=production_eval_dir,
        refresh_frozen=refresh_frozen,
    )
    extra = ensure_eval_symlinks(
        eval_dir=crop_eval_dir,
        production_eval_dir=production_eval_dir,
        symlink_segmentation=False,
        symlink_tap_features=True,
    )
    result["tap_features_symlink"] = extra
    return result
