"""Attach frozen production segmentation/validation to crop-detail eval dirs."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

from pipeline.experiments.tap_residual_sweep.apply_trackpy_winner import invalidate_lineage_outputs
from pipeline.validation_paths import resolve_movie_validation_dir

logger = logging.getLogger(__name__)

FROZEN_FROM_PRODUCTION = ("segmentation",)


def _symlink_resolves_to(dst: Path, src: Path) -> bool:
    if not dst.is_symlink():
        return False
    try:
        return dst.resolve() == Path(src).resolve()
    except OSError:
        return False


def _symlink_dir(src: Path, dst: Path) -> None:
    """Symlink production ``segmentation`` or ``validation`` into a trial eval dir."""
    src = Path(src).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Missing source directory: {src}")
    if dst.is_symlink():
        dst.unlink()
    elif dst.exists():
        shutil.rmtree(dst)
    dst.symlink_to(src, target_is_directory=True)


def _link_validation_dir(*, eval_dir: Path, refresh_frozen: bool) -> None:
    """Symlink per-movie validation from ``/scratch/$USER/data/yeast/mov_{nr}/``."""
    dst = eval_dir / "validation"
    src = resolve_movie_validation_dir(eval_dir.name, eval_dir=eval_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Missing movie validation directory: {src}")
    needs_link = refresh_frozen or not dst.exists()
    if dst.exists() and not dst.is_symlink():
        needs_link = True
    if needs_link:
        _symlink_dir(src, dst)


def setup_eval_dir_for_lineage_infer(
    *,
    eval_dir: Path,
    production_eval_dir: Path,
    refresh_frozen: bool = True,
) -> dict[str, Any]:
    """Symlink production segmentation + per-movie validation; clear stale Step 6-8 outputs."""
    eval_dir = Path(eval_dir)
    production_eval_dir = Path(production_eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)

    linked: list[str] = []
    for subdir in FROZEN_FROM_PRODUCTION:
        src = production_eval_dir / subdir
        dst = eval_dir / subdir
        if not src.is_dir():
            raise FileNotFoundError(f"Missing production {subdir}: {src}")
        needs_link = refresh_frozen or not dst.exists()
        if dst.exists() and not dst.is_symlink():
            # Replace leftover copytree artifacts from older runs.
            needs_link = True
        elif dst.exists() and not _symlink_resolves_to(dst, src):
            needs_link = True
        if needs_link:
            _symlink_dir(src, dst)
            linked.append(subdir)

    _link_validation_dir(eval_dir=eval_dir, refresh_frozen=refresh_frozen)
    linked.append("validation")

    removed = invalidate_lineage_outputs(eval_dir)
    required = [
        eval_dir / "annotations" / "regions.csv",
        eval_dir / "budding_regions" / "budding_regions_detection_masks.npz",
        eval_dir / "segmentation" / "regions.csv",
        eval_dir / "segmentation" / "cell_detection_masks.npz",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Eval dir missing budding/segmentation artifacts: {missing}")

    return {
        "eval_dir": str(eval_dir.resolve()),
        "production_eval_dir": str(production_eval_dir.resolve()),
        "linked_frozen": linked,
        "invalidated": removed,
    }
