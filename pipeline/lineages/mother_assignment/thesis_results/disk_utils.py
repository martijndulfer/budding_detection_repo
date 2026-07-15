"""Scratch-space helpers for thesis_results."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / (1024**3)


def maybe_prune_training_bundles(
    bundles_root: Path,
    *,
    min_free_gb: float,
    check_path: Path | None = None,
) -> bool:
    """Remove combinatorial training bundles if filesystem free space is below threshold."""
    bundles_root = Path(bundles_root)
    if not bundles_root.is_dir():
        return False
    usage_path = Path(check_path or bundles_root)
    free = free_gb(usage_path)
    if free >= float(min_free_gb):
        return False
    size_mb = sum(
        f.stat().st_size for f in bundles_root.rglob("*") if f.is_file()
    ) / (1024**2)
    logger.warning(
        "Low disk on %s (%.1f GB free < %.1f GB); pruning bundles %s (%.0f MB)",
        usage_path,
        free,
        min_free_gb,
        bundles_root,
        size_mb,
    )
    shutil.rmtree(bundles_root)
    return True
