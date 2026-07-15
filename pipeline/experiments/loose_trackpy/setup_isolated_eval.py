"""Create isolated eval trees with symlinks; only relinked ``regions.csv`` is written."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd


def _symlink(src: Path, dst: Path) -> None:
    src = src.resolve()
    if not src.exists():
        raise FileNotFoundError(f"Missing source path: {src}")
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink():
            dst.unlink()
        elif dst.is_dir():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.symlink_to(src, target_is_directory=src.is_dir())


def setup_baseline_eval_dir(
    *,
    source_eval_dir: Path,
    dest_eval_dir: Path,
    condition_name: str,
    movie: str,
) -> dict[str, Any]:
    """Symlink the full source eval directory for the untouched baseline condition."""
    source_eval_dir = Path(source_eval_dir)
    dest_eval_dir = Path(dest_eval_dir)
    parent = dest_eval_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    if dest_eval_dir.is_symlink() or dest_eval_dir.exists():
        if dest_eval_dir.is_symlink():
            dest_eval_dir.unlink()
        elif dest_eval_dir.is_dir():
            shutil.rmtree(dest_eval_dir)
        else:
            dest_eval_dir.unlink()
    dest_eval_dir.symlink_to(source_eval_dir.resolve(), target_is_directory=True)
    meta_path = parent / "condition.json"
    meta_path.write_text(
        json.dumps(
            {
                "condition": condition_name,
                "movie": movie,
                "source_eval_dir": str(source_eval_dir.resolve()),
                "regions_csv": str((source_eval_dir / "segmentation" / "regions.csv").resolve()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "dest_eval_dir": str(dest_eval_dir.resolve()),
        "source_eval_dir": str(source_eval_dir.resolve()),
        "linked_dirs": ["<full eval symlink>"],
        "regions_csv": str((source_eval_dir / "segmentation" / "regions.csv").resolve()),
    }


def setup_relinked_eval_dir(
    *,
    source_eval_dir: Path,
    dest_eval_dir: Path,
    relinked_regions: pd.DataFrame,
    condition_name: str,
    movie: str,
    cell_tracking_params: dict[str, Any],
) -> dict[str, Any]:
    """Mirror ``source_eval_dir`` using symlinks; write only ``segmentation/regions.csv``."""
    source_eval_dir = Path(source_eval_dir)
    dest_eval_dir = Path(dest_eval_dir)
    dest_eval_dir.mkdir(parents=True, exist_ok=True)

    linked_dirs: list[str] = []
    for child in sorted(source_eval_dir.iterdir()):
        if not child.is_dir():
            continue
        if child.name == "segmentation":
            continue
        _symlink(child, dest_eval_dir / child.name)
        linked_dirs.append(child.name)

    src_seg = source_eval_dir / "segmentation"
    dst_seg = dest_eval_dir / "segmentation"
    dst_seg.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_seg.iterdir()):
        if item.name == "regions.csv":
            continue
        _symlink(item, dst_seg / item.name)

    regions_path = dst_seg / "regions.csv"
    relinked_regions.to_csv(regions_path, index=False)

    meta_dir = dest_eval_dir / "relink_trackpy"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "condition.json").write_text(
        json.dumps(
            {
                "condition": condition_name,
                "movie": movie,
                "source_eval_dir": str(source_eval_dir.resolve()),
                "relinked_regions_csv": str(regions_path.resolve()),
                "cell_tracking": cell_tracking_params,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "dest_eval_dir": str(dest_eval_dir.resolve()),
        "source_eval_dir": str(source_eval_dir.resolve()),
        "linked_dirs": linked_dirs,
        "regions_csv": str(regions_path.resolve()),
    }
