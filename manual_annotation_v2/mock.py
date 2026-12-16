"""Synthetic movie + safe demo project helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile

from .store import AnnotationStore


def make_mock_stack(
    *,
    n_frames: int = 40,
    height: int = 128,
    width: int = 128,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    stack = rng.normal(100.0, 8.0, size=(n_frames, height, width)).astype(np.float32)
    cell_a = np.array([40.0, 45.0])
    cell_b = np.array([90.0, 80.0])
    for t in range(n_frames):
        ca = cell_a + np.array([0.15 * t, 0.05 * t])
        cb = cell_b + np.array([-0.05 * t, 0.1 * t])
        _blob(stack[t], ca[0], ca[1], radius=10.0, value=180.0)
        _blob(stack[t], cb[0], cb[1], radius=9.0, value=170.0)
        if t >= 15:
            bud = ca + np.array([12.0, -4.0])
            growth = min(1.0, (t - 15) / 8.0)
            _blob(stack[t], bud[0], bud[1], radius=3.0 + 3.0 * growth, value=200.0)
    return np.clip(stack, 0, 255).astype(np.uint16)


def write_mock_movie(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), make_mock_stack(), photometric="minisblack")
    return path


def create_demo_store(
    output_dir: str | Path,
    *,
    reset: bool = False,
) -> AnnotationStore:
    """Create or reopen a demo project. Never silently destroys annotations.

    If ``output_dir/project`` already exists and ``reset`` is False, reopen it.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    movie = write_mock_movie(output_dir / "mock_mov.tif")
    project = output_dir / "project"
    if (project / "project.json").exists() and not reset:
        return AnnotationStore.open(project)
    if (project / "project.json").exists() and reset:
        return AnnotationStore.create(
            project, movie, overwrite=True, axes_override="TYX"
        )
    return AnnotationStore.create(
        project, movie, overwrite=False, axes_override="TYX"
    )


def _blob(frame: np.ndarray, y: float, x: float, *, radius: float, value: float) -> None:
    h, w = frame.shape
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - y) ** 2 + (xx - x) ** 2)
    mask = dist <= radius
    frame[mask] = np.maximum(
        frame[mask], value * (1.0 - 0.35 * dist[mask] / max(radius, 1e-6))
    )
