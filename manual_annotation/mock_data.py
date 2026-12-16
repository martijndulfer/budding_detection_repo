"""Synthetic movie + candidate events for offline prototype demos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import tifffile


def make_mock_stack(
    *,
    n_frames: int = 40,
    height: int = 128,
    width: int = 128,
    seed: int = 0,
) -> np.ndarray:
    """Return a ``(T, Y, X)`` uint16 stack with a few bright 'cell-like' blobs."""
    rng = np.random.default_rng(seed)
    stack = rng.normal(100.0, 8.0, size=(n_frames, height, width)).astype(np.float32)

    # Two drifting adult cells + one emerging bud near cell A.
    cell_a = np.array([40.0, 45.0])
    cell_b = np.array([90.0, 80.0])
    for t in range(n_frames):
        ca = cell_a + np.array([0.15 * t, 0.05 * t])
        cb = cell_b + np.array([-0.05 * t, 0.1 * t])
        _paint_blob(stack[t], ca[0], ca[1], radius=10.0, value=180.0)
        _paint_blob(stack[t], cb[0], cb[1], radius=9.0, value=170.0)
        if t >= 15:
            bud = ca + np.array([12.0, -4.0])
            growth = min(1.0, (t - 15) / 8.0)
            _paint_blob(stack[t], bud[0], bud[1], radius=3.0 + 3.0 * growth, value=200.0)

    stack = np.clip(stack, 0, 255).astype(np.uint16)
    return stack


def make_mock_events() -> pd.DataFrame:
    """Five candidate events (mix of true-ish and distractors) for the demo movie."""
    return pd.DataFrame(
        [
            {"event_id": 1, "Event": "Bud", "Cell": 1, "x": 52.0, "y": 41.0, "t": 16},
            {"event_id": 2, "Event": "Bud", "Cell": 2, "x": 88.0, "y": 78.0, "t": 20},
            {"event_id": 3, "Event": "Bud", "Cell": 3, "x": 20.0, "y": 20.0, "t": 10},
            {"event_id": 4, "Event": "Bud", "Cell": 4, "x": 60.0, "y": 100.0, "t": 25},
            {"event_id": 5, "Event": "Bud", "Cell": 5, "x": 55.0, "y": 42.0, "t": 22},
        ]
    )


def write_mock_project(output_dir: str | Path) -> dict[str, Path]:
    """Write mock TIFF + early_manual_buds.csv (+ session path placeholder)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    movie_path = output_dir / "mock_mov.tif"
    events_path = output_dir / "early_manual_buds.csv"
    session_path = output_dir / "mock_mov_manual_annotation_session.csv"

    stack = make_mock_stack()
    tifffile.imwrite(str(movie_path), stack, photometric="minisblack")
    make_mock_events().to_csv(events_path, index=False)

    return {
        "movie": movie_path,
        "events": events_path,
        "session": session_path,
        "output_dir": output_dir,
    }


def _paint_blob(frame: np.ndarray, y: float, x: float, *, radius: float, value: float) -> None:
    """Add a soft circular blob at ``(y, x)`` in image coordinates."""
    h, w = frame.shape
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - y) ** 2 + (xx - x) ** 2)
    mask = dist <= radius
    frame[mask] = np.maximum(frame[mask], value * (1.0 - 0.35 * dist[mask] / max(radius, 1e-6)))
