"""Grid parameter definitions for candidate-generation sweeps."""

from __future__ import annotations

import itertools
from typing import Any, Dict, Iterable, List, Mapping


DEFAULT_SWEEP_GRID: Dict[str, List[Any]] = {
    "max_candidates": [4, 8, 12],
    "candidate_frame_pad": [1, 2, 3],
    "max_centroid_dist_px": [None, 80],
}


def iter_grid(grid: Mapping[str, Iterable[Any]]) -> List[Dict[str, Any]]:
    """Expand a parameter grid into trial dicts."""
    keys = list(grid.keys())
    values = [list(grid[k]) for k in keys]
    trials: List[Dict[str, Any]] = []
    for combo in itertools.product(*values):
        trial = {k: v for k, v in zip(keys, combo)}
        trials.append(trial)
    return trials
