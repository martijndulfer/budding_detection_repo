"""Helpers for constructing movie train/test split definitions."""

from __future__ import annotations

import itertools
from typing import Dict, Iterable, List, Sequence, Tuple


def heldout_combinations(movies: Sequence[str], min_k: int = 1, max_k: int | None = None) -> List[Tuple[str, ...]]:
    """Generate held-out movie combinations between ``min_k`` and ``max_k`` sizes."""
    movies = list(movies)
    if max_k is None:
        max_k = len(movies) - 1
    max_k = min(int(max_k), len(movies) - 1)
    out: List[Tuple[str, ...]] = []
    for k in range(int(min_k), max_k + 1):
        out.extend(tuple(c) for c in itertools.combinations(movies, k))
    return out


def complement_split(all_movies: Sequence[str], test_movies: Sequence[str]) -> List[str]:
    """Return movies not present in the held-out test set."""
    test = set(test_movies)
    return [m for m in all_movies if m not in test]


def predefined_minimal_training_sets() -> Dict[str, List[str]]:
    """Return named minimal training subsets used in ablation experiments."""
    return {
        "mov3_only": ["mov3"],
        "mov6_only": ["mov6"],
        "mov3_mov6": ["mov3", "mov6"],
        "mov1_mov4_easy": ["mov1", "mov4"],
        "mov1_mov4_mov3": ["mov1", "mov4", "mov3"],
    }
