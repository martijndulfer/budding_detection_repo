"""CPU budget helpers for phased bud-detection sweeps."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class SweepParallelism:
    """Resolved worker counts for Optuna + cross-movie + per-frame parallelism."""

    optuna_n_jobs: int
    movie_parallel_workers: int
    frame_parallel_workers: int
    total_cpus: int


def _detect_total_cpus() -> int:
    """Infer available CPU budget from SLURM/env hints, then system fallback."""
    for key in ("SLURM_CPUS_PER_TASK", "OMP_NUM_THREADS"):
        raw = os.environ.get(key)
        if raw:
            try:
                return max(1, int(raw))
            except ValueError:
                continue
    return max(1, int(os.cpu_count() or 1))


def resolve_sweep_parallelism(
    *,
    n_movies: int,
    optuna_n_jobs: int | None = None,
    movie_parallel_workers: int | None = None,
    frame_parallel_workers: int | None = None,
    total_cpus: int | None = None,
) -> SweepParallelism:
    """
    Split CPUs across concurrent Optuna trials, movies, and frame workers.

    Defaults favor **parallel movies** (not serial mov1→mov2→mov3) while avoiding
    oversubscription when ``optuna_n_jobs > 1``.
    """
    cpus = max(1, int(total_cpus or _detect_total_cpus()))
    n_jobs = max(1, int(optuna_n_jobs or 1))
    n_movies = max(1, int(n_movies))

    per_trial_cpus = max(1, cpus // n_jobs)

    if movie_parallel_workers is None:
        # Prefer running all movies concurrently when possible.
        movie_parallel_workers = min(n_movies, per_trial_cpus)
    movie_parallel_workers = max(1, min(int(movie_parallel_workers), n_movies))

    if frame_parallel_workers is None:
        frame_parallel_workers = max(1, per_trial_cpus // movie_parallel_workers)
    frame_parallel_workers = max(1, int(frame_parallel_workers))

    return SweepParallelism(
        optuna_n_jobs=n_jobs,
        movie_parallel_workers=movie_parallel_workers,
        frame_parallel_workers=frame_parallel_workers,
        total_cpus=cpus,
    )
