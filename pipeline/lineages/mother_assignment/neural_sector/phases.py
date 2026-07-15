"""Temporal phase labels derived from TAP bud birth frame."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .config import SectorExperimentConfig

PHASE_PRE = 0
PHASE_BIRTH = 1
PHASE_POST = 2
PHASE_NAMES = ("pre", "birth", "post")


def tau_for_frame(frame: int, t_birth: int) -> int:
    return int(frame) - int(t_birth)


def phase_label_for_tau(tau: int, cfg: SectorExperimentConfig) -> int:
    if tau <= int(cfg.sector_get("phase_pre_tau_max", -2)):
        return PHASE_PRE
    if tau >= int(cfg.sector_get("phase_post_tau_min", 2)):
        return PHASE_POST
    if int(cfg.sector_get("phase_birth_tau_min", -1)) <= tau <= int(cfg.sector_get("phase_birth_tau_max", 1)):
        return PHASE_BIRTH
    if tau < 0:
        return PHASE_PRE
    return PHASE_POST


def phase_labels_for_frames(
    frames: Sequence[int],
    t_birth: int,
    cfg: SectorExperimentConfig,
) -> np.ndarray:
    return np.asarray(
        [phase_label_for_tau(tau_for_frame(f, t_birth), cfg) for f in frames],
        dtype=np.int64,
    )


def circular_shift_labels(labels: np.ndarray, shift: int) -> np.ndarray:
    """Corrupt phase labels by circular shift (negative control)."""
    shift = int(shift) % len(labels)
    if shift == 0:
        shift = 1
    return np.roll(labels, shift)
