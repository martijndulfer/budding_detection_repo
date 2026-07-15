"""Interpretable mother-assignment package used by Step 6 and thesis experiments."""

from .exports import build_bud_parent_assignments, build_mother_candidate_cues_long
from .types import MotherAssignmentInputs

__all__ = [
    "MotherAssignmentInputs",
    "MotherAssignmentConfig",
    "run_mother_assignment",
    "build_bud_parent_assignments",
    "build_mother_candidate_cues_long",
]


def __getattr__(name: str):
    """Lazily expose production symbols to avoid importing heavy dependencies at import time."""
    if name == "MotherAssignmentConfig":
        from .production import MotherAssignmentConfig

        return MotherAssignmentConfig
    if name == "run_mother_assignment":
        from .production import run_mother_assignment

        return run_mother_assignment
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
