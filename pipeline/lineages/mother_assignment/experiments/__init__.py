"""Validation and robustness experiments for mother assignment.

This package is intentionally model-side / experiment-side. It should not contain
feature extraction logic. Feature generation remains in mother_assignment.features;
model fitting/inference remains in mother_assignment.models. This package
orchestrates reproducible experiment matrices, statistics, and summaries.
"""

__all__ = [
    "config",
    "metrics",
    "stats",
    "splits",
    "runner",
]
