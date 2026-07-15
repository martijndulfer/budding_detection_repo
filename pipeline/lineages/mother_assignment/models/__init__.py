"""
Trainable model infrastructure for interpretable yeast mother assignment.

This package is intentionally isolated from feature generation. It consumes
candidate-feature tables such as `interpretable_candidates.csv` and never reads
masks, NPZ files, TIFF movies, or segmentation outputs directly.
"""

from .feature_sets import FEATURE_SETS, get_feature_set, available_feature_sets, DEFAULT_PIPELINE_FEATURE_SET
from .data import (
    load_candidate_table,
    validate_candidate_table,
    labelled_events,
    apply_candidate_filter,
    candidate_recall_stats,
)
from .rankers import (
    CandidateLogisticClassifier,
    CandidateLinearSVM,
    PairwiseLogisticRanker,
    build_ranker,
)
from .evaluate import (
    score_and_rank,
    summarize_ranked_predictions,
    evaluate_lomo,
    margin_calibration_table,
)

__all__ = [
    "FEATURE_SETS",
    "get_feature_set",
    "available_feature_sets",
    "DEFAULT_PIPELINE_FEATURE_SET",
    "load_candidate_table",
    "validate_candidate_table",
    "labelled_events",
    "apply_candidate_filter",
    "candidate_recall_stats",
    "CandidateLogisticClassifier",
    "CandidateLinearSVM",
    "PairwiseLogisticRanker",
    "build_ranker",
    "score_and_rank",
    "summarize_ranked_predictions",
    "evaluate_lomo",
    "margin_calibration_table",
]
