"""Tests for thesis LOMO holdout inference helpers."""

from __future__ import annotations

import pandas as pd

from mother_assignment.thesis_results.inference import (
    bundle_matches_holdout_k,
    micro_pooled_accuracy,
)


def test_bundle_matches_holdout_k():
    assert bundle_matches_holdout_k("holdout_1__mov1", 1)
    assert not bundle_matches_holdout_k("holdout_2__mov1+mov2", 1)
    assert bundle_matches_holdout_k("holdout_2__mov1+mov2", 2)


def test_micro_pooled_accuracy():
    rows = []
    for movie, event_id, correct in [("mov1", 1, 1), ("mov1", 2, 0), ("mov2", 3, 1)]:
        for rank, is_mother in [(1, correct), (2, 0)]:
            rows.append(
                {
                    "movie": movie,
                    "event_id": event_id,
                    "pred_rank": rank,
                    "event_has_manual": 1,
                    "is_manual_mother": is_mother,
                    "candidate_cell_id": rank,
                }
            )
    pred = pd.DataFrame(rows)
    acc, n = micro_pooled_accuracy(pred)
    assert n == 3
    assert abs(acc - 2 / 3) < 1e-9
