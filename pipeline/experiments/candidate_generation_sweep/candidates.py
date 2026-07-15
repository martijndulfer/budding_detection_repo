"""Nearest budding-site candidate generation for recall sweeps."""

from __future__ import annotations

from pipeline.lineages.mother_assignment.features.candidate_generation import (
    MovieCandidateContext,
    build_movie_candidate_context,
    nearest_bud_site_candidates_for_event,
    tap_bud_site_yx,
)
from pipeline.lineages.mother_assignment.features.interpretable_v2 import (
    MovieData,
    clean_manual_annotations,
    event_bud_instances,
)

__all__ = [
    "MovieCandidateContext",
    "build_movie_candidate_context",
    "build_nearest_candidate_recall_table",
    "nearest_bud_site_candidates_for_event",
    "tap_bud_site_yx",
]


def build_nearest_candidate_recall_table(
    ctx: MovieCandidateContext,
    cfg: dict,
):
    """Build a lightweight candidate table for strict initial-recall measurement."""
    import numpy as np
    import pandas as pd

    data = ctx.data
    manual = clean_manual_annotations(data.manual, cfg)
    manual_by_event = dict(zip(manual["event_id"], manual["manual_mother_cell_id"]))

    event_ids = sorted(int(e) for e in data.bud_regions["event_id"].dropna().unique())
    rows = []

    for event_id in event_ids:
        candidates = nearest_bud_site_candidates_for_event(ctx, event_id, cfg)
        initial_candidates = {int(c) for c in candidates}
        manual_mother = manual_by_event.get(int(event_id))
        manual_in_initial = manual_mother is not None and int(manual_mother) in initial_candidates

        bud_insts = event_bud_instances(data, int(event_id))
        t_birth = min((inst.frame for inst in bud_insts), default=-1)

        if not candidates:
            if manual_mother is not None:
                rows.append(
                    {
                        "movie": data.movie,
                        "event_id": int(event_id),
                        "t_birth": int(t_birth),
                        "candidate_cell_id": np.nan,
                        "manual_mother_cell_id": int(manual_mother),
                        "event_has_manual": 1,
                        "is_manual_mother": 0,
                        "manual_in_initial_candidates": int(bool(manual_in_initial)),
                    }
                )
            continue

        for rank, cell_id in enumerate(candidates, start=1):
            rows.append(
                {
                    "movie": data.movie,
                    "event_id": int(event_id),
                    "t_birth": int(t_birth),
                    "candidate_cell_id": int(cell_id),
                    "candidate_generation_rank": int(rank),
                    "manual_mother_cell_id": int(manual_mother) if manual_mother is not None else np.nan,
                    "event_has_manual": int(manual_mother is not None),
                    "is_manual_mother": int(
                        manual_mother is not None and int(cell_id) == int(manual_mother)
                    ),
                    "manual_in_initial_candidates": int(bool(manual_in_initial)),
                }
            )

    return pd.DataFrame(rows)
