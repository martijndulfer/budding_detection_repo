"""Output-table builders for production mother-assignment artifacts."""

from __future__ import annotations

import pandas as pd


def build_bud_parent_assignments(parent_df: pd.DataFrame, local_scored_df: pd.DataFrame) -> pd.DataFrame:
    """Merge winning mother predictions into parent-event rows and normalize output columns."""
    out = parent_df.copy()

    drop_if_present = [
        "parent_cell_id",
        "mother_id",
        "daughter_id",
        "n_daughter_candidates",
        "n_mother_candidates",
    ]
    out = out.drop(columns=[c for c in drop_if_present if c in out.columns], errors="ignore")

    if local_scored_df.empty:
        out["parent_cell_id"] = pd.NA
        out["n_mother_candidates"] = 0
    else:
        winners = local_scored_df[local_scored_df["local_is_winner"]].copy()
        winners = winners.rename(columns={"candidate_cell_id": "parent_cell_id"})

        overlap_cols = (set(out.columns) & set(winners.columns)) - {"event_id", "parent_cell_id"}
        if overlap_cols:
            winners = winners.drop(columns=sorted(overlap_cols), errors="ignore")

        keep_cols = [c for c in winners.columns if c != "movie" and c in winners.columns]
        out = out.merge(winners[keep_cols], on="event_id", how="left")

        candidate_counts = (
            local_scored_df.groupby("event_id", as_index=False)["candidate_cell_id"]
            .nunique()
            .rename(columns={"candidate_cell_id": "n_mother_candidates"})
        )
        out = out.merge(candidate_counts, on="event_id", how="left")
        out["n_mother_candidates"] = (
            pd.to_numeric(out["n_mother_candidates"], errors="coerce").fillna(0).astype(int)
        )

    out["mother_id"] = out.get("parent_cell_id", pd.Series(index=out.index, dtype="float64"))
    out["daughter_id"] = out.get("daughter_cell_id", pd.Series(index=out.index, dtype="float64"))

    daughter_candidates = out.get("daughter_n_candidates_final", None)
    if daughter_candidates is None:
        daughter_candidates = out.get("daughter_n_candidates_initial", None)
    if daughter_candidates is None:
        out["n_daughter_candidates"] = 0
    else:
        out["n_daughter_candidates"] = (
            pd.to_numeric(daughter_candidates, errors="coerce").fillna(0).astype(int)
        )

    return out


def build_mother_candidate_cues_long(local_scored_df: pd.DataFrame) -> pd.DataFrame:
    """Convert wide scored-candidate table into long ``metric/value`` cue rows."""
    if local_scored_df.empty:
        return pd.DataFrame(columns=["event_id", "candidate_cell_id", "metric", "value"])

    id_cols = ["event_id", "t_birth", "daughter_cell_id", "candidate_cell_id"]
    metric_cols = [c for c in local_scored_df.columns if c not in id_cols]

    return local_scored_df.melt(
        id_vars=[c for c in id_cols if c in local_scored_df.columns],
        value_vars=metric_cols,
        var_name="metric",
        value_name="value",
    )
