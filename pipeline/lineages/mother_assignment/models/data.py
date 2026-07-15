"""
Candidate-table loading, validation, and post-hoc filtering.

This module operates only on already-generated event-candidate feature tables.
It deliberately does not read segmentation masks or raw images.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .candidate_geometry_filter import (
    DEFAULT_ADULT_AREA_REFERENCE_PX,
    DEFAULT_ADULT_DISK_FRAME_OFFSETS,
    DEFAULT_DAUGHTER_INFERENCE,
    FAIR_ADULT_DISK_PM1,
    CandidateGeometryContext,
    apply_geometry_candidate_filter,
    requires_geometry_filter,
)


REQUIRED_COLUMNS = [
    "movie",
    "event_id",
    "candidate_cell_id",
    "candidate_generation_rank",
    "manual_mother_cell_id",
    "is_manual_mother",
    "event_has_manual",
]

# Manual-review rows with these annotation_status values are excluded from mother-ranker
# training, validation denominators, and candidate-recall statistics.
MOTHER_RANKER_EXCLUDED_ANNOTATION_STATUSES = frozenset(
    {
        "not_budding_event",
        "ambiguous_event",
        "skipped",
        "no_manual_assignment",
        "out_of_scope_mother_ranker",
    }
)

FILTER_PRESETS: Dict[str, Dict[str, Any]] = {
    "none": {},
    "top8": {"max_rank": 8},
    "top4": {"max_rank": 4},
    "top3": {"max_rank": 3},
    "top2": {"max_rank": 2},
    "top4_area_plaus_ge_0.50": {"max_rank": 4, "min_area_plausibility": 0.50},
    "top4_area_plaus_ge_0.75": {"max_rank": 4, "min_area_plausibility": 0.75},
    "top4_age_norm_ge_0.25": {"max_rank": 4, "min_mother_age_norm": 0.25},
    "top4_age_norm_ge_0.50": {"max_rank": 4, "min_mother_age_norm": 0.50},
    "top4_not_too_young_penalty_le_0.50": {
        "max_rank": 4,
        "max_too_young_penalty": 0.50,
    },
    "top4_age_ge_0.25_area_plaus_ge_0.50": {
        "max_rank": 4,
        "min_mother_age_norm": 0.25,
        "min_area_plausibility": 0.50,
    },
    FAIR_ADULT_DISK_PM1: {
        "geometry_filter": FAIR_ADULT_DISK_PM1,
        "drop_force_included_manual": True,
        "daughter_inference": DEFAULT_DAUGHTER_INFERENCE,
    },
}


def load_candidate_table(path: str | Path) -> pd.DataFrame:
    """Load an `interpretable_candidates.csv` table."""
    df = pd.read_csv(path)
    validate_candidate_table(df)
    return df


def validate_candidate_table(df: pd.DataFrame, feature_cols: Sequence[str] | None = None) -> None:
    """Validate the minimal schema required for model training/evaluation."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Candidate table missing required columns: {missing}")

    if feature_cols is not None:
        missing_features = [c for c in feature_cols if c not in df.columns]
        if missing_features:
            raise ValueError(f"Candidate table missing feature columns: {missing_features}")

    labelled = df[df["event_has_manual"] == 1]
    if not labelled.empty:
        per_event_pos = labelled.groupby(["movie", "event_id"])["is_manual_mother"].sum()
        bad = per_event_pos[(per_event_pos != 1)]
        if not bad.empty:
            raise ValueError(
                "Each labelled event must have exactly one manual mother row. "
                f"Found {len(bad)} problematic events."
            )


def labelled_events(df: pd.DataFrame) -> pd.DataFrame:
    """Return only rows from events with manual labels."""
    return df[df["event_has_manual"] == 1].copy()


def _clear_manual_flags_when_mother_absent(df: pd.DataFrame) -> pd.DataFrame:
    """Drop ``event_has_manual`` for events whose manual mother row did not survive filtering."""
    out = df.copy()
    if "event_has_manual" not in out.columns or "is_manual_mother" not in out.columns:
        return out
    manual_events = out.loc[out["event_has_manual"] == 1, ["movie", "event_id", "is_manual_mother"]]
    if manual_events.empty:
        return out
    has_mother = (
        manual_events.groupby(["movie", "event_id"], sort=False)["is_manual_mother"]
        .max()
        .reset_index()
    )
    orphan = has_mother.loc[has_mother["is_manual_mother"] != 1, ["movie", "event_id"]]
    if orphan.empty:
        return out
    orphan_keys = {
        (str(movie), int(event_id)) for movie, event_id in orphan.to_numpy()
    }
    drop_mask = out.apply(
        lambda row: (str(row["movie"]), int(row["event_id"])) in orphan_keys,
        axis=1,
    )
    out.loc[drop_mask, "event_has_manual"] = 0
    return out


def _manual_mother_id_for_event_group(grp: pd.DataFrame) -> int | None:
    """Return the manual mother cell id for one event group when available."""
    if "manual_mother_cell_id" not in grp.columns:
        return None
    vals = pd.to_numeric(grp["manual_mother_cell_id"], errors="coerce").dropna()
    positives = vals[vals > 0]
    if positives.empty:
        return None
    return int(positives.iloc[0])


def _mother_in_candidate_shortlist(grp: pd.DataFrame, mother_id: int | None) -> bool:
    """True when ``mother_id`` appears among shortlisted ``candidate_cell_id`` rows."""
    if mother_id is not None:
        candidate_ids = set(pd.to_numeric(grp["candidate_cell_id"], errors="coerce").dropna().astype(int))
        return int(mother_id) in candidate_ids

    manual_in_candidates = bool(pd.to_numeric(grp["is_manual_mother"], errors="coerce").fillna(0).max())
    if "manual_in_initial_candidates" in grp.columns:
        manual_in_candidates = manual_in_candidates or bool(
            pd.to_numeric(grp["manual_in_initial_candidates"], errors="coerce").fillna(0).max()
        )
    if "manual_in_candidate_set" in grp.columns:
        manual_in_candidates = manual_in_candidates or bool(
            grp["manual_in_candidate_set"].fillna(False).astype(bool).max()
        )
    return manual_in_candidates


def event_level_candidate_table(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse labelled candidate rows to one summary row per (movie, event_id)."""
    labelled = labelled_events(df)
    if labelled.empty:
        return pd.DataFrame(
            columns=[
                "movie",
                "event_id",
                "manual_in_candidates",
                "annotation_status",
            ]
        )

    rows: list[dict[str, Any]] = []
    for (movie, event_id), grp in labelled.groupby(["movie", "event_id"], sort=False):
        mother_id = _manual_mother_id_for_event_group(grp)
        manual_in_candidates = _mother_in_candidate_shortlist(grp, mother_id)

        status: str | None = None
        if "annotation_status" in grp.columns:
            statuses = (
                grp["annotation_status"]
                .dropna()
                .astype(str)
                .str.strip()
            )
            statuses = statuses[
                (statuses != "")
                & (~statuses.str.lower().isin({"nan", "none", "<na>"}))
            ]
            if not statuses.empty:
                status = str(statuses.iloc[0])

        rows.append(
            {
                "movie": str(movie),
                "event_id": int(event_id),
                "manual_in_candidates": bool(manual_in_candidates),
                "annotation_status": status,
            }
        )
    return pd.DataFrame(rows)


def ranker_evaluable_event_mask(events: pd.DataFrame) -> pd.Series:
    """True for labelled events that should count toward ranker metrics."""
    if events.empty:
        return pd.Series(dtype=bool)
    if "annotation_status" not in events.columns:
        return pd.Series(True, index=events.index)
    status = events["annotation_status"]
    excluded = status.notna() & status.astype(str).isin(MOTHER_RANKER_EXCLUDED_ANNOTATION_STATUSES)
    return ~excluded


def restrict_to_ranker_trainable_events(df: pd.DataFrame) -> pd.DataFrame:
    """Drop candidate rows for events marked out-of-scope for the mother ranker."""
    if df.empty or "annotation_status" not in df.columns:
        return df
    events = event_level_candidate_table(df)
    if events.empty:
        return df
    keep_events = events.loc[ranker_evaluable_event_mask(events), ["movie", "event_id"]]
    if keep_events.empty:
        return df.iloc[0:0].copy()
    work = df.copy()
    work["movie"] = work["movie"].astype(str)
    work["event_id"] = pd.to_numeric(work["event_id"], errors="coerce")
    return work.merge(keep_events, on=["movie", "event_id"], how="inner")


def events_with_manual_present(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only ranker-trainable labelled events whose manual mother row survived filtering."""
    labelled = restrict_to_ranker_trainable_events(labelled_events(df))
    keep = (
        labelled.groupby(["movie", "event_id"])["is_manual_mother"]
        .max()
        .reset_index()
    )
    keep = keep[keep["is_manual_mother"] == 1][["movie", "event_id"]]
    return labelled.merge(keep, on=["movie", "event_id"], how="inner")


def all_detected_events(df: pd.DataFrame) -> pd.DataFrame:
    """All ranker-trainable budding events, including those without manual mother labels."""
    return restrict_to_ranker_trainable_events(df.copy())


def event_universe_table(df: pd.DataFrame, *, universe: str) -> pd.DataFrame:
    if universe == "manual_present":
        return events_with_manual_present(df)
    if universe == "all_detected":
        return all_detected_events(df)
    raise ValueError(f"Unknown event universe {universe!r}; expected manual_present or all_detected")


def _apply_filter_kwargs(
    df: pd.DataFrame,
    *,
    max_rank: Optional[int] = None,
    min_mother_age_norm: Optional[float] = None,
    max_too_young_penalty: Optional[float] = None,
    min_area_plausibility: Optional[float] = None,
    min_candidate_area_norm: Optional[float] = None,
    drop_force_included_manual: bool = False,
) -> pd.DataFrame:
    """Apply low-level boolean filter constraints and return surviving candidate rows."""
    out = df.copy()
    mask = pd.Series(True, index=out.index)

    if max_rank is not None:
        mask &= out["candidate_generation_rank"] <= int(max_rank)

    if min_mother_age_norm is not None and "mother_age_norm" in out.columns:
        mask &= out["mother_age_norm"] >= float(min_mother_age_norm)

    if max_too_young_penalty is not None and "candidate_too_young_penalty" in out.columns:
        mask &= out["candidate_too_young_penalty"] <= float(max_too_young_penalty)

    if min_area_plausibility is not None and "candidate_area_plausibility" in out.columns:
        mask &= out["candidate_area_plausibility"] >= float(min_area_plausibility)

    if min_candidate_area_norm is not None and "candidate_area_birth_norm" in out.columns:
        mask &= out["candidate_area_birth_norm"] >= float(min_candidate_area_norm)

    if drop_force_included_manual and "candidate_was_force_included_manual" in out.columns:
        mask &= out["candidate_was_force_included_manual"] == 0

    return out[mask].copy()


def apply_candidate_filter(
    df: pd.DataFrame,
    filter_name: str = "none",
    *,
    rescue_manual: bool = False,
    geometry_context: CandidateGeometryContext | None = None,
    **override_kwargs: Any,
) -> pd.DataFrame:
    """Apply a named post-hoc candidate filter.

    Parameters
    ----------
    df:
        Candidate feature table.
    filter_name:
        One of `FILTER_PRESETS`, or "custom" with keyword overrides.
    rescue_manual:
        If true, re-add a manual mother row if the filter removed it. Use only
        for feature-discriminability tests, not strict end-to-end evaluation.
    geometry_context:
        Required for geometry-based filters such as ``fair_adult_disk_pm1``.
    override_kwargs:
        Extra filter keyword arguments. These override preset values.
        May include ``cell_regions``, ``bud_regions``, ``cell_regions_csv``,
        ``bud_regions_csv``, ``crop_run_root``, and ``crop_detail`` to build
        geometry context automatically.
    """
    validate_candidate_table(df)

    if filter_name == "custom":
        spec: Dict[str, Any] = {}
    elif filter_name in FILTER_PRESETS:
        spec = dict(FILTER_PRESETS[filter_name])
    else:
        raise KeyError(f"Unknown filter {filter_name!r}. Available: {sorted(FILTER_PRESETS)}")

    spec.update(override_kwargs)

    if requires_geometry_filter(filter_name):
        ctx = geometry_context
        if ctx is None:
            from .candidate_geometry_filter import geometry_filter_kwargs_from_paths

            cell_regions_csv = spec.pop("cell_regions_csv", None)
            if cell_regions_csv is None and "cell_regions" in spec:
                cell_regions_df = spec.pop("cell_regions")
                bud_regions_df = spec.pop("bud_regions", None)
                from .candidate_geometry_filter import build_candidate_geometry_context

                ctx = build_candidate_geometry_context(
                    cell_regions=cell_regions_df,
                    bud_regions=bud_regions_df,
                )
            elif cell_regions_csv is not None:
                built = geometry_filter_kwargs_from_paths(
                    df,
                    cell_regions_csv=cell_regions_csv,
                    bud_regions_csv=spec.pop("bud_regions_csv", None),
                    crop_run_root=spec.pop("crop_run_root", None),
                    crop_detail=spec.pop("crop_detail", None),
                    daughter_inference=str(
                        spec.pop("daughter_inference", DEFAULT_DAUGHTER_INFERENCE)
                    ),
                    area_reference_px=float(
                        spec.pop("area_reference_px", DEFAULT_ADULT_AREA_REFERENCE_PX)
                    ),
                    frame_offsets=tuple(
                        spec.pop("frame_offsets", DEFAULT_ADULT_DISK_FRAME_OFFSETS)
                    ),
                )
                ctx = built["geometry_context"]
            else:
                raise ValueError(
                    f"Filter {filter_name!r} requires geometry_context or cell_regions(_csv)."
                )
        filtered = apply_geometry_candidate_filter(df, filter_name, ctx)
        if rescue_manual:
            manual_rows = df[(df["event_has_manual"] == 1) & (df["is_manual_mother"] == 1)]
            present = set(map(tuple, filtered[["movie", "event_id", "candidate_cell_id"]].to_numpy()))
            rescue = []
            for _, row in manual_rows.iterrows():
                key = (row["movie"], row["event_id"], row["candidate_cell_id"])
                if key not in present:
                    rescue.append(row)
            if rescue:
                filtered = pd.concat([filtered, pd.DataFrame(rescue)], ignore_index=True)
        filtered = _clear_manual_flags_when_mother_absent(filtered)
        return filtered.copy()

    filtered = _apply_filter_kwargs(df, **spec)

    if rescue_manual:
        manual_rows = df[(df["event_has_manual"] == 1) & (df["is_manual_mother"] == 1)]
        present = set(map(tuple, filtered[["movie", "event_id", "candidate_cell_id"]].to_numpy()))
        rescue = []
        for _, row in manual_rows.iterrows():
            key = (row["movie"], row["event_id"], row["candidate_cell_id"])
            if key not in present:
                rescue.append(row)
        if rescue:
            filtered = pd.concat([filtered, pd.DataFrame(rescue)], ignore_index=True)

    filtered = _clear_manual_flags_when_mother_absent(filtered.copy())
    filtered["candidate_filter"] = filter_name
    return filtered


def build_event_mother_truth(df: pd.DataFrame) -> pd.DataFrame:
    """One row per labelled event with manual mother id and annotation status."""
    labelled = labelled_events(df)
    if labelled.empty:
        return pd.DataFrame(
            columns=["movie", "event_id", "manual_mother_cell_id", "annotation_status"]
        )

    rows: list[dict[str, Any]] = []
    for (movie, event_id), grp in labelled.groupby(["movie", "event_id"], sort=False):
        mother_id = _manual_mother_id_for_event_group(grp)
        if mother_id is None:
            continue

        status: str | None = None
        if "annotation_status" in grp.columns:
            statuses = (
                grp["annotation_status"]
                .dropna()
                .astype(str)
                .str.strip()
            )
            statuses = statuses[
                (statuses != "")
                & (~statuses.str.lower().isin({"nan", "none", "<na>"}))
            ]
            if not statuses.empty:
                status = str(statuses.iloc[0])

        rows.append(
            {
                "movie": str(movie),
                "event_id": int(event_id),
                "manual_mother_cell_id": int(mother_id),
                "annotation_status": status,
            }
        )
    return pd.DataFrame(rows)


def _shortlist_membership_by_event(
    candidates: pd.DataFrame,
    event_truth: pd.DataFrame,
) -> pd.Series:
    """True where the manual mother cell id appears in the candidate shortlist."""
    if event_truth.empty or candidates.empty:
        return pd.Series(dtype=bool)

    cand_keys = candidates[["movie", "event_id", "candidate_cell_id"]].copy()
    cand_keys["movie"] = cand_keys["movie"].astype(str)
    cand_keys["event_id"] = pd.to_numeric(cand_keys["event_id"], errors="coerce")
    cand_keys["candidate_cell_id"] = pd.to_numeric(cand_keys["candidate_cell_id"], errors="coerce")

    truth = event_truth.copy()
    truth["movie"] = truth["movie"].astype(str)
    truth["event_id"] = pd.to_numeric(truth["event_id"], errors="coerce")
    truth["manual_mother_cell_id"] = pd.to_numeric(
        truth["manual_mother_cell_id"], errors="coerce"
    )

    merged = truth.merge(
        cand_keys,
        left_on=["movie", "event_id", "manual_mother_cell_id"],
        right_on=["movie", "event_id", "candidate_cell_id"],
        how="left",
        indicator=True,
    )
    return merged["_merge"] == "both"


def geometric_shortlist_recall_stats(
    candidates: pd.DataFrame,
    event_truth: pd.DataFrame,
) -> Dict[str, float]:
    """Fraction of ranker-evaluable events whose manual mother is in the shortlist."""
    if event_truth.empty:
        return {
            "n_ranker_evaluable_events": 0.0,
            "n_events_manual_mother_in_shortlist": 0.0,
            "candidate_recall_ranker_evaluable": np.nan,
        }

    eval_mask = ranker_evaluable_event_mask(event_truth)
    truth = event_truth.loc[eval_mask].copy()
    if truth.empty:
        return {
            "n_ranker_evaluable_events": 0.0,
            "n_events_manual_mother_in_shortlist": 0.0,
            "candidate_recall_ranker_evaluable": np.nan,
        }

    in_shortlist = _shortlist_membership_by_event(candidates, truth)
    n_den = int(len(truth))
    n_num = int(in_shortlist.sum())
    return {
        "n_ranker_evaluable_events": float(n_den),
        "n_events_manual_mother_in_shortlist": float(n_num),
        "candidate_recall_ranker_evaluable": n_num / n_den if n_den else np.nan,
    }


def anchor_match_recall_stats(
    *,
    n_mother_labels_accepted: int,
    n_mother_missing_from_candidates: int,
    n_bud_matches: int = 0,
    n_unmatched_anchors: int = 0,
    n_anchor_mother_in_shortlist: int | None = None,
    match_rows: pd.DataFrame | None = None,
) -> Dict[str, float]:
    """Anchor-level recall among in-scope annotations whose bud matched a pipeline event.

    ``candidate_recall_anchor_shortlist`` counts anchors where the ROI-derived mother
    cell appears in the initial shortlist (``manual_in_candidates`` in anchor match rows).

    ``candidate_recall_anchor_matched`` counts anchors where a mother label was
    successfully assigned: accepted / (accepted + mother_missing).
    """
    evaluable = int(n_mother_labels_accepted) + int(n_mother_missing_from_candidates)
    n_shortlist: int | None = n_anchor_mother_in_shortlist
    if n_shortlist is None and match_rows is not None and not match_rows.empty and "manual_in_candidates" in match_rows.columns:
        n_shortlist = int(match_rows["manual_in_candidates"].fillna(False).astype(bool).sum())

    return {
        "n_anchor_bud_matched_evaluable": float(evaluable),
        "n_anchor_mother_labels_accepted": float(n_mother_labels_accepted),
        "n_anchor_mother_missing_from_candidates": float(n_mother_missing_from_candidates),
        "n_anchor_bud_matches": float(n_bud_matches) if n_bud_matches else float(evaluable),
        "n_anchor_unmatched_buds": float(n_unmatched_anchors),
        "n_anchor_mother_in_shortlist": float(n_shortlist) if n_shortlist is not None else np.nan,
        "candidate_recall_anchor_matched": (
            float(n_mother_labels_accepted) / evaluable if evaluable else np.nan
        ),
        "candidate_recall_anchor_shortlist": (
            float(n_shortlist) / evaluable if evaluable and n_shortlist is not None else np.nan
        ),
    }


def aggregate_anchor_recall_counts(
    movie_summaries: Mapping[str, Mapping[str, Any]],
) -> Dict[str, int]:
    """Sum anchor-labelling counters across per-movie summaries."""
    totals = {
        "n_mother_labels_accepted": 0,
        "n_mother_missing_from_candidates": 0,
        "n_bud_matches": 0,
        "n_unmatched_anchors": 0,
        "n_anchor_mother_in_shortlist": 0,
    }
    for summary in movie_summaries.values():
        for key in totals:
            if key == "n_anchor_mother_in_shortlist":
                recall = summary.get("candidate_recall") or {}
                totals[key] += int(recall.get("n_anchor_mother_in_shortlist", 0))
            else:
                totals[key] += int(summary.get(key, 0))
    return totals


def candidate_recall_from_batch_summary(batch_summary: Mapping[str, Any]) -> Dict[str, float]:
    """Aggregate anchor candidate-recall metrics from a centroid batch summary."""
    movies = batch_summary.get("movies") or {}
    counts = aggregate_anchor_recall_counts(movies)
    return anchor_match_recall_stats(
        n_mother_labels_accepted=counts["n_mother_labels_accepted"],
        n_mother_missing_from_candidates=counts["n_mother_missing_from_candidates"],
        n_bud_matches=counts["n_bud_matches"],
        n_unmatched_anchors=counts["n_unmatched_anchors"],
        n_anchor_mother_in_shortlist=counts["n_anchor_mother_in_shortlist"],
    )


def candidate_recall_from_centroid_match_details(details: pd.DataFrame) -> Dict[str, float]:
    """Compute anchor candidate-recall metrics from Step-8 centroid derivation details."""
    if details.empty:
        return {}

    work = details.copy()
    if "pipeline_event_id" in work.columns:
        work = work.loc[pd.to_numeric(work["pipeline_event_id"], errors="coerce").notna()].copy()
    if work.empty:
        return {}

    if "annotation_status" in work.columns:
        excluded = work["annotation_status"].astype(str).isin(MOTHER_RANKER_EXCLUDED_ANNOTATION_STATUSES)
        work = work.loc[~excluded].copy()
    if work.empty:
        return {}

    status = work["annotation_status"].astype(str) if "annotation_status" in work.columns else pd.Series(dtype=str)
    n_accepted = int((status == "mother_anchored").sum())
    n_missing = int((status == "mother_cell_derivation_failed").sum())
    match_subset = work.loc[status.isin({"mother_anchored", "mother_cell_derivation_failed"})].copy()
    return anchor_match_recall_stats(
        n_mother_labels_accepted=n_accepted,
        n_mother_missing_from_candidates=n_missing,
        n_bud_matches=int(len(work)),
        match_rows=match_subset if not match_subset.empty else None,
    )


def candidate_recall_stats(
    original: pd.DataFrame,
    filtered: pd.DataFrame,
    *,
    unlabelled: pd.DataFrame | None = None,
    anchor_counts: Mapping[str, int] | None = None,
    match_rows: pd.DataFrame | None = None,
) -> Dict[str, float]:
    """Compute candidate-recall metrics for training tables and anchor labelling.

    Geometric shortlist recall checks whether each ranker-evaluable event's
    ``manual_mother_cell_id`` appears among ``candidate_cell_id`` rows. This
    avoids the circular definition where only successfully labelled events
    appear in the denominator.

    When anchor labelling counters are supplied, also reports
    ``candidate_recall_anchor_shortlist`` and ``candidate_recall_anchor_matched``
    among bud-matched in-scope anchors (accepted + mother_missing).

    ``candidate_recall`` is the anchor shortlist recall when anchor data is
    available; otherwise it is geometric recall on ``filtered``.
    """
    event_truth = build_event_mother_truth(original)
    initial_candidates = unlabelled if unlabelled is not None else original
    geom_initial = geometric_shortlist_recall_stats(initial_candidates, event_truth)
    geom_filtered = geometric_shortlist_recall_stats(filtered, event_truth)

    anchor_stats: Dict[str, float] = {}
    if anchor_counts is not None:
        anchor_stats = anchor_match_recall_stats(
            match_rows=match_rows,
            n_mother_labels_accepted=int(anchor_counts.get("n_mother_labels_accepted", 0)),
            n_mother_missing_from_candidates=int(
                anchor_counts.get("n_mother_missing_from_candidates", 0)
            ),
            n_bud_matches=int(anchor_counts.get("n_bud_matches", 0)),
            n_unmatched_anchors=int(anchor_counts.get("n_unmatched_anchors", 0)),
            n_anchor_mother_in_shortlist=(
                int(anchor_counts["n_anchor_mother_in_shortlist"])
                if anchor_counts.get("n_anchor_mother_in_shortlist") is not None
                else None
            ),
        )
    elif match_rows is not None and not match_rows.empty:
        n_accepted = (
            int(match_rows["accepted"].fillna(False).astype(bool).sum())
            if "accepted" in match_rows.columns
            else 0
        )
        n_missing = int(len(match_rows) - n_accepted)
        anchor_stats = anchor_match_recall_stats(
            match_rows=match_rows,
            n_mother_labels_accepted=n_accepted,
            n_mother_missing_from_candidates=n_missing,
            n_bud_matches=int(len(match_rows)),
        )

    filt_labelled = restrict_to_ranker_trainable_events(filtered)
    filt_labelled = filt_labelled[filt_labelled["event_has_manual"] == 1]
    kept_events = int(filt_labelled.groupby(["movie", "event_id"]).ngroups)
    mean_candidates = (
        float(filt_labelled.groupby(["movie", "event_id"]).size().mean())
        if kept_events
        else np.nan
    )

    denominator = int(geom_filtered["n_ranker_evaluable_events"])
    numerator = int(geom_filtered["n_events_manual_mother_in_shortlist"])
    anchor_shortlist = anchor_stats.get("candidate_recall_anchor_shortlist", np.nan)
    primary_recall = (
        anchor_shortlist
        if anchor_stats and np.isfinite(anchor_shortlist)
        else geom_filtered["candidate_recall_ranker_evaluable"]
    )

    out: Dict[str, float] = {
        "total_labelled_events": float(denominator),
        "n_ranker_evaluable_events": geom_filtered["n_ranker_evaluable_events"],
        "events_with_any_candidate_after_filter": float(kept_events),
        "events_with_manual_mother_after_filter": float(numerator),
        "candidate_recall": primary_recall,
        "candidate_recall_ranker_evaluable": geom_filtered["candidate_recall_ranker_evaluable"],
        "candidate_recall_ranker_evaluable_initial": geom_initial["candidate_recall_ranker_evaluable"],
        "candidate_recall_filter_survival": geom_filtered["candidate_recall_ranker_evaluable"],
        "n_events_manual_mother_in_shortlist": geom_filtered["n_events_manual_mother_in_shortlist"],
        "n_events_manual_mother_in_shortlist_initial": geom_initial["n_events_manual_mother_in_shortlist"],
        "event_retention": kept_events / denominator if denominator else np.nan,
        "mean_candidates_per_labelled_event_after_filter": mean_candidates,
        "n_candidate_rows_after_filter": float(len(filtered)),
    }
    out.update(anchor_stats)
    return out


def clean_feature_matrix(df: pd.DataFrame, feature_cols: Sequence[str]) -> pd.DataFrame:
    """Return numeric feature matrix with NaN/inf replaced by zeros."""
    return df[list(feature_cols)].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
