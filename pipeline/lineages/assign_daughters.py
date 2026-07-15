"""Assign a **daughter** ``cell_id`` to each budding ``event_id`` (daughter-first lineage).

Uses bud and cell region CSVs plus NPZ mask crops from upstream steps. For each
event, the pipeline searches for newborn cells near the bud that overlap the bud
track in subsequent frames, ranks candidates by overlap/boundary geometry, then
either picks the best per event independently or enforces **global exclusivity**
(no cell may be daughter to two events).

Steps
-----
1. Validate columns and attach ``mask_key`` for NPZ lookup.
2. :func:`build_daughter_stage_context` — bud/cell lookups, per-frame object cache.
3. :func:`score_daughter_candidates_for_event` — candidates + temporal overlap features.
4. :func:`resolve_daughter_assignments_independently` or
   :func:`resolve_daughter_assignments_exclusive`.

See :mod:`pipeline.lineages.daughters` for geometry scoring and
:class:`~pipeline.lineages.daughters.DaughterParams` for tunables (mirrored in YAML
``lineage`` section).

Public API: :func:`assign_daughters`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import (
    BudObjectCache,
    build_indices,
    load_masks_by_detection,
    normalize_detection_key,
    precompute_frame_cache,
    safe_int,
)
from .daughters import (
    DaughterParams,
    add_daughter_score_columns,
    choose_best_daughter_candidate,
    classify_daughter_candidates,
    compute_daughter_features_over_time,
    daughter_confidence_from_pick,
    generate_daughter_candidates,
    write_daughter_pick,
)


# ---------------------------------------------------------------------
# Stable output schema
# ---------------------------------------------------------------------


DAUGHTER_OUTPUT_COLUMNS: tuple[str, ...] = (
    "daughter_cell_id",
    "daughter_status",
    "daughter_confidence",
    "daughter_score",
    "daughter_first_frame",
    "daughter_birth_frame_offset",
    "daughter_mean_overlap",
    "daughter_max_overlap",
    "daughter_mean_iou",
    "daughter_mean_boundary_dist",
    "daughter_mean_centroid_dist",
    "daughter_n_candidates_initial",
    "daughter_n_candidates_final",
    "daughter_chosen_rank",
)


# ---------------------------------------------------------------------
# Input loading / preparation
# ---------------------------------------------------------------------


def load_lineage_region_tables(
    bud_regions_csv: str | Path,
    cell_regions_csv: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load budding and cell CSVs produced by upstream annotation / segmentation steps."""
    bud_df = pd.read_csv(bud_regions_csv).copy()
    cell_df = pd.read_csv(cell_regions_csv).copy()
    return bud_df, cell_df


def validate_daughter_stage_inputs(
    bud_df: pd.DataFrame,
    cell_df: pd.DataFrame,
) -> None:
    """Raise ``ValueError`` if either table lacks geometry / identity columns."""
    required_bud_cols = {"detection_id", "frame", "label", "event_id", "y0", "y1", "x0", "x1"}
    required_cell_cols = {"detection_id", "frame", "label", "cell_id", "y0", "y1", "x0", "x1"}

    missing_bud = required_bud_cols - set(bud_df.columns)
    missing_cell = required_cell_cols - set(cell_df.columns)

    if missing_bud:
        raise ValueError(f"Bud regions file missing columns: {missing_bud}")
    if missing_cell:
        raise ValueError(f"Cell regions file missing columns: {missing_cell}")


def attach_mask_keys(
    bud_df: pd.DataFrame,
    cell_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ensure ``mask_key`` aligns NPZ dict keys with ``detection_id`` strings."""
    bud_df = bud_df.copy()
    cell_df = cell_df.copy()
    bud_df["mask_key"] = bud_df["detection_id"].map(normalize_detection_key)
    cell_df["mask_key"] = cell_df["detection_id"].map(normalize_detection_key)
    return bud_df, cell_df


def load_lineage_masks(
    bud_masks_npz: str | Path,
    cell_masks_npz: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load compressed NPZ dictionaries of cropped binary masks."""
    bud_masks_raw = load_masks_by_detection(bud_masks_npz)
    cell_masks_raw = load_masks_by_detection(cell_masks_npz)
    return bud_masks_raw, cell_masks_raw


def build_daughter_stage_context(
    bud_df: pd.DataFrame,
    cell_df: pd.DataFrame,
    bud_masks_raw: dict[str, Any],
    cell_masks_raw: dict[str, Any],
) -> dict[str, Any]:
    """Package ``bud_lookup``, ``cell_lookup``, per-frame object caches for scoring."""
    indices = build_indices(bud_df, cell_df)

    frame_cache = precompute_frame_cache(indices["cells_by_frame"], cell_masks_raw)
    bud_cache = BudObjectCache(bud_masks_raw)

    return {
        "bud_lookup": indices["bud_lookup"],
        "cell_lookup": indices["cell_lookup"],
        "buds_by_event": indices["buds_by_event"],
        "cells_by_frame": indices["cells_by_frame"],
        "cell_first_frame": indices["cell_first_frame"],
        "frame_cache": frame_cache,
        "bud_cache": bud_cache,
    }


# ---------------------------------------------------------------------
# Output dataframe setup
# ---------------------------------------------------------------------


def initialize_daughter_output_table(parent_df: pd.DataFrame) -> pd.DataFrame:
    """Clone ``parent_df`` and NaN-fill columns listed in ``DAUGHTER_OUTPUT_COLUMNS``."""
    out_df = parent_df.copy()

    out_df["daughter_cell_id"] = np.nan
    out_df["daughter_status"] = "not_evaluated"
    out_df["daughter_confidence"] = 0.0
    out_df["daughter_score"] = np.nan
    out_df["daughter_first_frame"] = np.nan
    out_df["daughter_birth_frame_offset"] = np.nan
    out_df["daughter_mean_overlap"] = np.nan
    out_df["daughter_max_overlap"] = np.nan
    out_df["daughter_mean_iou"] = np.nan
    out_df["daughter_mean_boundary_dist"] = np.nan
    out_df["daughter_mean_centroid_dist"] = np.nan
    out_df["daughter_n_candidates_initial"] = 0
    out_df["daughter_n_candidates_final"] = 0
    out_df["daughter_chosen_rank"] = np.nan

    return out_df


# ---------------------------------------------------------------------
# Per-event evaluation
# ---------------------------------------------------------------------


def score_daughter_candidates_for_event(
    *,
    event_id: int,
    parent_cell_id: int | None,
    buds_by_event: dict[int, list[dict[str, Any]]],
    bud_lookup: dict[tuple[int, int], Any],
    cell_lookup: dict[tuple[int, int], Any],
    bud_cache: BudObjectCache,
    frame_cache: dict[int, Any],
    cell_first_frame: dict[int, int],
    params: DaughterParams,
) -> tuple[str, pd.DataFrame | None, dict[str, Any]]:
    """Run candidate generation, temporal overlap features, ranking for one event.

    Returns
    -------
    status : str
        One of: ``missing_bud_track``, ``missing_bud_mask``, ``no_candidate_daughters``,
        ``no_daughter_features``, ``no_plausible_daughter`` (failed gates), or ``ok``.
    ranked : pandas.DataFrame or None
        Candidates with scores, sorted by ``score`` descending; ``None`` if status≠``ok``.
    diagnostics : dict
        ``n_initial`` (spatial candidates) and ``n_final`` (after overlap gates / scoring).
    """
    bud_track = buds_by_event.get(int(event_id), [])
    if not bud_track:
        return "missing_bud_track", None, {"n_initial": 0, "n_final": 0}

    birth_row = bud_track[0]
    t_birth = int(birth_row["frame"])

    bud_birth_obj = bud_cache.from_row(birth_row)
    if bud_birth_obj is None:
        return "missing_bud_mask", None, {"n_initial": 0, "n_final": 0}

    candidates = generate_daughter_candidates(
        bud_obj=bud_birth_obj,
        t_birth=t_birth,
        parent_cell_id=parent_cell_id,
        frame_cache=frame_cache,
        cell_first_frame=cell_first_frame,
        max_frame_offset=params.daughter_max_frame_offset,
        max_bbox_dist=params.daughter_max_bbox_dist,
        k_nearest=params.daughter_k_nearest,
        max_centroid_dist=params.daughter_max_centroid_dist,
        max_final_candidates=params.daughter_max_final_candidates,
    )

    if not candidates:
        return "no_candidate_daughters", None, {"n_initial": 0, "n_final": 0}

    feature_rows: list[dict[str, Any]] = []
    for cand in candidates:
        feats = compute_daughter_features_over_time(
            event_id=int(event_id),
            candidate=cand,
            bud_lookup=bud_lookup,
            cell_lookup=cell_lookup,
            bud_cache=bud_cache,
            frame_cache=frame_cache,
            future_frames=params.daughter_future_frames,
        )
        if feats is not None:
            feature_rows.append(feats)

    if not feature_rows:
        return "no_daughter_features", None, {"n_initial": len(candidates), "n_final": 0}

    cand_df = pd.DataFrame(feature_rows)
    cand_df = classify_daughter_candidates(
        cand_df,
        min_mean_overlap=params.min_mean_overlap,
        min_max_overlap=params.min_max_overlap,
        max_mean_boundary_dist=params.max_mean_boundary_dist,
        max_birth_frame_offset=params.daughter_max_frame_offset,
    )

    if cand_df.empty:
        return "no_plausible_daughter", None, {"n_initial": len(candidates), "n_final": 0}

    cand_df = add_daughter_score_columns(cand_df)
    cand_df = cand_df.sort_values("score", ascending=False).reset_index(drop=True)

    return "ok", cand_df, {"n_initial": len(candidates), "n_final": len(cand_df)}


# ---------------------------------------------------------------------
# Winner resolution
# ---------------------------------------------------------------------


def _next_score_from_ranked(ranked: pd.DataFrame) -> float:
    """Return runner-up score used for confidence margin calculations."""
    if ranked is None or ranked.empty:
        return float("-inf")
    if len(ranked) >= 2:
        return float(ranked.iloc[1]["score"])
    return float(ranked.iloc[0]["score"]) - 1.0


def resolve_daughter_assignments_independently(
    out_df: pd.DataFrame,
    scored_events: list[dict[str, Any]],
) -> pd.DataFrame:
    """Pick top-ranked candidate per event (same ``cell_id`` may win multiple events)."""
    for item in scored_events:
        idx = item["idx"]
        ranked = item["ranked"]
        best = choose_best_daughter_candidate(ranked)
        if best is None:
            out_df.at[idx, "daughter_status"] = "no_plausible_daughter"
            continue

        chosen, rank = best
        confidence, status = daughter_confidence_from_pick(chosen, _next_score_from_ranked(ranked))
        write_daughter_pick(out_df, idx, chosen, confidence, status, rank)

    return out_df


def resolve_daughter_assignments_exclusive(
    out_df: pd.DataFrame,
    scored_events: list[dict[str, Any]],
) -> pd.DataFrame:
    """Process events in chronological order; first claim on a ``cell_id`` wins.

    Later events that would reuse an already-assigned daughter get status
    ``daughter_claimed_elsewhere``.
    """
    claimed: set[int] = set()

    pending = sorted(
        scored_events,
        key=lambda x: (int(x["t_birth"]), int(x["event_id"])),
    )

    for item in pending:
        idx = item["idx"]
        ranked = item["ranked"]

        chosen = None
        chosen_rank = None
        for rnk, row in enumerate(ranked.itertuples(index=False), start=1):
            cid = int(row.cell_id)
            if cid in claimed:
                continue
            chosen = pd.Series(row._asdict())
            chosen_rank = rnk
            break

        if chosen is None or chosen_rank is None:
            out_df.at[idx, "daughter_status"] = "daughter_claimed_elsewhere"
            continue

        claimed.add(int(chosen["cell_id"]))
        confidence, status = daughter_confidence_from_pick(chosen, _next_score_from_ranked(ranked))
        write_daughter_pick(out_df, idx, chosen, confidence, status, chosen_rank)

    return out_df


# ---------------------------------------------------------------------
# Public stage entry point
# ---------------------------------------------------------------------


def assign_daughters(
    bud_regions_csv: str | Path,
    bud_masks_npz: str | Path,
    cell_regions_csv: str | Path,
    cell_masks_npz: str | Path,
    parent_df: pd.DataFrame,
    output_csv: str | Path | None = None,
    daughter_future_frames: int = 5,
    daughter_max_frame_offset: int = 6,
    daughter_max_bbox_dist: float = 30.0,
    daughter_k_nearest: int = 12,
    daughter_max_centroid_dist: float = 50.0,
    daughter_max_final_candidates: int = 6,
    min_mean_overlap: float = 0.15,
    min_max_overlap: float = 0.30,
    max_mean_boundary_dist: float = 15.0,
    exclusive_daughter_assignment: bool = True,
) -> pd.DataFrame:
    """Populate daughter assignment columns on ``parent_df`` (one row per event).

    Parameters
    ----------
    bud_regions_csv, bud_masks_npz :
        Bud detection CSV and NPZ from budding annotation (masks keyed by ``detection_id``).
    cell_regions_csv, cell_masks_npz :
        Cell segmentation CSV and NPZ from step 4 (same key convention).
    parent_df :
        Must include ``event_id``. ``parent_cell_id`` (mother) is optional; if present,
        that cell is excluded from daughter candidates. Other columns are preserved.
    output_csv :
        If set, writes the enriched table (directory created if needed).
    daughter_* / min_* / max_mean_boundary_dist :
        Forwarded into :class:`~pipeline.lineages.daughters.DaughterParams` (see that
        class and ``LineageConfig`` for semantics).
    exclusive_daughter_assignment :
        If True (default), use :func:`resolve_daughter_assignments_exclusive`; else
        each event keeps its best candidate independently.

    Returns
    -------
    pandas.DataFrame
        Copy of ``parent_df`` with columns listed in ``DAUGHTER_OUTPUT_COLUMNS``.
    """
    params = DaughterParams(
        daughter_future_frames=daughter_future_frames,
        daughter_max_frame_offset=daughter_max_frame_offset,
        daughter_max_bbox_dist=daughter_max_bbox_dist,
        daughter_k_nearest=daughter_k_nearest,
        daughter_max_centroid_dist=daughter_max_centroid_dist,
        daughter_max_final_candidates=daughter_max_final_candidates,
        min_mean_overlap=min_mean_overlap,
        min_max_overlap=min_max_overlap,
        max_mean_boundary_dist=max_mean_boundary_dist,
    )

    bud_df, cell_df = load_lineage_region_tables(bud_regions_csv, cell_regions_csv)
    validate_daughter_stage_inputs(bud_df, cell_df)
    bud_df, cell_df = attach_mask_keys(bud_df, cell_df)

    bud_masks_raw, cell_masks_raw = load_lineage_masks(bud_masks_npz, cell_masks_npz)
    ctx = build_daughter_stage_context(bud_df, cell_df, bud_masks_raw, cell_masks_raw)

    out_df = initialize_daughter_output_table(parent_df)

    scored_events: list[dict[str, Any]] = []

    for idx, row in out_df.iterrows():
        event_id = int(row["event_id"])
        parent_cell_id = safe_int(row.get("parent_cell_id"))

        status, ranked, diag = score_daughter_candidates_for_event(
            event_id=event_id,
            parent_cell_id=parent_cell_id,
            buds_by_event=ctx["buds_by_event"],
            bud_lookup=ctx["bud_lookup"],
            cell_lookup=ctx["cell_lookup"],
            bud_cache=ctx["bud_cache"],
            frame_cache=ctx["frame_cache"],
            cell_first_frame=ctx["cell_first_frame"],
            params=params,
        )

        out_df.at[idx, "daughter_status"] = status
        out_df.at[idx, "daughter_n_candidates_initial"] = int(diag["n_initial"])
        out_df.at[idx, "daughter_n_candidates_final"] = int(diag["n_final"])

        if ranked is not None and not ranked.empty:
            t_birth = int(ctx["buds_by_event"][event_id][0]["frame"])
            scored_events.append(
                {
                    "idx": idx,
                    "event_id": event_id,
                    "t_birth": t_birth,
                    "ranked": ranked,
                }
            )

    if exclusive_daughter_assignment:
        out_df = resolve_daughter_assignments_exclusive(out_df, scored_events)
    else:
        out_df = resolve_daughter_assignments_independently(out_df, scored_events)

    if output_csv is not None:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(output_csv, index=False)

    return out_df

