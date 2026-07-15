"""Daughter candidate search, bud–cell overlap metrics, linear score, and picks.

Spatial stage (:func:`generate_daughter_candidates`) scans frames near ``t_birth``
for cells that appear after the mother bud and lie close to the bud centroid.
Temporal stage (:func:`compute_daughter_features_over_time`) measures overlap and
boundary proximity between the bud mask track and a candidate cell track over a
short lookahead window. :func:`classify_daughter_candidates` applies hard gates;
:func:`add_daughter_score_columns` combines signals into a scalar ``score`` for
ranking (see :func:`choose_best_daughter_candidate` and :func:`daughter_confidence_from_pick`).

All ``frame`` keys follow pipeline convention (**1-based** time indices).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .data import (
    BudObjectCache,
    query_nearby_cells,
    t_birth_frame_from_bud_lookup,
)
from .geometry import (
    bbox_min_distance,
    boundary_distance_from_crops,
    mask_iou_from_crops,
    mask_overlap_fraction_from_crops,
)
from .ranking import daughter_absolute_quality


@dataclass
class DaughterParams:
    """Hyperparameters for daughter search and overlap gates (YAML ``lineage`` mirrors these).

    Attributes
    ----------
    daughter_future_frames :
        Lookahead length when averaging overlap vs the bud track (inclusive of birth).
    daughter_max_frame_offset :
        Ignore spatial hits whose tracked ``first_frame`` is farther than this from ``t_birth``.
    daughter_max_bbox_dist :
        Max axis-aligned bbox–bbox gap between bud and candidate on the discovery frame (pixels).
    daughter_k_nearest, daughter_max_centroid_dist :
        Caps on spatial neighbor search (:func:`query_nearby_cells`).
    daughter_max_final_candidates :
        Max distinct ``cell_id`` rows passed from spatial search into temporal scoring.
    min_mean_overlap, min_max_overlap :
        Minimum mean and peak fractional overlap of masks over compared frames.
    max_mean_boundary_dist :
        Upper bound on mean boundary separation (pixels); smaller is tighter adjacency.
    """

    daughter_future_frames: int = 5
    daughter_max_frame_offset: int = 6
    daughter_max_bbox_dist: float = 30.0
    daughter_k_nearest: int = 12
    daughter_max_centroid_dist: float = 50.0
    daughter_max_final_candidates: int = 6
    min_mean_overlap: float = 0.15
    min_max_overlap: float = 0.30
    max_mean_boundary_dist: float = 15.0


def write_daughter_pick(
    out_df: pd.DataFrame,
    idx: Any,
    chosen: pd.Series,
    confidence: float,
    status: str,
    rank: int,
) -> None:
    """Write one winner row into ``out_df`` using the stable lineage column schema."""
    out_df.at[idx, "daughter_cell_id"] = int(chosen["cell_id"])
    out_df.at[idx, "daughter_status"] = status
    out_df.at[idx, "daughter_confidence"] = float(confidence)
    out_df.at[idx, "daughter_score"] = float(chosen["score"])
    out_df.at[idx, "daughter_chosen_rank"] = int(rank)
    out_df.at[idx, "daughter_first_frame"] = int(chosen["daughter_first_frame"])
    out_df.at[idx, "daughter_birth_frame_offset"] = int(chosen["birth_frame_offset"])
    out_df.at[idx, "daughter_mean_overlap"] = float(chosen["mean_overlap"])
    out_df.at[idx, "daughter_max_overlap"] = float(chosen["max_overlap"])
    out_df.at[idx, "daughter_mean_iou"] = float(chosen["mean_iou"])
    out_df.at[idx, "daughter_mean_boundary_dist"] = float(chosen["mean_boundary_dist"])
    out_df.at[idx, "daughter_mean_centroid_dist"] = float(chosen["mean_centroid_dist"])


def generate_daughter_candidates(
    bud_obj: dict[str, Any],
    t_birth: int,
    parent_cell_id: int | None,
    frame_cache: dict[int, Any],
    cell_first_frame: dict[int, int],
    max_frame_offset: int = 6,
    max_bbox_dist: float = 30.0,
    k_nearest: int = 12,
    max_centroid_dist: float = 50.0,
    max_final_candidates: int = 6,
) -> list[dict[str, Any]]:
    """Collect nearby newborn cells after ``t_birth`` as spatial daughter hypotheses.

    Iterates frames ``t_birth … t_birth + max_frame_offset``. Keeps cells whose
    first appearance is in-window, excludes ``parent_cell_id``, ranks by early
    appearance then bbox distance, then caps count.

    Returns
    -------
    list of dict
        Records with ``cell_id``, ``first_frame``, ``birth_frame_offset``, distances,
        and ``cell_area``; empty if none qualify.
    """
    candidate_rows = []

    for t in range(t_birth, t_birth + max_frame_offset + 1):
        if t not in frame_cache:
            continue

        frame_entry = frame_cache[t]
        nearby = query_nearby_cells(
            frame_entry=frame_entry,
            bud_centroid=bud_obj["centroid"],
            k_nearest=k_nearest,
            max_centroid_dist=max_centroid_dist,
        )

        for cell_id, centroid_dist in nearby:
            if parent_cell_id is not None and int(cell_id) == int(parent_cell_id):
                continue

            first_frame = int(cell_first_frame.get(cell_id, t))
            if first_frame < t_birth:
                continue
            if first_frame > t_birth + max_frame_offset:
                continue

            cell_obj = frame_entry["objects"].get(cell_id)
            if cell_obj is None:
                continue

            bbox_dist = bbox_min_distance(bud_obj["bbox"], cell_obj["bbox"])
            if bbox_dist > max_bbox_dist:
                continue

            candidate_rows.append(
                {
                    "cell_id": int(cell_id),
                    "first_frame": int(first_frame),
                    "birth_frame_offset": int(first_frame - t_birth),
                    "birth_centroid_dist": float(centroid_dist),
                    "birth_bbox_dist": float(bbox_dist),
                    "cell_area": int(cell_obj["area"]),
                }
            )

    if not candidate_rows:
        return []

    cand_df = pd.DataFrame(candidate_rows).drop_duplicates(subset=["cell_id"]).copy()

    cand_df = cand_df.sort_values(
        ["birth_frame_offset", "birth_bbox_dist", "birth_centroid_dist"],
        ascending=[True, True, True],
    ).reset_index(drop=True)

    return cand_df.head(max_final_candidates).to_dict("records")


def compute_daughter_features_over_time(
    event_id: int,
    candidate: dict[str, Any],
    bud_lookup: dict[tuple[int, int], Any],
    cell_lookup: dict[tuple[int, int], Any],
    bud_cache: BudObjectCache,
    frame_cache: dict[int, Any],
    future_frames: int = 5,
) -> dict[str, Any] | None:
    """Aggregate overlap / IoU / boundary stats between bud and candidate over time.

    For ``dt`` in ``0 … future_frames``, loads bud and cell mask objects at frame
    ``t_birth + dt`` when both exist. Returns ``None`` if no frames could be compared.

    Notes
    -----
    ``consistent_presence`` becomes ``0`` if either track goes missing after birth.
    """
    cell_id = int(candidate["cell_id"])
    t_birth = t_birth_frame_from_bud_lookup(bud_lookup, event_id)
    if t_birth is None:
        return None

    overlap_fracs = []
    ious = []
    centroid_dists = []
    boundary_dists = []
    frames_compared = 0
    consistent_presence = 1

    for dt in range(future_frames + 1):
        t = t_birth + dt

        bud_row_t = bud_lookup.get((t, event_id))
        cell_row_t = cell_lookup.get((t, cell_id))

        if bud_row_t is None or cell_row_t is None:
            if dt > 0:
                consistent_presence = 0
            continue

        bud_obj_t = bud_cache.from_row(bud_row_t)
        frame_t = frame_cache.get(t, {})
        cell_obj_t = frame_t.get("objects", {}).get(cell_id)

        if bud_obj_t is None or cell_obj_t is None:
            if dt > 0:
                consistent_presence = 0
            continue

        overlap = mask_overlap_fraction_from_crops(
            bud_obj_t["mask"],
            bud_obj_t["bbox"],
            cell_obj_t["mask"],
            cell_obj_t["bbox"],
            pad=3,
        )

        iou = mask_iou_from_crops(
            bud_obj_t["mask"],
            bud_obj_t["bbox"],
            cell_obj_t["mask"],
            cell_obj_t["bbox"],
            pad=3,
        )

        bd = boundary_distance_from_crops(
            bud_obj_t["boundary"],
            bud_obj_t["bbox"],
            cell_obj_t["boundary"],
            cell_obj_t["bbox"],
            pad=3,
        )

        cy_b, cx_b = bud_obj_t["centroid"]
        cy_c, cx_c = cell_obj_t["centroid"]
        centroid_dist = float(np.hypot(cy_b - cy_c, cx_b - cx_c))

        overlap_fracs.append(overlap)
        ious.append(iou)
        boundary_dists.append(bd)
        centroid_dists.append(centroid_dist)
        frames_compared += 1

    if frames_compared == 0:
        return None

    bud_birth_row = bud_lookup.get((t_birth, event_id))
    bud_birth_obj = bud_cache.from_row(bud_birth_row) if bud_birth_row is not None else None
    bud_area = int(bud_birth_obj["area"]) if bud_birth_obj is not None else np.nan

    return {
        "event_id": int(event_id),
        "t_birth": int(t_birth),
        "cell_id": int(cell_id),
        "daughter_first_frame": int(candidate["first_frame"]),
        "birth_frame_offset": int(candidate["birth_frame_offset"]),
        "birth_centroid_dist": float(candidate["birth_centroid_dist"]),
        "birth_bbox_dist": float(candidate["birth_bbox_dist"]),
        "frames_compared": int(frames_compared),
        "consistent_presence": int(consistent_presence),
        "mean_overlap": float(np.mean(overlap_fracs)),
        "max_overlap": float(np.max(overlap_fracs)),
        "mean_iou": float(np.mean(ious)),
        "max_iou": float(np.max(ious)),
        "mean_boundary_dist": float(np.mean(boundary_dists)),
        "min_boundary_dist": float(np.min(boundary_dists)),
        "mean_centroid_dist": float(np.mean(centroid_dists)),
        "bud_area": bud_area,
    }


def add_daughter_score_columns(cand_df: pd.DataFrame) -> pd.DataFrame:
    """Append a weighted linear ``score`` column for ranking (higher is better)."""
    cand_df = cand_df.copy()

    cand_df["score"] = (
        4.0 * cand_df["mean_overlap"]
        + 2.0 * cand_df["max_overlap"]
        + 1.5 * cand_df["mean_iou"]
        + 0.5 * cand_df["consistent_presence"]
        - 0.5 * cand_df["birth_frame_offset"]
        - 0.08 * cand_df["mean_boundary_dist"]
        - 0.03 * cand_df["mean_centroid_dist"]
    )

    return cand_df


def classify_daughter_candidates(
    cand_df: pd.DataFrame,
    min_mean_overlap: float = 0.15,
    min_max_overlap: float = 0.30,
    max_mean_boundary_dist: float = 15.0,
    max_birth_frame_offset: int = 6,
) -> pd.DataFrame:
    """Hard-filter candidates by overlap floors and geometry ceilings."""
    plausible = (
        (cand_df["mean_overlap"] >= min_mean_overlap)
        & (cand_df["max_overlap"] >= min_max_overlap)
        & (cand_df["mean_boundary_dist"] <= max_mean_boundary_dist)
        & (cand_df["birth_frame_offset"] <= max_birth_frame_offset)
    )
    return cand_df.loc[plausible].copy()


def choose_best_daughter_candidate(cand_df: pd.DataFrame) -> tuple[pd.Series, int] | None:
    """Return the top-scoring candidate row and rank ``1``, or ``None`` if empty.

    Margin / ambiguity handling happens later in
    :func:`daughter_confidence_from_pick` using the full ranked table.
    """
    if cand_df is None or cand_df.empty:
        return None
    ranked = cand_df.sort_values("score", ascending=False).reset_index(drop=True)
    return ranked.iloc[0], 1


def daughter_confidence_from_pick(chosen: pd.Series, next_best_score: float) -> tuple[float, str]:
    """Map score margin vs runner-up into a confidence scalar and ``ok`` / ``ambiguous``."""
    margin = float(chosen["score"] - next_best_score)
    absolute_quality = daughter_absolute_quality(chosen)
    confidence = float(max(0.0, margin) + absolute_quality)
    status = "ok" if margin >= 0.5 else "ambiguous"
    return confidence, status
