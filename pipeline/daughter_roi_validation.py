"""Validate pipeline daughter assignments against propagated bud ROI anchors."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.compare_annotations_to_tracks import (
    _json_sanitize,
    compare_anchor_buds_one_to_one,
)
from pipeline.lineages.assign_daughters import (
    attach_mask_keys,
    build_daughter_stage_context,
    load_lineage_masks,
    load_lineage_region_tables,
    validate_daughter_stage_inputs,
)
from pipeline.lineages.daughters import DaughterParams, generate_daughter_candidates
from pipeline.lineages.mother_assignment.features.label_candidates_from_centroid_anchors import (
    _bbox_roi_overlap_fractions,
    _frames_to_scan_for_mother_overlap,
)
from pipeline.propagated_roi_anchors import (
    collapse_propagated_to_static_anchors,
    extract_bud_roi_at_frame,
    load_anchor_table,
    lookup_propagated_frame_row,
)

logger = logging.getLogger(__name__)

DAUGHTER_ROI_DEFAULTS: dict[str, float | int] = {
    "min_bud_roi_overlap_fraction_cell": 0.3,
    "min_bud_roi_overlap_fraction_roi": 0.2,
    "daughter_future_frames": 5,
    "segmentation_frame_offset": 0,
}


def _frames_to_scan_for_bud_roi_overlap(
    t_birth: int,
    propagated: pd.DataFrame | None,
    *,
    anchor_id: int,
    daughter_future_frames: int,
) -> list[int]:
    """Return ``t_birth … t_birth+K`` plus propagated annotated frames for bud ROI overlap."""
    frames = list(range(int(t_birth), int(t_birth) + int(daughter_future_frames) + 1))
    if propagated is None or propagated.empty:
        return frames
    extras = _frames_to_scan_for_mother_overlap(
        int(t_birth),
        propagated,
        anchor_id=int(anchor_id),
        temporal_tolerance=int(daughter_future_frames),
        scan_propagated=True,
    )
    for frame in extras:
        if frame not in frames:
            frames.append(frame)
    return sorted(frames, key=lambda f: (abs(f - int(t_birth)), f))


def choose_daughter_from_bud_roi(
    *,
    movie: str,
    anchor_id: int,
    t_birth: int,
    cell_regions: pd.DataFrame,
    propagated: pd.DataFrame | None,
    static_row: pd.Series | None = None,
    exclude_cell_id: int | None = None,
    daughter_future_frames: int = 5,
    segmentation_frame_offset: int = 0,
    min_bud_roi_overlap_fraction_cell: float = 0.3,
    min_bud_roi_overlap_fraction_roi: float = 0.2,
) -> dict[str, Any]:
    """Pick the cell with strongest propagated bud-ROI overlap after ``t_birth``."""
    scan_frames = _frames_to_scan_for_bud_roi_overlap(
        int(t_birth),
        propagated,
        anchor_id=int(anchor_id),
        daughter_future_frames=int(daughter_future_frames),
    )
    if "movie" in cell_regions.columns:
        movie_cells = cell_regions.loc[cell_regions["movie"].astype(str) == str(movie)].copy()
    else:
        movie_cells = cell_regions.copy()

    best: tuple[float, float, float, int, int] | None = None
    best_meta: dict[str, Any] = {}

    for scan_frame in scan_frames:
        frame_row = None
        if propagated is not None:
            frame_row = lookup_propagated_frame_row(
                propagated,
                anchor_id=int(anchor_id),
                target_frame=int(scan_frame),
            )
        roi_info = extract_bud_roi_at_frame(frame_row, static_row=static_row)
        roi_x = roi_info.get("bud_roi_x")
        roi_y = roi_info.get("bud_roi_y")
        roi_w = roi_info.get("bud_roi_w")
        roi_h = roi_info.get("bud_roi_h")
        bud_x = roi_info.get("bud_x")
        bud_y = roi_info.get("bud_y")
        if None in (roi_x, roi_y, roi_w, roi_h, bud_x, bud_y):
            continue

        seg_frame = int(scan_frame) + int(segmentation_frame_offset)
        frame_cells = movie_cells.loc[movie_cells["frame"] == int(seg_frame)]
        for _, row in frame_cells.iterrows():
            cell_id = int(row["cell_id"])
            if exclude_cell_id is not None and cell_id == int(exclude_cell_id):
                continue

            overlap_cell, overlap_roi = _bbox_roi_overlap_fractions(
                float(roi_x),
                float(roi_y),
                float(roi_w),
                float(roi_h),
                float(row["x0"]),
                float(row["y0"]),
                float(row["x1"]),
                float(row["y1"]),
            )
            if overlap_cell < float(min_bud_roi_overlap_fraction_cell):
                continue
            if overlap_roi < float(min_bud_roi_overlap_fraction_roi):
                continue

            centroid_x = (float(row["x0"]) + float(row["x1"])) / 2.0
            centroid_y = (float(row["y0"]) + float(row["y1"])) / 2.0
            dist = float(np.hypot(centroid_x - float(bud_x), centroid_y - float(bud_y)))
            score = (
                float(overlap_cell),
                float(overlap_roi),
                -dist,
                -abs(int(scan_frame) - int(t_birth)),
                int(cell_id),
            )
            if best is None or score > best:
                best = score
                best_meta = {
                    "manual_daughter_cell_id": int(cell_id),
                    "manual_daughter_frame": int(scan_frame),
                    "overlap_fraction_cell": float(overlap_cell),
                    "overlap_fraction_roi": float(overlap_roi),
                    "bud_centroid_distance_px": dist,
                }

    if best is None:
        return {
            "manual_daughter_cell_id": np.nan,
            "manual_daughter_frame": np.nan,
            "overlap_fraction_cell": np.nan,
            "overlap_fraction_roi": np.nan,
            "bud_centroid_distance_px": np.nan,
            "roi_labeled": False,
        }

    return {**best_meta, "roi_labeled": True}


def _daughter_candidate_ids_for_event(
    *,
    event_id: int,
    t_birth: int,
    parent_cell_id: int | None,
    daughter_ctx: dict[str, Any],
    params: DaughterParams,
) -> set[int]:
    """Return spatial daughter candidate cell IDs for one pipeline event."""
    bud_track = daughter_ctx["buds_by_event"].get(int(event_id), [])
    if not bud_track:
        return set()
    birth_row = bud_track[0]
    bud_birth_obj = daughter_ctx["bud_cache"].from_row(birth_row)
    if bud_birth_obj is None:
        return set()

    candidates = generate_daughter_candidates(
        bud_obj=bud_birth_obj,
        t_birth=int(t_birth),
        parent_cell_id=parent_cell_id,
        frame_cache=daughter_ctx["frame_cache"],
        cell_first_frame=daughter_ctx["cell_first_frame"],
        max_frame_offset=params.daughter_max_frame_offset,
        max_bbox_dist=params.daughter_max_bbox_dist,
        k_nearest=params.daughter_k_nearest,
        max_centroid_dist=params.daughter_max_centroid_dist,
        max_final_candidates=params.daughter_max_final_candidates,
    )
    return {int(c["cell_id"]) for c in candidates}


def compare_daughter_roi_assignments(
    *,
    movie: str,
    anchors_csv: str | Path,
    candidates_csv: str | Path,
    bud_regions_csv: str | Path,
    bud_masks_npz: str | Path,
    cell_regions_csv: str | Path,
    cell_masks_npz: str | Path,
    bud_parent_assignments_csv: str | Path,
    daughter_future_frames: int = 5,
    segmentation_frame_offset: int = 0,
    min_bud_roi_overlap_fraction_cell: float = 0.3,
    min_bud_roi_overlap_fraction_roi: float = 0.2,
    daughter_params: DaughterParams | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Label daughters from propagated bud ROIs and compare to pipeline assignments."""
    params = daughter_params or DaughterParams(daughter_future_frames=int(daughter_future_frames))

    bud_matches_df, bud_summary = compare_anchor_buds_one_to_one(
        anchors_csv=anchors_csv,
        candidates_csv=candidates_csv,
        bud_regions_csv=bud_regions_csv,
        bud_masks_npz=bud_masks_npz,
        movie=movie,
    )

    propagated = load_anchor_table(anchors_csv, movie=movie)
    static_df = collapse_propagated_to_static_anchors(propagated, movie=movie)
    static_by_anchor = {int(row["anchor_id"]): row for _, row in static_df.iterrows()}

    cell_regions = pd.read_csv(cell_regions_csv)
    assignments = pd.read_csv(bud_parent_assignments_csv)
    if "movie" in assignments.columns:
        assignments = assignments.loc[assignments["movie"].astype(str) == str(movie)].copy()
    assignment_by_event = {
        int(row["event_id"]): row for _, row in assignments.iterrows() if pd.notna(row.get("event_id"))
    }

    bud_df, cell_df = load_lineage_region_tables(bud_regions_csv, cell_regions_csv)
    validate_daughter_stage_inputs(bud_df, cell_df)
    bud_df, cell_df = attach_mask_keys(bud_df, cell_df)
    bud_masks_raw, cell_masks_raw = load_lineage_masks(bud_masks_npz, cell_masks_npz)
    daughter_ctx = build_daughter_stage_context(bud_df, cell_df, bud_masks_raw, cell_masks_raw)

    rows: list[dict[str, Any]] = []
    matched = bud_matches_df.loc[bud_matches_df["matched"]].copy()
    for _, match_row in matched.iterrows():
        anchor_id = int(match_row["anchor_id"])
        event_id = int(match_row["pipeline_event_id"])
        t_birth = int(match_row["matched_bud_frame"]) if pd.notna(match_row["matched_bud_frame"]) else int(
            match_row["manual_bud_frame"]
        )
        assign_row = assignment_by_event.get(event_id)
        parent_cell_id = (
            int(assign_row["parent_cell_id"])
            if assign_row is not None and pd.notna(assign_row.get("parent_cell_id"))
            else None
        )
        pipeline_daughter = (
            int(assign_row["daughter_cell_id"])
            if assign_row is not None and pd.notna(assign_row.get("daughter_cell_id"))
            else np.nan
        )
        pipeline_status = (
            str(assign_row.get("daughter_status", "")) if assign_row is not None else ""
        )

        label = choose_daughter_from_bud_roi(
            movie=str(movie),
            anchor_id=anchor_id,
            t_birth=t_birth,
            cell_regions=cell_regions,
            propagated=propagated,
            static_row=static_by_anchor.get(anchor_id),
            exclude_cell_id=parent_cell_id,
            daughter_future_frames=int(daughter_future_frames),
            segmentation_frame_offset=int(segmentation_frame_offset),
            min_bud_roi_overlap_fraction_cell=float(min_bud_roi_overlap_fraction_cell),
            min_bud_roi_overlap_fraction_roi=float(min_bud_roi_overlap_fraction_roi),
        )

        roi_labeled = bool(label.get("roi_labeled"))
        manual_daughter = label.get("manual_daughter_cell_id")
        comparable = roi_labeled and pd.notna(pipeline_daughter)
        correct = comparable and int(manual_daughter) == int(pipeline_daughter)

        candidate_ids: set[int] = set()
        in_shortlist = False
        if roi_labeled:
            candidate_ids = _daughter_candidate_ids_for_event(
                event_id=event_id,
                t_birth=t_birth,
                parent_cell_id=parent_cell_id,
                daughter_ctx=daughter_ctx,
                params=params,
            )
            in_shortlist = int(manual_daughter) in candidate_ids

        rows.append(
            {
                "anchor_id": anchor_id,
                "event_id": event_id,
                "t_birth": int(t_birth),
                "bud_matched": True,
                "manual_daughter_cell_id": manual_daughter,
                "manual_daughter_frame": label.get("manual_daughter_frame"),
                "overlap_fraction_cell": label.get("overlap_fraction_cell"),
                "overlap_fraction_roi": label.get("overlap_fraction_roi"),
                "bud_centroid_distance_px": label.get("bud_centroid_distance_px"),
                "roi_labeled": roi_labeled,
                "pipeline_parent_cell_id": parent_cell_id,
                "pipeline_daughter_cell_id": pipeline_daughter,
                "pipeline_daughter_status": pipeline_status,
                "comparable": comparable,
                "correct": correct,
                "in_candidate_shortlist": in_shortlist,
                "n_spatial_candidates": len(candidate_ids),
            }
        )

    details_df = pd.DataFrame(rows)
    n_bud_matched = int(len(matched))
    n_roi_labeled = int(details_df["roi_labeled"].sum()) if not details_df.empty else 0
    n_comparable = int(details_df["comparable"].sum()) if not details_df.empty else 0
    n_correct = int(details_df["correct"].sum()) if not details_df.empty else 0
    n_shortlist_hits = int(details_df.loc[details_df["roi_labeled"], "in_candidate_shortlist"].sum()) if n_roi_labeled else 0
    summary: dict[str, Any] = {
        "matcher": "daughter_roi_overlap",
        "movie": str(movie),
        "anchors_csv": str(anchors_csv),
        "candidates_csv": str(candidates_csv),
        "bud_parent_assignments_csv": str(bud_parent_assignments_csv),
        "cell_regions_csv": str(cell_regions_csv),
        "daughter_future_frames": int(daughter_future_frames),
        "min_bud_roi_overlap_fraction_cell": float(min_bud_roi_overlap_fraction_cell),
        "min_bud_roi_overlap_fraction_roi": float(min_bud_roi_overlap_fraction_roi),
        "n_bud_matched_events": n_bud_matched,
        "n_roi_daughter_labeled": n_roi_labeled,
        "daughter_roi_yield": (n_roi_labeled / n_bud_matched) if n_bud_matched else float("nan"),
        "n_comparable_events": n_comparable,
        "n_correct_assignments": n_correct,
        "assignment_accuracy": (n_correct / n_comparable) if n_comparable else float("nan"),
        "assignment_accuracy_all_labeled": (n_correct / n_roi_labeled) if n_roi_labeled else float("nan"),
        "candidate_recall": (n_shortlist_hits / n_roi_labeled) if n_roi_labeled else float("nan"),
        "n_pipeline_daughter_assigned": int(
            details_df["pipeline_daughter_cell_id"].notna().sum() if not details_df.empty else 0
        ),
        "bud_match_summary": bud_summary,
    }
    return details_df, summary


def run_step8_daughter_roi_validation(
    *,
    input_name: str,
    anchors_csv: str | Path,
    candidates_csv: str | Path,
    bud_regions_csv: str | Path,
    bud_masks_npz: str | Path,
    cell_regions_csv: str | Path,
    cell_masks_npz: str | Path,
    bud_parent_assignments_csv: str | Path,
    output_dir: str | Path,
    daughter_future_frames: int = 5,
    segmentation_frame_offset: int = 0,
    min_bud_roi_overlap_fraction_cell: float = 0.3,
    min_bud_roi_overlap_fraction_roi: float = 0.2,
) -> dict[str, Any]:
    """Run daughter ROI validation and write Step 8 summary/detail artifacts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "input_name": str(input_name),
        "anchors_csv": str(anchors_csv),
        "bud_parent_assignments_csv": str(bud_parent_assignments_csv),
        "anchors_found": Path(anchors_csv).exists(),
        "bud_parent_assignments_found": Path(bud_parent_assignments_csv).exists(),
        "daughter_future_frames": int(daughter_future_frames),
        "min_bud_roi_overlap_fraction_cell": float(min_bud_roi_overlap_fraction_cell),
        "min_bud_roi_overlap_fraction_roi": float(min_bud_roi_overlap_fraction_roi),
    }

    details_df: pd.DataFrame | None = None
    if not Path(anchors_csv).exists():
        logger.warning("Step 8 daughter validation: anchors CSV missing at %s", anchors_csv)
    elif not Path(bud_parent_assignments_csv).exists():
        logger.warning(
            "Step 8 daughter validation: bud parent assignments missing at %s",
            bud_parent_assignments_csv,
        )
    else:
        try:
            details_df, compare_summary = compare_daughter_roi_assignments(
                movie=str(input_name),
                anchors_csv=anchors_csv,
                candidates_csv=candidates_csv,
                bud_regions_csv=bud_regions_csv,
                bud_masks_npz=bud_masks_npz,
                cell_regions_csv=cell_regions_csv,
                cell_masks_npz=cell_masks_npz,
                bud_parent_assignments_csv=bud_parent_assignments_csv,
                daughter_future_frames=daughter_future_frames,
                segmentation_frame_offset=segmentation_frame_offset,
                min_bud_roi_overlap_fraction_cell=min_bud_roi_overlap_fraction_cell,
                min_bud_roi_overlap_fraction_roi=min_bud_roi_overlap_fraction_roi,
            )
            summary.update(compare_summary)
            logger.info(
                "Step 8 daughter validation (%s): labeled=%d comparable=%d acc=%.3f cand_recall=%.3f",
                input_name,
                summary.get("n_roi_daughter_labeled", 0),
                summary.get("n_comparable_events", 0),
                summary.get("assignment_accuracy", float("nan")),
                summary.get("candidate_recall", float("nan")),
            )
        except ValueError as exc:
            logger.warning("Step 8 daughter validation skipped: %s", exc)

    summary_json = output_dir / "step8_daughter_roi_validation_summary.json"
    summary_csv = output_dir / "step8_daughter_roi_validation_summary.csv"
    details_csv = output_dir / "step8_daughter_roi_validation_details.csv"

    summary_payload = _json_sanitize(summary)
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, allow_nan=False)
    pd.DataFrame([summary]).to_csv(summary_csv, index=False)
    if details_df is not None and not details_df.empty:
        details_df.to_csv(details_csv, index=False)
    else:
        pd.DataFrame(
            columns=[
                "anchor_id",
                "event_id",
                "t_birth",
                "manual_daughter_cell_id",
                "pipeline_daughter_cell_id",
                "roi_labeled",
                "comparable",
                "correct",
                "in_candidate_shortlist",
            ]
        ).to_csv(details_csv, index=False)

    logger.info("Step 8 daughter validation summary written: %s", summary_json)
    return {
        "summary": summary_payload,
        "daughter_validation_summary_json": str(summary_json),
        "daughter_validation_summary_csv": str(summary_csv),
        "daughter_validation_details_csv": str(details_csv),
    }
