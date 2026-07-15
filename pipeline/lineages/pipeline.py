"""Orchestration: daughter-first lineage (daughters, mothers, propagation). ``assign_parents`` delegates to the same path as ``track_lineages``."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .assign_daughters import assign_daughters as assign_daughters_stage
from .mother_assignment import (
    MotherAssignmentConfig,
    MotherAssignmentInputs,
    run_mother_assignment,
)

logger = logging.getLogger(__name__)


def _resolve_path_like(path_value: str | None) -> str | None:
    """Normalize optional user-provided paths, returning ``None`` for blank values."""
    if path_value is None:
        return None
    s = str(path_value).strip()
    if not s:
        return None
    return os.path.expandvars(os.path.expanduser(s))


def daughter_birth_frame_map_from_assignments(daughter_df: pd.DataFrame) -> dict[int, int]:
    """Earliest daughter first-frame per daughter cell id from assignments."""
    if daughter_df is None or daughter_df.empty:
        return {}
    if "daughter_cell_id" not in daughter_df.columns or "daughter_first_frame" not in daughter_df.columns:
        return {}
    out: dict[int, int] = {}
    for _, row in daughter_df.iterrows():
        if pd.isna(row.get("daughter_cell_id")) or pd.isna(row.get("daughter_first_frame")):
            continue
        cid = int(row["daughter_cell_id"])
        fr = int(row["daughter_first_frame"])
        prev = out.get(cid)
        if prev is None or fr < prev:
            out[cid] = fr
    return out


def build_lineage_event_skeleton(bud_regions_csv, lineage_col="lineage_id"):
    """
    One row per budding ``event_id`` with unknown parent (NaN), for daughter-first lineage.

    Does not use ``build_indices`` (that path requires ``mask_key`` on the bud table).
    """
    bud_df = pd.read_csv(bud_regions_csv).copy()
    if lineage_col not in bud_df.columns:
        bud_df[lineage_col] = bud_df["event_id"]

    rows = []
    for event_id, grp in bud_df.groupby("event_id", sort=False):
        t_birth = int(grp["frame"].min())
        rows.append(
            {
                "event_id": int(event_id),
                "t_birth": t_birth,
                "parent_cell_id": np.nan,
            }
        )

    return pd.DataFrame(rows).sort_values("event_id").reset_index(drop=True)


def assign_daughters(
    bud_regions_csv,
    bud_masks_npz,
    cell_regions_csv,
    cell_masks_npz,
    parent_df,
    output_csv=None,
    daughter_future_frames=5,
    daughter_max_frame_offset=6,
    daughter_max_bbox_dist=30.0,
    daughter_k_nearest=12,
    daughter_max_centroid_dist=50.0,
    daughter_max_final_candidates=6,
    min_mean_overlap=0.15,
    min_max_overlap=0.30,
    max_mean_boundary_dist=15.0,
    exclusive_daughter_assignment: bool = True,
):
    """Backward-compatible wrapper delegating daughter stage to dedicated module."""
    return assign_daughters_stage(
        bud_regions_csv=bud_regions_csv,
        bud_masks_npz=bud_masks_npz,
        cell_regions_csv=cell_regions_csv,
        cell_masks_npz=cell_masks_npz,
        parent_df=parent_df,
        output_csv=output_csv,
        daughter_future_frames=daughter_future_frames,
        daughter_max_frame_offset=daughter_max_frame_offset,
        daughter_max_bbox_dist=daughter_max_bbox_dist,
        daughter_k_nearest=daughter_k_nearest,
        daughter_max_centroid_dist=daughter_max_centroid_dist,
        daughter_max_final_candidates=daughter_max_final_candidates,
        min_mean_overlap=min_mean_overlap,
        min_max_overlap=min_max_overlap,
        max_mean_boundary_dist=max_mean_boundary_dist,
        exclusive_daughter_assignment=exclusive_daughter_assignment,
    )


def assign_mothers_after_daughters(
    daughter_df,
    bud_regions_csv,
    bud_masks_npz,
    cell_regions_csv,
    cell_masks_npz,
    output_csv=None,
    *,
    lineage_col="lineage_id",
    overwrite_event_parent_with_lineage_parent=True,
    input_movie: str | None = None,
    mother_export_candidate_cues_long: bool = False,
    **kwargs,
):
    """Mother stage delegated to mother_assignment.run_mother_assignment."""
    out_df = daughter_df.copy()
    if out_df.empty:
        if output_csv is not None:
            out_df.to_csv(output_csv, index=False)
        return out_df

    mother_image_movie = kwargs.get("mother_image_movie")
    mother_image_enable = bool(kwargs.get("mother_image_enable", True))
    mother_image_channel_index = kwargs.get("mother_image_channel_index", 0)
    model_bundle_path = kwargs.get("model_bundle_path")
    pretrained_bundles_dir = kwargs.get("pretrained_bundles_dir")
    mother_model_type = kwargs.get("mother_model_type", "extra_trees")
    model_name = kwargs.get("model_name")
    feature_set = kwargs.get("feature_set")
    candidate_filter = kwargs.get("candidate_filter")
    local_cfg = MotherAssignmentConfig(
        max_candidates=int(kwargs.get("max_final_candidates", 8)),
        min_age_frames=int(kwargs.get("min_mother_cell_age_frames", 10)),
        mother_birth_frames=int(kwargs.get("mother_birth_frames", 4)),
        candidate_generation_mode=str(kwargs.get("candidate_generation_mode", "nearest_bud_site")),
        candidate_frame_pad=int(kwargs.get("candidate_frame_pad", 2)),
        mother_candidate_band_dilation_iters=int(
            kwargs.get("mother_candidate_band_dilation_iters", 10)
        ),
        mother_candidate_band_scale_from_bud_equivalent_radius=bool(
            kwargs.get("mother_candidate_band_scale_from_bud_equivalent_radius", False)
        ),
        mother_candidate_band_dilation_cap_iters=int(
            kwargs.get("mother_candidate_band_dilation_cap_iters", 64)
        ),
        bud_motion_future_frames=int(
            kwargs.get("bud_motion_future_frames", 3)
        ),
        model_bundle_path=model_bundle_path,
        pretrained_bundles_dir=pretrained_bundles_dir,
        pipeline_mode=str(kwargs.get("pipeline_mode", "inference")),
        mother_model_type=str(mother_model_type),
        model_name=model_name,
        feature_set=feature_set,
        candidate_filter=candidate_filter,
    )
    cue_movie_path = None
    if mother_image_enable:
        configured_cue_movie = _resolve_path_like(mother_image_movie)
        fallback_input_movie = _resolve_path_like(input_movie)
        cue_movie_path = configured_cue_movie or fallback_input_movie

        if cue_movie_path is None:
            raise ValueError(
                "Mother image cues are enabled, but no movie path is available. "
                "Set lineage.mother_image_movie in YAML or provide input_data_segmentation."
            )

        if not Path(cue_movie_path).exists():
            src = "lineage.mother_image_movie" if configured_cue_movie else "input_data_segmentation"
            raise FileNotFoundError(
                f"Mother cue movie from {src} does not exist: {cue_movie_path}"
            )

    # mother_assignment expects a parent events CSV path.
    with tempfile.TemporaryDirectory(prefix="mother_assignment_") as tmp_dir:
        parent_events_csv = Path(tmp_dir) / "parent_events.csv"
        out_df.to_csv(parent_events_csv, index=False)
        run_output_dir = Path(output_csv).parent if output_csv is not None else Path(tmp_dir)
        local_out = run_mother_assignment(
            inputs=MotherAssignmentInputs(
                bud_regions_csv=str(bud_regions_csv),
                bud_masks_npz=str(bud_masks_npz),
                cell_regions_csv=str(cell_regions_csv),
                cell_masks_npz=str(cell_masks_npz),
                parent_events_csv=str(parent_events_csv),
                image_movie_tif=str(cue_movie_path) if cue_movie_path else None,
                image_channel_index=int(mother_image_channel_index),
            ),
            output_dir=run_output_dir,
            config=local_cfg,
        )
        out_df = local_out["assignments_df"].copy()

    bud_df = pd.read_csv(bud_regions_csv).copy()
    if lineage_col not in bud_df.columns:
        bud_df[lineage_col] = bud_df["event_id"]
    out_df = propagate_lineage_parent_assignments(
        out_df=out_df,
        bud_df=bud_df,
        lineage_col=lineage_col,
    )

    if overwrite_event_parent_with_lineage_parent and "lineage_parent_cell_id" in out_df.columns:
        has_lineage_parent = out_df["lineage_parent_cell_id"].notna()
        out_df.loc[has_lineage_parent, "parent_cell_id"] = out_df.loc[
            has_lineage_parent, "lineage_parent_cell_id"
        ]

    if output_csv is not None:
        out_path = Path(output_csv)
        out_df.to_csv(out_path, index=False)
        if not bool(mother_export_candidate_cues_long):
            cues_path = out_path.parent / "mother_candidate_cues_long.csv"
            if cues_path.exists():
                cues_path.unlink()

    return out_df


def propagate_lineage_parent_assignments(
    out_df: pd.DataFrame,
    bud_df: pd.DataFrame,
    lineage_col: str = "lineage_id",
) -> pd.DataFrame:
    """
    Propagate earliest known parent assignment to all events in each lineage.

    For each value of ``lineage_col``, copy ``parent_cell_id`` from the earliest
    event (by ``t_birth``, then ``event_id``) with a non-null parent onto all
    other events in the same lineage.

    Merges ``lineage_col`` from ``bud_df`` into ``out_df`` on ``event_id``.
    If ``lineage_col`` is missing from ``bud_df``, returns ``out_df`` unchanged
    (``assign_parents`` normally adds ``lineage_id := event_id`` before calling
    this so propagation runs).
    """
    if lineage_col not in bud_df.columns:
        return out_df

    event_lineage = (
        bud_df.groupby("event_id", as_index=False)
        .agg(
            **{
                lineage_col: (lineage_col, "first"),
                "event_first_frame": ("frame", "min"),
            }
        )
    )

    merged = out_df.copy()
    # Keep lineage ids from out_df when already present; only merge missing ids.
    if lineage_col not in merged.columns:
        merged = merged.merge(event_lineage[["event_id", lineage_col]], on="event_id", how="left")
    merged = merged.merge(event_lineage[["event_id", "event_first_frame"]], on="event_id", how="left")

    merged["lineage_parent_cell_id"] = merged["parent_cell_id"]
    merged["lineage_source_event_id"] = np.nan
    merged["lineage_source_t_birth"] = np.nan
    merged["lineage_assignment_applied"] = 0

    # ``t_birth`` is the canonical chronology key. In case upstream tables used
    # an alternate name or a merge previously introduced suffixes, fall back to
    # the event-level first frame so propagation remains deterministic.
    if "t_birth" in merged.columns:
        merged["t_birth"] = pd.to_numeric(merged["t_birth"], errors="coerce")
    else:
        merged["t_birth"] = np.nan
    merged["t_birth"] = merged["t_birth"].fillna(
        pd.to_numeric(merged.get("event_first_frame"), errors="coerce")
    )

    for lineage_id, grp in merged.groupby(lineage_col, dropna=True):
        valid = grp.loc[grp["parent_cell_id"].notna()].copy()
        if valid.empty:
            continue

        valid = valid.sort_values(["t_birth", "event_id"], ascending=[True, True])
        source = valid.iloc[0]

        idx = grp.index
        merged.loc[idx, "lineage_parent_cell_id"] = source["parent_cell_id"]
        merged.loc[idx, "lineage_source_event_id"] = int(source["event_id"])
        merged.loc[idx, "lineage_source_t_birth"] = int(source["t_birth"])

        changed = merged.loc[idx, "parent_cell_id"] != source["parent_cell_id"]
        changed = changed.fillna(False)
        merged.loc[idx, "lineage_assignment_applied"] = changed.astype(int)

    return merged


def assign_parents(
    bud_regions_csv,
    bud_masks_npz,
    cell_regions_csv,
    cell_masks_npz,
    output_csv=None,
    *,
    lineage_col="lineage_id",
    overwrite_event_parent_with_lineage_parent=True,
    input_movie: str | None = None,
    **kwargs,
):
    """
    Assign lineage parents using daughter-first orchestration and mother ranking.

    Match ``track_lineages`` orchestration (skeleton, daughters, then mothers
    with mask-prior membrane-junction scoring, frame-supported neck cue,
    secondary bulge term, and optional global mother cooldown).
    """
    daughter_future_frames = kwargs.get("daughter_future_frames", 5)
    daughter_max_frame_offset = kwargs.get("daughter_max_frame_offset", 6)
    daughter_max_bbox_dist = kwargs.get("daughter_max_bbox_dist", 30.0)
    daughter_k_nearest = kwargs.get("daughter_k_nearest", 12)
    daughter_max_centroid_dist = kwargs.get("daughter_max_centroid_dist", 50.0)
    daughter_max_final_candidates = kwargs.get("daughter_max_final_candidates", 6)
    min_mean_overlap = kwargs.get("min_mean_overlap", 0.15)
    min_max_overlap = kwargs.get("min_max_overlap", 0.30)
    max_mean_boundary_dist = kwargs.get("max_mean_boundary_dist", 15.0)
    exclusive_daughter_assignment = kwargs.get("exclusive_daughter_assignment", True)

    skeleton_df = build_lineage_event_skeleton(bud_regions_csv, lineage_col=lineage_col)
    daughter_df = assign_daughters(
        bud_regions_csv=bud_regions_csv,
        bud_masks_npz=bud_masks_npz,
        cell_regions_csv=cell_regions_csv,
        cell_masks_npz=cell_masks_npz,
        parent_df=skeleton_df,
        output_csv=None,
        daughter_future_frames=daughter_future_frames,
        daughter_max_frame_offset=daughter_max_frame_offset,
        daughter_max_bbox_dist=daughter_max_bbox_dist,
        daughter_k_nearest=daughter_k_nearest,
        daughter_max_centroid_dist=daughter_max_centroid_dist,
        daughter_max_final_candidates=daughter_max_final_candidates,
        min_mean_overlap=min_mean_overlap,
        min_max_overlap=min_max_overlap,
        max_mean_boundary_dist=max_mean_boundary_dist,
        exclusive_daughter_assignment=exclusive_daughter_assignment,
    )
    return assign_mothers_after_daughters(
        daughter_df,
        bud_regions_csv=bud_regions_csv,
        bud_masks_npz=bud_masks_npz,
        cell_regions_csv=cell_regions_csv,
        cell_masks_npz=cell_masks_npz,
        output_csv=output_csv,
        lineage_col=lineage_col,
        overwrite_event_parent_with_lineage_parent=overwrite_event_parent_with_lineage_parent,
        input_movie=input_movie,
        **kwargs,
    )


if __name__ == "__main__":
    for i in range(1, 4):
        out_df = assign_parents(
            bud_regions_csv=f"TAP/mov{i}/regions.csv",
            bud_masks_npz=f"TAP/mov{i}/bud_detection_masks.npz",
            cell_regions_csv=f"segmentation/mov{i}/regions.csv",
            cell_masks_npz=f"segmentation/mov{i}/mov{i}_cellpose_masks.npz",
            output_csv=f"segmentation/mov{i}/bud_parent_assignments.csv",
            lineage_col="lineage_id",
            overwrite_event_parent_with_lineage_parent=True,
        )

        print(out_df.head(20).to_string(index=False))
