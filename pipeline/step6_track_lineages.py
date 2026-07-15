"""
Step 6: track lineages.

This step is intentionally thin:
1. read lineage inputs
2. build the event table
3. assign daughters
4. assign mothers
5. write lineage outputs

Primary output:
- ``lineages/bud_parent_assignments.csv``

Optional output (handled by the mother stage when enabled):
- ``lineages/mother_candidate_cues_long.csv``
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd

from .config import LineageConfig, set_random_seeds
from .lineages import (
    assign_daughters,
    assign_mothers_after_daughters,
    build_lineage_event_skeleton,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Path / output helpers
# ---------------------------------------------------------------------


def ensure_lineage_output_dir(output_path: str | Path) -> Path:
    """Create and return the lineage output directory."""
    out_dir = Path(output_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def get_bud_parent_assignments_csv(output_dir: str | Path) -> Path:
    """Canonical Step 6 lineage-assignment CSV path."""
    return Path(output_dir) / "bud_parent_assignments.csv"


def validate_step6_output_ids(
    *,
    lineage_dir: str | Path,
    bud_regions_csv: str | Path,
    cell_regions_csv: str | Path,
) -> tuple[bool, str]:
    """Validate cached Step 6 IDs against current bud/cell region tables.

    This protects cache reuse when region tables were regenerated with different
    TrackPy IDs while Step 6 outputs still come from an older run.
    """
    lineage_dir = Path(lineage_dir)
    assignments_csv = lineage_dir / "bud_parent_assignments.csv"
    predictions_csv = lineage_dir / "mother_assignment_predictions.csv"
    features_csv = lineage_dir / "mother_candidate_features.csv"

    required = [assignments_csv, predictions_csv, features_csv]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        return False, f"missing Step 6 outputs: {missing}"

    bud_df = pd.read_csv(bud_regions_csv)
    cell_df = pd.read_csv(cell_regions_csv)
    if "event_id" not in bud_df.columns:
        return False, f"bud regions missing event_id: {bud_regions_csv}"
    if "cell_id" not in cell_df.columns:
        return False, f"cell regions missing cell_id: {cell_regions_csv}"

    bud_events = set(
        pd.to_numeric(bud_df["event_id"], errors="coerce")
        .dropna()
        .astype(int)
        .tolist()
    )
    cell_ids = set(
        pd.to_numeric(cell_df["cell_id"], errors="coerce")
        .dropna()
        .astype(int)
        .tolist()
    )
    if not bud_events:
        return False, "no event_id values in current bud regions"
    if not cell_ids:
        return False, "no cell_id values in current cell regions"

    assignments = pd.read_csv(assignments_csv)
    if "event_id" not in assignments.columns:
        return False, f"assignments missing event_id: {assignments_csv}"
    assignment_events = set(
        pd.to_numeric(assignments["event_id"], errors="coerce")
        .dropna()
        .astype(int)
        .tolist()
    )
    bad_assignment_events = sorted(assignment_events - bud_events)
    if bad_assignment_events:
        return False, f"assignments contain event_id not in current bud regions: {bad_assignment_events[:10]}"

    if "parent_cell_id" in assignments.columns:
        assignment_parents = set(
            pd.to_numeric(assignments["parent_cell_id"], errors="coerce")
            .dropna()
            .astype(int)
            .tolist()
        )
        bad_assignment_parents = sorted(assignment_parents - cell_ids)
        if bad_assignment_parents:
            return False, f"assignments contain parent_cell_id not in current cell regions: {bad_assignment_parents[:10]}"

    predictions = pd.read_csv(predictions_csv)
    pred_event_col = "event_id" if "event_id" in predictions.columns else None
    pred_parent_col = (
        "predicted_mother_cell_id"
        if "predicted_mother_cell_id" in predictions.columns
        else ("parent_cell_id" if "parent_cell_id" in predictions.columns else None)
    )
    if pred_event_col is None or pred_parent_col is None:
        return False, f"predictions missing required columns: {predictions_csv}"

    pred_events = set(
        pd.to_numeric(predictions[pred_event_col], errors="coerce")
        .dropna()
        .astype(int)
        .tolist()
    )
    bad_pred_events = sorted(pred_events - bud_events)
    if bad_pred_events:
        return False, f"predictions contain event_id not in current bud regions: {bad_pred_events[:10]}"

    pred_parents = set(
        pd.to_numeric(predictions[pred_parent_col], errors="coerce")
        .dropna()
        .astype(int)
        .tolist()
    )
    bad_pred_parents = sorted(pred_parents - cell_ids)
    if bad_pred_parents:
        return False, f"predictions contain mother cell IDs not in current cell regions: {bad_pred_parents[:10]}"

    features = pd.read_csv(features_csv)
    if "event_id" not in features.columns or "candidate_cell_id" not in features.columns:
        return False, f"features missing required columns: {features_csv}"
    feature_events = set(
        pd.to_numeric(features["event_id"], errors="coerce")
        .dropna()
        .astype(int)
        .tolist()
    )
    bad_feature_events = sorted(feature_events - bud_events)
    if bad_feature_events:
        return False, f"features contain event_id not in current bud regions: {bad_feature_events[:10]}"

    feature_cells = set(
        pd.to_numeric(features["candidate_cell_id"], errors="coerce")
        .dropna()
        .astype(int)
        .tolist()
    )
    bad_feature_cells = sorted(feature_cells - cell_ids)
    if bad_feature_cells:
        return False, f"features contain candidate_cell_id not in current cell regions: {bad_feature_cells[:10]}"

    return True, "step6 ids consistent with current regions"


def log_mother_cue_movie_source(
    config: LineageConfig,
    input_movie: str | Path,
) -> None:
    """Log which movie will be used for mother image cues, if configured."""
    cue_movie = (config.mother_image_movie or "").strip() or None
    if not cue_movie:
        logger.info(
            "Lineage: no explicit mother cue movie configured; using segmentation movie fallback: %r",
            input_movie,
        )
        return

    cue_effective = os.path.expandvars(os.path.expanduser(cue_movie))
    logger.info(
        "Lineage: mother cue TIFF (effective path): %r; config value: %r; segmentation fallback: %r",
        cue_effective,
        cue_movie,
        input_movie,
    )


# ---------------------------------------------------------------------
# Input table construction
# ---------------------------------------------------------------------


def build_lineage_events_table(
    bud_regions_csv: str | Path,
) -> pd.DataFrame:
    """Build the one-row-per-event lineage table used by downstream stages."""
    return build_lineage_event_skeleton(
        str(bud_regions_csv),
        lineage_col="lineage_id",
    )


# ---------------------------------------------------------------------
# Stage config forwarding
# ---------------------------------------------------------------------


def collect_daughter_stage_inputs(config: LineageConfig) -> dict[str, Any]:
    """Return only the daughter-stage arguments needed by ``assign_daughters``."""
    return {
        "daughter_future_frames": config.daughter_future_frames,
        "daughter_max_frame_offset": config.daughter_max_frame_offset,
        "daughter_max_bbox_dist": config.daughter_max_bbox_dist,
        "daughter_k_nearest": config.daughter_k_nearest,
        "daughter_max_centroid_dist": config.daughter_max_centroid_dist,
        "daughter_max_final_candidates": config.daughter_max_final_candidates,
        "min_mean_overlap": config.min_mean_overlap,
        "min_max_overlap": config.min_max_overlap,
        "max_mean_boundary_dist": config.max_mean_boundary_dist,
        "exclusive_daughter_assignment": config.exclusive_daughter_assignment,
    }


def collect_mother_stage_inputs(
    config: LineageConfig,
    input_movie: str | Path,
    pipeline_mode: str = "inference",
) -> dict[str, Any]:
    """
    Return the mother-stage arguments needed by ``assign_mothers_after_daughters``.

    This function exists so Step 6 stays focused on data flow and outputs rather
    than hundreds of lines of inline parameter forwarding.
    """
    return {
        "lineage_col": "lineage_id",
        "overwrite_event_parent_with_lineage_parent": True,
        "input_movie": str(input_movie),
        "mother_birth_frames": config.mother_birth_frames,
        "min_mother_cell_age_frames": config.min_mother_cell_age_frames,
        "max_final_candidates": config.max_final_candidates,
        "candidate_generation_mode": config.candidate_generation_mode,
        "candidate_frame_pad": config.candidate_frame_pad,
        "mother_candidate_band_dilation_iters": config.mother_candidate_band_dilation_iters,
        "mother_candidate_band_scale_from_bud_equivalent_radius": (
            config.mother_candidate_band_scale_from_bud_equivalent_radius
        ),
        "mother_candidate_band_dilation_cap_iters": config.mother_candidate_band_dilation_cap_iters,
        "mother_image_movie": config.mother_image_movie,
        "mother_image_enable": config.mother_image_enable,
        "mother_image_channel_index": config.mother_image_channel_index,
        "bud_motion_future_frames": config.bud_motion_future_frames,
        "model_bundle_path": config.model_bundle_path,
        "pretrained_bundles_dir": config.pretrained_bundles_dir,
        "mother_model_type": config.mother_model_type,
        "model_name": config.model_name,
        "feature_set": config.feature_set,
        "candidate_filter": config.candidate_filter,
        "pipeline_mode": str(pipeline_mode),
        "mother_export_candidate_cues_long": config.mother_export_candidate_cues_long,
    }


# ---------------------------------------------------------------------
# Stage runners
# ---------------------------------------------------------------------


def run_daughter_assignment_stage(
    bud_regions_csv: str | Path,
    bud_masks_npz: str | Path,
    cell_regions_csv: str | Path,
    cell_masks_npz: str | Path,
    lineage_events_df: pd.DataFrame,
    config: LineageConfig,
) -> pd.DataFrame:
    """Run the daughter-assignment stage and return the enriched event table."""
    return assign_daughters(
        bud_regions_csv=str(bud_regions_csv),
        bud_masks_npz=str(bud_masks_npz),
        cell_regions_csv=str(cell_regions_csv),
        cell_masks_npz=str(cell_masks_npz),
        parent_df=lineage_events_df,
        output_csv=None,
        **collect_daughter_stage_inputs(config),
    )


def run_mother_assignment_stage(
    daughter_assigned_df: pd.DataFrame,
    bud_regions_csv: str | Path,
    bud_masks_npz: str | Path,
    cell_regions_csv: str | Path,
    cell_masks_npz: str | Path,
    input_movie: str | Path,
    assignments_csv: str | Path,
    config: LineageConfig,
    pipeline_mode: str = "inference",
) -> pd.DataFrame:
    """Run the mother-assignment stage and write final Step 6 lineage assignments."""
    return assign_mothers_after_daughters(
        daughter_assigned_df,
        bud_regions_csv=str(bud_regions_csv),
        bud_masks_npz=str(bud_masks_npz),
        cell_regions_csv=str(cell_regions_csv),
        cell_masks_npz=str(cell_masks_npz),
        output_csv=str(assignments_csv),
        **collect_mother_stage_inputs(config, input_movie, pipeline_mode=pipeline_mode),
    )


# ---------------------------------------------------------------------
# Public Step 6 entry point
# ---------------------------------------------------------------------


def track_lineages(
    bud_regions_csv: str | Path,
    bud_masks_npz: str | Path,
    cell_regions_csv: str | Path,
    cell_masks_npz: str | Path,
    input_movie: str | Path,
    output_path: str | Path | None = None,
    config: LineageConfig | None = None,
    seed: int = 42,
    pipeline_mode: str = "inference",
) -> tuple[pd.DataFrame, None]:
    """
    Run Step 6 lineage tracking.

    Inputs
    ------
    bud_regions_csv, bud_masks_npz :
        Bud region table and masks from earlier pipeline steps.
    cell_regions_csv, cell_masks_npz :
        Cell region table and masks from earlier pipeline steps.
    input_movie :
        Segmentation-aligned movie path used as fallback cue source.
    output_path :
        Directory where Step 6 writes lineage outputs.
    config :
        ``LineageConfig`` controlling daughter and mother stages.

    Outputs
    -------
    Returns ``(lineage_df, None)`` for pipeline compatibility.
    Writes ``bud_parent_assignments.csv`` under ``output_path``.
    """
    set_random_seeds(seed)
    config = config or LineageConfig()

    if output_path is None:
        raise ValueError("output_path must be provided")

    output_dir = ensure_lineage_output_dir(output_path)
    assignments_csv = get_bud_parent_assignments_csv(output_dir)

    log_mother_cue_movie_source(config, input_movie)

    logger.info("Lineage Step 6: building event table")
    lineage_events_df = build_lineage_events_table(bud_regions_csv)

    logger.info("Lineage Step 6: assigning daughters")
    daughter_assigned_df = run_daughter_assignment_stage(
        bud_regions_csv=bud_regions_csv,
        bud_masks_npz=bud_masks_npz,
        cell_regions_csv=cell_regions_csv,
        cell_masks_npz=cell_masks_npz,
        lineage_events_df=lineage_events_df,
        config=config,
    )

    logger.info("Lineage Step 6: assigning mothers")
    lineage_df = run_mother_assignment_stage(
        daughter_assigned_df=daughter_assigned_df,
        bud_regions_csv=bud_regions_csv,
        bud_masks_npz=bud_masks_npz,
        cell_regions_csv=cell_regions_csv,
        cell_masks_npz=cell_masks_npz,
        input_movie=input_movie,
        assignments_csv=assignments_csv,
        config=config,
        pipeline_mode=pipeline_mode,
    )

    return lineage_df, None