"""
Step 7: Visualization outputs for lineage and segmentation results.

This step is a *downstream visualization* step: it does not change any lineage
assignments. It reads already-produced pipeline outputs (regions, masks, and the
mother/daughter assignment CSV) and writes overlay movies for qualitative review.

Outputs (written under ``output_path``)
--------------------------------------
- ``lineage_overlay.tif``:
  Stable color per cell lineage (mother/daughter/bud share a palette key).
- ``lineage_event_timeline_overlay.tif``:
  Color per budding event id; mother cells switch color at each new bud event.
- ``lineage_event_timeline_mother_daughter_overlay.tif``:
  Same as the event timeline overlay, but restricted to events where both mother
  and daughter were assigned.
- ``segmentation_overlay.tif`` (optional):
  Tints Cellpose segmentation ``cell_id`` masks with stable colors.
- ``representative_15_cell_raster_pred_only.png``:
  BudFinder-style raster of predicted budding events (no ground truth).
- ``predictions_by_confidence_bin.png``:
  Event counts grouped by model margin/confidence bin.
- ``mother_assignment_metrics/``:
  Pipeline-aligned bud/cell metrics and margin summaries.

Frame indexing
--------------
Pipeline region tables use 1-based ``frame`` values. Overlay renderers therefore
use ``frame_base_in_regions=1`` (frame 1 corresponds to movie index 0).
"""

import logging
from pathlib import Path

from .config import LineageConfig, set_random_seeds
from .visualize_lineages import create_lineage_event_timeline_overlay, create_lineage_overlay_2
from .visualize_mother_assignment import write_mother_assignment_visualizations
from .visualize_segmentation import event_visualisation as visualize_segmentation_overlay

logger = logging.getLogger(__name__)


def visualize_lineages(
    input_movie: str | Path,
    bud_regions_csv: str | Path,
    bud_masks_npz: str | Path,
    cell_regions_csv: str | Path,
    cell_masks_npz: str | Path,
    bud_parent_csv: str | Path,
    output_path: str | Path | None = None,
    config: LineageConfig | None = None,
    seed: int = 42,
    save_segmentation_overlay: bool = True,
    lineage_dir: str | Path | None = None,
    mother_model_id: str | None = None,
    mother_feature_set: str | None = None,
    frame_interval_min: float = 5.0,
    n_representative_cells: int = 15,
) -> dict:
    """
    Build ``lineage_overlay.tif`` using ``create_lineage_overlay_2``.

    If ``save_segmentation_overlay`` is True, also writes ``segmentation_overlay.tif``
    by tinting all Cellpose cells from ``cell_regions_csv`` / ``cell_masks_npz``.

    Returns:
        Dict with ``lineage_overlay``, ``lineage_event_timeline_overlay``,
        ``lineage_event_timeline_mother_daughter_overlay`` (same as timeline but
        only events with both mother and daughter assigned), and optionally
        ``segmentation_overlay``.
    """
    set_random_seeds(seed)

    if config is None:
        config = LineageConfig()

    if output_path is None:
        raise ValueError("output_path must be provided")

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    lineage_overlay_path = output_path / "lineage_overlay.tif"
    event_timeline_overlay_path = output_path / "lineage_event_timeline_overlay.tif"
    event_timeline_md_overlay_path = (
        output_path / "lineage_event_timeline_mother_daughter_overlay.tif"
    )
    segmentation_overlay_path = output_path / "segmentation_overlay.tif"

    results = {}

    if lineage_overlay_path.exists():
        logger.info(f"Skipping lineage overlay (exists): {lineage_overlay_path}")
    else:
        logger.info("Creating lineage overlay visualization...")
        create_lineage_overlay_2(
            movie_path=str(input_movie),
            bud_regions_csv=str(bud_regions_csv),
            bud_masks_npz=str(bud_masks_npz),
            cell_regions_csv=str(cell_regions_csv),
            cell_masks_npz=str(cell_masks_npz),
            bud_parent_csv=str(bud_parent_csv),
            output_path=str(lineage_overlay_path),
            fps=getattr(config, "fps", 10),
            alpha_cell=getattr(config, "alpha_cell", 0.20),
            alpha_bud=getattr(config, "alpha_bud", 0.45),
            outline_thickness=getattr(config, "outline_thickness", 1),
            frame_base_in_regions=1,
        )
    results["lineage_overlay"] = str(lineage_overlay_path)

    if event_timeline_overlay_path.exists():
        logger.info(f"Skipping event timeline overlay (exists): {event_timeline_overlay_path}")
    else:
        logger.info("Creating lineage event timeline overlay (per-event colors)...")
        create_lineage_event_timeline_overlay(
            movie_path=str(input_movie),
            bud_regions_csv=str(bud_regions_csv),
            bud_masks_npz=str(bud_masks_npz),
            cell_regions_csv=str(cell_regions_csv),
            cell_masks_npz=str(cell_masks_npz),
            bud_parent_csv=str(bud_parent_csv),
            output_path=str(event_timeline_overlay_path),
            fps=getattr(config, "fps", 10),
            alpha_cell=getattr(config, "alpha_cell", 0.20),
            alpha_bud=getattr(config, "alpha_bud", 0.45),
            outline_thickness=getattr(config, "outline_thickness", 1),
            frame_base_in_regions=1,
        )
    results["lineage_event_timeline_overlay"] = str(event_timeline_overlay_path)

    if event_timeline_md_overlay_path.exists():
        logger.info(
            f"Skipping mother+daughter timeline overlay (exists): {event_timeline_md_overlay_path}"
        )
    else:
        logger.info(
            "Creating lineage event timeline overlay (mother + daughter assigned only)..."
        )
        create_lineage_event_timeline_overlay(
            movie_path=str(input_movie),
            bud_regions_csv=str(bud_regions_csv),
            bud_masks_npz=str(bud_masks_npz),
            cell_regions_csv=str(cell_regions_csv),
            cell_masks_npz=str(cell_masks_npz),
            bud_parent_csv=str(bud_parent_csv),
            output_path=str(event_timeline_md_overlay_path),
            fps=getattr(config, "fps", 10),
            alpha_cell=getattr(config, "alpha_cell", 0.20),
            alpha_bud=getattr(config, "alpha_bud", 0.45),
            outline_thickness=getattr(config, "outline_thickness", 1),
            events_with_mother_and_daughter_only=True,
            frame_base_in_regions=1,
        )
    results["lineage_event_timeline_mother_daughter_overlay"] = str(
        event_timeline_md_overlay_path
    )

    if save_segmentation_overlay:
        if segmentation_overlay_path.exists():
            logger.info(f"Skipping segmentation overlay (exists): {segmentation_overlay_path}")
        else:
            logger.info("Creating segmentation overlay visualization...")
            visualize_segmentation_overlay(
                regions_csv=str(cell_regions_csv),
                masks_npz=str(cell_masks_npz),
                movie_tif=str(input_movie),
                out_path=str(segmentation_overlay_path),
                alpha=getattr(config, "alpha_cell", 0.20),
                min_event_id=0,
                frame_base_in_regions=1,
            )
        results["segmentation_overlay"] = str(segmentation_overlay_path)

    if lineage_dir is not None:
        ma_figures = write_mother_assignment_visualizations(
            lineage_dir=Path(lineage_dir),
            output_dir=output_path,
            cell_regions_csv=Path(cell_regions_csv),
            model_id=str(mother_model_id or config.mother_model_type),
            feature_set=str(mother_feature_set or config.feature_set or ""),
            frame_interval_min=frame_interval_min,
            n_representative_cells=n_representative_cells,
        )
        results.update(ma_figures)

    return results