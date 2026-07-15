"""
Budding event annotation from binary budding-region movies.

Loads budding_regions.npy (or TIFF), runs extract_regions_from_masks to build
per-detection rows and saves stem_detection_masks.npz beside the budding file.
TrackPy assigns event_id; quality filters select tracks for budding_annotations.csv.
Writes regions.csv (all detections with event_id), budding_visualization.tif, and
other outputs under output_path. The pipeline passes annotations/regions.csv and
the budding-dir npz into lineage tracking.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from tifffile import imread, imwrite, TiffFile

from .config import AnnotationConfig, BudTrackingConfig, set_random_seeds
from .bud_region_extraction import extract_regions_from_masks
from .trackPY_clustering import track_events_trackpy
from .metrics import event_features, summarize_events
from .visualize_budding_events_from_pipeline import event_visualisation
logger = logging.getLogger(__name__)


def budding_annotation_outputs_stale(
    budding_regions_path: str | Path,
    annotation_dir: str | Path,
    detection_masks_npz: str | Path,
) -> tuple[bool, str]:
    """Return whether Step 5 exports should be regenerated from ``budding_regions``."""
    budding_regions_path = Path(budding_regions_path)
    annotation_dir = Path(annotation_dir)
    detection_masks_npz = Path(detection_masks_npz)

    if not budding_regions_path.exists():
        return True, f"{budding_regions_path.name} missing"

    required_outputs = (
        annotation_dir / "budding_annotations.csv",
        annotation_dir / "regions.csv",
        detection_masks_npz,
    )
    missing = [p for p in required_outputs if not p.exists()]
    if missing:
        names = ", ".join(p.name for p in missing)
        return True, f"annotation outputs missing: {names}"

    mask_mtime = budding_regions_path.stat().st_mtime
    for path in required_outputs:
        if path.stat().st_mtime + 1e-6 < mask_mtime:
            return True, f"{path.name} is older than {budding_regions_path.name}"

    return False, ""


def annotate_budding_cells(
    budding_regions: np.ndarray | str | Path | None = None,
    input_movie:TiffFile|str|Path = None,
    output_path: str | Path | None = None,
    config: BudTrackingConfig | AnnotationConfig | None = None,
    seed: int = 42,
    save_visualizations: bool = True,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """
    Annotate budding events from budding-region masks (file path required).

    Returns:
        Tuple of (event summary DataFrame, RGB uint8 movie array) with one summary
        row per kept ``event_id`` and visualization colored by ``event_id``.
    """
    set_random_seeds(seed)

    if config is None:
        config = BudTrackingConfig()

    if budding_regions is None:
        raise ValueError("budding_regions must be provided")

    # Load budding regions
    if isinstance(budding_regions, (str, Path)):
        budding_regions_path = Path(budding_regions)
        logger.info(f"Loading budding regions from {budding_regions_path}")

        if budding_regions_path.suffix == ".npy":
            budding_regions_arr = np.load(budding_regions_path)
        else:
            budding_regions_arr = imread(budding_regions_path)
    else:
        budding_regions_arr = np.asarray(budding_regions)

    budding_regions_arr = budding_regions_arr > 0

    logger.info(f"Budding regions shape: {budding_regions_arr.shape}")

    # If we got a path, use it directly so masks can be saved alongside it
    if isinstance(budding_regions, (str, Path)):
        budding_regions_path = Path(budding_regions_path)
        masks_npz_path = str(
            budding_regions_path.with_name(budding_regions_path.stem + "_detection_masks.npz")
        )
        regions = extract_regions_from_masks(
            budding_regions_path,
            min_area=20,
            frame_base=1,
            save_masks_npz=masks_npz_path,
        )
    else:
        # fallback for in-memory arrays: write temp-free extraction if you adapt extract_regions_from_masks later
        raise ValueError("Current extract_regions_from_masks expects a file path")

    if regions.empty:
        logger.warning("No budding detections extracted; writing empty annotation tables")
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        regions.to_csv(output_path / "regions.csv", index=False)
        budding_df = pd.DataFrame(columns=["event_id"])
        budding_df.to_csv(output_path / "budding_annotations.csv", index=False)
        return budding_df, None

    # Track into events
    regions["event_id"] = track_events_trackpy(
        regions,
        max_dist=int(getattr(config, "max_dist", 7)),
        max_frame_gap=int(getattr(config, "max_frame_gap", 3)),
        max_duration=int(getattr(config, "max_duration", 214)),
        max_area_ratio=float(getattr(config, "max_area_ratio", 4.0)),
        max_area_shrink_ratio=getattr(config, "max_area_shrink_ratio", None),
    )

    # Event-level metrics
    feats = event_features(regions)

    # Keep all events by default, or filter if config has thresholds
    min_duration = getattr(config, "min_duration", 1)
    max_velocity = getattr(config, "max_velocity", np.inf)
    max_area_cv = getattr(config, "max_area_cv", np.inf)

    good = feats[
        (feats["duration"] >= min_duration) &
        (feats["mean_velocity"] <= max_velocity) &
        (feats["area_cv"] <= max_area_cv)
    ]["event_id"]

    regions["event_id_filtered"] = regions["event_id"].where(regions["event_id"].isin(good), np.nan)
    regions_filtered = regions[regions["event_id"].isin(good)].copy()

    members = (
        regions_filtered.reset_index(names="detection_idx")
        .groupby("event_id")["detection_idx"]
        .apply(list)
        .rename("detection_indices")
        .reset_index()
    )

    budding_df = summarize_events(regions_filtered)
    budding_df = budding_df.merge(members, on="event_id", how="left")

    logger.info(f"Found {len(budding_df)} budding events")

    if output_path is None:
        raise ValueError("output_path must be provided")

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    regions_csv_path = output_path / "regions.csv"
    visualization_path = output_path / "budding_visualization.tif"

    regions.to_csv(regions_csv_path, index=False)

    visualization: np.ndarray | None = None
    if save_visualizations:
        visualization = event_visualisation(
            regions_csv=str(regions_csv_path),
            masks_npz=masks_npz_path,
            movie_tif=str(input_movie),
            out_path=str(visualization_path),
            alpha=getattr(config, "alpha", 0.45),
        )
        imwrite(visualization_path, visualization)

    budding_df.to_csv(output_path / "budding_annotations.csv", index=False)

    logger.info(
        "Wrote %d detections to %s and detection masks to %s",
        len(regions),
        regions_csv_path,
        masks_npz_path,
    )

    return budding_df, visualization


def filter_budding_by_confidence(
    budding_df: pd.DataFrame,
    min_duration: int = 1,
    max_gap: int = 3,
) -> pd.DataFrame:
    """Filter budding summary rows by minimum duration and maximum frame gap."""
    filtered = budding_df[
        (budding_df["duration"] >= min_duration) &
        (budding_df["max_gap"] <= max_gap)
    ].copy()

    logger.info(f"Filtered {len(budding_df)} -> {len(filtered)} budding events")
    return filtered
