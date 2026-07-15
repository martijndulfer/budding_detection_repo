"""Intersect TAP v2 detection masks with best-matching production masks per frame."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from pipeline.lineages.mother_assignment.features.interpretable_v2 import get_npz_mask, load_npz

logger = logging.getLogger(__name__)


def _mask_key(detection_id: Any) -> str:
    if isinstance(detection_id, str) and detection_id.lower().startswith("d"):
        return detection_id if detection_id.startswith("d") else f"d{detection_id[1:]}"
    return f"d{int(detection_id)}"


def _parse_detection_index(detection_id: Any) -> int:
    text = str(detection_id).strip()
    if text.lower().startswith("d"):
        text = text[1:]
    return int(float(text))


def _infer_canvas_shape(*dfs: pd.DataFrame) -> tuple[int, int]:
    max_y = max(int(df["y1"].max()) for df in dfs)
    max_x = max(int(df["x1"].max()) for df in dfs)
    return max_y + 2, max_x + 2


def _rasterize_row(
    row: pd.Series,
    mask_crop: np.ndarray,
    *,
    height: int,
    width: int,
) -> np.ndarray:
    """Place a bbox crop mask into a full-frame boolean canvas."""
    canvas = np.zeros((height, width), dtype=bool)
    y0, y1 = int(row["y0"]), int(row["y1"])
    x0, x1 = int(row["x0"]), int(row["x1"])
    crop = np.asarray(mask_crop).astype(bool)
    expected = (y1 - y0, x1 - x0)
    if crop.shape != expected:
        fixed = np.zeros(expected, dtype=bool)
        h = min(crop.shape[0], expected[0])
        w = min(crop.shape[1], expected[1])
        fixed[:h, :w] = crop[:h, :w]
        crop = fixed
    canvas[y0:y1, x0:x1] = crop
    return canvas


def _crop_from_canvas(canvas: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Tight bbox crop around True pixels; returns uint8 crop and geometry dict."""
    if not canvas.any():
        return np.zeros((1, 1), dtype=np.uint8), {
            "area": 0.0,
            "x": float("nan"),
            "y": float("nan"),
            "y0": 0.0,
            "y1": 1.0,
            "x0": 0.0,
            "x1": 1.0,
        }
    ys, xs = np.where(canvas)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = canvas[y0:y1, x0:x1].astype(np.uint8)
    cy, cx = ndi.center_of_mass(crop)
    return crop, {
        "area": float(crop.sum()),
        "x": float(cx),
        "y": float(cy),
        "y0": float(y0),
        "y1": float(y1),
        "x0": float(x0),
        "x1": float(x1),
    }


def intersect_tap_with_production_masks(
    *,
    tap_regions_csv: str | Any,
    tap_masks_npz: str | Any,
    prod_regions_csv: str | Any,
    prod_masks_npz: str | Any,
    min_intersection_area: int = 1,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    """
    Keep TAP ``regions.csv`` tracks; replace each detection mask with the intersection
    of the TAP mask and the same-frame production mask with largest overlap.
    """
    tap_regions = pd.read_csv(tap_regions_csv).copy()
    prod_regions = pd.read_csv(prod_regions_csv)
    tap_npz = load_npz(Path(tap_masks_npz))
    prod_npz = load_npz(Path(prod_masks_npz))

    height, width = _infer_canvas_shape(tap_regions, prod_regions)
    prod_by_frame: dict[int, list[pd.Series]] = {}
    for _, row in prod_regions.iterrows():
        prod_by_frame.setdefault(int(row["frame"]), []).append(row)

    out_masks: dict[str, np.ndarray] = {}
    stats = {
        "n_detections": int(len(tap_regions)),
        "n_intersected": 0,
        "n_fallback_tap": 0,
        "n_empty": 0,
        "n_no_prod_in_frame": 0,
        "mean_intersection_over_tap_area": 0.0,
    }
    intersection_ratios: list[float] = []

    for idx, tap_row in tap_regions.iterrows():
        det_key = _mask_key(tap_row["detection_id"])
        frame = int(tap_row["frame"])
        tap_crop = get_npz_mask(tap_npz, _parse_detection_index(tap_row["detection_id"]))
        tap_canvas = _rasterize_row(tap_row, tap_crop, height=height, width=width)
        tap_area = int(tap_canvas.sum())

        prod_rows = prod_by_frame.get(frame, [])
        if not prod_rows:
            stats["n_no_prod_in_frame"] += 1
            stats["n_fallback_tap"] += 1
            out_masks[det_key] = np.asarray(tap_crop).astype(np.uint8)
            continue

        best_area = 0
        best_canvas: Optional[np.ndarray] = None
        best_prod_id: Optional[str] = None
        for prod_row in prod_rows:
            prod_crop = get_npz_mask(prod_npz, _parse_detection_index(prod_row["detection_id"]))
            prod_canvas = _rasterize_row(prod_row, prod_crop, height=height, width=width)
            inter = tap_canvas & prod_canvas
            inter_area = int(inter.sum())
            if inter_area > best_area:
                best_area = inter_area
                best_canvas = inter
                best_prod_id = str(prod_row["detection_id"])

        if best_canvas is None or best_area < min_intersection_area:
            stats["n_fallback_tap"] += 1
            out_masks[det_key] = np.asarray(tap_crop).astype(np.uint8)
            continue

        crop, geom = _crop_from_canvas(best_canvas)
        out_masks[det_key] = crop
        if geom["area"] <= 0:
            stats["n_empty"] += 1
        else:
            stats["n_intersected"] += 1
            if tap_area > 0:
                intersection_ratios.append(best_area / tap_area)

        for col in ("area", "x", "y", "y0", "y1", "x0", "x1"):
            tap_regions.at[idx, col] = geom[col]
        tap_regions.at[idx, "matched_prod_detection_id"] = best_prod_id
        tap_regions.at[idx, "intersection_area"] = float(best_area)

    if intersection_ratios:
        stats["mean_intersection_over_tap_area"] = float(np.mean(intersection_ratios))
    stats["intersection_ratio_median"] = (
        float(np.median(intersection_ratios)) if intersection_ratios else float("nan")
    )
    return tap_regions, out_masks, stats


def write_intersected_bud_artifacts(
    *,
    tap_regions_csv: str | Any,
    tap_masks_npz: str | Any,
    prod_regions_csv: str | Any,
    prod_masks_npz: str | Any,
    out_annotations_dir: str | Any,
    out_budding_dir: str | Any,
) -> dict[str, Any]:
    """Write intersected ``regions.csv``, masks NPZ, and ``budding_annotations.csv``."""
    from pathlib import Path

    from pipeline.metrics import summarize_events

    out_annotations_dir = Path(out_annotations_dir)
    out_budding_dir = Path(out_budding_dir)
    out_annotations_dir.mkdir(parents=True, exist_ok=True)
    out_budding_dir.mkdir(parents=True, exist_ok=True)

    regions, masks, stats = intersect_tap_with_production_masks(
        tap_regions_csv=tap_regions_csv,
        tap_masks_npz=tap_masks_npz,
        prod_regions_csv=prod_regions_csv,
        prod_masks_npz=prod_masks_npz,
    )

    regions_path = out_annotations_dir / "regions.csv"
    regions.to_csv(regions_path, index=False)

    masks_path = out_budding_dir / "budding_regions_detection_masks.npz"
    np.savez_compressed(masks_path, **masks)

    active = regions[regions["event_id"].notna()].copy()
    budding_df = summarize_events(active)
    budding_path = out_annotations_dir / "budding_annotations.csv"
    budding_df.to_csv(budding_path, index=False)

    summary = {
        "regions_csv": str(regions_path),
        "masks_npz": str(masks_path),
        "budding_annotations_csv": str(budding_path),
        "n_events": int(active["event_id"].nunique()),
        **stats,
    }
    logger.info(
        "Intersect masks %s: %d/%d intersected, fallback=%d, mean|∩|/tap=%.3f",
        out_annotations_dir.parent.name,
        stats["n_intersected"],
        stats["n_detections"],
        stats["n_fallback_tap"],
        stats.get("mean_intersection_over_tap_area", 0.0),
    )
    return summary
