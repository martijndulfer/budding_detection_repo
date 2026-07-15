"""Annotation overlays for seeded-detail sweep trials."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from skimage import measure
from pipeline.bud_event_labels import export_pipeline_event_labels
from pipeline.compare_annotations_to_tracks import compare_bud_matches, tp_event_ids_from_matches
from pipeline.validation_paths import resolve_manual_bud_events_csv

logger = logging.getLogger(__name__)


def _normalize_feature_frame(feature_frame: np.ndarray) -> np.ndarray:
    frame = np.asarray(feature_frame, dtype=np.float32)
    lo, hi = float(frame.min()), float(frame.max())
    if hi <= lo:
        return np.zeros_like(frame, dtype=np.float32)
    return (frame - lo) / (hi - lo)


def _draw_mask_contour(ax, mask: np.ndarray, *, color: str, label: str) -> None:
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return
    contours = measure.find_contours(mask.astype(float), 0.5)
    for contour in contours:
        ax.plot(contour[:, 1], contour[:, 0], color=color, linewidth=1.2, label=label)
        label = "_nolegend_"


def _save_overlay_png(
    *,
    out_path: Path,
    feature_frame: np.ndarray,
    seed_mask: np.ndarray | None,
    final_mask: np.ndarray | None,
    title: str,
    manual_xy: tuple[float, float] | None = None,
    event_id: int | None = None,
    detection_id: str | None = None,
    label: str | None = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(_normalize_feature_frame(feature_frame), cmap="gray")
    if seed_mask is not None:
        _draw_mask_contour(ax, seed_mask, color="cyan", label="seed")
    if final_mask is not None:
        _draw_mask_contour(ax, final_mask, color="lime", label="final")
    if manual_xy is not None:
        ax.add_patch(
            Circle(
                (manual_xy[0], manual_xy[1]),
                radius=4.0,
                fill=False,
                edgecolor="yellow",
                linewidth=1.5,
                label="manual",
            )
        )
    subtitle_parts = []
    if label:
        subtitle_parts.append(label.upper())
    if event_id is not None:
        subtitle_parts.append(f"event={event_id}")
    if detection_id is not None:
        subtitle_parts.append(f"det={detection_id}")
    ax.set_title(f"{title}\n" + " | ".join(subtitle_parts))
    ax.axis("off")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _load_feature_stack(features_npz: Path, feature_channel_1based: int) -> np.ndarray:
    features = np.load(features_npz)["features"]
    idx = int(feature_channel_1based) - 1
    if idx < 0 or idx >= features.shape[1]:
        raise ValueError(
            f"feature_channel {feature_channel_1based} (1-based) out of range for {features.shape}"
        )
    return np.asarray(features[:, idx, :, :], dtype=np.float32)


def save_bud_annotation_overlays(
    *,
    movie: str,
    trial_movie_dir: Path,
    production_eval_dir: Path,
    feature_channel: int,
    max_dist: float,
    max_dt: float,
    overlay_max_tp: int = 50,
    seed_masks_npy: Path | None = None,
) -> dict[str, Any]:
    """
    Save PNG overlays under ``trial_movie_dir/annotation_overlays/<movie>/``.

    Saves all FP/FN overlays and up to ``overlay_max_tp`` TP samples.
    """
    trial_movie_dir = Path(trial_movie_dir)
    production_eval_dir = Path(production_eval_dir)
    out_dir = trial_movie_dir / "annotation_overlays" / movie
    out_dir.mkdir(parents=True, exist_ok=True)

    budding_npy = trial_movie_dir / "budding_regions" / "budding_regions.npy"
    regions_csv = trial_movie_dir / "annotations" / "regions.csv"
    budding_csv = trial_movie_dir / "annotations" / "budding_annotations.csv"
    features_npz = production_eval_dir / "features" / "extracted_features.npz"

    metadata: dict[str, Any] = {
        "movie": movie,
        "overlay_dir": str(out_dir),
        "warnings": [],
        "n_saved": 0,
        "saved_by_label": {"tp": 0, "fp": 0, "fn": 0, "detector_only": 0},
    }

    if not budding_npy.is_file() or not regions_csv.is_file():
        metadata["warnings"].append("Missing budding masks or regions.csv; skipped overlays")
        _write_metadata(out_dir, metadata)
        return metadata

    masks = np.load(budding_npy) > 0
    # Optional seed masks for seeded-detail visualization (detection branch before detail merge).
    seed_stack: np.ndarray | None = None
    if seed_masks_npy is not None and Path(seed_masks_npy).is_file():
        seed_stack = np.load(seed_masks_npy) > 0

    feature_stack: np.ndarray | None = None
    if features_npz.is_file():
        feature_stack = _load_feature_stack(features_npz, feature_channel)
    else:
        metadata["warnings"].append(f"Missing features NPZ: {features_npz}")

    regions = pd.read_csv(regions_csv)
    labeled_df: pd.DataFrame | None = None
    manual_csv = resolve_manual_bud_events_csv(production_eval_dir)
    if manual_csv is not None and manual_csv.is_file() and budding_csv.is_file():
        try:
            labeled_df = export_pipeline_event_labels(
                manual_csv=manual_csv,
                pipeline_events_csv=budding_csv,
                regions_csv=regions_csv,
                movie=movie,
                max_dist=max_dist,
                max_dt=max_dt,
                production_eval_dir=production_eval_dir,
                trial_movie_dir=trial_movie_dir,
            )
        except Exception as exc:
            metadata["warnings"].append(f"Could not export event labels: {exc}")
    else:
        metadata["warnings"].append("Manual labels unavailable; saving detector-only overlays")

    fn_rows: list[dict[str, Any]] = []
    if manual_csv is not None and manual_csv.is_file() and budding_csv.is_file():
        try:
            matches_df, summary = compare_bud_matches(
                movie=movie,
                pipeline_events_csv=budding_csv,
                manual_buds_csv=manual_csv,
                eval_dir=production_eval_dir,
                max_dist=max_dist,
                max_dt=max_dt,
            )
            tp_ids = tp_event_ids_from_matches(matches_df, summary)
            if labeled_df is not None and not labeled_df.empty:
                labeled_df = labeled_df.copy()
                labeled_df["label"] = labeled_df["event_id"].astype(int).map(
                    lambda eid: "tp" if int(eid) in tp_ids else "fp"
                )
            if "manual_event_id" in matches_df.columns:
                matched_manual = set(matches_df["manual_event_id"].dropna().astype(int))
            else:
                matched_manual = set()
            manual_df = pd.read_csv(manual_csv)
            t_col = next((c for c in ("t", "frame", "min_frame", "birth_frame") if c in manual_df.columns), None)
            x_col = next((c for c in ("x", "centroid_x", "X") if c in manual_df.columns), None)
            y_col = next((c for c in ("y", "centroid_y", "Y") if c in manual_df.columns), None)
            id_col = next((c for c in ("event_id", "bud_id", "id") if c in manual_df.columns), None)
            if t_col and x_col and y_col and id_col:
                for _, row in manual_df.iterrows():
                    mid = int(row[id_col])
                    if mid in matched_manual:
                        continue
                    fn_rows.append(
                        {
                            "label": "fn",
                            "frame_zb": int(row[t_col]) - 1,
                            "x": float(row[x_col]),
                            "y": float(row[y_col]),
                            "manual_event_id": mid,
                        }
                    )
        except Exception as exc:
            metadata["warnings"].append(f"Could not compute TP/FP/FN labels: {exc}")

    saved = 0

    if labeled_df is not None and not labeled_df.empty and feature_stack is not None:
        tp_saved = 0
        for label in ("fp", "tp"):
            subset = labeled_df.loc[labeled_df["label"] == label]
            if label == "tp":
                subset = subset.head(int(overlay_max_tp))
            for _, event in subset.iterrows():
                event_id = int(event["event_id"])
                event_regions = regions.loc[regions["event_id"].astype(int) == event_id]
                if event_regions.empty:
                    continue
                row0 = event_regions.iloc[0]
                frame_zb = int(row0["frame"]) - 1
                if frame_zb < 0 or frame_zb >= masks.shape[0]:
                    continue
                det_mask = np.zeros(masks.shape[1:], dtype=bool)
                for _, det in event_regions.iterrows():
                    y0, y1 = int(det["y0"]), int(det["y1"])
                    x0, x1 = int(det["x0"]), int(det["x1"])
                    det_mask[y0:y1, x0:x1] |= masks[frame_zb, y0:y1, x0:x1]
                seed_mask = seed_stack[frame_zb] if seed_stack is not None else None
                out_png = out_dir / f"{label}_event_{event_id:04d}_frame_{frame_zb:04d}.png"
                _save_overlay_png(
                    out_path=out_png,
                    feature_frame=feature_stack[frame_zb],
                    seed_mask=seed_mask,
                    final_mask=det_mask,
                    title=f"{movie} {label.upper()}",
                    event_id=event_id,
                    label=label,
                )
                saved += 1
                metadata["saved_by_label"][label] += 1
                if label == "tp":
                    tp_saved += 1

    if feature_stack is not None:
        for fn in fn_rows:
            frame_zb = int(fn["frame_zb"])
            if frame_zb < 0 or frame_zb >= masks.shape[0]:
                continue
            out_png = out_dir / f"fn_manual_{int(fn['manual_event_id']):04d}_frame_{frame_zb:04d}.png"
            _save_overlay_png(
                out_path=out_png,
                feature_frame=feature_stack[frame_zb],
                seed_mask=seed_stack[frame_zb] if seed_stack is not None else None,
                final_mask=None,
                title=f"{movie} FN",
                manual_xy=(float(fn["x"]), float(fn["y"])),
                label="fn",
            )
            saved += 1
            metadata["saved_by_label"]["fn"] += 1

    if saved == 0 and feature_stack is not None and not regions.empty:
        metadata["warnings"].append("No labeled overlays; saving detector-only sample")
        for _, det in regions.head(min(20, len(regions))).iterrows():
            frame_zb = int(det["frame"]) - 1
            if frame_zb < 0 or frame_zb >= masks.shape[0]:
                continue
            y0, y1 = int(det["y0"]), int(det["y1"])
            x0, x1 = int(det["x0"]), int(det["x1"])
            det_mask = np.zeros(masks.shape[1:], dtype=bool)
            det_mask[y0:y1, x0:x1] |= masks[frame_zb, y0:y1, x0:x1]
            out_png = out_dir / f"detector_{det['detection_id']}_frame_{frame_zb:04d}.png"
            _save_overlay_png(
                out_path=out_png,
                feature_frame=feature_stack[frame_zb],
                seed_mask=seed_stack[frame_zb] if seed_stack is not None else None,
                final_mask=det_mask,
                title=f"{movie} detector",
                detection_id=str(det["detection_id"]),
                label="detector_only",
            )
            saved += 1
            metadata["saved_by_label"]["detector_only"] += 1

    metadata["n_saved"] = int(saved)
    _write_metadata(out_dir, metadata)
    logger.info("Saved %d overlays for %s → %s", saved, movie, out_dir)
    return metadata


def _write_metadata(out_dir: Path, metadata: Mapping[str, Any]) -> None:
    (out_dir / "overlay_metadata.json").write_text(json.dumps(dict(metadata), indent=2), encoding="utf-8")


def save_overlay_tiff_stack(
    *,
    movie: str,
    trial_movie_dir: Path,
    production_eval_dir: Path,
    feature_channel: int,
) -> str | None:
    """Optional RGB overlay TIFF stack (green = final mask)."""
    budding_npy = Path(trial_movie_dir) / "budding_regions" / "budding_regions.npy"
    features_npz = Path(production_eval_dir) / "features" / "extracted_features.npz"
    if not budding_npy.is_file() or not features_npz.is_file():
        return None
    masks = np.load(budding_npy) > 0
    feature_stack = _load_feature_stack(features_npz, feature_channel)
    overlays = []
    for t in range(min(masks.shape[0], feature_stack.shape[0])):
        gray = (_normalize_feature_frame(feature_stack[t]) * 255).astype(np.uint8)
        rgb = np.stack([gray, gray, gray], axis=-1)
        rgb[masks[t], 1] = 255
        overlays.append(rgb)
    out_path = Path(trial_movie_dir) / "annotation_overlays" / movie / "overlay_stack.tif"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imwrite = __import__("tifffile").imwrite
    imwrite(out_path, np.stack(overlays, axis=0), imagej=True)
    return str(out_path)
