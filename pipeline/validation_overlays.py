"""Beamer-ready validation overlays: full-movie MP4s and categorized event crops."""

from __future__ import annotations

import colorsys
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tifffile import imread

from pipeline.lineages.mother_assignment.features.interpretable_v2 import load_npz
from pipeline.step8_validation import step8_output_dir
from pipeline.visualize_lineages import (
    apply_crop_overlay,
    build_crop_mask_cache,
    build_frame_track_lookup,
    normalize_detection_key,
    to_rgb_frame,
)

logger = logging.getLogger(__name__)

EVENT_CATEGORIES: tuple[str, ...] = (
    "correct_bud_and_mother",
    "missed_bud",
    "bud_ok_mother_wrong",
    "mother_not_in_candidates",
)

_CATEGORY_LABELS: dict[str, str] = {
    "correct_bud_and_mother": "Correct bud + mother",
    "missed_bud": "Missed bud",
    "bud_ok_mother_wrong": "Bud OK, wrong mother",
    "mother_not_in_candidates": "Mother not in candidates",
}


def _frame_to_index(frame: int, n_frames: int) -> int | None:
    if 0 <= int(frame) < int(n_frames):
        return int(frame)
    if 0 <= int(frame) - 1 < int(n_frames):
        return int(frame) - 1
    return None


def _crop_slices(
    *,
    h: int,
    w: int,
    points_xy: list[tuple[float, float]],
    pad: int = 28,
) -> tuple[slice, slice]:
    if not points_xy:
        return slice(0, h), slice(0, w)
    xs = [float(x) for x, _ in points_xy if np.isfinite(float(x))]
    ys = [float(y) for _, y in points_xy if np.isfinite(float(y))]
    if not xs or not ys:
        return slice(0, h), slice(0, w)
    x0 = max(0, int(np.floor(min(xs))) - pad)
    x1 = min(w, int(np.ceil(max(xs))) + pad + 1)
    y0 = max(0, int(np.floor(min(ys))) - pad)
    y1 = min(h, int(np.ceil(max(ys))) + pad + 1)
    return slice(y0, y1), slice(x0, x1)


def _load_rgb_stack(path: Path) -> np.ndarray:
    stack = np.asarray(imread(str(path)))
    if stack.ndim == 2:
        stack = stack[np.newaxis, ...]
    elif stack.ndim == 4:
        stack = stack[..., 0]
    if stack.ndim == 3 and stack.shape[-1] in (3, 4):
        if stack.shape[0] <= 4 and stack.shape[0] < min(stack.shape[1], stack.shape[2]):
            stack = np.moveaxis(stack, -1, 0)
        frames = []
        for t in range(stack.shape[0]):
            frames.append(to_rgb_frame(stack[t]))
        stack = np.stack(frames, axis=0)
    elif stack.ndim == 3:
        frames = [to_rgb_frame(stack[t]) for t in range(stack.shape[0])]
        stack = np.stack(frames, axis=0)
    else:
        raise ValueError(f"Unsupported movie shape: {stack.shape}")
    return stack.astype(np.uint8, copy=False)



def _draw_circle(
    rgb: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    color: tuple[int, int, int],
    thickness: int = 3,
) -> None:
    """Draw a visible circle outline in-place."""
    if not (np.isfinite(cx) and np.isfinite(cy) and np.isfinite(radius)):
        return
    yy, xx = np.ogrid[: rgb.shape[0], : rgb.shape[1]]
    dist = np.sqrt((xx - float(cx)) ** 2 + (yy - float(cy)) ** 2)
    r = max(4.0, float(radius))
    t = max(2, int(thickness))
    ring = (dist >= r - t) & (dist <= r + t)
    rgb[ring] = color


def bright_track_color(i: int) -> tuple[int, int, int]:
    """High-saturation colours that stay visible on grey microscopy backgrounds."""
    hue = (i * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
    return (int(r * 255), int(g * 255), int(b * 255))


def _build_event_color_map(event_ids: list[int]) -> dict[int, tuple[int, int, int]]:
    return {eid: bright_track_color(i) for i, eid in enumerate(sorted(event_ids))}


def _anchor_bud_match_lookup(
    bud_matches_df: pd.DataFrame,
) -> tuple[dict[int, bool], dict[int, int]]:
    """Map anchor_id -> bud matched flag and matched pipeline event_id."""
    df = bud_matches_df.copy()
    if "anchor_id" not in df.columns and "anchor_index" in df.columns:
        df = df.rename(columns={"anchor_index": "anchor_id"})
    matched_by_anchor: dict[int, bool] = {}
    event_by_anchor: dict[int, int] = {}
    for _, row in df.iterrows():
        if pd.isna(row.get("anchor_id")):
            continue
        aid = int(row["anchor_id"])
        is_matched = bool(row.get("matched", False))
        matched_by_anchor[aid] = is_matched
        ev = row.get("pipeline_event_id")
        if is_matched and pd.notna(ev):
            event_by_anchor[aid] = int(float(ev))
    return matched_by_anchor, event_by_anchor


def _bud_match_status_color(matched: bool) -> tuple[int, int, int]:
    """Green when manual bud anchor matches a pipeline event; red otherwise."""
    return (0, 255, 0) if matched else (255, 0, 0)


def _manual_status_color(row: pd.Series) -> tuple[int, int, int]:
    """Green for correct bud+mother; red for wrong, missed, or recall failure."""
    if str(row.get("category")) == "correct_bud_and_mother":
        return (0, 255, 0)
    return (255, 0, 0)


def _draw_manual_annotation_circles(rgb: np.ndarray, row: pd.Series, *, thickness: int = 4) -> None:
    """Draw manual bud (match colour) and mother (mother correctness) circles."""
    bud_color = _bud_match_status_color(bool(row.get("matched_bud", False)))
    mother_color = _manual_status_color(row)
    bud_r = float(row.get("bud_radius_px", 12.0))
    mother_r = float(row.get("mother_radius_px", 16.0))
    if np.isfinite(row.get("manual_bud_x", np.nan)):
        _draw_circle(rgb, row["manual_bud_x"], row["manual_bud_y"], bud_r, bud_color, thickness=thickness)
    if np.isfinite(row.get("manual_mother_x", np.nan)):
        _draw_circle(
            rgb, row["manual_mother_x"], row["manual_mother_y"], mother_r, mother_color, thickness=thickness
        )


def _draw_prediction_manual_circles(rgb: np.ndarray, row: pd.Series, *, thickness: int = 4) -> None:
    """Green manual bud+mother outlines when prediction correct; red when wrong."""
    outline = _manual_status_color(row)
    bud_r = float(row.get("bud_radius_px", 12.0))
    mother_r = float(row.get("mother_radius_px", 16.0))
    if np.isfinite(row.get("manual_bud_x", np.nan)):
        _draw_circle(rgb, row["manual_bud_x"], row["manual_bud_y"], bud_r, outline, thickness=thickness)
    if np.isfinite(row.get("manual_mother_x", np.nan)):
        _draw_circle(
            rgb, row["manual_mother_x"], row["manual_mother_y"], mother_r, outline, thickness=thickness
        )


def _event_mask_color(
    eid: int,
    *,
    event_to_color: dict[int, tuple[int, int, int]],
    event_to_correct: dict[int, bool],
) -> tuple[int, int, int]:
    """Per-event colour when mother is correct; both masks red when wrong."""
    if event_to_correct.get(int(eid), False):
        return event_to_color[int(eid)]
    return (255, 0, 0)


def _anchor_id_column(df: pd.DataFrame) -> str:
    if "anchor_id" in df.columns:
        return "anchor_id"
    if "anchor_index" in df.columns:
        return "anchor_index"
    unnamed = [c for c in df.columns if str(c).strip() == "" or str(c).startswith("Unnamed")]
    if unnamed:
        return unnamed[0]
    return df.columns[0]


def _load_anchors(anchors_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(anchors_csv)
    aid_col = _anchor_id_column(df)
    if aid_col != "anchor_id":
        df = df.rename(columns={aid_col: "anchor_id"})
    if "anchor_index" in df.columns and "anchor_id" not in df.columns:
        df["anchor_id"] = df["anchor_index"]
    df["anchor_id"] = pd.to_numeric(df["anchor_id"], errors="coerce")
    df = df.dropna(subset=["anchor_id"]).copy()
    # Propagated long tables have one row per frame; keep the annotated birth frame.
    if {"t", "annotated_frame"}.issubset(df.columns):
        birth = df["t"].astype(float) == df["annotated_frame"].astype(float)
        if birth.any():
            df = df.loc[birth].copy()
    df = df.drop_duplicates(subset=["anchor_id"], keep="first")
    return df


def classify_anchor_events(
    *,
    anchors_df: pd.DataFrame,
    bud_matches_df: pd.DataFrame,
    scored_df: pd.DataFrame,
) -> pd.DataFrame:
    """Assign each mother-anchored event to one validation overlay category."""
    matches = bud_matches_df.copy()
    if "anchor_id" not in matches.columns and "anchor_index" in matches.columns:
        matches = matches.rename(columns={"anchor_index": "anchor_id"})
    matches["anchor_id"] = pd.to_numeric(matches["anchor_id"], errors="coerce")

    scored = scored_df.copy()
    if "event_id" in scored.columns:
        scored["event_id"] = pd.to_numeric(scored["event_id"], errors="coerce")

    rows: list[dict[str, Any]] = []
    if "annotation_status" in anchors_df.columns:
        mother_mask = anchors_df["annotation_status"].astype(str) == "mother_anchored"
    else:
        mother_mask = pd.Series(True, index=anchors_df.index)
    mother_anchored = anchors_df.loc[mother_mask].copy()

    for _, anchor in mother_anchored.iterrows():
        aid = int(anchor["anchor_id"])
        match_row = matches.loc[matches["anchor_id"] == aid]
        matched = False
        pipeline_event_id = None
        if not match_row.empty:
            matched = bool(match_row.iloc[0].get("matched", False))
            ev = match_row.iloc[0].get("pipeline_event_id")
            if pd.notna(ev):
                pipeline_event_id = int(float(ev))

        scored_row = pd.DataFrame()
        if pipeline_event_id is not None and not scored.empty:
            scored_row = scored.loc[scored["event_id"] == pipeline_event_id]

        manual_in_candidates = False
        is_correct = False
        predicted_mother = None
        manual_mother = None
        t_birth = None
        if not scored_row.empty:
            sr = scored_row.iloc[0]
            manual_in_candidates = bool(sr.get("manual_in_candidate_set", False))
            is_correct = bool(sr.get("is_correct", False))
            if pd.notna(sr.get("predicted_mother_cell_id")):
                predicted_mother = int(float(sr["predicted_mother_cell_id"]))
            if pd.notna(sr.get("manual_mother_cell_id")):
                manual_mother = int(float(sr["manual_mother_cell_id"]))
            if pd.notna(sr.get("lookup_frame_t_birth")):
                t_birth = int(float(sr["lookup_frame_t_birth"]))
            elif pd.notna(sr.get("t_birth")):
                t_birth = int(float(sr["t_birth"]))

        if t_birth is None:
            for col in ("annotated_frame", "t", "manual_bud_frame"):
                if col in anchor and pd.notna(anchor[col]):
                    t_birth = int(float(anchor[col]))
                    break

        if not matched or pipeline_event_id is None:
            category = "missed_bud"
        elif not manual_in_candidates:
            category = "mother_not_in_candidates"
        elif is_correct:
            category = "correct_bud_and_mother"
        else:
            category = "bud_ok_mother_wrong"

        rows.append(
            {
                "anchor_id": aid,
                "pipeline_event_id": pipeline_event_id,
                "category": category,
                "matched_bud": matched,
                "manual_in_candidate_set": manual_in_candidates,
                "is_correct": is_correct,
                "predicted_mother_cell_id": predicted_mother,
                "manual_mother_cell_id": manual_mother,
                "lookup_frame_t_birth": t_birth,
                "manual_bud_x": float(anchor.get("bud_x_frame", anchor.get("x", np.nan))),
                "manual_bud_y": float(anchor.get("bud_y_frame", anchor.get("y", np.nan))),
                "bud_roi_x": float(anchor.get("bud_roi_x_frame", anchor.get("bud_roi_x", np.nan))),
                "bud_roi_y": float(anchor.get("bud_roi_y_frame", anchor.get("bud_roi_y", np.nan))),
                "bud_roi_w": float(anchor.get("bud_roi_w", 16.0)),
                "bud_roi_h": float(anchor.get("bud_roi_h", 16.0)),
                "mother_roi_x": float(
                    anchor.get("mother_roi_x_frame", anchor.get("mother_roi_x", np.nan))
                ),
                "mother_roi_y": float(
                    anchor.get("mother_roi_y_frame", anchor.get("mother_roi_y", np.nan))
                ),
                "mother_roi_w": float(anchor.get("mother_roi_w", 24.0)),
                "mother_roi_h": float(anchor.get("mother_roi_h", 24.0)),
                "manual_mother_x": float(
                    anchor.get("mother_x_frame", anchor.get("mother_x", np.nan))
                ),
                "manual_mother_y": float(
                    anchor.get("mother_y_frame", anchor.get("mother_y", np.nan))
                ),
                "bud_radius_px": float(anchor.get("bud_radius_px", 12.0)),
                "mother_radius_px": float(anchor.get("mother_radius_px", 16.0)),
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty and out["pipeline_event_id"].notna().any():
        event_ids = sorted(int(e) for e in out["pipeline_event_id"].dropna().astype(int).unique())
        color_map = _build_event_color_map(event_ids)
        out["event_color_r"] = out["pipeline_event_id"].map(
            lambda e: color_map[int(e)][0] if pd.notna(e) else np.nan
        )
        out["event_color_g"] = out["pipeline_event_id"].map(
            lambda e: color_map[int(e)][1] if pd.notna(e) else np.nan
        )
        out["event_color_b"] = out["pipeline_event_id"].map(
            lambda e: color_map[int(e)][2] if pd.notna(e) else np.nan
        )
    return out


def _event_color(row: pd.Series) -> tuple[int, int, int] | None:
    if pd.isna(row.get("pipeline_event_id")):
        return None
    try:
        return (
            int(row["event_color_r"]),
            int(row["event_color_g"]),
            int(row["event_color_b"]),
        )
    except (KeyError, TypeError, ValueError):
        return bright_track_color(int(row["pipeline_event_id"]))


def _write_mp4(path: Path, frames: np.ndarray | list[np.ndarray], fps: float) -> None:
    """Write RGB uint8 frames to MP4 via imageio-ffmpeg."""
    import imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(path), fps=fps, format="FFMPEG", codec="libx264")
    try:
        if isinstance(frames, np.ndarray):
            for t in range(frames.shape[0]):
                writer.append_data(frames[t])
        else:
            for frame in frames:
                writer.append_data(np.asarray(frame, dtype=np.uint8))
    finally:
        writer.close()


def render_bud_roi_overlay_mp4(
    *,
    budding_viz_tif: Path,
    anchors_df: pd.DataFrame,
    bud_matches_df: pd.DataFrame,
    bud_regions_csv: Path,
    bud_masks_npz: Path,
    output_path: Path,
    fps: float = 5.0,
) -> None:
    """Full-movie MP4: bright matched bud tracks + green/red bud-anchor ROIs."""
    stack = _load_rgb_stack(budding_viz_tif)
    matched_by_anchor, event_by_anchor = _anchor_bud_match_lookup(bud_matches_df)
    event_ids = sorted(set(event_by_anchor.values()))
    event_to_color = _build_event_color_map(event_ids)

    bud_df = pd.read_csv(bud_regions_csv)
    bud_masks = load_npz(bud_masks_npz)
    if "mask_key" not in bud_df.columns:
        bud_df["mask_key"] = bud_df["detection_id"].map(normalize_detection_key)
    bud_sub = bud_df.loc[bud_df["event_id"].isin(event_ids)].copy()
    bud_cache = build_crop_mask_cache(bud_sub, bud_masks)
    bud_lookup = build_frame_track_lookup(bud_sub, "event_id")

    anchors_by_frame: dict[int, list[pd.Series]] = {}
    for _, anchor in anchors_df.iterrows():
        t = anchor.get("annotated_frame", anchor.get("t"))
        if pd.isna(t):
            continue
        idx = _frame_to_index(int(t), stack.shape[0])
        if idx is None:
            continue
        anchors_by_frame.setdefault(int(idx), []).append(anchor)

    frames_out: list[np.ndarray] = []
    for t in range(stack.shape[0]):
        rgb = stack[t].copy()
        frame_val = t + 1

        for eid in event_ids:
            color = event_to_color[eid]
            bud_row = bud_lookup.get(frame_val, {}).get(eid)
            if bud_row is not None:
                key = (int(bud_row["frame"]), bud_row["mask_key"])
                info = bud_cache.get(key)
                if info is not None:
                    apply_crop_overlay(rgb, info, color, alpha=0.78, outline_thickness=3)

        for anchor in anchors_by_frame.get(t, []):
            aid = int(anchor["anchor_id"])
            bud_x = float(anchor.get("bud_x_frame", anchor.get("x", np.nan)))
            bud_y = float(anchor.get("bud_y_frame", anchor.get("y", np.nan)))
            if np.isfinite(bud_x) and np.isfinite(bud_y):
                roi_color = _bud_match_status_color(matched_by_anchor.get(aid, False))
                _draw_circle(
                    rgb,
                    bud_x,
                    bud_y,
                    anchor.get("bud_radius_px", 12.0),
                    roi_color,
                    thickness=4,
                )
        frames_out.append(rgb)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_mp4(output_path, frames_out, fps=fps)
    logger.info("Wrote bud ROI overlay MP4: %s", output_path)


def render_prediction_overlay_mp4(
    *,
    budding_viz_tif: Path,
    event_table: pd.DataFrame,
    bud_regions_csv: Path,
    bud_masks_npz: Path,
    cell_regions_csv: Path,
    output_path: Path,
    fps: float = 5.0,
) -> None:
    """Full-movie MP4: per-event bud+mother masks (same colour) + manual green/red circles."""
    stack = _load_rgb_stack(budding_viz_tif)
    bud_df = pd.read_csv(bud_regions_csv)
    cell_df = pd.read_csv(cell_regions_csv)
    bud_masks = load_npz(bud_masks_npz)
    if "mask_key" not in bud_df.columns:
        bud_df["mask_key"] = bud_df["detection_id"].map(normalize_detection_key)
    if "mask_key" not in cell_df.columns:
        cell_df["mask_key"] = cell_df["detection_id"].map(normalize_detection_key)

    matched = event_table.loc[
        event_table["matched_bud"] & event_table["pipeline_event_id"].notna()
    ].copy()
    event_ids = sorted(int(e) for e in matched["pipeline_event_id"].astype(int).unique())
    event_to_color = _build_event_color_map(event_ids)
    event_to_mother: dict[int, int] = {}
    event_to_correct: dict[int, bool] = {}
    for _, row in matched.iterrows():
        eid = int(row["pipeline_event_id"])
        if pd.notna(row.get("predicted_mother_cell_id")):
            event_to_mother[eid] = int(row["predicted_mother_cell_id"])
        event_to_correct[eid] = str(row.get("category")) == "correct_bud_and_mother"

    bud_sub = bud_df.loc[bud_df["event_id"].isin(event_ids)].copy()
    mother_ids = sorted(set(event_to_mother.values()))
    cell_sub = cell_df.loc[cell_df["cell_id"].isin(mother_ids)].copy()

    bud_cache = build_crop_mask_cache(bud_sub, bud_masks)
    cell_masks = load_npz(cell_regions_csv.parent / "cell_detection_masks.npz")
    cell_cache = build_crop_mask_cache(cell_sub, cell_masks)
    bud_lookup = build_frame_track_lookup(bud_sub, "event_id")
    cell_lookup = build_frame_track_lookup(cell_sub, "cell_id")

    frames_out: list[np.ndarray] = []
    manual_by_frame: dict[int, list[pd.Series]] = {}
    for _, row in event_table.iterrows():
        t = row.get("lookup_frame_t_birth")
        if pd.isna(t):
            continue
        idx = _frame_to_index(int(t), stack.shape[0])
        if idx is not None:
            manual_by_frame.setdefault(int(idx), []).append(row)

    for t in range(stack.shape[0]):
        rgb = stack[t].copy()
        frame_val = t + 1

        # Per event: bud + predicted mother share one colour; red pair when mother wrong.
        for eid in event_ids:
            color = _event_mask_color(eid, event_to_color=event_to_color, event_to_correct=event_to_correct)
            bud_row = bud_lookup.get(frame_val, {}).get(eid)
            if bud_row is not None:
                key = (int(bud_row["frame"]), bud_row["mask_key"])
                info = bud_cache.get(key)
                if info is not None:
                    apply_crop_overlay(rgb, info, color, alpha=0.78, outline_thickness=3)

            pred_mother = event_to_mother.get(eid)
            if pred_mother is not None:
                cell_row = cell_lookup.get(frame_val, {}).get(int(pred_mother))
                if cell_row is not None:
                    key = (int(cell_row["frame"]), cell_row["mask_key"])
                    info = cell_cache.get(key)
                    if info is not None:
                        apply_crop_overlay(rgb, info, color, alpha=0.55, outline_thickness=3)

        # Manual anchors at birth: green when mother correct, red when wrong.
        for row in manual_by_frame.get(t, []):
            _draw_prediction_manual_circles(rgb, row, thickness=4)

        frames_out.append(rgb)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_mp4(output_path, frames_out, fps=fps)
    logger.info("Wrote prediction overlay MP4: %s", output_path)


def _pick_preview_frame_index(event_table: pd.DataFrame, n_frames: int) -> int:
    """Pick the movie frame index with the most annotated birth events (best slide preview)."""
    counts: dict[int, int] = {}
    for _, row in event_table.iterrows():
        t = row.get("lookup_frame_t_birth")
        if pd.isna(t):
            continue
        idx = _frame_to_index(int(t), n_frames)
        if idx is not None:
            counts[int(idx)] = counts.get(int(idx), 0) + 1
    if counts:
        return max(counts, key=lambda k: counts[k])
    return max(0, int(n_frames) // 2)


def _save_preview_panel(rgb: np.ndarray, path: Path, title: str) -> None:
    """Save one labelled preview frame as a standalone PNG."""
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 5.8), constrained_layout=True)
    ax.imshow(rgb)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def render_validation_preview_pngs(
    *,
    budding_viz_tif: Path,
    anchors_df: pd.DataFrame,
    bud_matches_df: pd.DataFrame,
    event_table: pd.DataFrame,
    bud_regions_csv: Path,
    bud_masks_npz: Path,
    cell_regions_csv: Path,
    movie_stem: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Separate PNG previews for bud validation and mother+bud prediction."""
    stack = _load_rgb_stack(budding_viz_tif)
    t = _pick_preview_frame_index(event_table, stack.shape[0])
    frame_val = t + 1

    matched_by_anchor, event_by_anchor = _anchor_bud_match_lookup(bud_matches_df)
    bud_event_ids = sorted(set(event_by_anchor.values()))
    bud_event_colors = _build_event_color_map(bud_event_ids)

    bud_df = pd.read_csv(bud_regions_csv)
    bud_masks = load_npz(bud_masks_npz)
    if "mask_key" not in bud_df.columns:
        bud_df["mask_key"] = bud_df["detection_id"].map(normalize_detection_key)
    bud_sub = bud_df.loc[bud_df["event_id"].isin(bud_event_ids)].copy()
    bud_cache = build_crop_mask_cache(bud_sub, bud_masks)
    bud_lookup = build_frame_track_lookup(bud_sub, "event_id")

    anchors_by_frame: dict[int, list[pd.Series]] = {}
    for _, anchor in anchors_df.iterrows():
        anchor_t = anchor.get("annotated_frame", anchor.get("t"))
        if pd.isna(anchor_t):
            continue
        idx = _frame_to_index(int(anchor_t), stack.shape[0])
        if idx is not None:
            anchors_by_frame.setdefault(int(idx), []).append(anchor)

    bud_rgb = stack[t].copy()
    for eid in bud_event_ids:
        color = bud_event_colors[eid]
        bud_row = bud_lookup.get(frame_val, {}).get(eid)
        if bud_row is not None:
            key = (int(bud_row["frame"]), bud_row["mask_key"])
            info = bud_cache.get(key)
            if info is not None:
                apply_crop_overlay(bud_rgb, info, color, alpha=0.78, outline_thickness=3)
    for anchor in anchors_by_frame.get(t, []):
        aid = int(anchor["anchor_id"])
        bud_x = float(anchor.get("bud_x_frame", anchor.get("x", np.nan)))
        bud_y = float(anchor.get("bud_y_frame", anchor.get("y", np.nan)))
        if np.isfinite(bud_x) and np.isfinite(bud_y):
            _draw_circle(
                bud_rgb,
                bud_x,
                bud_y,
                anchor.get("bud_radius_px", 12.0),
                _bud_match_status_color(matched_by_anchor.get(aid, False)),
                thickness=4,
            )

    cell_df = pd.read_csv(cell_regions_csv)
    if "mask_key" not in cell_df.columns:
        cell_df["mask_key"] = cell_df["detection_id"].map(normalize_detection_key)

    matched = event_table.loc[
        event_table["matched_bud"] & event_table["pipeline_event_id"].notna()
    ].copy()
    pred_event_ids = sorted(int(e) for e in matched["pipeline_event_id"].astype(int).unique())
    event_to_color = _build_event_color_map(pred_event_ids)
    event_to_mother: dict[int, int] = {}
    event_to_correct: dict[int, bool] = {}
    for _, row in matched.iterrows():
        eid = int(row["pipeline_event_id"])
        if pd.notna(row.get("predicted_mother_cell_id")):
            event_to_mother[eid] = int(row["predicted_mother_cell_id"])
        event_to_correct[eid] = str(row.get("category")) == "correct_bud_and_mother"

    pred_bud_sub = bud_df.loc[bud_df["event_id"].isin(pred_event_ids)].copy()
    mother_ids = sorted(set(event_to_mother.values()))
    cell_sub = cell_df.loc[cell_df["cell_id"].isin(mother_ids)].copy()
    pred_bud_cache = build_crop_mask_cache(pred_bud_sub, bud_masks)
    cell_masks = load_npz(cell_regions_csv.parent / "cell_detection_masks.npz")
    cell_cache = build_crop_mask_cache(cell_sub, cell_masks)
    pred_bud_lookup = build_frame_track_lookup(pred_bud_sub, "event_id")
    cell_lookup = build_frame_track_lookup(cell_sub, "cell_id")

    manual_by_frame: dict[int, list[pd.Series]] = {}
    for _, row in event_table.iterrows():
        birth = row.get("lookup_frame_t_birth")
        if pd.isna(birth):
            continue
        idx = _frame_to_index(int(birth), stack.shape[0])
        if idx is not None:
            manual_by_frame.setdefault(int(idx), []).append(row)

    pred_rgb = stack[t].copy()
    for eid in pred_event_ids:
        color = _event_mask_color(eid, event_to_color=event_to_color, event_to_correct=event_to_correct)
        bud_row = pred_bud_lookup.get(frame_val, {}).get(eid)
        if bud_row is not None:
            key = (int(bud_row["frame"]), bud_row["mask_key"])
            info = pred_bud_cache.get(key)
            if info is not None:
                apply_crop_overlay(pred_rgb, info, color, alpha=0.78, outline_thickness=3)
        pred_mother = event_to_mother.get(eid)
        if pred_mother is not None:
            cell_row = cell_lookup.get(frame_val, {}).get(int(pred_mother))
            if cell_row is not None:
                key = (int(cell_row["frame"]), cell_row["mask_key"])
                info = cell_cache.get(key)
                if info is not None:
                    apply_crop_overlay(pred_rgb, info, color, alpha=0.55, outline_thickness=3)
    for row in manual_by_frame.get(t, []):
        _draw_prediction_manual_circles(pred_rgb, row, thickness=4)

    output_dir = Path(output_dir)
    bud_preview_path = output_dir / f"{movie_stem}_bud_validation_preview.png"
    pred_preview_path = output_dir / f"{movie_stem}_mother_bud_prediction_preview.png"
    legacy_combined = output_dir / f"{movie_stem}_validation_preview.png"
    if legacy_combined.is_file():
        legacy_combined.unlink()
    _save_preview_panel(
        bud_rgb,
        bud_preview_path,
        f"{movie_stem} — Bud validation (frame {frame_val})",
    )
    _save_preview_panel(
        pred_rgb,
        pred_preview_path,
        f"{movie_stem} — Mother+bud prediction (frame {frame_val})",
    )
    logger.info(
        "Wrote validation preview PNGs: %s, %s (frame %d)",
        bud_preview_path,
        pred_preview_path,
        frame_val,
    )
    return {
        "preview_frame": int(frame_val),
        "bud_validation_preview_png": str(bud_preview_path),
        "mother_bud_prediction_preview_png": str(pred_preview_path),
    }


def _render_category_crop_png(
    *,
    stack: np.ndarray,
    row: pd.Series,
    movie_stem: str,
    output_png: Path,
    show_tracks: bool,
    bud_regions: pd.DataFrame | None = None,
    cell_regions: pd.DataFrame | None = None,
    track_window: int = 8,
) -> str:
    t_birth = int(row["lookup_frame_t_birth"])
    idx = _frame_to_index(t_birth, stack.shape[0])
    if idx is None:
        return "frame_out_of_range"

    h, w = stack.shape[1], stack.shape[2]
    bud_x = float(row["manual_bud_x"])
    bud_y = float(row["manual_bud_y"])
    points: list[tuple[float, float]] = [(bud_x, bud_y)]
    if np.isfinite(row.get("mother_roi_x", np.nan)):
        points.extend(
            [
                (row["mother_roi_x"], row["mother_roi_y"]),
                (row["mother_roi_x"] + row["mother_roi_w"], row["mother_roi_y"] + row["mother_roi_h"]),
            ]
        )
    if np.isfinite(row.get("manual_mother_x", np.nan)):
        points.append((row["manual_mother_x"], row["manual_mother_y"]))

    eid = row.get("pipeline_event_id")
    if show_tracks and pd.notna(eid) and bud_regions is not None and cell_regions is not None:
        bud_track = bud_regions.loc[
            (bud_regions["event_id"].astype("Int64") == int(eid))
            & (bud_regions["frame"].astype("Int64") >= t_birth - track_window)
            & (bud_regions["frame"].astype("Int64") <= t_birth + track_window)
        ]
        if not bud_track.empty:
            points.extend([(float(x), float(y)) for x, y in zip(bud_track["x"], bud_track["y"])])
        pred_mother = row.get("predicted_mother_cell_id")
        if pd.notna(pred_mother):
            mother_track = cell_regions.loc[
                (cell_regions["cell_id"].astype("Int64") == int(pred_mother))
                & (cell_regions["frame"].astype("Int64") >= t_birth - track_window)
                & (cell_regions["frame"].astype("Int64") <= t_birth + track_window)
            ]
            if not mother_track.empty:
                points.extend([(float(x), float(y)) for x, y in zip(mother_track["x"], mother_track["y"])])

    ys, xs = _crop_slices(h=h, w=w, points_xy=points, pad=36)
    crop = stack[idx, ys, xs]
    if crop.ndim == 2:
        crop = np.stack([crop, crop, crop], axis=-1)
    gray = crop.mean(axis=-1) if crop.shape[-1] == 3 else crop[..., 0]
    p1, p99 = np.percentile(gray, [1, 99]) if gray.size else (0.0, 1.0)
    denom = max(1e-9, p99 - p1)
    norm = np.clip((gray - p1) / denom, 0.0, 1.0)

    fig, ax = plt.subplots(1, 1, figsize=(5.5, 5.5), constrained_layout=True)
    ax.imshow(norm, cmap="gray")

    mother_correct = str(row.get("category")) == "correct_bud_and_mother"
    mother_status_mpl = (0.0, 1.0, 0.0) if mother_correct else (1.0, 0.0, 0.0)
    if np.isfinite(row.get("manual_bud_x", np.nan)):
        bud_circle = plt.Circle(
            (bud_x - xs.start, bud_y - ys.start),
            radius=float(row.get("bud_radius_px", 12.0)),
            fill=False,
            edgecolor=mother_status_mpl,
            linewidth=3.5,
        )
        ax.add_patch(bud_circle)
    if np.isfinite(row.get("manual_mother_x", np.nan)):
        mother_circle = plt.Circle(
            (row["manual_mother_x"] - xs.start, row["manual_mother_y"] - ys.start),
            radius=float(row.get("mother_radius_px", 16.0)),
            fill=False,
            edgecolor=mother_status_mpl,
            linewidth=3.5,
        )
        ax.add_patch(mother_circle)

    event_color = _event_color(row)
    pair_correct = mother_correct
    if show_tracks and pd.notna(eid) and bud_regions is not None:
        bud_track = bud_regions.loc[
            (bud_regions["event_id"].astype("Int64") == int(eid))
            & (bud_regions["frame"].astype("Int64") >= t_birth - track_window)
            & (bud_regions["frame"].astype("Int64") <= t_birth + track_window)
        ]
        if not bud_track.empty:
            ec = (
                tuple(c / 255.0 for c in event_color)
                if pair_correct and event_color
                else (1.0, 0.0, 0.0)
            )
            ax.plot(
                bud_track["x"] - xs.start,
                bud_track["y"] - ys.start,
                color=ec,
                linewidth=3.0,
                label=f"predicted bud event={int(eid)}",
            )

    pred_mother = row.get("predicted_mother_cell_id")
    if show_tracks and pd.notna(pred_mother) and cell_regions is not None:
        mother_track = cell_regions.loc[
            (cell_regions["cell_id"].astype("Int64") == int(pred_mother))
            & (cell_regions["frame"].astype("Int64") >= t_birth - track_window)
            & (cell_regions["frame"].astype("Int64") <= t_birth + track_window)
        ]
        if not mother_track.empty:
            ec = (
                tuple(c / 255.0 for c in event_color)
                if pair_correct and event_color
                else (1.0, 0.0, 0.0)
            )
            ax.plot(
                mother_track["x"] - xs.start,
                mother_track["y"] - ys.start,
                color=ec,
                linewidth=2.5,
                label=f"predicted mother={int(pred_mother)}",
            )

    aid = int(row["anchor_id"])
    eid_label = int(eid) if pd.notna(eid) else -1
    ax.set_title(
        f"{movie_stem} {_CATEGORY_LABELS.get(str(row['category']), row['category'])}\n"
        f"anchor={aid} event={eid_label} frame={t_birth}",
        fontsize=9,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    if show_tracks:
        ax.legend(loc="lower right", fontsize=7, framealpha=0.45)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return "ok"


def render_category_crops(
    *,
    budding_viz_tif: Path,
    event_table: pd.DataFrame,
    output_dir: Path,
    movie_stem: str,
    bud_regions_csv: Path | None = None,
    cell_regions_csv: Path | None = None,
) -> pd.DataFrame:
    """Write one PNG per categorized event under category subfolders."""
    stack = _load_rgb_stack(budding_viz_tif)
    bud_regions = pd.read_csv(bud_regions_csv) if bud_regions_csv and bud_regions_csv.is_file() else None
    cell_regions = pd.read_csv(cell_regions_csv) if cell_regions_csv and cell_regions_csv.is_file() else None

    rows_out: list[dict[str, Any]] = []
    for _, row in event_table.iterrows():
        category = str(row["category"])
        aid = int(row["anchor_id"])
        eid = row.get("pipeline_event_id")
        eid_suffix = f"event_{int(eid):04d}_" if pd.notna(eid) else ""
        out_png = output_dir / category / f"{movie_stem}_anchor_{aid:04d}_{eid_suffix}crop.png"
        show_tracks = category != "missed_bud"
        status = _render_category_crop_png(
            stack=stack,
            row=row,
            movie_stem=movie_stem,
            output_png=out_png,
            show_tracks=show_tracks,
            bud_regions=bud_regions,
            cell_regions=cell_regions,
        )
        rows_out.append(
            {
                "anchor_id": aid,
                "pipeline_event_id": eid,
                "category": category,
                "crop_png": str(out_png) if status == "ok" else None,
                "render_status": status,
            }
        )
    index_csv = output_dir / "validation_overlay_crops_index.csv"
    pd.DataFrame(rows_out).to_csv(index_csv, index=False)
    return pd.DataFrame(rows_out)


def run_validation_overlays_for_eval(
    *,
    eval_dir: str | Path,
    movie_stem: str,
    fps: float = 5.0,
    output_subdir: str = "validation_overlays",
) -> dict[str, Any]:
    """Generate MP4 + categorized PNG crops for one movie eval directory."""
    eval_dir = Path(eval_dir)
    step8_dir = step8_output_dir(eval_dir)
    anchors_csv = eval_dir / "validation" / "bud_mother_rois_propagated_long.csv"
    budding_viz = eval_dir / "annotations" / "budding_visualization.tif"
    bud_regions_csv = eval_dir / "annotations" / "regions.csv"
    bud_masks_npz = eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"
    cell_regions_csv = eval_dir / "segmentation" / "regions.csv"
    scored_csv = step8_dir / "validation_predictions_scored.csv"
    bud_matches_csv = step8_dir / "step8_budding_annotation_matches.csv"

    missing = [p for p in (anchors_csv, budding_viz, scored_csv, bud_matches_csv) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    out_dir = step8_dir / output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    anchors = _load_anchors(anchors_csv)
    bud_matches = pd.read_csv(bud_matches_csv)
    event_table = classify_anchor_events(
        anchors_df=anchors,
        bud_matches_df=bud_matches,
        scored_df=pd.read_csv(scored_csv),
    )
    event_table["movie_stem"] = movie_stem
    event_table.to_csv(out_dir / "validation_overlay_event_table.csv", index=False)

    render_bud_roi_overlay_mp4(
        budding_viz_tif=budding_viz,
        anchors_df=anchors,
        bud_matches_df=bud_matches,
        bud_regions_csv=bud_regions_csv,
        bud_masks_npz=bud_masks_npz,
        output_path=out_dir / f"{movie_stem}_bud_roi_overlay.mp4",
        fps=fps,
    )
    if bud_masks_npz.is_file() and cell_regions_csv.is_file():
        render_prediction_overlay_mp4(
            budding_viz_tif=budding_viz,
            event_table=event_table,
            bud_regions_csv=bud_regions_csv,
            bud_masks_npz=bud_masks_npz,
            cell_regions_csv=cell_regions_csv,
            output_path=out_dir / f"{movie_stem}_bud_mother_prediction_overlay.mp4",
            fps=fps,
        )

    preview_info: dict[str, Any] | None = None
    if bud_masks_npz.is_file() and cell_regions_csv.is_file():
        preview_info = render_validation_preview_pngs(
            budding_viz_tif=budding_viz,
            anchors_df=anchors,
            bud_matches_df=bud_matches,
            event_table=event_table,
            bud_regions_csv=bud_regions_csv,
            bud_masks_npz=bud_masks_npz,
            cell_regions_csv=cell_regions_csv,
            movie_stem=movie_stem,
            output_dir=out_dir,
        )

    crop_index = render_category_crops(
        budding_viz_tif=budding_viz,
        event_table=event_table,
        output_dir=out_dir,
        movie_stem=movie_stem,
        bud_regions_csv=bud_regions_csv,
        cell_regions_csv=cell_regions_csv,
    )

    summary = {
        "eval_dir": str(eval_dir.resolve()),
        "movie_stem": movie_stem,
        "output_dir": str(out_dir.resolve()),
        "n_events": int(len(event_table)),
        "n_bud_anchors": int(len(anchors)),
        "fps": float(fps),
        "category_counts": event_table["category"].value_counts().to_dict(),
        "bud_roi_mp4": str(out_dir / f"{movie_stem}_bud_roi_overlay.mp4"),
        "prediction_mp4": str(out_dir / f"{movie_stem}_bud_mother_prediction_overlay.mp4"),
        "bud_validation_preview_png": preview_info.get("bud_validation_preview_png") if preview_info else None,
        "mother_bud_prediction_preview_png": (
            preview_info.get("mother_bud_prediction_preview_png") if preview_info else None
        ),
        "preview_frame": preview_info.get("preview_frame") if preview_info else None,
        "crop_index_csv": str(out_dir / "validation_overlay_crops_index.csv"),
        "n_crops_rendered": int((crop_index["render_status"] == "ok").sum()),
    }
    (out_dir / "validation_overlays_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "[%s] validation overlays: %s",
        movie_stem,
        summary["category_counts"],
    )
    return summary
