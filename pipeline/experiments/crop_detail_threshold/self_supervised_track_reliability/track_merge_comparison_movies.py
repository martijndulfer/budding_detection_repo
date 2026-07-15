"""Side-by-side MP4s: proposed merged track vs current split tracks at handoffs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import pandas as pd

from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.cell_track_spatial import (
    _load_masks_silent,
    load_full_cell_regions,
    resolve_movie_mask_npz_paths,
)
from pipeline.visualize_budding_events_from_pipeline import _load_movie
from pipeline.visualize_lineages import (
    apply_crop_overlay,
    build_crop_mask_cache,
    normalize_detection_key,
    to_rgb_frame,
)

COLOR_CURRENT_PRED = (255, 140, 0)
COLOR_CURRENT_SUCC = (0, 220, 255)
COLOR_MERGED = (120, 255, 120)
HEADER_H = 32
DIVIDER_W = 4


@dataclass(frozen=True)
class HandoffExample:
    movie: str
    predecessor_cell_id: int
    successor_cell_id: int
    predicted_handoff_class: str
    split_continuation_probability: float
    review_frame_lo: int
    review_frame_hi: int
    pred_first_frame: int
    pred_last_frame: int
    succ_first_frame: int
    succ_last_frame: int


def select_handoff_examples(
    scored: pd.DataFrame,
    track_area: pd.DataFrame,
    *,
    examples_per_class: int = 2,
    movies: list[str] | None = None,
    pad_frames: int = 10,
) -> list[HandoffExample]:
    """Pick up to N highest-probability examples per (movie, handoff class)."""
    if scored.empty or track_area.empty:
        return []

    area_idx = track_area.set_index(["movie", "cell_id"])
    out: list[HandoffExample] = []
    sub = scored.copy()
    if movies is not None:
        sub = sub.loc[sub["movie"].astype(str).isin([str(m) for m in movies])]

    for (movie, handoff_class), grp in sub.groupby(
        [sub["movie"].astype(str), sub["predicted_handoff_class"].astype(str)], sort=True
    ):
        ranked = grp.sort_values("split_continuation_probability", ascending=False)
        for _, row in ranked.head(int(examples_per_class)).iterrows():
            pred_id = int(row["predecessor_cell_id"])
            succ_id = int(row["successor_cell_id"])
            try:
                pred = area_idx.loc[(str(movie), pred_id)]
                succ = area_idx.loc[(str(movie), succ_id)]
            except KeyError:
                continue
            if isinstance(pred, pd.DataFrame):
                pred = pred.iloc[0]
            if isinstance(succ, pd.DataFrame):
                succ = succ.iloc[0]
            pred_last = int(pred["last_frame"])
            succ_first = int(succ["first_frame"])
            out.append(
                HandoffExample(
                    movie=str(movie),
                    predecessor_cell_id=pred_id,
                    successor_cell_id=succ_id,
                    predicted_handoff_class=str(handoff_class),
                    split_continuation_probability=float(row["split_continuation_probability"]),
                    review_frame_lo=max(1, pred_last - int(pad_frames)),
                    review_frame_hi=succ_first + int(pad_frames),
                    pred_first_frame=int(pred["first_frame"]),
                    pred_last_frame=pred_last,
                    succ_first_frame=succ_first,
                    succ_last_frame=int(succ["last_frame"]),
                )
            )
    return out


def _frame_to_index(frame: int, n_frames: int) -> int:
    idx = int(frame) - 1
    if 0 <= idx < n_frames:
        return idx
    return max(0, min(n_frames - 1, idx))


def _compute_crop_box(
    regions: pd.DataFrame,
    *,
    movie: str,
    pred_id: int,
    succ_id: int,
    frame_lo: int,
    frame_hi: int,
    pad: int,
    height: int,
    width: int,
) -> tuple[int, int, int, int]:
    sub = regions.loc[
        (regions["movie"].astype(str) == movie)
        & (regions["cell_id"].astype(int).isin([pred_id, succ_id]))
        & (regions["frame"].astype(int) >= int(frame_lo))
        & (regions["frame"].astype(int) <= int(frame_hi))
    ]
    if sub.empty:
        cy = height // 2
        cx = width // 2
        half = 128
        return (
            max(0, cy - half),
            min(height, cy + half),
            max(0, cx - half),
            min(width, cx + half),
        )
    y0 = max(0, int(sub["y0"].min()) - pad)
    x0 = max(0, int(sub["x0"].min()) - pad)
    y1 = min(height, int(sub["y1"].max()) + pad)
    x1 = min(width, int(sub["x1"].max()) + pad)
    if y1 <= y0:
        y1 = min(height, y0 + 1)
    if x1 <= x0:
        x1 = min(width, x0 + 1)
    return y0, y1, x0, x1


def _draw_header(panel: np.ndarray, title: str) -> np.ndarray:
    out = np.zeros((HEADER_H, panel.shape[1], 3), dtype=np.uint8)
    out[:] = (24, 24, 24)
    cv2.putText(
        out,
        title,
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([out, panel])


def _overlay_handoff_cells(
    rgb: np.ndarray,
    *,
    frame_val: int,
    cell_sub: pd.DataFrame,
    full_cache: dict[tuple[int, str], dict[str, Any]],
    pred_id: int,
    succ_id: int,
    mode: str,
) -> None:
    for cell_id in (pred_id, succ_id):
        row = cell_sub.loc[
            (cell_sub["cell_id"].astype(int) == int(cell_id))
            & (cell_sub["frame"].astype(int) == int(frame_val))
        ]
        if row.empty:
            continue
        det = row.iloc[0]
        key = (int(det["frame"]), str(det["mask_key"]))
        info = full_cache.get(key)
        if info is None:
            continue
        if mode == "merged":
            color = COLOR_MERGED
        elif int(cell_id) == int(pred_id):
            color = COLOR_CURRENT_PRED
        else:
            color = COLOR_CURRENT_SUCC
        apply_crop_overlay(rgb, info, color, alpha=0.38, outline_thickness=2)


def _render_panel(
    movie_stack: np.ndarray,
    *,
    frame_val: int,
    crop_box: tuple[int, int, int, int],
    cell_sub: pd.DataFrame,
    full_cache: dict[tuple[int, str], dict[str, Any]],
    pred_id: int,
    succ_id: int,
    mode: str,
) -> np.ndarray:
    y0, y1, x0, x1 = crop_box
    idx = _frame_to_index(frame_val, movie_stack.shape[0])
    rgb = to_rgb_frame(movie_stack[idx]).copy()
    _overlay_handoff_cells(
        rgb,
        frame_val=frame_val,
        cell_sub=cell_sub,
        full_cache=full_cache,
        pred_id=pred_id,
        succ_id=succ_id,
        mode=mode,
    )
    return rgb[y0:y1, x0:x1].copy()


def _compose_comparison_frame(
    movie_stack: np.ndarray,
    *,
    frame_val: int,
    example: HandoffExample,
    crop_box: tuple[int, int, int, int],
    cell_sub: pd.DataFrame,
    full_cache: dict[tuple[int, str], dict[str, Any]],
) -> np.ndarray:
    proposed = _render_panel(
        movie_stack,
        frame_val=frame_val,
        crop_box=crop_box,
        cell_sub=cell_sub,
        full_cache=full_cache,
        pred_id=example.predecessor_cell_id,
        succ_id=example.successor_cell_id,
        mode="merged",
    )
    current = _render_panel(
        movie_stack,
        frame_val=frame_val,
        crop_box=crop_box,
        cell_sub=cell_sub,
        full_cache=full_cache,
        pred_id=example.predecessor_cell_id,
        succ_id=example.successor_cell_id,
        mode="current",
    )
    proposed = _draw_header(proposed, "Proposed merge (same track)")
    current = _draw_header(current, "Current tracks")
    divider = np.full((proposed.shape[0], DIVIDER_W, 3), 220, dtype=np.uint8)
    return np.hstack([proposed, divider, current])


def _pad_even(frame: np.ndarray) -> np.ndarray:
    """Pad frame to even H/W for libx264 (yuv420p)."""
    h, w = frame.shape[:2]
    pad_h = h % 2
    pad_w = w % 2
    if pad_h == 0 and pad_w == 0:
        return frame
    return np.pad(frame, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")


def _write_mp4(path: Path, frames: list[np.ndarray], fps: float) -> None:
    import imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(path), fps=fps, format="FFMPEG", codec="libx264", macro_block_size=1
    )
    try:
        for frame in frames:
            writer.append_data(_pad_even(frame.astype(np.uint8)))
    finally:
        writer.close()


def render_handoff_comparison_movie(
    example: HandoffExample,
    *,
    edge_movie_path: Path,
    regions: pd.DataFrame,
    masks: Mapping[str, np.ndarray],
    output_mp4: Path,
    fps: float = 6.0,
    crop_pad: int = 48,
) -> dict[str, Any]:
    """Render one side-by-side comparison MP4 for a predecessor/successor handoff."""
    movie_stack = _load_movie(edge_movie_path, channel_index=0)
    movie_regions = regions.loc[regions["movie"].astype(str) == example.movie].copy()
    movie_regions["mask_key"] = movie_regions["detection_id"].map(normalize_detection_key)

    show_ids = {example.predecessor_cell_id, example.successor_cell_id}
    cell_sub = movie_regions.loc[movie_regions["cell_id"].astype(int).isin(show_ids)]
    full_cache = build_crop_mask_cache(cell_sub, masks)

    crop_box = _compute_crop_box(
        movie_regions,
        movie=example.movie,
        pred_id=example.predecessor_cell_id,
        succ_id=example.successor_cell_id,
        frame_lo=example.review_frame_lo,
        frame_hi=example.review_frame_hi,
        pad=crop_pad,
        height=movie_stack.shape[1],
        width=movie_stack.shape[2],
    )

    frames_out: list[np.ndarray] = []
    for frame_val in range(example.review_frame_lo, example.review_frame_hi + 1):
        frames_out.append(
            _compose_comparison_frame(
                movie_stack,
                frame_val=frame_val,
                example=example,
                crop_box=crop_box,
                cell_sub=cell_sub,
                full_cache=full_cache,
            )
        )

    output_mp4 = Path(output_mp4)
    _write_mp4(output_mp4, frames_out, fps=fps)
    return {
        "movie": example.movie,
        "predicted_handoff_class": example.predicted_handoff_class,
        "predecessor_cell_id": example.predecessor_cell_id,
        "successor_cell_id": example.successor_cell_id,
        "split_continuation_probability": example.split_continuation_probability,
        "review_frame_lo": example.review_frame_lo,
        "review_frame_hi": example.review_frame_hi,
        "edge_movie_path": str(edge_movie_path),
        "output_mp4": str(output_mp4.resolve()),
        "n_frames": len(frames_out),
    }


def render_track_merge_comparison_movies(
    *,
    analysis_dir: Path,
    out_dir: Path,
    scratch_root: Path,
    crop_run_root: Path | None = None,
    approach: str = "crop_otsu",
    yeast_data_rel: str = "data/yeast",
    inference_root: Path | None = None,
    examples_per_class: int = 2,
    movies: list[str] | None = None,
    fps: float = 6.0,
    crop_pad: int = 48,
    pad_frames: int = 10,
) -> pd.DataFrame:
    """Render comparison MP4s for a few examples of each predicted handoff class per movie."""
    analysis_dir = Path(analysis_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scored = pd.read_csv(analysis_dir / "track_split_predictions.csv", low_memory=False)
    track_area = pd.read_csv(analysis_dir / "track_area_metadata.csv", low_memory=False)

    examples = select_handoff_examples(
        scored,
        track_area,
        examples_per_class=examples_per_class,
        movies=movies,
        pad_frames=pad_frames,
    )
    if not examples:
        return pd.DataFrame()

    if inference_root is None:
        inference_root = Path(
            "/scratch/p324228/runtime_data/yeast/crop_detail_threshold/research_inference_pseudo_q50_lomo"
        )
    regions = load_full_cell_regions(Path(inference_root))
    if regions.empty:
        raise FileNotFoundError(f"No cell regions found under {inference_root}")

    movie_list = sorted({ex.movie for ex in examples})
    mask_paths = resolve_movie_mask_npz_paths(
        movie_list,
        crop_run_root=crop_run_root,
        approach=approach,
    )
    masks_by_movie = {m: _load_masks_silent(mask_paths[m]) for m in movie_list}

    rows: list[dict[str, Any]] = []
    for ex in examples:
        edge_path = Path(scratch_root) / yeast_data_rel / f"{ex.movie}_edge_2.tif"
        if not edge_path.is_file():
            rows.append(
                {
                    "movie": ex.movie,
                    "predicted_handoff_class": ex.predicted_handoff_class,
                    "predecessor_cell_id": ex.predecessor_cell_id,
                    "successor_cell_id": ex.successor_cell_id,
                    "output_mp4": "",
                    "status": f"missing_edge_movie: {edge_path}",
                }
            )
            continue

        safe_class = ex.predicted_handoff_class.replace("/", "_")
        out_name = (
            f"{ex.movie}_{safe_class}_pred{ex.predecessor_cell_id}_succ{ex.successor_cell_id}.mp4"
        )
        out_path = out_dir / ex.movie / out_name
        meta = render_handoff_comparison_movie(
            ex,
            edge_movie_path=edge_path,
            regions=regions,
            masks=masks_by_movie[ex.movie],
            output_mp4=out_path,
            fps=fps,
            crop_pad=crop_pad,
        )
        meta["status"] = "ok"
        rows.append(meta)

    manifest = pd.DataFrame(rows)
    manifest_path = out_dir / "track_merge_comparison_movies_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    summary = {
        "n_examples": len(examples),
        "n_rendered": int((manifest.get("status", pd.Series(dtype=str)) == "ok").sum())
        if not manifest.empty
        else 0,
        "out_dir": str(out_dir.resolve()),
        "manifest": str(manifest_path.resolve()),
    }
    (out_dir / "track_merge_comparison_movies_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return manifest
