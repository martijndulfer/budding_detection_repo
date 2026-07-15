"""Render six-panel error-audit figure from real brightfield crops and pipeline masks."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from scipy.ndimage import binary_dilation

from mother_assignment.models.candidate_geometry_filter import geometry_filter_kwargs_from_paths
from mother_assignment.models.data import apply_candidate_filter

from pipeline.budding_event_brightfield_montage import (
    _apply_crop_overlay,
    _build_crop_mask_cache,
    _load_brightfield_stack,
    _load_npz_masks,
    _normalize_detection_key,
    _normalize_gray,
    _to_rgb_frame,
    plan_budding_event_montage,
)
from pipeline.config import load_pipeline_config
from pipeline.paths import expand_path
from pipeline.validation_paths import resolve_centroid_anchor_training_csv

logger = logging.getLogger(__name__)

# Thesis overlay palette (RGB 0–255)
TRUE_MOTHER_RGB = (30, 180, 60)
PRED_MOTHER_RGB = (255, 140, 0)
TRUE_BUD_RGB = (0, 210, 210)
PRED_BUD_RGB = (230, 45, 45)
CANDIDATE_RGB = (255, 255, 255)

CASE_NOTES: dict[str, str] = {
    "false_positive_bud": "False-positive bud",
    "false_negative_bud": "False-negative bud (missed)",
    "wrong_direction": "Close ranking – confusing cues",
    "confident_wrong": "Strong preference for wrong mother",
    "filtered_shortlist": "True mother excluded by filter",
    "not_in_candidates": "True mother absent from candidate set",
}


@dataclass
class EvalData:
    eval_dir: Path
    bud_regions: pd.DataFrame
    cell_regions: pd.DataFrame
    bud_cache: dict[tuple[int, str], dict[str, Any]]
    cell_cache: dict[tuple[int, str], dict[str, Any]]


@dataclass
class PanelStats:
    top1_label: str | None = None
    top1_score: float | None = None
    top2_label: str | None = None
    top2_score: float | None = None
    margin: float | None = None
    shortlist_initial: int | None = None
    shortlist_filtered: int | None = None
    note: str = ""
    extra_lines: list[str] = field(default_factory=list)


@dataclass
class ResolvedCase:
    spec: Mapping[str, Any]
    movie: str
    frame: int
    center_x: float
    center_y: float
    crop_half: int
    event_id: int | None = None
    anchor_id: int | None = None
    true_mother_cell_id: int | None = None
    predicted_mother_cell_id: int | None = None
    true_bud_xy: tuple[float, float] | None = None
    true_mother_xy: tuple[float, float] | None = None
    true_mother_roi: tuple[float, float, float, float] | None = None
    predicted_bud_event_id: int | None = None
    candidate_ids: list[int] = field(default_factory=list)
    filtered_candidate_ids: list[int] = field(default_factory=list)
    stats: PanelStats = field(default_factory=PanelStats)


def resolve_input_movie(*, movie: str, config_dir: Path, delta_pattern: str) -> Path:
    config_path = config_dir / f"pipeline_config_{delta_pattern}_{movie}.yaml"
    config = load_pipeline_config(config_path)
    input_movie = expand_path(config.input_data)
    if input_movie is None or not Path(input_movie).is_file():
        raise FileNotFoundError(f"input_data not found for {movie}: {config.input_data}")
    return Path(input_movie)


def load_eval_data(eval_dir: Path) -> EvalData:
    bud_regions = pd.read_csv(eval_dir / "annotations" / "regions.csv").copy()
    cell_regions = pd.read_csv(eval_dir / "segmentation" / "regions.csv").copy()
    bud_regions["mask_key"] = bud_regions["detection_id"].map(_normalize_detection_key)
    cell_regions["mask_key"] = cell_regions["detection_id"].map(_normalize_detection_key)
    bud_masks = _load_npz_masks(eval_dir / "budding_regions" / "budding_regions_detection_masks.npz")
    cell_masks = _load_npz_masks(eval_dir / "segmentation" / "cell_detection_masks.npz")
    return EvalData(
        eval_dir=eval_dir,
        bud_regions=bud_regions,
        cell_regions=cell_regions,
        bud_cache=_build_crop_mask_cache(bud_regions, bud_masks),
        cell_cache=_build_crop_mask_cache(cell_regions, cell_masks),
    )


def load_movie_frame(
    movie_stack: np.ndarray,
    frame: int,
    *,
    frame_base: int = 1,
) -> np.ndarray:
    idx = int(frame) - int(frame_base) if frame_base == 1 else int(frame)
    if not 0 <= idx < movie_stack.shape[0]:
        raise ValueError(f"Frame {frame} out of range (n={movie_stack.shape[0]})")
    return _to_rgb_frame(_normalize_gray(np.asarray(movie_stack[idx])))


def crop_image(rgb: np.ndarray, cx: float, cy: float, crop_half: int) -> tuple[np.ndarray, slice, slice]:
    h, w = rgb.shape[:2]
    y0 = int(round(cy)) - int(crop_half)
    x0 = int(round(cx)) - int(crop_half)
    y1 = y0 + 2 * int(crop_half)
    x1 = x0 + 2 * int(crop_half)
    ys = slice(max(0, y0), min(h, y1))
    xs = slice(max(0, x0), min(w, x1))
    out = np.zeros((2 * int(crop_half), 2 * int(crop_half), 3), dtype=rgb.dtype)
    sy0 = ys.start - y0
    sx0 = xs.start - x0
    out[sy0 : sy0 + (ys.stop - ys.start), sx0 : sx0 + (xs.stop - xs.start)] = rgb[ys, xs]
    return out, ys, xs


def to_crop_xy(x: float, y: float, ys: slice, xs: slice, crop_half: int, cy: float, cx: float) -> tuple[float, float]:
    y0 = int(round(cy)) - int(crop_half)
    x0 = int(round(cx)) - int(crop_half)
    return float(x - x0), float(y - y0)


def draw_mask_outline(
    rgb: np.ndarray,
    cache: dict[tuple[int, str], dict[str, Any]],
    regions: pd.DataFrame,
    *,
    frame: int,
    object_id_col: str,
    object_id: int,
    color: tuple[int, int, int],
    alpha: float = 0.18,
    thickness: int = 2,
    dashed: bool = False,
) -> bool:
    rows = regions.loc[
        (regions[object_id_col].astype(int) == int(object_id))
        & (regions["frame"].astype(int) == int(frame))
    ]
    drew = False
    for _, det in rows.iterrows():
        info = cache.get((int(frame), str(det["mask_key"])))
        if info is None:
            continue
        if dashed:
            _apply_crop_overlay(rgb, info, color, alpha=0.08, outline_thickness=1)
            y0, x0 = int(info["y0"]), int(info["x0"])
            mask = info["mask"]
            dil = binary_dilation(mask, iterations=1)
            edge = dil ^ mask
            yy1 = min(y0 + mask.shape[0], rgb.shape[0])
            xx1 = min(x0 + mask.shape[1], rgb.shape[1])
            patch = rgb[y0:yy1, x0:xx1]
            m = mask[: yy1 - y0, : xx1 - x0]
            e = edge[: yy1 - y0, : xx1 - x0]
            patch[e] = np.array(color, dtype=np.uint8)
        else:
            _apply_crop_overlay(rgb, info, color, alpha=alpha, outline_thickness=thickness)
        drew = True
    return drew


def draw_bud_masks_for_event(
    rgb: np.ndarray,
    data: EvalData,
    *,
    frame: int,
    event_id: int,
    color: tuple[int, int, int],
    alpha: float = 0.22,
    thickness: int = 2,
) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    rows = data.bud_regions.loc[
        (data.bud_regions["event_id"].astype(int) == int(event_id))
        & (data.bud_regions["frame"].astype(int) == int(frame))
    ]
    for _, det in rows.iterrows():
        info = data.bud_cache.get((int(frame), str(det["mask_key"])))
        if info is not None:
            _apply_crop_overlay(rgb, info, color, alpha=alpha, outline_thickness=thickness)
        points.append((float(det["x"]), float(det["y"])))
    return points


def draw_center(ax: Axes, x: float, y: float, color: str, *, size: float = 5.0) -> None:
    ax.plot([x], [y], "o", markersize=size, markerfacecolor=color, markeredgecolor="white", markeredgewidth=1.2, zorder=12)
    ax.plot([x], [y], "+", markersize=size + 1.5, markeredgewidth=1.4, color="white", zorder=13)


def format_stats_lines(stats: PanelStats) -> list[str]:
    """Compact, non-redundant audit lines for the text strip below each panel."""
    lines: list[str] = []
    if stats.top1_label is not None:
        line = f"top-1: {stats.top1_label}"
        if stats.top1_score is not None and np.isfinite(stats.top1_score):
            line += f" ({stats.top1_score:.2f})"
        lines.append(line)
    if stats.top2_label is not None:
        line = f"top-2: {stats.top2_label}"
        if stats.top2_score is not None and np.isfinite(stats.top2_score):
            line += f" ({stats.top2_score:.2f})"
        lines.append(line)
    if stats.margin is not None and np.isfinite(stats.margin):
        margin_line = f"margin: {stats.margin:.2f}"
        rank_lines = [line for line in stats.extra_lines if line.startswith("true mother rank:")]
        if rank_lines:
            margin_line += f"  ·  {rank_lines[0].replace('true mother rank:', 'true mother').strip()}"
        lines.append(margin_line)
    else:
        rank_lines = [line for line in stats.extra_lines if line.startswith("true mother rank:")]
        lines.extend(rank_lines)
    if stats.shortlist_initial is not None or stats.shortlist_filtered is not None:
        init = "?" if stats.shortlist_initial is None else str(stats.shortlist_initial)
        filt = "?" if stats.shortlist_filtered is None else str(stats.shortlist_filtered)
        lines.append(f"shortlist: {init} → {filt}")
    other_extra = [line for line in stats.extra_lines if not line.startswith("true mother rank:")]
    lines.extend(other_extra)
    if stats.note and stats.note not in lines:
        has_specific_exclusion = any("excluded" in line.lower() for line in stats.extra_lines)
        if not has_specific_exclusion:
            lines.append(stats.note)
    return lines


def populate_stats_axes(ax: Axes, stats: PanelStats) -> None:
    """Render audit statistics in a dedicated axes below the microscopy panel."""
    lines = format_stats_lines(stats)
    ax.set_axis_off()
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    if not lines:
        return
    ax.text(
        0.02,
        0.92,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        color="#111111",
        linespacing=1.5,
        wrap=False,
        bbox=dict(
            boxstyle="round,pad=0.55",
            facecolor="#f4f4f4",
            edgecolor="#999999",
            linewidth=1.0,
            alpha=1.0,
        ),
        zorder=5,
    )


def draw_stats_box(ax: Axes, stats: PanelStats) -> None:
    """Legacy overlay helper; prefer ``populate_stats_axes`` on a dedicated strip."""
    lines = format_stats_lines(stats)
    if not lines:
        return
    ax.text(
        0.02,
        0.98,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
        color="white",
        linespacing=1.4,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="black", alpha=0.82, edgecolor="white", linewidth=0.6),
        zorder=20,
        path_effects=[pe.withStroke(linewidth=1.5, foreground="black")],
    )


def load_event_rank_stats(
    predictions_csv: Path | None,
    *,
    movie: str,
    event_id: int,
    true_mother_cell_id: int | None,
) -> PanelStats:
    stats = PanelStats()
    if predictions_csv is None or not predictions_csv.is_file():
        return stats
    pred = pd.read_csv(predictions_csv)
    sub = pred.loc[
        (pred["movie"].astype(str) == str(movie)) & (pred["event_id"].astype(int) == int(event_id))
    ].copy()
    if sub.empty or "pred_rank" not in sub.columns:
        return stats
    score_col = "model_score" if "model_score" in sub.columns else "score"
    sub = sub.sort_values("pred_rank")
    top1 = sub.iloc[0]
    stats.top1_label = f"cell {int(top1['candidate_cell_id'])}"
    stats.top1_score = float(top1[score_col]) if score_col in top1 else None
    if len(sub) >= 2:
        top2 = sub.iloc[1]
        stats.top2_label = f"cell {int(top2['candidate_cell_id'])}"
        stats.top2_score = float(top2[score_col]) if score_col in top2 else None
        if stats.top1_score is not None and stats.top2_score is not None:
            stats.margin = float(stats.top1_score - stats.top2_score)
    if true_mother_cell_id is not None:
        true_row = sub.loc[sub["candidate_cell_id"].astype(int) == int(true_mother_cell_id)]
        if not true_row.empty and "pred_rank" in true_row.columns:
            stats.extra_lines.append(f"true mother rank: #{int(true_row.iloc[0]['pred_rank'])}")
    return stats


def load_shortlist_sizes(
    candidates_csv: Path | None,
    *,
    movie: str,
    event_id: int,
    crop_run_root: Path,
    crop_detail: str,
) -> tuple[int | None, int | None]:
    if candidates_csv is None or not candidates_csv.is_file():
        return None, None
    full = pd.read_csv(candidates_csv)
    sub = full.loc[
        (full["movie"].astype(str) == str(movie)) & (full["event_id"].astype(int) == int(event_id))
    ]
    if sub.empty:
        return None, None
    init_n = int(sub["candidate_cell_id"].nunique())
    geo = geometry_filter_kwargs_from_paths(
        sub,
        cell_regions_csv=crop_run_root / crop_detail / "features" / "cell_regions_all.csv",
        crop_run_root=crop_run_root,
        crop_detail=crop_detail,
    )
    filt = apply_candidate_filter(sub, "fair_adult_disk_pm1", **geo)
    return init_n, int(filt["candidate_cell_id"].nunique())


def _finite_rect(x: object, y: object, w: object, h: object) -> tuple[float, float, float, float] | None:
    vals = [x, y, w, h]
    if any(pd.isna(v) for v in vals):
        return None
    xf, yf, wf, hf = float(x), float(y), float(w), float(h)
    if wf <= 0 or hf <= 0:
        return None
    return xf, yf, wf, hf


def _panel_event_label(spec: Mapping[str, Any], resolved: ResolvedCase) -> str:
    movie = str(resolved.movie)
    frame = int(resolved.frame)
    if resolved.event_id is not None:
        return f"{movie} · event {int(resolved.event_id)} · t_birth={frame}"
    if resolved.anchor_id is not None:
        return f"{movie} · anchor {int(resolved.anchor_id)} · frame {frame}"
    return f"{movie} · frame {frame}"


def _resolve_mother_annotation(
    eval_dir: Path,
    *,
    anchor_id: int,
    frame: int,
    fallback_xy: tuple[float, float] | None = None,
) -> tuple[tuple[float, float] | None, tuple[float, float, float, float] | None]:
    anchors_csv = resolve_centroid_anchor_training_csv(eval_dir)
    if anchors_csv is None or not anchors_csv.is_file():
        return fallback_xy, None
    df = pd.read_csv(anchors_csv)
    aid_col = "anchor_id" if "anchor_id" in df.columns else "anchor_index"
    sub = df.loc[df[aid_col].astype(int) == int(anchor_id)]
    if sub.empty:
        return fallback_xy, None
    slice_col = "annotated_slice" if "annotated_slice" in sub.columns else "frame"
    rows = sub.loc[sub[slice_col].astype(int) == int(frame)]
    if rows.empty:
        rows = sub.iloc[[0]]
    row = rows.iloc[0]
    mother_xy = fallback_xy
    mx = row.get("mother_x_frame", row.get("mother_x"))
    my = row.get("mother_y_frame", row.get("mother_y"))
    if pd.notna(mx) and pd.notna(my):
        mother_xy = (float(mx), float(my))
    mother_roi = _finite_rect(
        row.get("mother_roi_x_frame", row.get("mother_roi_x")),
        row.get("mother_roi_y_frame", row.get("mother_roi_y")),
        row.get("mother_roi_w_frame", row.get("mother_roi_w")),
        row.get("mother_roi_h_frame", row.get("mother_roi_h")),
    )
    return mother_xy, mother_roi


def _draw_true_mother_annotation(
    ax: Axes,
    pt,
    *,
    mother_xy: tuple[float, float] | None,
    mother_roi: tuple[float, float, float, float] | None,
) -> None:
    if mother_roi is not None:
        x, y, w, h = mother_roi
        px, py = pt(x, y)
        ax.add_patch(
            Rectangle(
                (px, py),
                w,
                h,
                fill=False,
                edgecolor="#1EB43C",
                linewidth=2.0,
                linestyle="--",
                zorder=11,
            )
        )
        draw_center(ax, px + w / 2.0, py + h / 2.0, "#1EB43C", size=4.5)
    elif mother_xy is not None:
        px, py = pt(*mother_xy)
        ax.add_patch(Circle((px, py), 10.0, fill=False, edgecolor="#1EB43C", linewidth=2.0, linestyle="--", zorder=11))
        draw_center(ax, px, py, "#1EB43C", size=4.5)


def resolve_anchor_row(eval_dir: Path, anchor_id: int) -> pd.Series:
    anchors_csv = resolve_centroid_anchor_training_csv(eval_dir)
    if anchors_csv is None or not anchors_csv.is_file():
        raise FileNotFoundError(f"No centroid anchor CSV for {eval_dir}")
    df = pd.read_csv(anchors_csv)
    aid_col = "anchor_id" if "anchor_id" in df.columns else "anchor_index"
    row = df.loc[df[aid_col].astype(int) == int(anchor_id)]
    if row.empty:
        raise ValueError(f"anchor {anchor_id} not found in {anchors_csv}")
    return row.iloc[0]


def resolve_case(
    spec: Mapping[str, Any],
    *,
    eval_dir: Path,
    predictions_csv: Path | None,
    candidates_csv: Path | None,
    crop_run_root: Path,
    crop_detail: str,
    default_crop_half: int,
) -> ResolvedCase:
    movie = str(spec["movie"])
    case_type = str(spec["case_type"])
    crop_half = int(spec.get("crop_half", default_crop_half))
    stats = PanelStats(note=CASE_NOTES.get(case_type, ""))

    true_mother = spec.get("true_mother_cell_id")
    pred_mother = spec.get("predicted_mother_cell_id")
    event_id = spec.get("event_id")
    anchor_id = spec.get("anchor_id")
    frame = spec.get("frame")
    center_x = spec.get("center_x")
    center_y = spec.get("center_y")
    true_bud_xy = spec.get("true_bud_xy")
    true_mother_xy = spec.get("true_mother_xy")
    if true_mother_xy is None and spec.get("mother_xy") is not None:
        mxy = spec["mother_xy"]
        true_mother_xy = (float(mxy[0]), float(mxy[1]))
    true_mother_roi: tuple[float, float, float, float] | None = None
    candidate_ids = list(spec.get("candidate_ids") or [])
    filtered_candidate_ids = list(spec.get("filtered_candidate_ids") or [])

    if event_id is not None:
        plan = plan_budding_event_montage(eval_dir=eval_dir, event_id=int(event_id), crop_half=crop_half)
        frame = int(spec.get("frame", plan.t_birth))
        center_x = float(center_x if center_x is not None else plan.center_x)
        center_y = float(center_y if center_y is not None else plan.center_y)
        if predictions_csv is not None:
            pred = pd.read_csv(predictions_csv)
            psub = pred.loc[
                (pred["movie"].astype(str) == movie) & (pred["event_id"].astype(int) == int(event_id))
            ]
            if not psub.empty:
                if anchor_id is None and "anchor_id" in psub.columns and pd.notna(psub.iloc[0]["anchor_id"]):
                    anchor_id = int(psub.iloc[0]["anchor_id"])
                if true_mother is None and "manual_mother_cell_id" in psub.columns:
                    val = psub.iloc[0]["manual_mother_cell_id"]
                    if pd.notna(val):
                        true_mother = int(val)
                if pred_mother is None and "pred_rank" in psub.columns:
                    top = psub.sort_values("pred_rank").iloc[0]
                    pred_mother = int(top["candidate_cell_id"])
                if true_mother_xy is None and {"anchor_mother_x", "anchor_mother_y"}.issubset(psub.columns):
                    ax0 = psub.iloc[0]["anchor_mother_x"]
                    ay0 = psub.iloc[0]["anchor_mother_y"]
                    if pd.notna(ax0) and pd.notna(ay0):
                        true_mother_xy = (float(ax0), float(ay0))
                stats = load_event_rank_stats(
                    predictions_csv,
                    movie=movie,
                    event_id=int(event_id),
                    true_mother_cell_id=int(true_mother) if true_mother is not None else None,
                )
                stats.note = CASE_NOTES.get(case_type, stats.note)
        if candidates_csv is not None and not candidate_ids and case_type in {
            "wrong_direction",
            "confident_wrong",
            "filtered_shortlist",
            "not_in_candidates",
        }:
            ctab = pd.read_csv(candidates_csv)
            csub = ctab.loc[
                (ctab["movie"].astype(str) == movie) & (ctab["event_id"].astype(int) == int(event_id))
            ]
            candidate_ids = sorted(csub["candidate_cell_id"].astype(int).unique().tolist())
            init_n, filt_n = load_shortlist_sizes(
                candidates_csv,
                movie=movie,
                event_id=int(event_id),
                crop_run_root=crop_run_root,
                crop_detail=crop_detail,
            )
            stats.shortlist_initial = init_n
            stats.shortlist_filtered = filt_n
            if not filtered_candidate_ids:
                geo = geometry_filter_kwargs_from_paths(
                    csub,
                    cell_regions_csv=crop_run_root / crop_detail / "features" / "cell_regions_all.csv",
                    crop_run_root=crop_run_root,
                    crop_detail=crop_detail,
                )
                filt = apply_candidate_filter(csub, "fair_adult_disk_pm1", **geo)
                filtered_candidate_ids = sorted(filt["candidate_cell_id"].astype(int).unique().tolist())
            if case_type == "filtered_shortlist" and true_mother is not None:
                ctx = geo["geometry_context"]
                daughter_id = None
                if not ctx.daughter_by_event.empty:
                    drow = ctx.daughter_by_event.loc[
                        (ctx.daughter_by_event["movie"].astype(str) == movie)
                        & (ctx.daughter_by_event["event_id"].astype(int) == int(event_id))
                    ]
                    if not drow.empty:
                        daughter_id = int(drow.iloc[0]["daughter_cell_id"])
                if daughter_id is not None and daughter_id == int(true_mother):
                    stats.extra_lines.append(f"excluded: daughter_cell_id={daughter_id}")
                else:
                    cells = pd.read_csv(crop_run_root / crop_detail / "features" / "cell_regions_all.csv")
                    tb = int(frame)
                    pres = cells.loc[
                        (cells["movie"].astype(str) == movie)
                        & (cells["cell_id"].astype(int) == int(true_mother))
                        & (cells["frame"].astype(int).isin({tb - 1, tb, tb + 1}))
                    ]
                    if pres.empty:
                        stats.extra_lines.append("excluded: not tracked at t_birth±1")
                    else:
                        stats.extra_lines.append("excluded: fails adult-disk rule")

    if case_type == "false_negative_bud":
        anchor_id = int(spec["anchor_id"])
        row = resolve_anchor_row(eval_dir, anchor_id)
        frame = int(spec.get("frame", row.get("anchor_t", row.get("t", 18))))
        if true_bud_xy is None:
            bx = row.get("x", row.get("bud_x_frame"))
            by = row.get("y", row.get("bud_y_frame"))
            true_bud_xy = (float(bx), float(by))
        if true_mother is None:
            mx = row.get("mother_x_frame", row.get("mother_x"))
            my = row.get("mother_y_frame", row.get("mother_y"))
            if pd.notna(mx) and pd.notna(my):
                true_mother_xy = (float(mx), float(my))
                center_x = float((float(true_bud_xy[0]) + float(mx)) / 2)
                center_y = float((float(true_bud_xy[1]) + float(my)) / 2)
        if center_x is None or center_y is None:
            center_x = float(true_bud_xy[0])
            center_y = float(true_bud_xy[1])

    if center_x is None or center_y is None:
        raise ValueError(f"Could not resolve crop center for case {spec.get('title')}")
    if frame is None:
        raise ValueError(f"Could not resolve frame for case {spec.get('title')}")

    if spec.get("top1_score") is not None:
        stats.top1_score = float(spec["top1_score"])
    if spec.get("top2_score") is not None:
        stats.top2_score = float(spec["top2_score"])
    if spec.get("margin") is not None:
        stats.margin = float(spec["margin"])
    if spec.get("shortlist_size") is not None:
        stats.shortlist_filtered = int(spec["shortlist_size"])
    if spec.get("note"):
        stats.note = str(spec["note"])

    if anchor_id is None and spec.get("anchor_id") is not None:
        anchor_id = int(spec["anchor_id"])
    if anchor_id is not None and frame is not None:
        true_mother_xy, true_mother_roi = _resolve_mother_annotation(
            eval_dir,
            anchor_id=int(anchor_id),
            frame=int(frame),
            fallback_xy=true_mother_xy,
        )

    return ResolvedCase(
        spec=spec,
        movie=movie,
        frame=int(frame),
        center_x=float(center_x),
        center_y=float(center_y),
        crop_half=crop_half,
        event_id=int(event_id) if event_id is not None else None,
        anchor_id=int(anchor_id) if anchor_id is not None else None,
        true_mother_cell_id=int(true_mother) if true_mother is not None else None,
        predicted_mother_cell_id=int(pred_mother) if pred_mother is not None else None,
        true_bud_xy=tuple(true_bud_xy) if true_bud_xy is not None else None,
        true_mother_xy=tuple(true_mother_xy) if true_mother_xy is not None else None,
        true_mother_roi=true_mother_roi,
        predicted_bud_event_id=int(event_id) if event_id is not None else None,
        candidate_ids=candidate_ids,
        filtered_candidate_ids=filtered_candidate_ids,
        stats=stats,
    )


def _mother_xy_from_anchor(eval_dir: Path, anchor_id: int) -> tuple[float, float] | None:
    try:
        row = resolve_anchor_row(eval_dir, anchor_id)
    except (FileNotFoundError, ValueError):
        return None
    mx = row.get("mother_x_frame", row.get("mother_x"))
    my = row.get("mother_y_frame", row.get("mother_y"))
    if pd.notna(mx) and pd.notna(my):
        return float(mx), float(my)
    return None


def render_error_panel(
    ax: Axes,
    *,
    resolved: ResolvedCase,
    data: EvalData,
    movie_stack: np.ndarray,
) -> None:
    spec = resolved.spec
    case_type = str(spec["case_type"])
    frame = resolved.frame
    rgb_full = load_movie_frame(movie_stack, frame)
    cx, cy = resolved.center_x, resolved.center_y
    ch = resolved.crop_half

    if case_type == "false_positive_bud" and resolved.predicted_bud_event_id is not None:
        draw_bud_masks_for_event(
            rgb_full,
            data,
            frame=frame,
            event_id=resolved.predicted_bud_event_id,
            color=PRED_BUD_RGB,
            alpha=0.28,
            thickness=2,
        )
        if resolved.predicted_mother_cell_id is not None:
            draw_mask_outline(
                rgb_full,
                data.cell_cache,
                data.cell_regions,
                frame=frame,
                object_id_col="cell_id",
                object_id=resolved.predicted_mother_cell_id,
                color=PRED_MOTHER_RGB,
            )

    elif case_type == "false_negative_bud":
        pass  # markers drawn after crop

    elif case_type in {"wrong_direction", "confident_wrong"}:
        if resolved.predicted_bud_event_id is not None:
            draw_bud_masks_for_event(
                rgb_full, data, frame=frame, event_id=resolved.predicted_bud_event_id,
                color=TRUE_BUD_RGB, alpha=0.24, thickness=2,
            )
        if resolved.true_mother_cell_id is not None:
            draw_mask_outline(
                rgb_full, data.cell_cache, data.cell_regions, frame=frame, object_id_col="cell_id",
                object_id=resolved.true_mother_cell_id, color=TRUE_MOTHER_RGB,
            )
        if resolved.predicted_mother_cell_id is not None:
            draw_mask_outline(
                rgb_full, data.cell_cache, data.cell_regions, frame=frame, object_id_col="cell_id",
                object_id=resolved.predicted_mother_cell_id, color=PRED_MOTHER_RGB,
            )

    elif case_type == "filtered_shortlist":
        if resolved.predicted_bud_event_id is not None:
            draw_bud_masks_for_event(
                rgb_full, data, frame=frame, event_id=resolved.predicted_bud_event_id,
                color=TRUE_BUD_RGB, alpha=0.24, thickness=2,
            )
        for cid in resolved.filtered_candidate_ids:
            if resolved.true_mother_cell_id is not None and int(cid) == int(resolved.true_mother_cell_id):
                continue
            draw_mask_outline(
                rgb_full, data.cell_cache, data.cell_regions, frame=frame, object_id_col="cell_id",
                object_id=int(cid), color=CANDIDATE_RGB, alpha=0.06, thickness=1, dashed=True,
            )
        if resolved.predicted_mother_cell_id is not None:
            draw_mask_outline(
                rgb_full, data.cell_cache, data.cell_regions, frame=frame, object_id_col="cell_id",
                object_id=resolved.predicted_mother_cell_id, color=PRED_MOTHER_RGB,
            )

    elif case_type == "not_in_candidates":
        if resolved.predicted_bud_event_id is not None:
            draw_bud_masks_for_event(
                rgb_full, data, frame=frame, event_id=resolved.predicted_bud_event_id,
                color=TRUE_BUD_RGB, alpha=0.24, thickness=2,
            )
        for cid in resolved.candidate_ids:
            draw_mask_outline(
                rgb_full, data.cell_cache, data.cell_regions, frame=frame, object_id_col="cell_id",
                object_id=int(cid), color=CANDIDATE_RGB, alpha=0.06, thickness=1, dashed=True,
            )
        if resolved.predicted_mother_cell_id is not None:
            draw_mask_outline(
                rgb_full, data.cell_cache, data.cell_regions, frame=frame, object_id_col="cell_id",
                object_id=resolved.predicted_mother_cell_id, color=PRED_MOTHER_RGB,
            )

    crop, ys, xs = crop_image(rgb_full, cx, cy, ch)

    def pt(x: float, y: float) -> tuple[float, float]:
        return to_crop_xy(x, y, ys, xs, ch, cy, cx)

    ax.imshow(crop)
    ax.set_xticks([])
    ax.set_yticks([])

    if case_type == "false_negative_bud":
        if resolved.true_bud_xy is not None:
            px, py = pt(*resolved.true_bud_xy)
            ax.add_patch(Circle((px, py), 8.0, fill=False, edgecolor="#00D2D2", linewidth=2.0))
            draw_center(ax, px, py, "#00D2D2", size=4.5)
        mother_xy = resolved.true_mother_xy
        if mother_xy is None and resolved.anchor_id is not None:
            mother_xy = _mother_xy_from_anchor(data.eval_dir, int(resolved.anchor_id))
        _draw_true_mother_annotation(ax, pt, mother_xy=mother_xy, mother_roi=resolved.true_mother_roi)

    if case_type == "filtered_shortlist":
        _draw_true_mother_annotation(
            ax,
            pt,
            mother_xy=resolved.true_mother_xy,
            mother_roi=resolved.true_mother_roi,
        )

    if case_type == "not_in_candidates":
        _draw_true_mother_annotation(
            ax,
            pt,
            mother_xy=resolved.true_mother_xy,
            mother_roi=resolved.true_mother_roi,
        )

    for cell_id, color in (
        (resolved.true_mother_cell_id, "#1EB43C"),
        (resolved.predicted_mother_cell_id, "#FF8C00"),
    ):
        if cell_id is None:
            continue
        rows = data.cell_regions.loc[
            (data.cell_regions["cell_id"].astype(int) == int(cell_id))
            & (data.cell_regions["frame"].astype(int) == frame)
        ]
        if not rows.empty:
            x, y = float(rows.iloc[0]["x"]), float(rows.iloc[0]["y"])
            px, py = pt(x, y)
            draw_center(ax, px, py, color)

    if resolved.predicted_bud_event_id is not None:
        bud_pts = data.bud_regions.loc[
            (data.bud_regions["event_id"].astype(int) == int(resolved.predicted_bud_event_id))
            & (data.bud_regions["frame"].astype(int) == frame)
        ]
        bud_color = "#E62D2D" if case_type == "false_positive_bud" else "#00D2D2"
        for _, det in bud_pts.iterrows():
            px, py = pt(float(det["x"]), float(det["y"]))
            draw_center(ax, px, py, bud_color, size=4.5)

    title = str(spec.get("title", ""))
    ax.set_title(
        f"{title}\n{_panel_event_label(spec, resolved)}",
        fontsize=9.5,
        fontweight="bold",
        loc="left",
        pad=8,
        linespacing=1.25,
    )
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#CCCCCC")
        spine.set_linewidth(0.8)


def render_legend(fig: Figure) -> None:
    entries = [
        ("True mother", TRUE_MOTHER_RGB),
        ("Predicted mother", PRED_MOTHER_RGB),
        ("True bud", TRUE_BUD_RGB),
        ("Predicted bud", PRED_BUD_RGB),
    ]
    ax = fig.add_axes([0.08, 0.015, 0.84, 0.045])
    ax.set_axis_off()
    n = len(entries)
    for i, (label, rgb) in enumerate(entries):
        x = i / n + 0.03
        color = tuple(c / 255.0 for c in rgb)
        ax.plot([x, x + 0.028], [0.5, 0.5], color=color, linewidth=3.2, solid_capstyle="round", transform=ax.transAxes)
        ax.plot([x + 0.014], [0.5], "o", color=color, markersize=5.5, transform=ax.transAxes)
        ax.text(x + 0.034, 0.5, label, transform=ax.transAxes, va="center", ha="left", fontsize=9.5, color="#111111")


def build_figure(
    cases: Sequence[Mapping[str, Any]],
    *,
    crop_run_root: Path,
    crop_detail: str,
    predictions_csv: Path | None,
    candidates_csv: Path | None,
    config_dir: Path,
    delta_pattern: str,
    default_crop_half: int = 72,
    suptitle: str = "Representative top-1 mother-assignment and bud-detection errors",
    dpi: int = 300,
    require_six_panels: bool = True,
) -> Figure:
    if require_six_panels and len(cases) != 6:
        raise ValueError(f"Expected exactly 6 cases, got {len(cases)}")

    movie_stacks: dict[str, np.ndarray] = {}
    eval_cache: dict[str, EvalData] = {}

    nrows, ncols = (3, 2) if len(cases) == 6 else (1, len(cases))
    fig_h = 17.4 if len(cases) == 6 else 5.8
    fig = plt.figure(figsize=(10.8, fig_h), dpi=dpi)
    fig.patch.set_facecolor("white")
    outer = gridspec.GridSpec(
        nrows,
        ncols,
        figure=fig,
        hspace=0.52,
        wspace=0.14,
        top=0.93,
        bottom=0.07,
        left=0.04,
        right=0.98,
    )

    for i, spec in enumerate(cases):
        row, col = divmod(i, ncols)
        inner = outer[row, col].subgridspec(2, 1, height_ratios=[3.8, 1.75], hspace=0.14)
        ax_img = fig.add_subplot(inner[0])
        ax_stats = fig.add_subplot(inner[1])

        movie = str(spec["movie"])
        eval_dir = crop_run_root / crop_detail / f"eval_{movie}"
        if movie not in eval_cache:
            eval_cache[movie] = load_eval_data(eval_dir)
        if movie not in movie_stacks:
            movie_path = resolve_input_movie(movie=movie, config_dir=config_dir, delta_pattern=delta_pattern)
            movie_stacks[movie] = _load_brightfield_stack(movie_path, channel_index=0)

        resolved = resolve_case(
            spec,
            eval_dir=eval_dir,
            predictions_csv=predictions_csv,
            candidates_csv=candidates_csv,
            crop_run_root=crop_run_root,
            crop_detail=crop_detail,
            default_crop_half=default_crop_half,
        )
        render_error_panel(ax_img, resolved=resolved, data=eval_cache[movie], movie_stack=movie_stacks[movie])
        populate_stats_axes(ax_stats, resolved.stats)

    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=0.985)
    if len(cases) == 6:
        render_legend(fig)
    return fig


def save_figure(fig: Figure, png_path: Path, pdf_path: Path, *, dpi: int = 300) -> None:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor="white", pad_inches=0.12)
    fig.savefig(pdf_path, facecolor="white", pad_inches=0.12)
    plt.close(fig)
