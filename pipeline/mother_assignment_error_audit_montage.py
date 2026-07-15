"""Six-panel mother-assignment / bud-validation error audit montage."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from mother_assignment.experiments.label_free_ranking.rankers import (
    build_label_free_ranker,
    event_percentile_evidence,
    feature_direction,
)
from mother_assignment.models.candidate_geometry_filter import (
    DEFAULT_ADULT_AREA_REFERENCE_PX,
    adult_cell_radius_px,
    geometry_filter_kwargs_from_paths,
)
from mother_assignment.models.data import apply_candidate_filter
from mother_assignment.models.feature_sets import FEATURE_SETS

from pipeline.budding_event_brightfield_montage import (
    BUD_COLOR,
    MANUAL_MOTHER_COLOR,
    PREDICTED_MOTHER_COLOR,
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

logger = logging.getLogger(__name__)

CELL_OUTLINE_COLOR = (160, 160, 160)
CANDIDATE_PALETTE = [
    "#4C78A8",
    "#F58518",
    "#E45756",
    "#72B7B2",
    "#54A24B",
    "#EECA3B",
    "#B279A2",
    "#FF9DA6",
]

EE6_FEATURES = FEATURE_SETS["ee_teacher_curated6"]
EE6_SHORT = {
    "candidate_area_birth_norm": "area",
    "neck_corridor_ease_max": "neck",
    "deform_local_birth": "deform",
    "deriv_laplacian_neck_structure_pre_to_early_delta": "lapl.",
    "birth_band_overlap": "overlap",
    "deriv_valid_fraction": "valid",
}


@dataclass(frozen=True)
class ErrorAuditPanelSpec:
    panel_id: str
    title: str
    caption: str
    movie: str
    kind: str
    event_id: int | None = None
    frame: int | None = None
    manual_xy: tuple[float, float] | None = None
    mother_xy: tuple[float, float] | None = None
    manual_mother_cell_id: int | None = None
    predicted_mother_cell_id: int | None = None
    anchor_id: int | None = None


DEFAULT_PANELS: tuple[ErrorAuditPanelSpec, ...] = (
    ErrorAuditPanelSpec(
        panel_id="bud_fp",
        title="1. False-positive bud",
        caption="Pipeline bud event with no manual anchor",
        movie="mov1",
        kind="bud_fp",
        event_id=20,
    ),
    ErrorAuditPanelSpec(
        panel_id="bud_fn",
        title="2. False-negative bud",
        caption="Manual bud anchor with no matched pipeline event",
        movie="mov1",
        kind="bud_fn",
        frame=18,
        manual_xy=(314.0, 2.0),
        anchor_id=4,
    ),
    ErrorAuditPanelSpec(
        panel_id="ranker_wrong_direction",
        title="3. Features mis-rank mothers",
        caption="EE and ranker disagree; cues favor different candidates",
        movie="mov2",
        kind="ranker_wrong_direction",
        event_id=23,
        manual_mother_cell_id=18,
        predicted_mother_cell_id=64,
    ),
    ErrorAuditPanelSpec(
        panel_id="ranker_confident_wrong",
        title="4. Confident wrong mother",
        caption="Large ranker margin but incorrect top-1",
        movie="mov2",
        kind="ranker_confident_wrong",
        event_id=58,
        manual_mother_cell_id=192,
        predicted_mother_cell_id=190,
    ),
    ErrorAuditPanelSpec(
        panel_id="mother_filtered_out",
        title="5. Mother excluded from fair shortlist",
        caption="Manual mother in initial shortlist but removed before ranker evaluation",
        movie="mov4",
        kind="mother_filtered_out",
        event_id=4,
        manual_mother_cell_id=20,
        predicted_mother_cell_id=18,
    ),
    ErrorAuditPanelSpec(
        panel_id="mother_not_in_candidates",
        title="6. Mother absent from candidates",
        caption="ROI mother not among generated candidates (others present)",
        movie="mov2",
        kind="mother_not_in_candidates",
        event_id=57,
        mother_xy=(50.0, 489.0),
        anchor_id=75,
    ),
)


@dataclass
class EvalAssets:
    eval_dir: Path
    bud_regions: pd.DataFrame
    cell_regions: pd.DataFrame
    bud_cache: dict
    cell_cache: dict


def _resolve_input_movie(*, movie: str, config_dir: Path, delta_pattern: str) -> Path:
    config_path = config_dir / f"pipeline_config_{delta_pattern}_{movie}.yaml"
    config = load_pipeline_config(config_path)
    input_movie = expand_path(config.input_data)
    if input_movie is None or not Path(input_movie).is_file():
        raise FileNotFoundError(f"input_data not found for {movie}: {config.input_data}")
    return Path(input_movie)


def _load_eval_assets(eval_dir: Path) -> EvalAssets:
    bud_regions = pd.read_csv(eval_dir / "annotations" / "regions.csv").copy()
    cell_regions = pd.read_csv(eval_dir / "segmentation" / "regions.csv").copy()
    bud_regions["mask_key"] = bud_regions["detection_id"].map(_normalize_detection_key)
    cell_regions["mask_key"] = cell_regions["detection_id"].map(_normalize_detection_key)
    bud_masks = _load_npz_masks(eval_dir / "budding_regions" / "budding_regions_detection_masks.npz")
    cell_masks = _load_npz_masks(eval_dir / "segmentation" / "cell_detection_masks.npz")
    return EvalAssets(
        eval_dir=eval_dir,
        bud_regions=bud_regions,
        cell_regions=cell_regions,
        bud_cache=_build_crop_mask_cache(bud_regions, bud_masks),
        cell_cache=_build_crop_mask_cache(cell_regions, cell_masks),
    )


def _crop_slices(
    *,
    h: int,
    w: int,
    points_xy: Sequence[tuple[float, float]],
    pad: int = 48,
) -> tuple[slice, slice]:
    xs = [float(x) for x, _ in points_xy if np.isfinite(x)]
    ys = [float(y) for _, y in points_xy if np.isfinite(y)]
    if not xs or not ys:
        cy, cx = h // 2, w // 2
        r = min(h, w) // 5
        return slice(cy - r, cy + r), slice(cx - r, cx + r)
    x0 = max(0, int(np.floor(min(xs))) - pad)
    x1 = min(w, int(np.ceil(max(xs))) + pad + 1)
    y0 = max(0, int(np.floor(min(ys))) - pad)
    y1 = min(h, int(np.ceil(max(ys))) + pad + 1)
    return slice(y0, y1), slice(x0, x1)


def _frame_to_index(frame: int, n_frames: int, *, frame_base: int = 1) -> int:
    idx = int(frame) - int(frame_base) if frame_base == 1 else int(frame)
    if not 0 <= idx < n_frames:
        raise ValueError(f"Frame {frame} out of range (n={n_frames})")
    return idx


def _to_crop_xy(x: float, y: float, ys: slice, xs: slice) -> tuple[float, float]:
    return float(x - xs.start), float(y - ys.start)


def _draw_axes_label(ax: Axes, text: str, *, loc: str = "upper left") -> None:
    coords = {
        "upper left": (0.03, 0.97, "top", "left"),
        "lower left": (0.03, 0.03, "bottom", "left"),
        "lower right": (0.97, 0.03, "bottom", "right"),
    }
    x, y, va, ha = coords.get(loc, coords["upper left"])
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        va=va,
        ha=ha,
        color="white",
        fontsize=7,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.82, edgecolor="white", linewidth=0.5),
        zorder=12,
        path_effects=[pe.withStroke(linewidth=1.8, foreground="black")],
    )


def _draw_center_marker(ax: Axes, x: float, y: float, *, color: str, size: float = 6.0) -> None:
    ax.plot([x], [y], marker="+", markersize=size, markeredgewidth=1.8, color=color, zorder=11)
    ax.plot(
        [x],
        [y],
        marker="o",
        markersize=size * 0.55,
        markerfacecolor="none",
        markeredgecolor=color,
        markeredgewidth=1.4,
        zorder=10,
    )


def _cell_mask_overlay(
    rgb: np.ndarray,
    assets: EvalAssets,
    *,
    frame: int,
    cell_id: int,
    color: tuple[int, int, int],
    alpha: float,
    thickness: int = 2,
) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    rows = assets.cell_regions.loc[
        (assets.cell_regions["cell_id"].astype(int) == int(cell_id))
        & (assets.cell_regions["frame"].astype(int) == int(frame))
    ]
    for _, det in rows.iterrows():
        info = assets.cell_cache.get((int(frame), str(det["mask_key"])))
        if info is not None:
            _apply_crop_overlay(rgb, info, color, alpha=alpha, outline_thickness=thickness)
        points.append((float(det["x"]), float(det["y"])))
    return points


def _bud_mask_overlay(
    rgb: np.ndarray,
    assets: EvalAssets,
    *,
    frame: int,
    event_id: int,
) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    rows = assets.bud_regions.loc[
        (assets.bud_regions["event_id"].astype(int) == int(event_id))
        & (assets.bud_regions["frame"].astype(int) == int(frame))
    ]
    for _, det in rows.iterrows():
        info = assets.bud_cache.get((int(frame), str(det["mask_key"])))
        if info is not None:
            _apply_crop_overlay(rgb, info, BUD_COLOR, alpha=0.5, outline_thickness=2)
        points.append((float(det["x"]), float(det["y"])))
    return points


def _render_rgb_crop(
    ax: Axes,
    *,
    movie_stack: np.ndarray,
    frame: int,
    rgb: np.ndarray,
    points: Sequence[tuple[float, float]],
    markers: Sequence[tuple[float, float, str]],
    legend: Sequence[str] | None = None,
) -> tuple[slice, slice]:
    h, w = rgb.shape[:2]
    ys, xs = _crop_slices(h=h, w=w, points_xy=points)
    crop = rgb[ys, xs]
    ax.imshow(crop)
    ax.set_xticks([])
    ax.set_yticks([])
    for x, y, color in markers:
        cx, cy = _to_crop_xy(x, y, ys, xs)
        if 0 <= cx < crop.shape[1] and 0 <= cy < crop.shape[0]:
            _draw_center_marker(ax, cx, cy, color=color)
    if legend:
        ax.legend(legend, loc="lower right", fontsize=5.5, framealpha=0.85, borderpad=0.3)
    return ys, xs


def _event_candidate_table(
    candidates_csv: Path,
    *,
    movie: str,
    event_id: int,
) -> pd.DataFrame:
    df = pd.read_csv(candidates_csv)
    return df.loc[
        (df["movie"].astype(str) == str(movie)) & (df["event_id"].astype(int) == int(event_id))
    ].copy()


def _score_ee_ranks(sub: pd.DataFrame) -> pd.DataFrame:
    ranker = build_label_free_ranker("untrained_equal_energy")
    feat_cols = [c for c in EE6_FEATURES if c in sub.columns]
    out = sub.copy()
    out["ee_score"] = ranker.score(out, feat_cols)
    out["ee_rank"] = (
        out["ee_score"].rank(method="first", ascending=False).astype(int)
    )
    return out


def _merge_ranker_ranks(
    sub: pd.DataFrame,
    predictions_csv: Path | None,
    *,
    movie: str,
    event_id: int,
) -> pd.DataFrame:
    out = sub.copy()
    if predictions_csv is None or not predictions_csv.is_file():
        out["ranker_rank"] = np.nan
        out["ranker_score"] = np.nan
        return out
    pred = pd.read_csv(predictions_csv)
    psub = pred.loc[
        (pred["movie"].astype(str) == str(movie)) & (pred["event_id"].astype(int) == int(event_id))
    ]
    if psub.empty:
        out["ranker_rank"] = np.nan
        out["ranker_score"] = np.nan
        return out
    score_col = "model_score" if "model_score" in psub.columns else "score"
    rank_cols = psub[["candidate_cell_id", "pred_rank", score_col]].rename(
        columns={"pred_rank": "ranker_rank", score_col: "ranker_score"}
    )
    return out.drop(columns=["ranker_rank", "ranker_score"], errors="ignore").merge(
        rank_cols,
        on="candidate_cell_id",
        how="left",
    )


def _feature_evidence_matrix(
    sub: pd.DataFrame,
    *,
    cell_ids: Sequence[int],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for feat in EE6_FEATURES:
        if feat not in sub.columns:
            continue
        direction = feature_direction(feat)
        evidence = event_percentile_evidence(sub[feat], direction)
        for cid in cell_ids:
            match = sub.loc[sub["candidate_cell_id"].astype(int) == int(cid)]
            if match.empty:
                continue
            val = float(evidence[match.index[0]])
            rows.append(
                {
                    "feature": EE6_SHORT.get(feat, feat),
                    "cell_id": int(cid),
                    "evidence": val,
                    "direction": direction,
                }
            )
    return pd.DataFrame(rows)


def _filtered_event_table(
    candidates_csv: Path,
    *,
    movie: str,
    event_id: int,
    crop_run_root: Path,
    crop_detail: str,
) -> pd.DataFrame:
    full = _event_candidate_table(candidates_csv, movie=movie, event_id=event_id)
    root = crop_run_root / crop_detail
    geo = geometry_filter_kwargs_from_paths(
        full,
        cell_regions_csv=root / "features" / "cell_regions_all.csv",
        crop_run_root=crop_run_root,
        crop_detail=crop_detail,
    )
    return apply_candidate_filter(full, "fair_adult_disk_pm1", **geo)


def _filter_drop_context(
    candidates_csv: Path,
    *,
    movie: str,
    event_id: int,
    manual_id: int,
    crop_run_root: Path,
    crop_detail: str,
) -> dict[str, Any]:
    initial = _event_candidate_table(candidates_csv, movie=movie, event_id=event_id)
    filtered = _filtered_event_table(
        candidates_csv,
        movie=movie,
        event_id=event_id,
        crop_run_root=crop_run_root,
        crop_detail=crop_detail,
    )
    init_ids = sorted(initial["candidate_cell_id"].astype(int).unique().tolist())
    filt_ids = sorted(filtered["candidate_cell_id"].astype(int).unique().tolist())
    geo = geometry_filter_kwargs_from_paths(
        initial,
        cell_regions_csv=crop_run_root / crop_detail / "features" / "cell_regions_all.csv",
        crop_run_root=crop_run_root,
        crop_detail=crop_detail,
    )
    ctx = geo["geometry_context"]
    daughter_id: int | None = None
    if not ctx.daughter_by_event.empty:
        drow = ctx.daughter_by_event.loc[
            (ctx.daughter_by_event["movie"].astype(str) == str(movie))
            & (ctx.daughter_by_event["event_id"].astype(int) == int(event_id))
        ]
        if not drow.empty:
            daughter_id = int(drow.iloc[0]["daughter_cell_id"])

    manual_row = initial.loc[initial["candidate_cell_id"].astype(int) == int(manual_id)]
    disk_ok = False
    if not manual_row.empty:
        from mother_assignment.models.candidate_geometry_filter import _candidate_touches_adult_disk

        disk_ok = bool(_candidate_touches_adult_disk(manual_row.iloc[0], ctx))

    if daughter_id is not None and daughter_id == int(manual_id):
        reason = "daughter"
    elif not disk_ok:
        reason = "adult_disk"
    else:
        reason = "other"

    return {
        "initial": initial,
        "filtered": filtered,
        "init_ids": init_ids,
        "filt_ids": filt_ids,
        "geometry_context": ctx,
        "daughter_id": daughter_id,
        "disk_ok": disk_ok,
        "reason": reason,
    }


def _mother_disk_touch_by_frame(
    assets: EvalAssets,
    *,
    movie: str,
    event_id: int,
    t_birth: int,
    mother_cell_id: int,
    crop_run_root: Path,
    crop_detail: str,
    candidates_csv: Path,
) -> dict[int, bool]:
    sub = _event_candidate_table(candidates_csv, movie=movie, event_id=event_id)
    root = crop_run_root / crop_detail
    geo = geometry_filter_kwargs_from_paths(
        sub,
        cell_regions_csv=root / "features" / "cell_regions_all.csv",
        crop_run_root=crop_run_root,
        crop_detail=crop_detail,
    )
    ctx = geo["geometry_context"]
    bud = ctx.bud_centroids.loc[
        (ctx.bud_centroids["movie"] == str(movie)) & (ctx.bud_centroids["event_id"] == int(event_id))
    ]
    if bud.empty:
        return {}
    bud_y, bud_x = float(bud.iloc[0]["bud_y"]), float(bud.iloc[0]["bud_x"])
    radius = adult_cell_radius_px(ctx.area_reference_px)
    out: dict[int, bool] = {}
    for off in (-1, 0, 1):
        frame = int(t_birth) + int(off)
        key = (str(movie), frame, int(mother_cell_id))
        if key not in ctx.cell_lookup.index:
            out[frame] = False
            continue
        cell = ctx.cell_lookup.loc[key]
        if isinstance(cell, pd.DataFrame):
            cell = cell.iloc[0]
        dist = math.hypot(float(cell["cell_y"]) - bud_y, float(cell["cell_x"]) - bud_x)
        out[frame] = bool(dist <= (radius + float(cell["cell_r"])))
    return out


def _panel_title(fig: Figure, ax: Axes, spec: ErrorAuditPanelSpec) -> None:
    pos = ax.get_position()
    fig.text(
        pos.x0,
        pos.y1 + 0.012,
        spec.title,
        fontsize=9.5,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    fig.text(
        pos.x0,
        pos.y0 - 0.018,
        spec.caption,
        fontsize=7,
        ha="left",
        va="top",
        color="#333333",
    )


def _render_bud_fp(
    fig: Figure,
    ax: Axes,
    *,
    spec: ErrorAuditPanelSpec,
    assets: EvalAssets,
    movie_stack: np.ndarray,
) -> None:
    ax.set_axis_off()
    sub = ax.get_subplotspec().subgridspec(1, 1)
    ax_img = fig.add_subplot(sub[0, 0])
    event_id = int(spec.event_id)
    plan = plan_budding_event_montage(eval_dir=assets.eval_dir, event_id=event_id)
    frame = int(plan.t_birth)
    idx = _frame_to_index(frame, movie_stack.shape[0])
    rgb = _to_rgb_frame(_normalize_gray(np.asarray(movie_stack[idx])))
    points = _bud_mask_overlay(rgb, assets, frame=frame, event_id=event_id)
    markers = [(points[0][0], points[0][1], "#FFFFFF")] if points else []
    _render_rgb_crop(
        ax_img,
        movie_stack=movie_stack,
        frame=frame,
        rgb=rgb,
        points=points,
        markers=markers,
        legend=["bud mask"],
    )
    _draw_axes_label(ax_img, f"event {event_id}", loc="lower left")
    _panel_title(fig, ax, spec)


def _render_bud_fn(
    fig: Figure,
    ax: Axes,
    *,
    spec: ErrorAuditPanelSpec,
    movie_stack: np.ndarray,
) -> None:
    ax.set_axis_off()
    sub = ax.get_subplotspec().subgridspec(1, 1)
    ax_img = fig.add_subplot(sub[0, 0])
    frame = int(spec.frame)
    idx = _frame_to_index(frame, movie_stack.shape[0])
    rgb = _to_rgb_frame(_normalize_gray(np.asarray(movie_stack[idx])))
    mx, my = spec.manual_xy or (0.0, 0.0)
    points = [(mx, my)]
    markers = [(mx, my, "#FFD700")]
    _render_rgb_crop(
        ax_img,
        movie_stack=movie_stack,
        frame=frame,
        rgb=rgb,
        points=points,
        markers=markers,
        legend=["manual bud"],
    )
    _draw_axes_label(ax_img, f"anchor {spec.anchor_id}", loc="lower left")
    _panel_title(fig, ax, spec)


def _render_ranker_disagreement(
    fig: Figure,
    ax: Axes,
    *,
    spec: ErrorAuditPanelSpec,
    assets: EvalAssets,
    movie_stack: np.ndarray,
    candidates_csv: Path,
    predictions_csv: Path | None,
) -> None:
    ax.set_axis_off()
    sub = ax.get_subplotspec().subgridspec(1, 3, width_ratios=[1.15, 1.0, 1.0], wspace=0.42)
    ax_img = fig.add_subplot(sub[0, 0])
    ax_rank = fig.add_subplot(sub[0, 1])
    ax_feat = fig.add_subplot(sub[0, 2])

    event_id = int(spec.event_id)
    manual_id = int(spec.manual_mother_cell_id)
    pred_id = int(spec.predicted_mother_cell_id)
    plan = plan_budding_event_montage(eval_dir=assets.eval_dir, event_id=event_id)
    frame = int(plan.t_birth)
    idx = _frame_to_index(frame, movie_stack.shape[0])
    rgb = _to_rgb_frame(_normalize_gray(np.asarray(movie_stack[idx])))
    points = _bud_mask_overlay(rgb, assets, frame=frame, event_id=event_id)
    points += _cell_mask_overlay(rgb, assets, frame=frame, cell_id=manual_id, color=MANUAL_MOTHER_COLOR, alpha=0.4)
    points += _cell_mask_overlay(rgb, assets, frame=frame, cell_id=pred_id, color=PREDICTED_MOTHER_COLOR, alpha=0.4)
    markers = []
    for cid, color, label in (
        (manual_id, "#2ECC71", None),
        (pred_id, "#2665FF", None),
    ):
        rows = assets.cell_regions.loc[
            (assets.cell_regions["cell_id"].astype(int) == int(cid))
            & (assets.cell_regions["frame"].astype(int) == frame)
        ]
        if not rows.empty:
            markers.append((float(rows.iloc[0]["x"]), float(rows.iloc[0]["y"]), color))
    _render_rgb_crop(
        ax_img,
        movie_stack=movie_stack,
        frame=frame,
        rgb=rgb,
        points=points,
        markers=markers,
    )
    ax_img.set_title("t_birth", fontsize=7, pad=2)
    _draw_axes_label(ax_img, "green=true  blue=pred", loc="lower left")

    sub_df = _event_candidate_table(candidates_csv, movie=spec.movie, event_id=event_id)
    sub_df = _score_ee_ranks(sub_df)
    sub_df = _merge_ranker_ranks(sub_df, predictions_csv, movie=spec.movie, event_id=event_id)
    focus = sub_df.loc[sub_df["candidate_cell_id"].astype(int).isin([manual_id, pred_id])].copy()
    focus = focus.sort_values("ranker_score", ascending=False)

    y = np.arange(len(focus))
    width = 0.35
    ax_rank.barh(y - width / 2, focus["ee_score"], height=width, color="#7DCEA0", label="EE score")
    ax_rank.barh(y + width / 2, focus["ranker_score"], height=width, color="#5DADE2", label="ranker score")
    ax_rank.set_yticks(y)
    labels = [
        f"cell {int(c)}  (EE #{int(r)}, ranker #{int(k)})"
        for c, r, k in zip(
            focus["candidate_cell_id"],
            focus["ee_rank"],
            focus["ranker_rank"],
        )
    ]
    ax_rank.set_yticklabels(labels, fontsize=6.5)
    ax_rank.invert_yaxis()
    ax_rank.set_xlabel("score", fontsize=7)
    ax_rank.set_title("EE score vs ranker score", fontsize=8)
    ax_rank.legend(fontsize=6, loc="lower right")

    ev = _feature_evidence_matrix(sub_df, cell_ids=[manual_id, pred_id])
    if not ev.empty:
        pivot = ev.pivot(index="feature", columns="cell_id", values="evidence")
        pivot = pivot.reindex(columns=[manual_id, pred_id])
        im = ax_feat.imshow(pivot.to_numpy(), aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
        ax_feat.set_xticks([0, 1])
        ax_feat.set_xticklabels([f"true {manual_id}", f"pred {pred_id}"], fontsize=7)
        ax_feat.set_yticks(range(len(pivot.index)))
        ax_feat.set_yticklabels(list(pivot.index), fontsize=7)
        ax_feat.set_title("within-event cue evidence", fontsize=8)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                ax_feat.text(j, i, f"{pivot.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6, color="black")
        fig.colorbar(im, ax=ax_feat, fraction=0.05, pad=0.06)

    _panel_title(fig, ax, spec)


def _render_ranker_confident_wrong(
    fig: Figure,
    ax: Axes,
    *,
    spec: ErrorAuditPanelSpec,
    assets: EvalAssets,
    movie_stack: np.ndarray,
    predictions_csv: Path | None,
    candidates_csv: Path,
) -> None:
    ax.set_axis_off()
    sub = ax.get_subplotspec().subgridspec(1, 2, width_ratios=[1.1, 1.0], wspace=0.38)
    ax_img = fig.add_subplot(sub[0, 0])
    ax_score = fig.add_subplot(sub[0, 1])

    event_id = int(spec.event_id)
    manual_id = int(spec.manual_mother_cell_id)
    pred_id = int(spec.predicted_mother_cell_id)
    plan = plan_budding_event_montage(eval_dir=assets.eval_dir, event_id=event_id)
    frame = int(plan.t_birth)
    idx = _frame_to_index(frame, movie_stack.shape[0])
    rgb = _to_rgb_frame(_normalize_gray(np.asarray(movie_stack[idx])))
    points = _bud_mask_overlay(rgb, assets, frame=frame, event_id=event_id)
    points += _cell_mask_overlay(rgb, assets, frame=frame, cell_id=manual_id, color=MANUAL_MOTHER_COLOR, alpha=0.45)
    points += _cell_mask_overlay(rgb, assets, frame=frame, cell_id=pred_id, color=PREDICTED_MOTHER_COLOR, alpha=0.45)
    markers = []
    for cid, color in ((manual_id, "#2ECC71"), (pred_id, "#2665FF")):
        rows = assets.cell_regions.loc[
            (assets.cell_regions["cell_id"].astype(int) == int(cid))
            & (assets.cell_regions["frame"].astype(int) == frame)
        ]
        if not rows.empty:
            markers.append((float(rows.iloc[0]["x"]), float(rows.iloc[0]["y"]), color))
    _render_rgb_crop(
        ax_img,
        movie_stack=movie_stack,
        frame=frame,
        rgb=rgb,
        points=points,
        markers=markers,
    )
    ax_img.set_title("t_birth", fontsize=7, pad=2)
    _draw_axes_label(ax_img, "green=true  blue=pred", loc="lower left")

    sub_df = _merge_ranker_ranks(
        _event_candidate_table(candidates_csv, movie=spec.movie, event_id=event_id),
        predictions_csv,
        movie=spec.movie,
        event_id=event_id,
    )
    sub_df = sub_df.sort_values("ranker_score", ascending=False).head(4)
    colors = ["#E74C3C" if int(c) == pred_id else "#2ECC71" if int(c) == manual_id else "#95A5A6" for c in sub_df["candidate_cell_id"]]
    ax_score.barh(
        [f"cell {int(c)}" for c in sub_df["candidate_cell_id"]][::-1],
        sub_df["ranker_score"].to_numpy()[::-1],
        color=colors[::-1],
    )
    ax_score.set_xlabel("pairwise-logreg score", fontsize=7)
    ax_score.set_title("ranker scores", fontsize=8)
    if len(sub_df) >= 2:
        margin = float(sub_df.iloc[0]["ranker_score"] - sub_df.iloc[1]["ranker_score"])
        ax_score.text(
            0.98,
            0.05,
            f"margin={margin:.2f}",
            transform=ax_score.transAxes,
            ha="right",
            va="bottom",
            fontsize=7,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
        )
    _panel_title(fig, ax, spec)


def _render_mother_filtered_out(
    fig: Figure,
    ax: Axes,
    *,
    spec: ErrorAuditPanelSpec,
    assets: EvalAssets,
    movie_stack: np.ndarray,
    candidates_csv: Path,
    crop_run_root: Path,
    crop_detail: str,
) -> None:
    ax.set_axis_off()
    event_id = int(spec.event_id)
    manual_id = int(spec.manual_mother_cell_id)
    pred_id = int(spec.predicted_mother_cell_id)
    plan = plan_budding_event_montage(eval_dir=assets.eval_dir, event_id=event_id)
    t_birth = int(plan.t_birth)
    drop = _filter_drop_context(
        candidates_csv,
        movie=spec.movie,
        event_id=event_id,
        manual_id=manual_id,
        crop_run_root=crop_run_root,
        crop_detail=crop_detail,
    )
    init_ids = drop["init_ids"]
    filt_ids = drop["filt_ids"]
    reason = str(drop["reason"])

    bud_rows = assets.bud_regions.loc[
        (assets.bud_regions["event_id"].astype(int) == event_id)
        & (assets.bud_regions["frame"].astype(int) == t_birth)
    ]
    bud_x = float(bud_rows.iloc[0]["x"]) if not bud_rows.empty else plan.center_x
    bud_y = float(bud_rows.iloc[0]["y"]) if not bud_rows.empty else plan.center_y
    disk_r = adult_cell_radius_px(DEFAULT_ADULT_AREA_REFERENCE_PX)

    if reason == "adult_disk":
        sub = ax.get_subplotspec().subgridspec(
            2, 4, height_ratios=[1.0, 0.5], width_ratios=[1.4, 1, 1, 1], wspace=0.14, hspace=0.18
        )
        touch = _mother_disk_touch_by_frame(
            assets,
            movie=spec.movie,
            event_id=event_id,
            t_birth=t_birth,
            mother_cell_id=manual_id,
            crop_run_root=crop_run_root,
            crop_detail=crop_detail,
            candidates_csv=candidates_csv,
        )
        ax_ctx = fig.add_subplot(sub[0, 0])
        idx = _frame_to_index(t_birth, movie_stack.shape[0])
        rgb_ctx = _to_rgb_frame(_normalize_gray(np.asarray(movie_stack[idx])))
        ctx_points = _bud_mask_overlay(rgb_ctx, assets, frame=t_birth, event_id=event_id)
        ctx_points += _cell_mask_overlay(
            rgb_ctx, assets, frame=t_birth, cell_id=manual_id, color=MANUAL_MOTHER_COLOR, alpha=0.42
        )
        ys_ctx, xs_ctx = _render_rgb_crop(
            ax_ctx, movie_stack=movie_stack, frame=t_birth, rgb=rgb_ctx, points=ctx_points, markers=[]
        )
        cx, cy = _to_crop_xy(bud_x, bud_y, ys_ctx, xs_ctx)
        ax_ctx.add_patch(
            Circle((cx, cy), disk_r, fill=False, edgecolor="#F39C12", linestyle="--", linewidth=1.0, alpha=0.9)
        )
        ax_ctx.set_title("t_birth (in initial shortlist)", fontsize=7)

        for col, off in enumerate((-1, 0, 1), start=1):
            frame = t_birth + off
            ax_f = fig.add_subplot(sub[0, col])
            idx = _frame_to_index(frame, movie_stack.shape[0])
            rgb = _to_rgb_frame(_normalize_gray(np.asarray(movie_stack[idx])))
            points = _bud_mask_overlay(rgb, assets, frame=frame, event_id=event_id)
            points += _cell_mask_overlay(
                rgb, assets, frame=frame, cell_id=manual_id, color=MANUAL_MOTHER_COLOR, alpha=0.35
            )
            ys, xs = _render_rgb_crop(
                ax_f, movie_stack=movie_stack, frame=frame, rgb=rgb, points=points, markers=[]
            )
            cx, cy = _to_crop_xy(bud_x, bud_y, ys, xs)
            ax_f.add_patch(
                Circle((cx, cy), disk_r, fill=False, edgecolor="#F39C12", linestyle="--", linewidth=1.0, alpha=0.9)
            )
            ok = touch.get(frame, False)
            ax_f.set_title(f"t_birth{off:+d} ({'in disk' if ok else 'out'})", fontsize=7)

        note = (
            f"manual mother {manual_id} never touches adult disk at t_birth±1 "
            "(OR rule in fair_adult_disk_pm1)"
        )
    else:
        sub = ax.get_subplotspec().subgridspec(2, 1, height_ratios=[1.15, 0.55], hspace=0.2)
        ax_ctx = fig.add_subplot(sub[0, 0])
        idx = _frame_to_index(t_birth, movie_stack.shape[0])
        rgb_ctx = _to_rgb_frame(_normalize_gray(np.asarray(movie_stack[idx])))
        ctx_points = _bud_mask_overlay(rgb_ctx, assets, frame=t_birth, event_id=event_id)
        ctx_points += _cell_mask_overlay(
            rgb_ctx, assets, frame=t_birth, cell_id=manual_id, color=MANUAL_MOTHER_COLOR, alpha=0.42
        )
        for cell_id in init_ids:
            if int(cell_id) == manual_id:
                continue
            ctx_points += _cell_mask_overlay(
                rgb_ctx,
                assets,
                frame=t_birth,
                cell_id=int(cell_id),
                color=CELL_OUTLINE_COLOR,
                alpha=0.12,
                thickness=1,
            )
        _render_rgb_crop(
            ax_ctx, movie_stack=movie_stack, frame=t_birth, rgb=rgb_ctx, points=ctx_points, markers=[]
        )
        ax_ctx.set_title("t_birth: manual mother present in initial shortlist", fontsize=7)
        if reason == "daughter":
            note = (
                f"pipeline daughter_cell_id = {drop['daughter_id']} matches manual mother {manual_id}; "
                "fair_adult_disk_pm1 excludes daughter tracks before ranker evaluation"
            )
        else:
            note = f"manual mother {manual_id} removed by fair_adult_disk_pm1 for an upstream reason"

    ax_txt = fig.add_subplot(sub[1, :])
    ax_txt.axis("off")
    ax_txt.text(
        0.02,
        0.82,
        f"initial shortlist ({len(init_ids)}): {init_ids}",
        fontsize=7,
        family="monospace",
        transform=ax_txt.transAxes,
    )
    ax_txt.text(
        0.02,
        0.52,
        f"after fair_adult_disk_pm1 ({len(filt_ids)}): {filt_ids}",
        fontsize=7,
        family="monospace",
        transform=ax_txt.transAxes,
    )
    ax_txt.text(0.02, 0.28, note, fontsize=7, transform=ax_txt.transAxes, color="#444444", wrap=True)
    ax_txt.text(
        0.02,
        0.05,
        f"ranker evaluated on filtered shortlist only; top-1 = cell {pred_id}",
        fontsize=7,
        transform=ax_txt.transAxes,
        color="#555555",
    )
    _panel_title(fig, ax, spec)


def _render_mother_not_in_candidates(
    fig: Figure,
    ax: Axes,
    *,
    spec: ErrorAuditPanelSpec,
    assets: EvalAssets,
    movie_stack: np.ndarray,
    candidates_csv: Path,
) -> None:
    ax.set_axis_off()
    sub = ax.get_subplotspec().subgridspec(2, 1, height_ratios=[1.25, 0.35], hspace=0.08)
    ax_img = fig.add_subplot(sub[0, 0])
    ax_txt = fig.add_subplot(sub[1, 0])

    event_id = int(spec.event_id)
    plan = plan_budding_event_montage(eval_dir=assets.eval_dir, event_id=event_id)
    frame = int(plan.t_birth)
    idx = _frame_to_index(frame, movie_stack.shape[0])
    rgb = _to_rgb_frame(_normalize_gray(np.asarray(movie_stack[idx])))
    sub_df = _event_candidate_table(candidates_csv, movie=spec.movie, event_id=event_id)
    cand_ids = sorted(sub_df["candidate_cell_id"].astype(int).unique().tolist())

    points = _bud_mask_overlay(rgb, assets, frame=frame, event_id=event_id)
    for cell_id in cand_ids:
        points += _cell_mask_overlay(
            rgb,
            assets,
            frame=frame,
            cell_id=cell_id,
            color=CELL_OUTLINE_COLOR,
            alpha=0.15,
            thickness=1,
        )
    markers: list[tuple[float, float, str]] = []
    for i, cell_id in enumerate(cand_ids):
        color_rgb = CANDIDATE_PALETTE[i % len(CANDIDATE_PALETTE)]
        hex_s = color_rgb.lstrip("#")
        rgb255 = tuple(int(hex_s[j : j + 2], 16) for j in (0, 2, 4))
        pts = _cell_mask_overlay(
            rgb,
            assets,
            frame=frame,
            cell_id=cell_id,
            color=rgb255,
            alpha=0.22,
            thickness=1,
        )
        points += pts
        if pts:
            markers.append((pts[0][0], pts[0][1], color_rgb))
    if spec.mother_xy is not None:
        mx, my = spec.mother_xy
        points.append((mx, my))
        markers.append((mx, my, "#2ECC71"))
    h, w = rgb.shape[:2]
    ys, xs = _crop_slices(h=h, w=w, points_xy=points, pad=72)
    crop = rgb[ys, xs]
    ax_img.imshow(crop)
    ax_img.set_xticks([])
    ax_img.set_yticks([])
    for x, y, color in markers:
        cx, cy = _to_crop_xy(x, y, ys, xs)
        if 0 <= cx < crop.shape[1] and 0 <= cy < crop.shape[0]:
            _draw_center_marker(ax_img, cx, cy, color=color)
    for i, cell_id in enumerate(cand_ids):
        rows = assets.cell_regions.loc[
            (assets.cell_regions["cell_id"].astype(int) == int(cell_id))
            & (assets.cell_regions["frame"].astype(int) == frame)
        ]
        if rows.empty:
            continue
        cx, cy = _to_crop_xy(float(rows.iloc[0]["x"]), float(rows.iloc[0]["y"]), ys, xs)
        ax_img.text(cx + 2, cy + 2, str(cell_id), color="white", fontsize=6, fontweight="bold")

    ax_txt.axis("off")
    ax_txt.text(
        0.02,
        0.65,
        f"candidate shortlist ({len(cand_ids)} cells): {cand_ids}",
        fontsize=7,
        family="monospace",
        transform=ax_txt.transAxes,
    )
    ax_txt.text(
        0.02,
        0.2,
        f"ROI mother (anchor {spec.anchor_id}) not among candidates",
        fontsize=7,
        transform=ax_txt.transAxes,
        color="#555555",
    )
    _panel_title(fig, ax, spec)


def _render_panel(
    fig: Figure,
    ax: Axes,
    *,
    spec: ErrorAuditPanelSpec,
    assets: EvalAssets,
    movie_stack: np.ndarray,
    predictions_csv: Path | None,
    candidates_csv: Path,
    crop_run_root: Path,
    crop_detail: str,
) -> None:
    if spec.kind == "bud_fp":
        _render_bud_fp(fig, ax, spec=spec, assets=assets, movie_stack=movie_stack)
    elif spec.kind == "bud_fn":
        _render_bud_fn(fig, ax, spec=spec, movie_stack=movie_stack)
    elif spec.kind == "ranker_wrong_direction":
        _render_ranker_disagreement(
            fig,
            ax,
            spec=spec,
            assets=assets,
            movie_stack=movie_stack,
            candidates_csv=candidates_csv,
            predictions_csv=predictions_csv,
        )
    elif spec.kind == "ranker_confident_wrong":
        _render_ranker_confident_wrong(
            fig,
            ax,
            spec=spec,
            assets=assets,
            movie_stack=movie_stack,
            predictions_csv=predictions_csv,
            candidates_csv=candidates_csv,
        )
    elif spec.kind == "mother_filtered_out":
        _render_mother_filtered_out(
            fig,
            ax,
            spec=spec,
            assets=assets,
            movie_stack=movie_stack,
            candidates_csv=candidates_csv,
            crop_run_root=crop_run_root,
            crop_detail=crop_detail,
        )
    elif spec.kind == "mother_not_in_candidates":
        _render_mother_not_in_candidates(
            fig,
            ax,
            spec=spec,
            assets=assets,
            movie_stack=movie_stack,
            candidates_csv=candidates_csv,
        )
    else:
        raise ValueError(f"Unknown panel kind: {spec.kind}")


def render_mother_assignment_error_audit_montage(
    *,
    crop_run_root: str | Path,
    output_path: str | Path,
    panels: Sequence[ErrorAuditPanelSpec] | None = None,
    predictions_csv: str | Path | None = None,
    candidates_csv: str | Path | None = None,
    config_dir: str | Path = "configs",
    delta_pattern: str = "delta_1",
    crop_detail: str = "crop_otsu",
    dpi: int = 200,
    title: str = "Pipeline failure modes (bud validation and mother assignment)",
) -> dict[str, Any]:
    crop_run_root = Path(crop_run_root)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    panel_specs = tuple(panels) if panels is not None else DEFAULT_PANELS
    predictions_csv = Path(predictions_csv) if predictions_csv is not None else None
    candidates_csv = Path(candidates_csv) if candidates_csv is not None else None
    if candidates_csv is None or not candidates_csv.is_file():
        raise FileNotFoundError("candidates_csv is required for error audit montage")

    movie_stacks: dict[str, np.ndarray] = {}
    asset_cache: dict[str, EvalAssets] = {}
    fig = plt.figure(figsize=(16.0, 10.5), dpi=dpi)
    outer = gridspec.GridSpec(2, 3, figure=fig, wspace=0.28, hspace=0.42)
    axes_flat = [fig.add_subplot(outer[i, j]) for i in range(2) for j in range(3)]

    rendered: list[dict[str, Any]] = []
    for ax, spec in zip(axes_flat, panel_specs):
        eval_dir = crop_run_root / crop_detail / f"eval_{spec.movie}"
        if spec.movie not in movie_stacks:
            movie_path = _resolve_input_movie(
                movie=spec.movie,
                config_dir=Path(config_dir),
                delta_pattern=delta_pattern,
            )
            movie_stacks[spec.movie] = _load_brightfield_stack(movie_path, channel_index=0)
        if spec.movie not in asset_cache:
            asset_cache[spec.movie] = _load_eval_assets(eval_dir)
        try:
            _render_panel(
                fig,
                ax,
                spec=spec,
                assets=asset_cache[spec.movie],
                movie_stack=movie_stacks[spec.movie],
                predictions_csv=predictions_csv,
                candidates_csv=candidates_csv,
                crop_run_root=crop_run_root,
                crop_detail=crop_detail,
            )
            rendered.append({"panel_id": spec.panel_id, "status": "ok"})
        except Exception as exc:
            logger.warning("Panel %s failed: %s", spec.panel_id, exc)
            ax.set_axis_off()
            ax.text(0.5, 0.5, f"{spec.title}\n(render failed)", ha="center", va="center")
            rendered.append({"panel_id": spec.panel_id, "status": "failed", "error": str(exc)})

    fig.suptitle(title, fontsize=12, y=0.98)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)

    meta = {
        "output_png": str(output_path),
        "crop_run_root": str(crop_run_root),
        "crop_detail": crop_detail,
        "predictions_csv": str(predictions_csv) if predictions_csv else None,
        "candidates_csv": str(candidates_csv),
        "panels": [spec.__dict__ for spec in panel_specs],
        "rendered": rendered,
    }
    meta_path = output_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Wrote error audit montage: %s", output_path)
    return meta


def panels_from_mapping(rows: Sequence[Mapping[str, Any]]) -> list[ErrorAuditPanelSpec]:
    out: list[ErrorAuditPanelSpec] = []
    for row in rows:
        manual_xy = row.get("manual_xy")
        mother_xy = row.get("mother_xy")
        out.append(
            ErrorAuditPanelSpec(
                panel_id=str(row["panel_id"]),
                title=str(row["title"]),
                caption=str(row["caption"]),
                movie=str(row["movie"]),
                kind=str(row["kind"]),
                event_id=int(row["event_id"]) if row.get("event_id") is not None else None,
                frame=int(row["frame"]) if row.get("frame") is not None else None,
                manual_xy=tuple(manual_xy) if manual_xy is not None else None,
                mother_xy=tuple(mother_xy) if mother_xy is not None else None,
                manual_mother_cell_id=int(row["manual_mother_cell_id"])
                if row.get("manual_mother_cell_id") is not None
                else None,
                predicted_mother_cell_id=int(row["predicted_mother_cell_id"])
                if row.get("predicted_mother_cell_id") is not None
                else None,
                anchor_id=int(row["anchor_id"]) if row.get("anchor_id") is not None else None,
            )
        )
    return out
