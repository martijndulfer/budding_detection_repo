#!/usr/bin/env python3
"""Render temporal mother-assignment validation montage for thesis experiments."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile as tf  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

DEFAULT_EXPERIMENT_DIR = Path(
    "/scratch/p324228/runtime_data/yeast/experiments/delta_1_python_edge_30039765"
)
DEFAULT_PREDICTIONS = Path(
    "/scratch/p324228/runtime_data/yeast/thesis_results/experiment_30039765/"
    "suite/crop_percentile/tracks_unmerged/models/pairwise_logreg/inference/"
    "heldout_bundle_predictions.csv"
)
DEFAULT_DATA_ROOT = Path("/scratch/p324228/data/yeast")
DEFAULT_OUT = Path("figures/experiments/experiments_mother_validation.png")

RowKind = Literal["good", "borderline", "wrong_mother", "shortlist_exclusion"]

BUD_ANCHOR_COLOR = "#CC79A7"
BUD_ROI_COLOR = "#D55E00"
MOTHER_ROI_COLOR = "#E69F00"
TRUE_MOTHER_RGB = (30, 180, 60)
PRED_MOTHER_RGB = (255, 140, 0)
EXCLUDED_MOTHER_RGB = (220, 50, 50)
EXCLUDED_MOTHER_HEX = "#DC3232"
BUD_MASK_RGB = (0, 200, 210)


@dataclass(frozen=True)
class FrameSpec:
    frame: int
    label: str


@dataclass(frozen=True)
class MotherValidationRow:
    kind: RowKind
    row_label: str
    movie: str
    event_id: int
    anchor_id: int
    birth_frame: int
    true_mother_cell_id: int
    predicted_mother_cell_id: int
    centroid: tuple[float, float]
    rank_margin: float | None
    frames: tuple[FrameSpec, ...]
    daughter_cell_id: int | None = None


@dataclass
class MovieAssets:
    raw_movie: Path
    eval_dir: Path
    anchors: pd.DataFrame
    bud_regions: pd.DataFrame
    cell_regions: pd.DataFrame
    bud_cache: dict[tuple[int, str], dict[str, Any]]
    cell_cache: dict[tuple[int, str], dict[str, Any]]


def default_validation_rows() -> list[MotherValidationRow]:
    return [
        MotherValidationRow(
            kind="good",
            row_label="Good (top-1)",
            movie="mov1",
            event_id=5,
            anchor_id=11,
            birth_frame=50,
            true_mother_cell_id=28,
            predicted_mother_cell_id=28,
            centroid=(428.5, 89.5),
            rank_margin=1.92,
            frames=(
                FrameSpec(48, r"$t{-}2$"),
                FrameSpec(49, r"$t{-}1$"),
                FrameSpec(50, "birth"),
                FrameSpec(53, r"$t{+}3$"),
                FrameSpec(55, r"$t{+}5$"),
            ),
        ),
        MotherValidationRow(
            kind="borderline",
            row_label="Borderline (top-1)",
            movie="mov1",
            event_id=16,
            anchor_id=24,
            birth_frame=139,
            true_mother_cell_id=1,
            predicted_mother_cell_id=1,
            centroid=(260.0, 42.3),
            rank_margin=0.013,
            frames=(
                FrameSpec(137, r"$t{-}2$"),
                FrameSpec(138, r"$t{-}1$"),
                FrameSpec(139, "birth"),
                FrameSpec(142, r"$t{+}3$"),
                FrameSpec(144, r"$t{+}5$"),
            ),
        ),
        MotherValidationRow(
            kind="wrong_mother",
            row_label="Wrong mother",
            movie="mov2",
            event_id=23,
            anchor_id=30,
            birth_frame=70,
            true_mother_cell_id=18,
            predicted_mother_cell_id=64,
            centroid=(45.8, 453.8),
            rank_margin=0.54,
            frames=(
                FrameSpec(68, r"$t{-}2$"),
                FrameSpec(69, r"$t{-}1$"),
                FrameSpec(70, "birth"),
                FrameSpec(73, r"$t{+}3$"),
                FrameSpec(75, r"$t{+}5$"),
            ),
        ),
        MotherValidationRow(
            kind="shortlist_exclusion",
            row_label="Shortlist exclusion",
            movie="mov4",
            event_id=4,
            anchor_id=1,
            birth_frame=11,
            true_mother_cell_id=20,
            predicted_mother_cell_id=18,
            daughter_cell_id=None,
            centroid=(138.0, 241.0),
            rank_margin=None,
            frames=(
                FrameSpec(9, r"$t{-}2$"),
                FrameSpec(10, r"$t{-}1$"),
                FrameSpec(11, "birth"),
                FrameSpec(14, r"$t{+}3$"),
                FrameSpec(16, r"$t{+}5$"),
            ),
        ),
    ]


def _norm01(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, (1, 99))
    return np.clip((img - lo) / (hi - lo + 1e-8), 0, 1)


def _load_raw_frame(raw_movie: Path, frame: int) -> np.ndarray:
    return tf.imread(raw_movie, key=(int(frame) - 1) * 3).astype(np.float32)


def _load_anchors(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "anchor_index" in df.columns and "anchor_id" not in df.columns:
        df = df.rename(columns={"anchor_index": "anchor_id"})
    return df


def _finite_rect(x: object, y: object, w: object, h: object) -> tuple[float, float, float, float] | None:
    vals = [x, y, w, h]
    if any(pd.isna(v) for v in vals):
        return None
    xf, yf, wf, hf = float(x), float(y), float(w), float(h)
    if wf <= 0 or hf <= 0:
        return None
    return xf, yf, wf, hf


def _anchor_row(anchors: pd.DataFrame, anchor_id: int, frame: int) -> pd.Series | None:
    sub = anchors.loc[anchors["anchor_id"].astype(int) == int(anchor_id)]
    if sub.empty:
        return None
    rows = sub.loc[sub["annotated_slice"].astype(int) == int(frame)]
    if rows.empty:
        return None
    return rows.iloc[0]


def _crop_slices(h: int, w: int, points: list[tuple[float, float]], pad: int) -> tuple[slice, slice]:
    if not points:
        return slice(0, h), slice(0, w)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0 = max(0, int(np.floor(min(xs))) - pad)
    x1 = min(w, int(np.ceil(max(xs))) + pad + 1)
    y0 = max(0, int(np.floor(min(ys))) - pad)
    y1 = min(h, int(np.ceil(max(ys))) + pad + 1)
    return slice(y0, y1), slice(x0, x1)


def _normalize_detection_key(x: object) -> str:
    s = str(x)
    return s if s.startswith("d") else f"d{s}"


def _load_masks_npz(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def _crop_to_bool_mask(arr: np.ndarray, label: int | None = None) -> np.ndarray:
    vals = np.unique(arr)
    if set(vals.tolist()).issubset({0, 1}):
        return arr.astype(bool)
    if label is not None:
        return arr == label
    return arr.astype(bool)


def _build_crop_mask_cache(
    df: pd.DataFrame,
    masks_raw: dict[str, np.ndarray],
) -> dict[tuple[int, str], dict[str, Any]]:
    cache: dict[tuple[int, str], dict[str, Any]] = {}
    for _, row in df.iterrows():
        key = str(row["mask_key"])
        if key not in masks_raw:
            continue
        crop_mask = _crop_to_bool_mask(masks_raw[key], int(row["label"]))
        if crop_mask.sum() == 0:
            continue
        y0, y1, x0, x1 = map(int, [row["y0"], row["y1"], row["x0"], row["x1"]])
        h, w = y1 - y0, x1 - x0
        if crop_mask.shape != (h, w):
            if crop_mask.shape == (h + 1, w + 1):
                y1 = y0 + crop_mask.shape[0]
                x1 = x0 + crop_mask.shape[1]
            else:
                continue
        cache[(int(row["frame"]), key)] = {
            "mask": crop_mask.astype(bool),
            "y0": y0,
            "y1": y1,
            "x0": x0,
            "x1": x1,
        }
    return cache


def _apply_mask(rgb: np.ndarray, info: dict[str, Any], color: tuple[int, int, int], *, alpha: float = 0.38) -> None:
    y0, x0 = info["y0"], info["x0"]
    mask = info["mask"]
    h, w = mask.shape
    yy1 = min(y0 + h, rgb.shape[0])
    xx1 = min(x0 + w, rgb.shape[1])
    crop_h, crop_w = yy1 - y0, xx1 - x0
    if crop_h <= 0 or crop_w <= 0:
        return
    patch = rgb[y0:yy1, x0:xx1]
    m = mask[:crop_h, :crop_w]
    c = np.array(color, dtype=float) / 255.0
    patch[m] = np.clip((1.0 - alpha) * patch[m] + alpha * c, 0.0, 1.0)


def _mask_centroid_crop(
    info: dict[str, Any],
    *,
    xsl: slice,
    ysl: slice,
) -> tuple[float, float] | None:
    mask = info["mask"]
    ys_idx, xs_idx = np.where(mask)
    if ys_idx.size == 0:
        return None
    y0, x0 = info["y0"], info["x0"]
    ox, oy = xsl.start or 0, ysl.start or 0
    cx = x0 + float(xs_idx.mean()) - ox
    cy = y0 + float(ys_idx.mean()) - oy
    return cx, cy


def _draw_cell_id_label(
    ax: Axes,
    xy: tuple[float, float],
    text: str,
    *,
    color: str,
    excluded: bool = False,
) -> None:
    ax.text(
        xy[0],
        xy[1],
        text,
        color="white",
        fontsize=7,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=13,
        bbox=dict(
            boxstyle="round,pad=0.2",
            facecolor=color,
            edgecolor=EXCLUDED_MOTHER_HEX if excluded else "white",
            linewidth=1.6 if excluded else 0.8,
            linestyle="--" if excluded else "-",
            alpha=0.92,
        ),
        path_effects=[pe.withStroke(linewidth=1.6, foreground="black")],
    )


def _draw_excluded_mother_roi(ax: Axes, anchor_row: pd.Series, *, xsl: slice, ysl: slice, cell_id: int) -> None:
    ox, oy = xsl.start or 0, ysl.start or 0
    mr = _finite_rect(
        anchor_row.get("mother_roi_x_frame", anchor_row.get("mother_roi_x")),
        anchor_row.get("mother_roi_y_frame", anchor_row.get("mother_roi_y")),
        anchor_row.get("mother_roi_w_frame", anchor_row.get("mother_roi_w")),
        anchor_row.get("mother_roi_h_frame", anchor_row.get("mother_roi_h")),
    )
    if mr is None:
        return
    x, y, w, h = mr
    ax.add_patch(
        Rectangle(
            (x - ox, y - oy),
            w,
            h,
            fill=False,
            edgecolor=EXCLUDED_MOTHER_HEX,
            linewidth=2.2,
            linestyle="--",
            zorder=8,
        )
    )
    _draw_cell_id_label(ax, (x - ox + w / 2, y - oy + h / 2), f"true {cell_id}\nexcluded", color="#8B0000", excluded=True)


def _draw_badge(ax: Axes, text: str, *, color: str = "white") -> None:
    ax.text(
        0.03,
        0.97,
        text,
        transform=ax.transAxes,
        color=color,
        fontsize=7.5,
        va="top",
        fontweight="bold",
        bbox=dict(facecolor="black", alpha=0.72, pad=2, edgecolor="none"),
        zorder=12,
        path_effects=[pe.withStroke(linewidth=2.0, foreground="black")],
    )


def _draw_manual_rois(ax: Axes, anchor_row: pd.Series, *, xsl: slice, ysl: slice) -> tuple[bool, bool]:
    ox, oy = xsl.start or 0, ysl.start or 0
    bud_status = str(anchor_row.get("bud_status", ""))
    has_bud = False
    has_mother = False

    mr = _finite_rect(
        anchor_row.get("mother_roi_x_frame", anchor_row.get("mother_roi_x")),
        anchor_row.get("mother_roi_y_frame", anchor_row.get("mother_roi_y")),
        anchor_row.get("mother_roi_w_frame", anchor_row.get("mother_roi_w")),
        anchor_row.get("mother_roi_h_frame", anchor_row.get("mother_roi_h")),
    )
    if mr:
        x, y, w, h = mr
        ax.add_patch(
            Rectangle((x - ox, y - oy), w, h, fill=False, edgecolor=MOTHER_ROI_COLOR, linewidth=2.0, zorder=7)
        )
        has_mother = True

    if bud_status not in {"not_saved_pre_birth", "nan", ""}:
        br = _finite_rect(
            anchor_row.get("bud_roi_x"),
            anchor_row.get("bud_roi_y"),
            anchor_row.get("bud_roi_w"),
            anchor_row.get("bud_roi_h"),
        )
        if br:
            x, y, w, h = br
            ax.add_patch(
                Rectangle((x - ox, y - oy), w, h, fill=False, edgecolor=BUD_ROI_COLOR, linewidth=2.0, zorder=8)
            )
            has_bud = True
        if pd.notna(anchor_row.get("bud_x_frame")) and pd.notna(anchor_row.get("bud_y_frame")):
            bx = float(anchor_row["bud_x_frame"]) - ox
            by = float(anchor_row["bud_y_frame"]) - oy
            ax.add_patch(Circle((bx, by), radius=3.0, fill=False, edgecolor=BUD_ANCHOR_COLOR, linewidth=1.6, zorder=9))
            ax.scatter([bx], [by], c=BUD_ANCHOR_COLOR, s=24, linewidths=0.5, edgecolors="white", zorder=10)
            has_bud = True
    return has_bud, has_mother


def _cell_mask_at_frame(
    cell_regions: pd.DataFrame,
    cell_cache: dict[tuple[int, str], dict[str, Any]],
    *,
    frame: int,
    cell_id: int,
) -> dict[str, Any] | None:
    rows = cell_regions.loc[
        (cell_regions["cell_id"].astype(int) == int(cell_id)) & (cell_regions["frame"].astype(int) == int(frame))
    ]
    if rows.empty:
        return None
    det = rows.iloc[0]
    return cell_cache.get((int(frame), str(det["mask_key"])))


def _panel_points(
    *,
    row: MotherValidationRow,
    frame: int,
    anchors: pd.DataFrame,
    assets: MovieAssets,
) -> list[tuple[float, float]]:
    points = [row.centroid]
    anchor_row = _anchor_row(anchors, row.anchor_id, frame)
    if anchor_row is not None:
        for xcol, ycol, wcol, hcol in (
            ("bud_roi_x", "bud_roi_y", "bud_roi_w", "bud_roi_h"),
            ("mother_roi_x_frame", "mother_roi_y_frame", "mother_roi_w_frame", "mother_roi_h_frame"),
        ):
            rect = _finite_rect(anchor_row.get(xcol), anchor_row.get(ycol), anchor_row.get(wcol), anchor_row.get(hcol))
            if rect:
                x, y, w, h = rect
                points.extend([(x, y), (x + w, y + h)])
        if pd.notna(anchor_row.get("bud_x_frame")) and pd.notna(anchor_row.get("bud_y_frame")):
            points.append((float(anchor_row["bud_x_frame"]), float(anchor_row["bud_y_frame"])))
        if pd.notna(anchor_row.get("mother_x_frame")) and pd.notna(anchor_row.get("mother_y_frame")):
            points.append((float(anchor_row["mother_x_frame"]), float(anchor_row["mother_y_frame"])))
    for cell_id in (row.true_mother_cell_id, row.predicted_mother_cell_id):
        rows = assets.cell_regions.loc[
            (assets.cell_regions["cell_id"].astype(int) == int(cell_id))
            & (assets.cell_regions["frame"].astype(int) == int(frame))
        ]
        if not rows.empty:
            points.append((float(rows.iloc[0]["x"]), float(rows.iloc[0]["y"])))
    det = assets.bud_regions.loc[
        (assets.bud_regions["event_id"].astype(int) == int(row.event_id))
        & (assets.bud_regions["frame"].astype(int) == int(frame))
    ]
    if not det.empty:
        points.extend([(float(x), float(y)) for x, y in zip(det["x"], det["y"])])
    return points


def _load_movie_assets(
    *,
    movie: str,
    experiment_dir: Path,
    data_root: Path,
) -> MovieAssets:
    eval_dir = experiment_dir / f"eval_{movie}"
    raw_movie = data_root / f"{movie}.tif"
    anchors = _load_anchors(data_root / "validation" / movie / "bud_mother_rois_propagated_long.csv")
    bud_regions = pd.read_csv(eval_dir / "annotations" / "regions.csv").copy()
    cell_regions = pd.read_csv(eval_dir / "segmentation" / "regions.csv").copy()
    bud_regions["mask_key"] = bud_regions["detection_id"].map(_normalize_detection_key)
    cell_regions["mask_key"] = cell_regions["detection_id"].map(_normalize_detection_key)
    bud_masks = _load_masks_npz(eval_dir / "budding_regions" / "budding_regions_detection_masks.npz")
    cell_masks = _load_masks_npz(eval_dir / "segmentation" / "cell_detection_masks.npz")
    return MovieAssets(
        raw_movie=raw_movie,
        eval_dir=eval_dir,
        anchors=anchors,
        bud_regions=bud_regions,
        cell_regions=cell_regions,
        bud_cache=_build_crop_mask_cache(bud_regions, bud_masks),
        cell_cache=_build_crop_mask_cache(cell_regions, cell_masks),
    )


def _draw_panel(
    ax: Axes,
    *,
    row: MotherValidationRow,
    frame_spec: FrameSpec,
    assets: MovieAssets,
    crop_pad: int,
) -> dict[str, Any]:
    frame = int(frame_spec.frame)
    raw = _load_raw_frame(assets.raw_movie, frame)
    h, w = raw.shape[:2]
    points = _panel_points(row=row, frame=frame, anchors=assets.anchors, assets=assets)
    ys, xs = _crop_slices(h, w, points, pad=crop_pad)
    full_rgb = np.stack([_norm01(raw), _norm01(raw), _norm01(raw)], axis=-1)

    bud_det = assets.bud_regions.loc[
        (assets.bud_regions["event_id"].astype(int) == int(row.event_id))
        & (assets.bud_regions["frame"].astype(int) == int(frame))
    ]
    if not bud_det.empty:
        info = assets.bud_cache.get((int(frame), str(bud_det.iloc[0]["mask_key"])))
        if info is not None:
            _apply_mask(full_rgb, info, BUD_MASK_RGB, alpha=0.30)

    show_pred = row.predicted_mother_cell_id != row.true_mother_cell_id or row.kind in {
        "wrong_mother",
        "shortlist_exclusion",
    }
    label_specs: list[tuple[dict[str, Any], str, str, bool]] = []

    true_info = _cell_mask_at_frame(
        assets.cell_regions, assets.cell_cache, frame=frame, cell_id=row.true_mother_cell_id
    )
    if true_info is not None:
        if row.kind == "shortlist_exclusion":
            _apply_mask(full_rgb, true_info, TRUE_MOTHER_RGB, alpha=0.16)
            label_specs.append((true_info, f"true {row.true_mother_cell_id}", "#1B7F1B", True))
        else:
            _apply_mask(full_rgb, true_info, TRUE_MOTHER_RGB, alpha=0.34)
            if row.kind == "wrong_mother":
                label_specs.append((true_info, f"true {row.true_mother_cell_id}", "#1B7F1B", False))

    if show_pred:
        pred_info = _cell_mask_at_frame(
            assets.cell_regions, assets.cell_cache, frame=frame, cell_id=row.predicted_mother_cell_id
        )
        if pred_info is not None:
            _apply_mask(full_rgb, pred_info, PRED_MOTHER_RGB, alpha=0.34)
            label_specs.append((pred_info, f"pred {row.predicted_mother_cell_id}", "#CC6600", False))

    ax.imshow(np.clip(full_rgb[ys, xs], 0, 1))
    for info, text, color, excluded in label_specs:
        centroid = _mask_centroid_crop(info, xsl=xs, ysl=ys)
        if centroid is not None:
            _draw_cell_id_label(ax, centroid, text, color=color, excluded=excluded)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(frame_spec.label, fontsize=9)

    pre_birth = False
    anchor_row = _anchor_row(assets.anchors, row.anchor_id, frame)
    if anchor_row is not None:
        status = str(anchor_row.get("bud_status", ""))
        pre_birth = status in {"not_saved_pre_birth", "nan", ""}
        draw_rois = (not pre_birth) or row.kind in {"wrong_mother", "shortlist_exclusion"}
        if draw_rois:
            if row.kind == "shortlist_exclusion":
                if not pre_birth:
                    _draw_manual_rois(ax, anchor_row, xsl=xs, ysl=ys)
                if true_info is None:
                    _draw_excluded_mother_roi(
                        ax, anchor_row, xsl=xs, ysl=ys, cell_id=row.true_mother_cell_id
                    )
            else:
                _draw_manual_rois(ax, anchor_row, xsl=xs, ysl=ys)
        elif row.kind == "shortlist_exclusion" and true_info is None:
            _draw_excluded_mother_roi(
                ax, anchor_row, xsl=xs, ysl=ys, cell_id=row.true_mother_cell_id
            )
        if pre_birth and row.kind not in {"shortlist_exclusion", "wrong_mother"}:
            _draw_badge(ax, "no bud ROI", color="#DDDDDD")
    elif frame < row.birth_frame:
        pre_birth = True
        if row.kind not in {"shortlist_exclusion"}:
            _draw_badge(ax, "no bud ROI", color="#DDDDDD")

    if frame_spec.label == "birth" and not pre_birth:
        if row.kind == "good" and row.rank_margin is not None:
            _draw_badge(ax, f"margin {row.rank_margin:.2f}", color="#AAFFAA")
        elif row.kind == "borderline" and row.rank_margin is not None:
            _draw_badge(ax, f"margin {row.rank_margin:.2f}", color="#FFE566")
        elif row.kind == "wrong_mother":
            _draw_badge(
                ax,
                f"true {row.true_mother_cell_id} · pred {row.predicted_mother_cell_id}",
                color="#FFAA55",
            )
        elif row.kind == "shortlist_exclusion":
            _draw_badge(
                ax,
                f"true {row.true_mother_cell_id} excluded · ranked {row.predicted_mother_cell_id}",
                color="#FF9999",
            )
    elif frame_spec.label == "birth" and row.kind == "shortlist_exclusion":
        _draw_badge(
            ax,
            f"true {row.true_mother_cell_id} excluded · ranked {row.predicted_mother_cell_id}",
            color="#FF9999",
        )

    return {
        "frame": frame,
        "frame_label": frame_spec.label,
        "pre_birth": pre_birth,
    }


def render_experiments_mother_validation_figure(
    *,
    experiment_dir: Path,
    predictions_csv: Path,
    data_root: Path,
    out_path: Path,
    rows: list[MotherValidationRow] | None = None,
    crop_pad: int = 58,
    dpi: int = 220,
) -> dict[str, Any]:
    experiment_dir = Path(experiment_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if rows is None:
        rows = default_validation_rows()

    asset_cache: dict[str, MovieAssets] = {}
    for row in rows:
        if row.movie not in asset_cache:
            asset_cache[row.movie] = _load_movie_assets(
                movie=row.movie,
                experiment_dir=experiment_dir,
                data_root=data_root,
            )

    nrows = len(rows)
    ncols = len(rows[0].frames)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.55 * ncols, 2.55 * nrows), dpi=dpi)
    if nrows == 1:
        axes = np.array([axes])
    if ncols == 1:
        axes = axes.reshape(-1, 1)

    panel_meta: dict[str, Any] = {"rows": []}
    for r, row in enumerate(rows):
        assets = asset_cache[row.movie]
        row_meta: dict[str, Any] = {
            "kind": row.kind,
            "row_label": row.row_label,
            "movie": row.movie,
            "event_id": row.event_id,
            "anchor_id": row.anchor_id,
            "birth_frame": row.birth_frame,
            "true_mother_cell_id": row.true_mother_cell_id,
            "predicted_mother_cell_id": row.predicted_mother_cell_id,
            "daughter_cell_id": row.daughter_cell_id,
            "rank_margin": row.rank_margin,
            "panels": [],
        }
        for c, frame_spec in enumerate(row.frames):
            info = _draw_panel(axes[r, c], row=row, frame_spec=frame_spec, assets=assets, crop_pad=crop_pad)
            row_meta["panels"].append(info)
        axes[r, 0].set_ylabel(row.row_label, fontsize=9, rotation=0, labelpad=58, va="center")
        panel_meta["rows"].append(row_meta)

    legend_handles = [
        Rectangle((0, 0), 1, 1, fill=False, edgecolor=MOTHER_ROI_COLOR, linewidth=2.0, label="manual mother ROI"),
        Rectangle((0, 0), 1, 1, fill=False, edgecolor=BUD_ROI_COLOR, linewidth=2.0, label="manual bud ROI"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=BUD_ANCHOR_COLOR, markersize=7, label="bud anchor"),
        Rectangle((0, 0), 1, 1, facecolor=np.array(TRUE_MOTHER_RGB) / 255, alpha=0.65, label="true mother"),
        Rectangle((0, 0), 1, 1, facecolor=np.array(PRED_MOTHER_RGB) / 255, alpha=0.65, label="predicted mother"),
        Rectangle(
            (0, 0),
            1,
            1,
            fill=False,
            edgecolor=EXCLUDED_MOTHER_HEX,
            linewidth=2.0,
            linestyle="--",
            label="excluded true mother",
        ),
        Rectangle((0, 0), 1, 1, facecolor=np.array(BUD_MASK_RGB) / 255, alpha=0.55, label="pipeline bud"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.03))
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    meta = {
        "output_png": str(out_path.resolve()),
        "experiment_dir": str(experiment_dir.resolve()),
        "predictions_csv": str(Path(predictions_csv).resolve()),
        **panel_meta,
    }
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR)
    parser.add_argument("--predictions-csv", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()

    meta = render_experiments_mother_validation_figure(
        experiment_dir=args.experiment_dir,
        predictions_csv=args.predictions_csv,
        data_root=args.data_root,
        out_path=args.out,
        dpi=int(args.dpi),
    )
    print(json.dumps({"output_png": meta["output_png"]}, indent=2))


if __name__ == "__main__":
    main()
