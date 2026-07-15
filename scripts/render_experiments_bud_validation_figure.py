#!/usr/bin/env python3
"""Render temporal bud-validation montage for thesis experiments section."""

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

DEFAULT_EVAL_DIR = Path(
    "/scratch/p324228/runtime_data/yeast/experiments/delta_1_python_edge_30039765/eval_mov1"
)
DEFAULT_RAW_MOVIE = Path("/scratch/p324228/data/yeast/mov1.tif")
DEFAULT_ANCHORS = Path("/scratch/p324228/data/yeast/validation/mov1/bud_mother_rois_propagated_long.csv")
DEFAULT_OUT = Path("figures/experiments/experiments_bud_validation.png")

RowKind = Literal["good", "average", "false_negative", "false_positive"]
BUD_ANCHOR_COLOR = "#CC79A7"
BUD_ROI_COLOR = "#D55E00"
MASK_COLOR_TP = (0.2, 0.95, 0.35)
MASK_COLOR_FP = (1.0, 0.25, 0.25)


@dataclass(frozen=True)
class FrameSpec:
    frame: int
    label: str


@dataclass(frozen=True)
class ValidationRow:
    kind: RowKind
    row_label: str
    event_id: int | None
    anchor_id: int | None
    birth_frame: int
    centroid: tuple[float, float]
    frames: tuple[FrameSpec, ...]


def default_validation_rows() -> list[ValidationRow]:
    return [
        ValidationRow(
            kind="good",
            row_label="Good (TP)",
            event_id=2,
            anchor_id=9,
            birth_frame=38,
            centroid=(444.4, 103.0),
            frames=(
                FrameSpec(36, r"$t{-}2$"),
                FrameSpec(37, r"$t{-}1$"),
                FrameSpec(38, "birth"),
                FrameSpec(41, r"$t{+}3$"),
                FrameSpec(43, r"$t{+}5$"),
            ),
        ),
        ValidationRow(
            kind="average",
            row_label="Borderline (TP)",
            event_id=32,
            anchor_id=40,
            birth_frame=208,
            centroid=(261.7, 77.1),
            frames=(
                FrameSpec(206, r"$t{-}2$"),
                FrameSpec(207, r"$t{-}1$"),
                FrameSpec(208, "birth"),
                FrameSpec(211, r"$t{+}3$"),
                FrameSpec(213, r"$t{+}5$"),
            ),
        ),
        ValidationRow(
            kind="false_negative",
            row_label="Missed (FN)",
            event_id=None,
            anchor_id=4,
            birth_frame=18,
            centroid=(314.0, 2.0),
            frames=(
                FrameSpec(16, r"$t{-}2$"),
                FrameSpec(17, r"$t{-}1$"),
                FrameSpec(18, "birth"),
                FrameSpec(21, r"$t{+}3$"),
                FrameSpec(23, r"$t{+}5$"),
            ),
        ),
        ValidationRow(
            kind="false_positive",
            row_label="False bud (FP)",
            event_id=20,
            anchor_id=None,
            birth_frame=146,
            centroid=(152.1, 275.0),
            frames=(
                FrameSpec(146, r"$t_0$"),
                FrameSpec(147, r"$t{+}1$"),
                FrameSpec(148, "peak"),
                FrameSpec(149, r"$t{+}3$"),
                FrameSpec(150, r"$t{+}4$"),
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


def _apply_event_mask(
    rgb: np.ndarray,
    info: dict[str, Any],
    color: tuple[int, int, int],
    *,
    alpha: float = 0.42,
) -> None:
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


def _panel_points(
    *,
    row: ValidationRow,
    frame: int,
    anchors: pd.DataFrame | None,
    regions: pd.DataFrame,
) -> list[tuple[float, float]]:
    points = [row.centroid]
    if row.anchor_id is not None and anchors is not None:
        anchor_row = _anchor_row(anchors, row.anchor_id, frame)
        if anchor_row is not None:
            br = _finite_rect(
                anchor_row.get("bud_roi_x"),
                anchor_row.get("bud_roi_y"),
                anchor_row.get("bud_roi_w"),
                anchor_row.get("bud_roi_h"),
            )
            if br:
                x, y, w, h = br
                points.extend([(x, y), (x + w, y + h)])
            if pd.notna(anchor_row.get("bud_x_frame")) and pd.notna(anchor_row.get("bud_y_frame")):
                points.append((float(anchor_row["bud_x_frame"]), float(anchor_row["bud_y_frame"])))
    if row.event_id is not None:
        det = regions.loc[
            (regions["event_id"].astype(int) == int(row.event_id))
            & (regions["frame"].astype(int) == int(frame))
        ]
        if not det.empty:
            points.extend([(float(x), float(y)) for x, y in zip(det["x"], det["y"])])
    return points


def _draw_badge(ax: Axes, text: str, *, color: str = "white") -> None:
    ax.text(
        0.03,
        0.97,
        text,
        transform=ax.transAxes,
        color=color,
        fontsize=8,
        va="top",
        fontweight="bold",
        bbox=dict(facecolor="black", alpha=0.72, pad=2, edgecolor="none"),
        zorder=12,
        path_effects=[pe.withStroke(linewidth=2.0, foreground="black")],
    )


def _draw_manual_bud(ax: Axes, anchor_row: pd.Series, *, xsl: slice, ysl: slice) -> bool:
    ox, oy = xsl.start or 0, ysl.start or 0
    bud_status = str(anchor_row.get("bud_status", ""))
    if bud_status in {"not_saved_pre_birth", "nan", ""}:
        return False

    drew = False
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
        drew = True
    if pd.notna(anchor_row.get("bud_x_frame")) and pd.notna(anchor_row.get("bud_y_frame")):
        bx = float(anchor_row["bud_x_frame"]) - ox
        by = float(anchor_row["bud_y_frame"]) - oy
        ax.add_patch(Circle((bx, by), radius=3.2, fill=False, edgecolor=BUD_ANCHOR_COLOR, linewidth=1.8, zorder=9))
        ax.scatter([bx], [by], c=BUD_ANCHOR_COLOR, s=28, linewidths=0.6, edgecolors="white", zorder=10)
        drew = True
    return drew


def _draw_panel(
    ax: Axes,
    *,
    row: ValidationRow,
    frame_spec: FrameSpec,
    raw_movie: Path,
    regions: pd.DataFrame,
    mask_cache: dict[tuple[int, str], dict[str, Any]],
    anchors: pd.DataFrame | None,
    crop_pad: int,
) -> dict[str, Any]:
    frame = int(frame_spec.frame)
    raw = _load_raw_frame(raw_movie, frame)
    h, w = raw.shape[:2]
    points = _panel_points(row=row, frame=frame, anchors=anchors, regions=regions)
    ys, xs = _crop_slices(h, w, points, pad=crop_pad)

    full_rgb = np.stack([_norm01(raw), _norm01(raw), _norm01(raw)], axis=-1)
    has_pipeline = False
    if row.event_id is not None:
        det = regions.loc[
            (regions["event_id"].astype(int) == int(row.event_id))
            & (regions["frame"].astype(int) == int(frame))
        ]
        if not det.empty:
            det = det.iloc[0]
            key = (int(det["frame"]), str(det["mask_key"]))
            info = mask_cache.get(key)
            if info is not None:
                has_pipeline = True
                color = (255, 64, 64) if row.kind == "false_positive" else (120, 255, 120)
                _apply_event_mask(full_rgb, info, color)

    ax.imshow(np.clip(full_rgb[ys, xs], 0, 1))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(frame_spec.label, fontsize=9)

    has_manual = False
    pre_birth = False
    if row.anchor_id is not None and anchors is not None:
        anchor_row = _anchor_row(anchors, row.anchor_id, frame)
        if anchor_row is not None:
            status = str(anchor_row.get("bud_status", ""))
            if status in {"not_saved_pre_birth", "nan", ""}:
                pre_birth = True
                _draw_badge(ax, "no bud ROI", color="#DDDDDD")
            else:
                has_manual = _draw_manual_bud(ax, anchor_row, xsl=xs, ysl=ys)

    if row.kind == "false_negative" and not pre_birth:
        _draw_badge(ax, "missed", color="#FFE566")
    if row.kind == "false_positive" and has_pipeline:
        _draw_badge(ax, "FP (no anchor)", color="#FF9999")

    return {
        "frame": frame,
        "frame_label": frame_spec.label,
        "has_manual_bud": has_manual,
        "pre_birth": pre_birth,
        "has_pipeline_mask": has_pipeline,
    }


def render_experiments_bud_validation_figure(
    *,
    eval_dir: Path,
    raw_movie: Path,
    anchors_csv: Path,
    out_path: Path,
    rows: list[ValidationRow] | None = None,
    crop_pad: int = 50,
    dpi: int = 220,
) -> dict[str, Any]:
    eval_dir = Path(eval_dir)
    raw_movie = Path(raw_movie)
    anchors_csv = Path(anchors_csv)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if rows is None:
        rows = default_validation_rows()

    anchors = _load_anchors(anchors_csv)
    regions = pd.read_csv(eval_dir / "annotations" / "regions.csv")
    regions = regions.copy()
    regions["mask_key"] = regions["detection_id"].map(_normalize_detection_key)
    masks_raw = _load_masks_npz(eval_dir / "budding_regions" / "budding_regions_detection_masks.npz")
    event_ids = {int(row.event_id) for row in rows if row.event_id is not None}
    event_regions = regions.loc[regions["event_id"].astype(int).isin(event_ids)]
    mask_cache = _build_crop_mask_cache(event_regions, masks_raw)

    nrows = len(rows)
    ncols = len(rows[0].frames)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.5 * ncols, 2.5 * nrows), dpi=dpi)
    if nrows == 1:
        axes = np.array([axes])
    if ncols == 1:
        axes = axes.reshape(-1, 1)

    panel_meta: dict[str, Any] = {"rows": []}
    for r, row in enumerate(rows):
        row_meta: dict[str, Any] = {
            "kind": row.kind,
            "row_label": row.row_label,
            "event_id": row.event_id,
            "anchor_id": row.anchor_id,
            "birth_frame": row.birth_frame,
            "panels": [],
        }
        for c, frame_spec in enumerate(row.frames):
            info = _draw_panel(
                axes[r, c],
                row=row,
                frame_spec=frame_spec,
                raw_movie=raw_movie,
                regions=regions,
                mask_cache=mask_cache,
                anchors=anchors,
                crop_pad=crop_pad,
            )
            row_meta["panels"].append(info)
        axes[r, 0].set_ylabel(row.row_label, fontsize=9, rotation=0, labelpad=52, va="center")
        panel_meta["rows"].append(row_meta)

    legend_handles = [
        Rectangle((0, 0), 1, 1, fill=False, edgecolor=BUD_ROI_COLOR, linewidth=2.0, label="manual bud ROI"),
        plt.Line2D(
            [0], [0], marker="o", color="w", markerfacecolor=BUD_ANCHOR_COLOR, markersize=7, label="manual bud anchor"
        ),
        Rectangle((0, 0), 1, 1, facecolor=MASK_COLOR_TP, alpha=0.55, edgecolor="none", label="pipeline bud (TP)"),
        Rectangle((0, 0), 1, 1, facecolor=MASK_COLOR_FP, alpha=0.55, edgecolor="none", label="pipeline bud (FP)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    meta = {
        "output_png": str(out_path.resolve()),
        "eval_dir": str(eval_dir.resolve()),
        "anchors_csv": str(anchors_csv.resolve()),
        "raw_movie": str(raw_movie.resolve()),
        **panel_meta,
    }
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--raw-movie", type=Path, default=DEFAULT_RAW_MOVIE)
    parser.add_argument("--anchors-csv", type=Path, default=DEFAULT_ANCHORS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()

    meta = render_experiments_bud_validation_figure(
        eval_dir=args.eval_dir,
        raw_movie=args.raw_movie,
        anchors_csv=args.anchors_csv,
        out_path=args.out,
        dpi=int(args.dpi),
    )
    print(json.dumps({"output_png": meta["output_png"]}, indent=2))


if __name__ == "__main__":
    main()
