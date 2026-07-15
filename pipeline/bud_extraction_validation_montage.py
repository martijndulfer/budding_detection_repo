"""Static 4-panel montage for bud-extraction validation slides (Beamer-ready)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import Circle
from matplotlib.figure import Figure

from pipeline.bud_event_labels import export_pipeline_event_labels
from pipeline.compare_annotations_to_tracks import compare_bud_matches
from pipeline.config import load_pipeline_config
from pipeline.lineages.mother_assignment.features.interpretable_v2 import load_npz
from pipeline.paths import expand_path
from pipeline.validation_paths import resolve_manual_bud_events_csv
from pipeline.visualize_budding_events_from_pipeline import _load_movie, _normalize_to_uint8
from pipeline.visualize_lineages import (
    apply_crop_overlay,
    build_crop_mask_cache,
    normalize_detection_key,
    to_rgb_frame,
)

logger = logging.getLogger(__name__)

PanelKind = Literal["good", "borderline", "false_positive", "false_negative"]
MONTAGE_PANEL_ORDER: tuple[PanelKind, ...] = (
    "good",
    "borderline",
    "false_positive",
    "false_negative",
)
MASK_COLOR_TP = (120, 255, 120)
MASK_COLOR_FP = (255, 0, 0)
MASK_ALPHA_TP = 0.36
MASK_ALPHA_FP = 0.42
TRACK_MPL = (1.0, 0.86, 0.31)
MANUAL_COLOR_TP = (0.0, 1.0, 0.0)
MANUAL_COLOR_FN = (1.0, 1.0, 0.0)
DEFAULT_MANUAL_RADIUS_PX = 10.0
LABEL_FONTSIZE = 10
CAPTION_FONTSIZE = 9.5
TITLE_FONTSIZE = 12


def _movie_production_eval(production_experiment_dir: Path, movie: str) -> Path:
    root = Path(production_experiment_dir)
    per_movie = root / f"eval_{movie}"
    if (per_movie / "step8_validation").is_dir() or (per_movie / "validation").is_dir():
        return per_movie
    return root


def _draw_panel_label(ax: Axes, text: str, *, xy: tuple[float, float] | None = None) -> None:
    """Readable overlay label (data coords or top-left axes coords)."""
    kwargs: dict[str, Any] = {
        "color": "white",
        "fontsize": LABEL_FONTSIZE,
        "fontweight": "bold",
        "bbox": dict(
            boxstyle="round,pad=0.35",
            facecolor="black",
            alpha=0.82,
            edgecolor="white",
            linewidth=0.8,
        ),
        "zorder": 10,
        "path_effects": [pe.withStroke(linewidth=2.5, foreground="black")],
    }
    if xy is None:
        ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left", **kwargs)
    else:
        ax.text(xy[0], xy[1], text, va="bottom", ha="left", **kwargs)


def _step8_matches_csv(production_eval_dir: Path) -> Path | None:
    for sub in ("step8_validation", "step8_mother_ranker_validation"):
        csv_path = production_eval_dir / sub / "step8_budding_annotation_matches.csv"
        if csv_path.is_file():
            return csv_path
    return None

_PANEL_TITLES: dict[PanelKind, str] = {
    "good": "Good",
    "borderline": "Borderline",
    "false_positive": "False positive",
    "false_negative": "False negative",
}
_PANEL_CAPTIONS: dict[PanelKind, str] = {
    "good": "Complete track, clean mask",
    "borderline": "Weak contrast / small bud",
    "false_positive": "Spurious detection (no manual bud)",
    "false_negative": "Missed bud (manual anchor only)",
}


@dataclass(frozen=True)
class MontageExample:
    kind: PanelKind
    movie: str
    event_id: int | None
    anchor_id: int | None
    frame: int
    duration: float | None
    mean_area: float | None
    label: str
    caption: str
    manual_xy: tuple[float, float] | None = None
    manual_radius_px: float = DEFAULT_MANUAL_RADIUS_PX


def _frame_to_index(frame: int, n_frames: int) -> int | None:
    frame = int(frame)
    if 0 <= frame < n_frames:
        return frame
    if 0 <= frame - 1 < n_frames:
        return frame - 1
    return None


def _crop_slices(
    *,
    h: int,
    w: int,
    points_xy: list[tuple[float, float]],
    pad: int = 42,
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


def _event_labels_for_movie(
    *,
    eval_dir: Path,
    production_eval_dir: Path,
    movie: str,
    max_dist: float,
    max_dt: float,
) -> pd.DataFrame:
    manual_csv = resolve_manual_bud_events_csv(production_eval_dir)
    return export_pipeline_event_labels(
        manual_csv=manual_csv,
        pipeline_events_csv=eval_dir / "annotations" / "budding_annotations.csv",
        regions_csv=eval_dir / "annotations" / "regions.csv",
        movie=movie,
        max_dist=max_dist,
        max_dt=max_dt,
        production_eval_dir=production_eval_dir,
        trial_movie_dir=eval_dir,
    )


def _compare_matches_for_movie(
    *,
    eval_dir: Path,
    production_eval_dir: Path,
    movie: str,
    max_dist: float,
    max_dt: float,
) -> pd.DataFrame:
    manual_csv = resolve_manual_bud_events_csv(production_eval_dir)
    budding_csv = eval_dir / "annotations" / "budding_annotations.csv"
    if manual_csv is None or not Path(manual_csv).is_file() or not budding_csv.is_file():
        return pd.DataFrame()

    candidates_csv = eval_dir / "lineages" / "sweep_candidates.csv"
    matches_df, _summary = compare_bud_matches(
        movie=movie,
        pipeline_events_csv=budding_csv,
        manual_buds_csv=manual_csv,
        eval_dir=production_eval_dir,
        bud_regions_csv=eval_dir / "annotations" / "regions.csv",
        bud_masks_npz=eval_dir / "budding_regions" / "budding_regions_detection_masks.npz",
        candidates_csv=candidates_csv if candidates_csv.is_file() else None,
        max_dist=max_dist,
        max_dt=max_dt,
    )
    return matches_df


def _manual_for_event_from_step8(
    production_eval_dir: Path,
    event_id: int,
) -> tuple[tuple[float, float], float] | None:
    csv_path = _step8_matches_csv(production_eval_dir)
    if csv_path is None:
        return None
    matches_df = pd.read_csv(csv_path)
    if "pipeline_event_id" not in matches_df.columns:
        return None
    rows = matches_df.loc[matches_df["pipeline_event_id"].astype("Int64") == int(event_id)]
    if "matched" in rows.columns:
        rows = rows.loc[rows["matched"] == True]
    if rows.empty:
        return None
    row = rows.iloc[0]
    x, y = row.get("manual_bud_x"), row.get("manual_bud_y")
    if pd.isna(x) or pd.isna(y):
        return None
    return (float(x), float(y)), float(row.get("bud_radius_px", DEFAULT_MANUAL_RADIUS_PX))


def _manual_for_event(
    matches_df: pd.DataFrame,
    event_id: int,
) -> tuple[tuple[float, float], float] | None:
    if matches_df.empty or "pipeline_event_id" not in matches_df.columns:
        return None
    rows = matches_df.loc[matches_df["pipeline_event_id"].astype("Int64") == int(event_id)]
    if "matched" in rows.columns:
        rows = rows.loc[rows["matched"] == True]
    if rows.empty:
        return None
    row = rows.iloc[0]
    x = row.get("manual_bud_x", row.get("x"))
    y = row.get("manual_bud_y", row.get("y"))
    if pd.isna(x) or pd.isna(y):
        return None
    radius = float(row.get("bud_radius_px", DEFAULT_MANUAL_RADIUS_PX))
    return (float(x), float(y)), radius


def _fn_from_step8_csv(production_eval_dir: Path) -> list[dict[str, Any]]:
    """Load unmatched manual anchors from cached Step-8 budding matches (fast)."""
    csv_path = _step8_matches_csv(production_eval_dir)
    if csv_path is None:
        return []
    return _fn_from_matches(pd.read_csv(csv_path))


def _fn_from_matches(matches_df: pd.DataFrame) -> list[dict[str, Any]]:
    if matches_df.empty or "matched" not in matches_df.columns:
        return []

    unmatched = matches_df.loc[matches_df["matched"] != True]
    rows: list[dict[str, Any]] = []
    for _, row in unmatched.iterrows():
        frame = row.get("manual_bud_frame", row.get("annotated_frame"))
        x = row.get("manual_bud_x", row.get("x"))
        y = row.get("manual_bud_y", row.get("y"))
        if pd.isna(frame) or pd.isna(x) or pd.isna(y):
            continue
        rows.append(
            {
                "anchor_id": int(row.get("anchor_id", -1)),
                "frame": int(frame),
                "x": float(x),
                "y": float(y),
                "radius": float(row.get("bud_radius_px", DEFAULT_MANUAL_RADIUS_PX)),
            }
        )
    return rows


def _fn_examples_for_movie(
    *,
    eval_dir: Path,
    production_eval_dir: Path,
    movie: str,
    max_dist: float,
    max_dt: float,
) -> list[dict[str, Any]]:
    matches_df = _compare_matches_for_movie(
        eval_dir=eval_dir,
        production_eval_dir=production_eval_dir,
        movie=movie,
        max_dist=max_dist,
        max_dt=max_dt,
    )
    return _fn_from_matches(matches_df)


def select_montage_examples(
    *,
    approach_eval_dir: Path,
    production_experiment_dir: Path,
    movies: list[str],
    max_dist: float = 10.0,
    max_dt: float = 10.0,
    prefer_same_movie: bool = True,
) -> dict[PanelKind, MontageExample]:
    """Pick good / borderline / FP / FN examples from crop-detail eval trees."""
    approach_eval_dir = Path(approach_eval_dir)
    production_experiment_dir = Path(production_experiment_dir)

    good_rows: list[tuple[float, MontageExample]] = []
    border_rows: list[tuple[float, MontageExample]] = []
    fail_fp_rows: list[tuple[float, MontageExample]] = []
    fail_fn_rows: list[tuple[float, MontageExample]] = []

    for movie in movies:
        eval_dir = approach_eval_dir / f"eval_{movie}"
        prod_eval = production_experiment_dir / f"eval_{movie}"
        budding_csv = eval_dir / "annotations" / "budding_annotations.csv"
        if not budding_csv.is_file():
            continue

        labels = _event_labels_for_movie(
            eval_dir=eval_dir,
            production_eval_dir=prod_eval,
            movie=movie,
            max_dist=max_dist,
            max_dt=max_dt,
        )
        matches_df = _compare_matches_for_movie(
            eval_dir=eval_dir,
            production_eval_dir=prod_eval,
            movie=movie,
            max_dist=max_dist,
            max_dt=max_dt,
        )
        events = pd.read_csv(budding_csv)
        tp = labels.loc[labels["label"] == "tp"].copy()
        fp = labels.loc[labels["label"] == "fp"].copy()

        for _, row in tp.iterrows():
            eid = int(row["event_id"])
            ev = events.loc[events["event_id"].astype(int) == eid]
            if ev.empty:
                continue
            frame = int(ev.iloc[0]["min_frame"])
            duration = float(row.get("duration", ev.iloc[0].get("duration", np.nan)))
            mean_area = float(row.get("mean_area", ev.iloc[0].get("mean_area", np.nan)))
            area_cv = float(row.get("area_cv", np.nan))
            good_score = duration * mean_area / (1.0 + max(0.0, area_cv))
            border_score = mean_area + 5.0 * duration
            manual = _manual_for_event(matches_df, eid)
            manual_xy = manual[0] if manual is not None else None
            manual_radius = manual[1] if manual is not None else DEFAULT_MANUAL_RADIUS_PX
            good_rows.append(
                (
                    good_score,
                    MontageExample(
                        kind="good",
                        movie=movie,
                        event_id=eid,
                        anchor_id=None,
                        frame=frame,
                        duration=duration,
                        mean_area=mean_area,
                        label="tp",
                        caption=_PANEL_CAPTIONS["good"],
                        manual_xy=manual_xy,
                        manual_radius_px=manual_radius,
                    ),
                )
            )
            border_rows.append(
                (
                    border_score,
                    MontageExample(
                        kind="borderline",
                        movie=movie,
                        event_id=eid,
                        anchor_id=None,
                        frame=frame,
                        duration=duration,
                        mean_area=mean_area,
                        label="tp",
                        caption=_PANEL_CAPTIONS["borderline"],
                        manual_xy=manual_xy,
                        manual_radius_px=manual_radius,
                    ),
                )
            )

        for _, row in fp.iterrows():
            eid = int(row["event_id"])
            ev = events.loc[events["event_id"].astype(int) == eid]
            if ev.empty:
                continue
            frame = int(ev.iloc[0]["min_frame"])
            mean_area = float(row.get("mean_area", ev.iloc[0].get("mean_area", np.nan)))
            fail_fp_rows.append(
                (
                    mean_area,
                    MontageExample(
                        kind="false_positive",
                        movie=movie,
                        event_id=eid,
                        anchor_id=None,
                        frame=frame,
                        duration=float(row.get("duration", ev.iloc[0].get("duration", np.nan))),
                        mean_area=mean_area,
                        label="fp",
                        caption=_PANEL_CAPTIONS["false_positive"],
                    ),
                )
            )

        for fn in _fn_from_matches(matches_df) or _fn_from_step8_csv(prod_eval):
            fail_fn_rows.append(
                (
                    1.0,
                    MontageExample(
                        kind="false_negative",
                        movie=movie,
                        event_id=None,
                        anchor_id=int(fn["anchor_id"]),
                        frame=int(fn["frame"]),
                        duration=None,
                        mean_area=None,
                        label="fn",
                        caption=_PANEL_CAPTIONS["false_negative"],
                        manual_xy=(float(fn["x"]), float(fn["y"])),
                        manual_radius_px=float(fn.get("radius", DEFAULT_MANUAL_RADIUS_PX)),
                    ),
                )
            )

    if not good_rows or not border_rows:
        raise RuntimeError("Could not find TP examples for montage selection")

    good_rows.sort(key=lambda item: item[0], reverse=True)
    border_rows.sort(key=lambda item: item[0])
    fail_fp_rows.sort(key=lambda item: item[0], reverse=True)

    good = good_rows[0][1]
    border = border_rows[0][1]

    if prefer_same_movie:
        same_movie_border = [item for item in border_rows if item[1].movie == good.movie]
        if same_movie_border:
            border = same_movie_border[0][1]

    if prefer_same_movie:
        same_movie_fp = [item for item in fail_fp_rows if item[1].movie == good.movie]
        false_positive = same_movie_fp[0][1] if same_movie_fp else None
    else:
        false_positive = None

    if false_positive is None:
        if fail_fp_rows:
            false_positive = fail_fp_rows[0][1]
        else:
            raise RuntimeError("Could not find FP example for montage")

    if prefer_same_movie:
        same_movie_fn = [item for item in fail_fn_rows if item[1].movie == good.movie]
        false_negative = same_movie_fn[0][1] if same_movie_fn else None
    else:
        false_negative = None

    if false_negative is None:
        if fail_fn_rows:
            false_negative = fail_fn_rows[0][1]
        else:
            raise RuntimeError("Could not find FN example for montage")

    return {
        "good": good,
        "borderline": border,
        "false_positive": false_positive,
        "false_negative": false_negative,
    }


def _resolve_input_movie(*, movie: str, config_dir: Path, delta_pattern: str) -> Path:
    config_path = config_dir / f"pipeline_config_{delta_pattern}_{movie}.yaml"
    config = load_pipeline_config(config_path)
    input_movie = expand_path(config.input_data)
    if input_movie is None or not Path(input_movie).is_file():
        raise FileNotFoundError(f"input_data not found for {movie}: {config.input_data}")
    return Path(input_movie)


def _draw_panel(
    ax: Axes,
    *,
    example: MontageExample,
    eval_dir: Path,
    movie_stack: np.ndarray,
    production_eval_dir: Path | None = None,
    track_window: int = 6,
) -> None:
    regions = pd.read_csv(eval_dir / "annotations" / "regions.csv")
    masks_raw = load_npz(eval_dir / "budding_regions" / "budding_regions_detection_masks.npz")
    regions = regions.copy()
    regions["mask_key"] = regions["detection_id"].map(normalize_detection_key)

    idx = _frame_to_index(example.frame, movie_stack.shape[0])
    if idx is None:
        raise ValueError(f"Frame {example.frame} out of range")

    rgb = to_rgb_frame(_normalize_to_uint8(movie_stack[idx]))
    points: list[tuple[float, float]] = []
    manual_xy = example.manual_xy
    manual_radius = float(example.manual_radius_px)
    if manual_xy is None and example.event_id is not None and example.label == "tp" and production_eval_dir is not None:
        manual = _manual_for_event_from_step8(production_eval_dir, int(example.event_id))
        if manual is not None:
            manual_xy, manual_radius = manual

    if example.event_id is not None:
        eid = int(example.event_id)
        event_regions = regions.loc[regions["event_id"].astype(int) == eid]
        if event_regions.empty:
            raise ValueError(f"event_id {eid} not found in regions")
        cache = build_crop_mask_cache(event_regions, masks_raw)
        birth_frame = int(example.frame)
        birth_dets = event_regions.loc[event_regions["frame"].astype(int) == birth_frame]
        if birth_dets.empty:
            birth_dets = event_regions.iloc[[0]]
            birth_frame = int(birth_dets.iloc[0]["frame"])

        for _, det in birth_dets.iterrows():
            key = (int(det["frame"]), det["mask_key"])
            info = cache.get(key)
            if info is not None:
                mask_color = MASK_COLOR_TP if example.label == "tp" else MASK_COLOR_FP
                mask_alpha = MASK_ALPHA_TP if example.label == "tp" else MASK_ALPHA_FP
                apply_crop_overlay(rgb, info, mask_color, alpha=mask_alpha, outline_thickness=2)
            points.append((float(det["x"]), float(det["y"])))

        track = event_regions.loc[
            (event_regions["frame"].astype(int) >= birth_frame - track_window)
            & (event_regions["frame"].astype(int) <= birth_frame + track_window)
        ]
        if not track.empty:
            points.extend([(float(x), float(y)) for x, y in zip(track["x"], track["y"])])

    if manual_xy is not None and example.label != "fp":
        points.append(manual_xy)

    h, w = rgb.shape[:2]
    ys, xs = _crop_slices(h=h, w=w, points_xy=points, pad=42)
    crop = rgb[ys, xs]
    ax.imshow(crop)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(_PANEL_TITLES[example.kind], fontsize=TITLE_FONTSIZE, fontweight="bold", pad=8)

    if example.event_id is not None:
        eid = int(example.event_id)
        track = regions.loc[
            (regions["event_id"].astype(int) == eid)
            & (regions["frame"].astype(int) >= example.frame - track_window)
            & (regions["frame"].astype(int) <= example.frame + track_window)
        ]
        if not track.empty:
            ax.plot(
                track["x"] - xs.start,
                track["y"] - ys.start,
                color=TRACK_MPL,
                linewidth=1.6,
                alpha=0.9,
            )
        dur = example.duration
        dur_txt = f"  d={int(dur)}" if dur is not None and np.isfinite(dur) else ""
        _draw_panel_label(ax, f"event={eid}{dur_txt}")

    if manual_xy is not None and example.label != "fp":
        mx, my = manual_xy
        manual_color = MANUAL_COLOR_TP if example.label == "tp" else MANUAL_COLOR_FN
        ax.add_patch(
            Circle(
                (mx - xs.start, my - ys.start),
                radius=max(manual_radius, 8.0),
                fill=False,
                edgecolor=manual_color,
                linewidth=2.8,
                zorder=8,
            )
        )
    if example.label == "fn":
        aid = example.anchor_id
        label_txt = f"anchor={aid}" if aid is not None else "missed"
        _draw_panel_label(ax, label_txt)

    ax.set_xlabel(example.caption, fontsize=CAPTION_FONTSIZE, labelpad=10)


def render_bud_extraction_validation_montage(
    *,
    approach_eval_dir: str | Path,
    production_experiment_dir: str | Path,
    output_path: str | Path,
    movies: list[str] | None = None,
    config_dir: str | Path = "configs",
    delta_pattern: str = "delta_1",
    examples: dict[PanelKind, MontageExample] | None = None,
    title: str = "Bud extraction validation (crop percentile detail)",
    dpi: int = 200,
    max_dist: float = 10.0,
    max_dt: float = 10.0,
) -> dict[str, Any]:
    """Render a 4-panel good / borderline / FP / FN montage PNG."""
    approach_eval_dir = Path(approach_eval_dir)
    production_experiment_dir = Path(production_experiment_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if movies is None:
        movies = [f"mov{i}" for i in range(1, 7)]

    if examples is None:
        examples = select_montage_examples(
            approach_eval_dir=approach_eval_dir,
            production_experiment_dir=production_experiment_dir,
            movies=movies,
            max_dist=max_dist,
            max_dt=max_dt,
        )

    movie_cache: dict[str, np.ndarray] = {}
    fig: Figure
    axes: np.ndarray
    fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.2), constrained_layout=True)
    panel_meta: dict[str, Any] = {}

    for ax, kind in zip(axes, MONTAGE_PANEL_ORDER):
        example = examples[kind]
        eval_dir = approach_eval_dir / f"eval_{example.movie}"
        if example.movie not in movie_cache:
            movie_path = _resolve_input_movie(
                movie=example.movie,
                config_dir=Path(config_dir),
                delta_pattern=delta_pattern,
            )
            movie_cache[example.movie] = _load_movie(movie_path)

        prod_eval = _movie_production_eval(production_experiment_dir, example.movie)
        _draw_panel(
            ax,
            example=example,
            eval_dir=eval_dir,
            movie_stack=movie_cache[example.movie],
            production_eval_dir=prod_eval,
        )
        panel_meta[kind] = {
            "movie": example.movie,
            "event_id": example.event_id,
            "anchor_id": example.anchor_id,
            "frame": example.frame,
            "duration": example.duration,
            "mean_area": example.mean_area,
            "label": example.label,
            "caption": example.caption,
        }

    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.03)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    meta = {
        "approach_eval_dir": str(approach_eval_dir.resolve()),
        "production_experiment_dir": str(production_experiment_dir.resolve()),
        "output_path": str(output_path.resolve()),
        "panels": panel_meta,
    }
    meta_path = output_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Wrote bud extraction validation montage: %s", output_path)
    return meta
