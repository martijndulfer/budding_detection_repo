#!/usr/bin/env python3
"""Presentation-ready visuals for interpretable mother-assignment feature families."""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Wedge
from scipy import ndimage as ndi

from mother_assignment.features import interpretable_v2 as iv2
from mother_assignment.features.derivative_coupling_constants import DEFAULT_DERIV_COUPLING

try:
    from skimage.graph import route_through_array
except Exception:  # pragma: no cover
    route_through_array = None

FAMILY_NAMES: tuple[str, ...] = (
    "contact_geometry",
    "motion",
    "mother_plausibility",
    "image_neck",
    "candidate_deformation",
    "derivative_coupling",
)

# Families whose scored values come primarily from mask geometry (not edge images).
MASK_BASED_FAMILIES: frozenset[str] = frozenset(
    {
        "contact_geometry",
        "motion",
        "mother_plausibility",
        "candidate_deformation",
    }
)

DEFAULT_MAX_DEFORM_LOCAL_BIRTH = 0.15

# Thesis-locked GT-mother panels (always re-rendered to the slugged ex## paths).
PINNED_GT_MOTHER_EXAMPLES: tuple[dict[str, object], ...] = (
    {
        "family": "contact_geometry",
        "movie": "mov5",
        "event_id": 36,
        "candidate_cell_id": 8,
        "example_index": 1,
    },
    {
        "family": "motion",
        "movie": "mov3",
        "event_id": 9,
        "candidate_cell_id": 11,
        "example_index": 2,
    },
    {
        "family": "mother_plausibility",
        "movie": "mov3",
        "event_id": 4,
        "candidate_cell_id": 9,
        "example_index": 3,
    },
    {
        "family": "image_neck",
        "movie": "mov5",
        "event_id": 19,
        "candidate_cell_id": 12,
        "example_index": 2,
    },
    {
        "family": "candidate_deformation",
        "movie": "mov4",
        "event_id": 26,
        "candidate_cell_id": 52,
        "example_index": 2,
    },
    {
        "family": "derivative_coupling",
        "movie": "mov4",
        "event_id": 34,
        "candidate_cell_id": 73,
        "example_index": 5,
    },
)

MASK_LEGEND_FAMILIES: frozenset[str] = frozenset(
    {"contact_geometry", "motion", "mother_plausibility", "image_neck"}
)

# Presentation color convention (consistent across families).
COLOR_BUD = "#e63946"  # red
COLOR_FOCAL = "#00b4d8"  # cyan — GT / focal mother
COLOR_COMPETITOR = "#9b5de5"  # violet — other shortlist candidates
COLOR_OTHER = COLOR_COMPETITOR  # backward-compatible alias
COLOR_CORRIDOR = "#f4a261"  # orange/yellow
COLOR_MOTION = "#2a9d8f"  # green
COLOR_DEFORM = "#c77dff"  # magenta
COLOR_BAND = "#90be6d"  # green tint for contact band

KEY_FEATURES: dict[str, list[str]] = {
    "contact_geometry": [
        "contact_support",
        "early_bud_overlap_mean",
        "early_band_overlap_mean",
        "birth_boundary_distance_norm",
    ],
    "motion": [
        "motion_validity",
        "relative_outward_motion_support",
        "relative_inward_motion_contradiction",
    ],
    "mother_plausibility": [
        "mother_age_norm",
        "candidate_area_birth_norm",
        "candidate_area_plausibility",
        "candidate_too_young_penalty",
    ],
    "image_neck": [
        "neck_corridor_cost_mean",
        "neck_corridor_ease_mean",
        "neck_corridor_persistent_fraction",
        "line_of_sight_clear_fraction",
    ],
    "candidate_deformation": [
        "deform_local_birth",
        "deform_local_pre_mean",
        "shape_major_axis_bud_alignment_birth",
        "shape_circularity_drop_pre_to_early",
    ],
    "derivative_coupling": [
        "deriv_path_cost_early",
        "deriv_gradient_barrier_early",
        "deriv_axis_derivative_alignment_early",
        "deriv_laplacian_neck_structure_early",
        "deriv_contact_stability_early",
        "deriv_valid_fraction",
    ],
}

FAMILY_INTERPRETATION: dict[str, str] = {
    "contact_geometry": (
        "The bud emerges from or overlaps the candidate boundary during early budding."
    ),
    "motion": (
        "Bud motion is consistent with outward growth from the candidate after birth."
    ),
    "mother_plausibility": (
        "The true mother is biologically plausible: old and large enough relative to other candidates."
    ),
    "image_neck": (
        "A plausible neck or corridor links the candidate cortex to the budding site."
    ),
    "candidate_deformation": (
        "The candidate boundary deforms locally near the future bud site across pre-birth to early budding."
    ),
    "derivative_coupling": (
        "Image gradients along a corridor-constrained least-cost path between candidate and bud cores "
        "summarize neck-like structure, barriers, and contact stability."
    ),
}


@dataclass
class MovieContext:
    movie: str
    event_id: int
    candidate_cell_id: int
    data: iv2.MovieData
    interp_cfg: Mapping[str, Any]
    bud_by_frame: dict[int, iv2.MaskInstance]
    cell_by_key: dict[tuple[int, int], iv2.MaskInstance]
    t_birth: int
    crop_ys: slice
    crop_xs: slice
    candidate_row: Mapping[str, Any] = field(default_factory=dict)
    event_candidates: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass
class SelectionResult:
    family: str
    movie: str
    event_id: int
    candidate_cell_id: int
    t_birth: int
    selection_mode: str
    key_feature_1: str
    key_feature_2: str
    key_value_1: float
    key_value_2: float
    notes: str = ""
    example_index: int = 1
    feature_margin: float = float("nan")
    runner_up_value: float = float("nan")


def safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else default


def fmt_feature(value: Any) -> str:
    val = safe_float(value)
    return "n/a" if not np.isfinite(val) else f"{val:.4f}"


def frame_to_index(frame: int, n_frames: int) -> int | None:
    if n_frames <= 0:
        return None
    if 0 <= frame < n_frames:
        return frame
    if 0 <= frame - 1 < n_frames:
        return frame - 1
    return None


def plan_temporal_frames(
    t_birth: int,
    *,
    pre_offset: int = 2,
    early_offset: int = 2,
    first_frame: int = 0,
    last_frame: int | None = None,
) -> tuple[int, int, int]:
    pre = max(first_frame, t_birth - pre_offset)
    birth = t_birth
    early = t_birth + early_offset
    if last_frame is not None:
        early = min(last_frame, early)
    return pre, birth, early


def crop_box_many(
    masks: Sequence[np.ndarray | None],
    h: int,
    w: int,
    pad: int,
) -> tuple[slice, slice]:
    union = np.zeros((h, w), dtype=bool)
    for mask in masks:
        if mask is not None:
            union |= mask
    ys, xs = np.nonzero(union)
    if ys.size == 0:
        cy, cx = h // 2, w // 2
        r = min(h, w) // 6
        return slice(max(0, cy - r), min(h, cy + r)), slice(max(0, cx - r), min(w, cx + r))
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    return slice(y0, y1), slice(x0, x1)


def normalize_crop(img: np.ndarray, ys: slice, xs: slice) -> np.ndarray:
    crop = img[ys, xs]
    if crop.size == 0:
        return np.zeros((max(1, ys.stop - ys.start), max(1, xs.stop - xs.start)), dtype=float)
    p1, p99 = np.percentile(crop, [1, 99])
    den = max(1e-9, float(p99 - p1))
    return np.clip((crop - p1) / den, 0.0, 1.0)


def background_frame(ctx: MovieContext, frame: int) -> np.ndarray:
    h, w = ctx.data.image_shape_hw
    image = ctx.data.image
    if image is None:
        return np.zeros((h, w), dtype=float)
    idx = frame_to_index(frame, int(image.shape[0]))
    if idx is None:
        return np.zeros((h, w), dtype=float)
    return np.asarray(image[idx], dtype=float)


def local_coords(point_yx: np.ndarray, ys: slice, xs: slice) -> tuple[float, float]:
    return float(point_yx[1] - xs.start), float(point_yx[0] - ys.start)


def figure_to_rgb(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return rgba[..., :3].copy()


def write_gif(frames: Sequence[np.ndarray], out_path: Path, *, fps: int = 4) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise RuntimeError("No frames were rendered for GIF.")
    uint_frames = [np.ascontiguousarray(frame.astype(np.uint8)) for frame in frames]

    try:
        import imageio.v2 as imageio

        imageio.mimsave(str(out_path), uint_frames, duration=1.0 / max(1, fps), loop=0)
        return
    except Exception as exc:
        warnings.warn(f"imageio GIF write failed ({exc}); trying PIL.")

    try:
        from PIL import Image

        pil_frames = [Image.fromarray(frame) for frame in uint_frames]
        pil_frames[0].save(
            out_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=int(1000 / max(1, fps)),
            loop=0,
        )
        return
    except Exception as exc:
        raise RuntimeError(f"Could not write GIF to {out_path}: {exc}") from exc


def build_movie_cfg(
    *,
    bud_regions_csv: Path,
    bud_masks_npz: Path,
    cell_regions_csv: Path,
    cell_masks_npz: Path,
    raw_movie: Path,
) -> dict[str, str]:
    return {
        "bud_regions_csv": str(bud_regions_csv),
        "bud_masks_npz": str(bud_masks_npz),
        "cell_regions_csv": str(cell_regions_csv),
        "cell_masks_npz": str(cell_masks_npz),
        "image_movie_tif": str(raw_movie),
    }


def load_movie_context(
    *,
    movie: str,
    event_id: int,
    candidate_cell_id: int,
    movie_cfg: Mapping[str, str],
    channel_index: int = 0,
    crop_pad: int = 28,
    candidate_row: Mapping[str, Any] | None = None,
    event_candidates: pd.DataFrame | None = None,
) -> MovieContext:
    global_cfg = {"image_channel_index": int(channel_index), "interpretable_features": {}}
    interp_cfg = iv2.merged_interpretable_config(global_cfg)
    data = iv2.load_movie_data(movie, movie_cfg, global_cfg)
    bud_insts = iv2.event_bud_instances(data, event_id)
    if not bud_insts:
        raise RuntimeError(f"No bud instances for event_id={event_id} in movie={movie!r}.")
    bud_by_frame = {inst.frame: inst for inst in bud_insts}
    cell_by_key = iv2.build_instances_by_frame_and_id(data.cell_regions, data.cell_masks, "cell_id")
    t_birth = min(bud_by_frame)
    h, w = data.image_shape_hw
    crop_masks: list[np.ndarray | None] = []
    for frame in (t_birth - 2, t_birth, t_birth + 2):
        crop_masks.append(iv2.get_bud_mask_at(data, bud_by_frame, frame))
    crop_masks.append(iv2.get_cell_mask_at(data, cell_by_key, t_birth, candidate_cell_id))
    crop_ys, crop_xs = crop_box_many(crop_masks, h, w, crop_pad)
    return MovieContext(
        movie=movie,
        event_id=int(event_id),
        candidate_cell_id=int(candidate_cell_id),
        data=data,
        interp_cfg=interp_cfg,
        bud_by_frame=bud_by_frame,
        cell_by_key=cell_by_key,
        t_birth=t_birth,
        crop_ys=crop_ys,
        crop_xs=crop_xs,
        candidate_row=dict(candidate_row or {}),
        event_candidates=event_candidates if event_candidates is not None else pd.DataFrame(),
    )


def _event_has_masks(df: pd.DataFrame, row: pd.Series) -> bool:
    required = ["movie", "event_id", "candidate_cell_id", "t_birth"]
    for col in required:
        if col not in row.index or pd.isna(row[col]):
            return False
    if "motion_validity" in df.columns and safe_float(row.get("motion_validity")) <= 0:
        return False
    return True


def _prefer_manual(df: pd.DataFrame) -> pd.DataFrame:
    if "is_manual_mother" not in df.columns:
        return df
    manual = df.loc[pd.to_numeric(df["is_manual_mother"], errors="coerce").fillna(0).astype(int) == 1]
    if not manual.empty:
        return manual
    if "event_has_manual" in df.columns:
        labelled = df.loc[pd.to_numeric(df["event_has_manual"], errors="coerce").fillna(0) > 0]
        if not labelled.empty:
            return labelled
    return df


def merge_anchor_labels(
    candidates: pd.DataFrame,
    labels_path: Path | str,
) -> pd.DataFrame:
    """Merge propagated ROI anchor labels (and optional deriv columns) into a feature table."""
    labels = pd.read_csv(labels_path)
    merge_keys = ["event_id", "candidate_cell_id"]
    if "movie" in candidates.columns and "movie" in labels.columns:
        merge_keys = ["movie", *merge_keys]
    drop_cols = [c for c in labels.columns if c in candidates.columns and c not in merge_keys]
    out = candidates.drop(columns=drop_cols, errors="ignore")
    return out.merge(labels, on=merge_keys, how="left")


def _family_score_series(work: pd.DataFrame, family: str) -> pd.Series:
    if family == "contact_geometry":
        return (
            safe_float_series(work.get("contact_support"))
            + 0.5 * safe_float_series(work.get("early_bud_overlap_mean"))
            + 0.5 * safe_float_series(work.get("early_band_overlap_mean"))
        )
    if family == "motion":
        return (
            safe_float_series(work.get("motion_validity"))
            * safe_float_series(work.get("relative_outward_motion_support"))
        )
    if family == "mother_plausibility":
        age = safe_float_series(work.get("mother_age_norm"))
        area = safe_float_series(work.get("candidate_area_plausibility"))
        if area.isna().all():
            area = safe_float_series(work.get("candidate_area_birth_norm"))
        return age + area
    if family == "image_neck":
        ease = safe_float_series(work.get("neck_corridor_ease_mean"))
        ease_max = safe_float_series(work.get("neck_corridor_ease_max"))
        los = safe_float_series(work.get("line_of_sight_clear_fraction"))
        blocked = safe_float_series(work.get("line_of_sight_blocked_fraction"))
        cost = safe_float_series(work.get("neck_corridor_cost_mean"))
        cost_scale = float(cost.replace(0, np.nan).median(skipna=True) or 1.0)
        return ease + 0.5 * ease_max + los - blocked - (cost / max(1e-9, cost_scale))
    if family == "candidate_deformation":
        return (
            safe_float_series(work.get("deform_local_birth"))
            + 0.5 * safe_float_series(work.get("shape_major_axis_bud_alignment_birth"))
        )
    if family == "derivative_coupling":
        if "deriv_axis_derivative_alignment_early" in work.columns:
            align = safe_float_series(work.get("deriv_axis_derivative_alignment_early"))
            contact = safe_float_series(work.get("deriv_contact_stability_early"))
            lap = safe_float_series(work.get("deriv_laplacian_neck_structure_early"))
            valid = safe_float_series(work.get("deriv_valid_fraction"))
            path_cost = safe_float_series(work.get("deriv_path_cost_early"))
            cost_scale = float(path_cost.replace(0, np.nan).median(skipna=True) or 1.0)
            return valid * (align + contact + lap - path_cost / max(1e-9, cost_scale))
        los = safe_float_series(work.get("line_of_sight_clear_fraction"))
        ease = safe_float_series(work.get("neck_corridor_ease_mean"))
        overlap = safe_float_series(work.get("early_bud_overlap_max"))
        return los + ease - 2.0 * overlap.clip(upper=0.5)
    return pd.Series(0.0, index=work.index, dtype=float)


def _primary_feature_for_family(family: str) -> tuple[str, bool]:
    """Return the clearest single feature column and whether higher is better."""
    mapping: dict[str, tuple[str, bool]] = {
        "contact_geometry": ("birth_band_overlap", True),
        "motion": ("relative_outward_motion_support", True),
        "mother_plausibility": ("candidate_area_birth_norm", True),
        "image_neck": ("neck_corridor_ease_max", True),
        "candidate_deformation": ("deform_local_birth", True),
        "derivative_coupling": ("deriv_axis_derivative_alignment_early", True),
    }
    return mapping.get(family, (KEY_FEATURES.get(family, ["contact_support"])[0], True))


def _event_deformation_exceeds_threshold(
    group: pd.DataFrame,
    *,
    threshold: float,
) -> bool:
    """True when any shortlist candidate exceeds ``deform_local_birth`` threshold."""
    if "deform_local_birth" not in group.columns:
        return False
    vals = safe_float_series(group["deform_local_birth"])
    if vals.empty:
        return False
    return bool(float(vals.max()) > float(threshold))


def resolve_movie_artifact_paths(
    *,
    movie: str,
    crop_run_root: Path,
    crop_detail: str,
    raw_movie_dir: Path,
) -> dict[str, Path]:
    """Per-movie eval artifacts under a crop-detail threshold run."""
    eval_dir = Path(crop_run_root) / crop_detail / f"eval_{movie}"
    raw_movie = Path(raw_movie_dir) / f"{movie}.tif"
    return {
        "bud_regions_csv": eval_dir / "annotations" / "regions.csv",
        "bud_masks_npz": eval_dir / "budding_regions" / "budding_regions_detection_masks.npz",
        "cell_regions_csv": eval_dir / "segmentation" / "regions.csv",
        "cell_masks_npz": eval_dir / "segmentation" / "cell_detection_masks.npz",
        "raw_movie": raw_movie,
    }


def _gt_margin_for_event(
    group: pd.DataFrame,
    gt_row: pd.Series,
    feature_col: str,
    *,
    higher_is_better: bool,
) -> tuple[float, float, float] | None:
    """Return (margin, gt_value, runner_up_value) when GT top-ranks on feature_col."""
    if feature_col not in group.columns:
        return None
    vals = safe_float_series(group[feature_col])
    gt_val = float(vals.loc[gt_row.name])
    if not np.isfinite(gt_val):
        return None
    others = vals.drop(index=gt_row.name)
    if others.empty:
        return (float("inf"), gt_val, float("nan"))
    if higher_is_better:
        if gt_val < float(others.max()) - 1e-9:
            return None
        runner_up = float(others.max())
        return (gt_val - runner_up, gt_val, runner_up)
    if gt_val > float(others.min()) + 1e-9:
        return None
    runner_up = float(others.min())
    return (runner_up - gt_val, gt_val, runner_up)


def select_gt_mother_examples_for_family(
    candidates: pd.DataFrame,
    family: str,
    *,
    movie: str | None = None,
    labels_csv: Path | str | None = None,
    n_examples: int = 2,
    min_margin: float = 0.03,
    min_contenders: int = 2,
    require_top_rank: bool = True,
    max_deform_local_birth: float | None = DEFAULT_MAX_DEFORM_LOCAL_BIRTH,
    min_runner_up: float = 0.0,
) -> list[SelectionResult]:
    """Pick GT-mother examples with the largest in-event margin on the primary feature."""
    df = candidates.copy()
    if labels_csv is not None:
        df = merge_anchor_labels(df, labels_csv)
    if movie is not None:
        df = df.loc[df["movie"].astype(str) == str(movie)].copy()
    if df.empty or "is_manual_mother" not in df.columns:
        return []

    df["is_manual_mother"] = pd.to_numeric(df["is_manual_mother"], errors="coerce").fillna(0).astype(int)
    if not (df["is_manual_mother"] == 1).any():
        return []

    keys = KEY_FEATURES.get(family, [])
    key1 = keys[0] if keys else ""
    key2 = keys[1] if len(keys) > 1 else keys[0] if keys else ""
    primary_col, higher_is_better = _primary_feature_for_family(family)
    if family == "mother_plausibility":
        score = safe_float_series(df.get(primary_col))
        if score.isna().all():
            score = _family_score_series(df, family)
    else:
        score = safe_float_series(df.get(primary_col))

    ranked: list[tuple[float, pd.Series, float, float]] = []
    for _, group in df.groupby(["movie", "event_id"], sort=False):
        if len(group) < int(min_contenders):
            continue
        if (
            family != "candidate_deformation"
            and max_deform_local_birth is not None
            and _event_deformation_exceeds_threshold(group, threshold=max_deform_local_birth)
        ):
            continue
        gt_rows = group.loc[group["is_manual_mother"] == 1]
        if gt_rows.empty:
            continue
        gt_row = gt_rows.iloc[0]
        if not _event_has_masks(df, gt_row):
            continue
        if family == "motion" and safe_float(gt_row.get("motion_validity")) <= 0:
            continue

        margin_info = _gt_margin_for_event(
            group,
            gt_row,
            primary_col,
            higher_is_better=higher_is_better,
        )
        if margin_info is None:
            if not require_top_rank:
                gt_val = float(safe_float_series(df.loc[[gt_row.name], primary_col]).iloc[0])
                margin = 0.0
                runner_up = float("nan")
            else:
                continue
        else:
            margin, gt_val, runner_up = margin_info

        if require_top_rank and margin < float(min_margin):
            continue
        if float(min_runner_up) > 0 and not np.isfinite(runner_up):
            continue
        if float(min_runner_up) > 0 and float(runner_up) < float(min_runner_up):
            continue
        ranked.append((margin, gt_row, gt_val, runner_up))

    if not ranked and require_top_rank:
        for _, group in df.groupby(["movie", "event_id"], sort=False):
            if len(group) < int(min_contenders):
                continue
            if (
                family != "candidate_deformation"
                and max_deform_local_birth is not None
                and _event_deformation_exceeds_threshold(group, threshold=max_deform_local_birth)
            ):
                continue
            gt_rows = group.loc[group["is_manual_mother"] == 1]
            if gt_rows.empty:
                continue
            gt_row = gt_rows.iloc[0]
            if not _event_has_masks(df, gt_row):
                continue
            margin_info = _gt_margin_for_event(
                group, gt_row, primary_col, higher_is_better=higher_is_better
            )
            if margin_info is None:
                gt_val = float(safe_float(gt_row.get(primary_col)))
                margin = 0.0
                runner_up = float("nan")
            else:
                margin, gt_val, runner_up = margin_info
            ranked.append((margin, gt_row, gt_val, runner_up))

    ranked.sort(key=lambda x: x[0], reverse=True)
    seen_events: set[tuple[str, int]] = set()
    selections: list[SelectionResult] = []
    for margin, row, gt_val, runner_up in ranked:
        event_key = (str(row["movie"]), int(row["event_id"]))
        if event_key in seen_events:
            continue
        seen_events.add(event_key)
        selections.append(
            SelectionResult(
                family=family,
                movie=str(row["movie"]),
                event_id=event_key[1],
                candidate_cell_id=int(row["candidate_cell_id"]),
                t_birth=int(row.get("t_birth", safe_float(row.get("t_birth"), 0))),
                selection_mode="gt_mother_clear_margin",
                key_feature_1=primary_col,
                key_feature_2=key2,
                key_value_1=float(gt_val),
                key_value_2=safe_float(row.get(key2)),
                notes=(
                    f"GT mother top-ranks {primary_col} "
                    f"with margin {margin:.4f} over runner-up ({runner_up:.4f})."
                ),
                example_index=len(selections) + 1,
                feature_margin=float(margin),
                runner_up_value=float(runner_up),
            )
        )
        if len(selections) >= int(n_examples):
            break
    return selections


def pinned_gt_mother_examples_for_family(family: str) -> list[dict[str, object]]:
    return [dict(pin) for pin in PINNED_GT_MOTHER_EXAMPLES if str(pin["family"]) == str(family)]


def selection_from_pinned_example(
    candidates: pd.DataFrame,
    family: str,
    pin: Mapping[str, object],
) -> SelectionResult | None:
    movie = str(pin["movie"])
    event_id = int(pin["event_id"])
    candidate_cell_id = int(pin["candidate_cell_id"])
    example_index = int(pin.get("example_index", 1))
    row = candidates.loc[
        (candidates["movie"].astype(str) == movie)
        & (candidates["event_id"].astype(int) == event_id)
        & (candidates["candidate_cell_id"].astype(int) == candidate_cell_id)
    ]
    if row.empty:
        return None
    row = row.iloc[0]
    primary_col, _ = _primary_feature_for_family(family)
    keys = KEY_FEATURES.get(family, [])
    key2 = keys[1] if len(keys) > 1 else keys[0] if keys else primary_col
    group = candidates.loc[
        (candidates["movie"].astype(str) == movie) & (candidates["event_id"].astype(int) == event_id)
    ]
    margin_info = _gt_margin_for_event(group, row, primary_col, higher_is_better=True)
    if margin_info is None:
        gt_val = float(safe_float(row.get(primary_col)))
        margin = 0.0
        runner_up = float("nan")
    else:
        margin, gt_val, runner_up = margin_info
    return SelectionResult(
        family=family,
        movie=movie,
        event_id=event_id,
        candidate_cell_id=candidate_cell_id,
        t_birth=int(row.get("t_birth", safe_float(row.get("t_birth"), 0))),
        selection_mode="pinned_gt_mother",
        key_feature_1=primary_col,
        key_feature_2=key2,
        key_value_1=float(gt_val),
        key_value_2=safe_float(row.get(key2)),
        notes=f"Pinned thesis example for {family}.",
        example_index=example_index,
        feature_margin=float(margin),
        runner_up_value=float(runner_up),
    )


def merge_pinned_and_auto_gt_selections(
    family: str,
    candidates: pd.DataFrame,
    *,
    n_examples: int,
    auto_selections: list[SelectionResult],
    min_margin: float,
    min_contenders: int,
    require_top_rank: bool,
    max_deform_local_birth: float | None,
    min_runner_up: float = 0.0,
) -> list[SelectionResult]:
    """Return pinned panels plus auto-picked examples, de-duplicated by (movie, event)."""
    pinned_specs = pinned_gt_mother_examples_for_family(family)
    pinned_by_index: dict[int, SelectionResult] = {}
    pinned_keys: set[tuple[str, int, int]] = set()
    for pin in pinned_specs:
        sel = selection_from_pinned_example(candidates, family, pin)
        if sel is None:
            continue
        pinned_by_index[int(sel.example_index)] = sel
        pinned_keys.add((sel.movie, sel.event_id, sel.candidate_cell_id))

    auto_filtered = [
        sel
        for sel in auto_selections
        if (sel.movie, sel.event_id, sel.candidate_cell_id) not in pinned_keys
    ]

    merged: list[SelectionResult] = []
    for idx in range(1, int(n_examples) + 1):
        if idx in pinned_by_index:
            merged.append(pinned_by_index[idx])
            continue
        if auto_filtered:
            next_sel = auto_filtered.pop(0)
            next_sel.example_index = idx
            merged.append(next_sel)

    if len(merged) < int(n_examples):
        extra = select_gt_mother_examples_for_family(
            candidates,
            family,
            n_examples=int(n_examples) * 3,
            min_margin=float(min_margin),
            min_contenders=int(min_contenders),
            require_top_rank=require_top_rank,
            max_deform_local_birth=max_deform_local_birth,
            min_runner_up=float(min_runner_up),
        )
        used = {(s.movie, s.event_id, s.candidate_cell_id) for s in merged}
        for sel in extra:
            key = (sel.movie, sel.event_id, sel.candidate_cell_id)
            if key in used:
                continue
            used.add(key)
            sel.example_index = len(merged) + 1
            merged.append(sel)
            if len(merged) >= int(n_examples):
                break
    return merged[: int(n_examples)]


def auto_select_gt_mother_for_family(
    candidates: pd.DataFrame,
    family: str,
    *,
    movie: str | None = None,
    labels_csv: Path | str | None = None,
    require_top_rank: bool = True,
) -> SelectionResult | None:
    """Pick a single GT-mother row (see ``select_gt_mother_examples_for_family``)."""
    picks = select_gt_mother_examples_for_family(
        candidates,
        family,
        movie=movie,
        labels_csv=labels_csv,
        n_examples=1,
        min_margin=0.0,
        require_top_rank=require_top_rank,
    )
    return picks[0] if picks else None


def auto_select_for_family(
    candidates: pd.DataFrame,
    family: str,
    *,
    movie: str | None = None,
) -> SelectionResult | None:
    df = candidates.copy()
    if movie is not None:
        df = df.loc[df["movie"].astype(str) == str(movie)].copy()
    if df.empty:
        return None

    keys = KEY_FEATURES.get(family, [])
    key1 = keys[0] if keys else ""
    key2 = keys[1] if len(keys) > 1 else keys[0] if keys else ""

    work = _prefer_manual(df)
    work = work.loc[work.apply(lambda r: _event_has_masks(df, r), axis=1)].copy()
    if work.empty:
        work = df.copy()

    if family == "contact_geometry":
        row = _top_row(work, _family_score_series(work, family))
    elif family == "motion":
        row = _top_row(work, _family_score_series(work, family))
    elif family == "mother_plausibility":
        row = _select_mother_plausibility(work)
    elif family == "image_neck":
        row = _top_row(work, _family_score_series(work, family))
    elif family == "candidate_deformation":
        row = _top_row(work, _family_score_series(work, family))
    elif family == "derivative_coupling":
        row = _top_row(work, _family_score_series(work, family))
    else:
        return None

    if row is None:
        return None

    t_birth = int(row.get("t_birth", safe_float(row.get("t_birth"), 0)))
    return SelectionResult(
        family=family,
        movie=str(row["movie"]),
        event_id=int(row["event_id"]),
        candidate_cell_id=int(row["candidate_cell_id"]),
        t_birth=t_birth,
        selection_mode="auto",
        key_feature_1=key1,
        key_feature_2=key2,
        key_value_1=safe_float(row.get(key1)),
        key_value_2=safe_float(row.get(key2)),
        notes=f"Auto-selected representative for {family}.",
    )


def safe_float_series(series: pd.Series | None) -> pd.Series:
    if series is None:
        return pd.Series(dtype=float)
    return pd.to_numeric(series, errors="coerce").fillna(0.0)


def _top_row(df: pd.DataFrame, score: pd.Series) -> pd.Series | None:
    work = df.copy()
    work["_score"] = score
    work = work.loc[np.isfinite(work["_score"]) & (work["_score"] > 0)].sort_values("_score", ascending=False)
    if work.empty:
        work = df.copy()
        work["_score"] = score
        work = work.sort_values("_score", ascending=False)
    if work.empty:
        return None
    return work.iloc[0]


def _select_mother_plausibility(df: pd.DataFrame) -> pd.Series | None:
    if df.empty:
        return None
    grouped = []
    for (movie, event_id), g in df.groupby(["movie", "event_id"], sort=False):
        if len(g) < 2:
            continue
        age = safe_float_series(g.get("mother_age_norm"))
        area = safe_float_series(g.get("candidate_area_plausibility"))
        if area.isna().all():
            area = safe_float_series(g.get("candidate_area_birth_norm"))
        spread = float(age.max() - age.min()) + float(area.max() - area.min())
        manual = g.loc[pd.to_numeric(g.get("is_manual_mother"), errors="coerce").fillna(0).astype(int) == 1]
        pick = manual.iloc[0] if not manual.empty else g.sort_values("candidate_area_plausibility", ascending=False).iloc[0]
        grouped.append((spread, pick))
    if not grouped:
        return _top_row(df, safe_float_series(df.get("candidate_area_plausibility")))
    grouped.sort(key=lambda x: x[0], reverse=True)
    return grouped[0][1]


def _mask_fill_rgba(mask_crop: np.ndarray, hex_color: str, alpha: float) -> np.ndarray:
    rgba = np.zeros((*mask_crop.shape, 4), dtype=float)
    if not np.any(mask_crop):
        return rgba
    rgba[mask_crop] = (*mcolors.to_rgb(hex_color), float(alpha))
    return rgba


def _manual_mother_cell_id(cand_df: pd.DataFrame) -> int | None:
    if "manual_mother_cell_id" not in cand_df.columns:
        return None
    manual_vals = cand_df["manual_mother_cell_id"].dropna().unique()
    if len(manual_vals):
        return int(manual_vals[0])
    return None


def _shortlist_candidate_rows(ctx: MovieContext) -> pd.DataFrame:
    cand_df = ctx.event_candidates.copy()
    if cand_df.empty:
        cand_df = pd.DataFrame([ctx.candidate_row])
    if "candidate_generation_rank" in cand_df.columns:
        cand_df = cand_df.sort_values("candidate_generation_rank", ascending=True, na_position="last")
    return cand_df.head(8)


def draw_shortlist_candidate_masks(
    ax: plt.Axes,
    ctx: MovieContext,
    frame: int,
    ys: slice,
    xs: slice,
    *,
    focal_cell_id: int | None = None,
    fill_alpha_competitor: float = 0.30,
    fill_alpha_focal: float = 0.26,
    label_candidates: bool = True,
) -> None:
    """Draw all shortlist candidate masks with distinct GT vs competitor styling."""
    focal_cell_id = int(focal_cell_id if focal_cell_id is not None else ctx.candidate_cell_id)
    cand_df = _shortlist_candidate_rows(ctx)
    manual_id = _manual_mother_cell_id(cand_df)

    competitors: list[tuple[int, np.ndarray, bool]] = []
    focal_entry: tuple[int, np.ndarray, bool] | None = None
    for _, row in cand_df.iterrows():
        cid = int(row["candidate_cell_id"])
        cmask = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, frame, cid)
        if cmask is None or not np.any(cmask):
            continue
        is_gt = int(safe_float(row.get("is_manual_mother"), 0)) == 1 or (
            manual_id is not None and cid == manual_id
        )
        if cid == focal_cell_id:
            focal_entry = (cid, cmask, is_gt)
        else:
            competitors.append((cid, cmask, is_gt))

    for cid, cmask, is_gt in competitors:
        cm = cmask[ys, xs]
        color = COLOR_COMPETITOR
        ax.imshow(_mask_fill_rgba(cm, color, fill_alpha_competitor))
        ax.contour(np.where(cm, 1.0, 0.0), levels=[0.5], colors=[color], linewidths=1.2, alpha=0.95)
        if label_candidates:
            cent = iv2.mask_centroid(cmask)
            if cent is not None:
                x, y = local_coords(cent, ys, xs)
                ax.text(
                    x,
                    y,
                    str(cid),
                    color="white",
                    fontsize=8,
                    ha="center",
                    va="center",
                    bbox=dict(facecolor=color, alpha=0.85, pad=1.5, edgecolor="none"),
                )

    if focal_entry is not None:
        cid, cmask, is_gt = focal_entry
        cm = cmask[ys, xs]
        ax.imshow(_mask_fill_rgba(cm, COLOR_FOCAL, fill_alpha_focal))
        ax.contour(np.where(cm, 1.0, 0.0), levels=[0.5], colors=[COLOR_FOCAL], linewidths=2.0)
        if label_candidates:
            cent = iv2.mask_centroid(cmask)
            if cent is not None:
                x, y = local_coords(cent, ys, xs)
                label = f"{cid}*" if is_gt else str(cid)
                ax.text(
                    x,
                    y,
                    label,
                    color="white",
                    fontsize=9,
                    ha="center",
                    va="center",
                    bbox=dict(facecolor=COLOR_FOCAL, alpha=0.9, pad=2.0, edgecolor="white", linewidth=0.6),
                )


def draw_bud_mask(
    ax: plt.Axes,
    bud_mask: np.ndarray | None,
    ys: slice,
    xs: slice,
    *,
    fill_alpha: float = 0.26,
    label: str = "bud",
) -> None:
    if bud_mask is None or not np.any(bud_mask):
        return
    bm = bud_mask[ys, xs]
    ax.imshow(_mask_fill_rgba(bm, COLOR_BUD, fill_alpha))
    ax.contour(np.where(bm, 1.0, 0.0), levels=[0.5], colors=[COLOR_BUD], linewidths=1.8)
    if label:
        cent = iv2.mask_centroid(bud_mask)
        if cent is not None:
            x, y = local_coords(cent, ys, xs)
            ax.text(
                x,
                y,
                label,
                color="white",
                fontsize=7,
                ha="center",
                va="center",
                bbox=dict(facecolor=COLOR_BUD, alpha=0.85, pad=1.2, edgecolor="none"),
            )


def add_mask_color_legend(ax: plt.Axes) -> None:
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=COLOR_FOCAL, alpha=0.55, edgecolor=COLOR_FOCAL, label="GT mother"),
        Patch(facecolor=COLOR_COMPETITOR, alpha=0.55, edgecolor=COLOR_COMPETITOR, label="Other candidate"),
        Patch(facecolor=COLOR_BUD, alpha=0.55, edgecolor=COLOR_BUD, label="Bud"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=7, framealpha=0.85)


def draw_base_overlay(
    ax: plt.Axes,
    background: np.ndarray,
    ys: slice,
    xs: slice,
    *,
    bud_mask: np.ndarray | None,
    focal_mask: np.ndarray | None,
    other_masks: Sequence[np.ndarray | None] | None = None,
    title: str = "",
    dim_factor: float = 1.0,
    fill_masks: bool = False,
    show_mask_contours: bool = True,
    ctx: MovieContext | None = None,
    frame: int | None = None,
    show_shortlist_legend: bool = False,
) -> None:
    base = normalize_crop(background, ys, xs) * float(dim_factor)
    ax.imshow(base, cmap="gray", vmin=0.0, vmax=1.0)
    if ctx is not None and frame is not None:
        draw_shortlist_candidate_masks(ax, ctx, int(frame), ys, xs)
    else:
        for mask in other_masks or []:
            if mask is None:
                continue
            om = mask[ys, xs]
            if not np.any(om):
                continue
            if fill_masks:
                ax.imshow(_mask_fill_rgba(om, COLOR_COMPETITOR, 0.30))
            if show_mask_contours:
                ax.contour(np.where(om, 1.0, 0.0), levels=[0.5], colors=[COLOR_COMPETITOR], linewidths=1.2, alpha=0.95)
        if focal_mask is not None:
            fm = focal_mask[ys, xs]
            if np.any(fm):
                if fill_masks:
                    ax.imshow(_mask_fill_rgba(fm, COLOR_FOCAL, 0.26))
                if show_mask_contours:
                    ax.contour(np.where(fm, 1.0, 0.0), levels=[0.5], colors=[COLOR_FOCAL], linewidths=1.8)
    if bud_mask is not None:
        draw_bud_mask(ax, bud_mask, ys, xs, fill_alpha=0.26 if fill_masks else 0.0, label="")
        if show_mask_contours and not fill_masks:
            bm = bud_mask[ys, xs]
            if np.any(bm):
                ax.contour(np.where(bm, 1.0, 0.0), levels=[0.5], colors=[COLOR_BUD], linewidths=1.8)
    if title:
        ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    if show_shortlist_legend:
        add_mask_color_legend(ax)


def annotate_ids(ax: plt.Axes, ctx: MovieContext) -> None:
    gt_tag = ""
    if int(safe_float(ctx.candidate_row.get("is_manual_mother"), 0)) == 1:
        gt_tag = " | GT mother"
    ax.text(
        0.02,
        0.02,
        f"event {ctx.event_id} | cand {ctx.candidate_cell_id}{gt_tag}",
        transform=ax.transAxes,
        fontsize=8,
        color="white",
        bbox=dict(facecolor="black", alpha=0.45, pad=2),
        va="bottom",
    )


def _corridor_segment(
    boundary_yx: np.ndarray,
    normal_yx: np.ndarray,
    interp_cfg: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    normal = iv2.unit_vector(normal_yx)
    inner_px = float(interp_cfg.get("neck_corridor_inner_px", 5.0))
    outer_px = float(interp_cfg.get("neck_corridor_outer_px", 8.0))
    start = boundary_yx - inner_px * normal
    end = boundary_yx + outer_px * normal
    return start, end


def _corridor_tube_mask(
    shape_hw: tuple[int, int],
    start_yx: np.ndarray,
    end_yx: np.ndarray,
    half_width_px: int,
) -> np.ndarray:
    """Boolean mask for the sampled neck-corridor tube (matches feature extraction)."""
    h, w = shape_hw
    vec = np.asarray(end_yx, dtype=float) - np.asarray(start_yx, dtype=float)
    dist = float(np.linalg.norm(vec))
    if dist <= iv2.EPS:
        return np.zeros((h, w), dtype=bool)
    direction = vec / dist
    perp = np.array([-direction[1], direction[0]], dtype=float)
    mask = np.zeros((h, w), dtype=bool)
    n_steps = max(2, int(math.ceil(dist * 1.5)))
    for frac in np.linspace(0.0, 1.0, n_steps):
        base = start_yx + frac * vec
        for off in range(-int(half_width_px), int(half_width_px) + 1):
            p = base + float(off) * perp
            y = int(round(float(p[0])))
            x = int(round(float(p[1])))
            if 0 <= y < h and 0 <= x < w:
                mask[y, x] = True
    return mask


def _example_slug(selection: SelectionResult) -> str:
    return (
        f"ex{selection.example_index:02d}_event{selection.event_id:03d}"
        f"_cand{selection.candidate_cell_id}"
    )


def _render_candidate_comparison_bars(
    ax: plt.Axes,
    ctx: MovieContext,
    *,
    feature_cols: Sequence[str],
    labels: Sequence[str] | None = None,
    colors: Sequence[str] | None = None,
    title: str,
) -> None:
    cand_df = ctx.event_candidates.copy()
    if cand_df.empty:
        cand_df = pd.DataFrame([ctx.candidate_row])
    cand_df = cand_df.sort_values("candidate_generation_rank", ascending=True, na_position="last").head(6)
    n_feat = len(feature_cols)
    labels = list(labels or feature_cols)
    colors = list(colors or [COLOR_FOCAL, COLOR_CORRIDOR, COLOR_MOTION][:n_feat])
    x = np.arange(len(cand_df))
    width = 0.8 / max(1, n_feat)
    manual_id = None
    if "manual_mother_cell_id" in cand_df.columns:
        manual_vals = cand_df["manual_mother_cell_id"].dropna().unique()
        if len(manual_vals):
            manual_id = int(manual_vals[0])
    for j, col in enumerate(feature_cols):
        vals = [safe_float(r.get(col)) for _, r in cand_df.iterrows()]
        offset = (j - (n_feat - 1) / 2.0) * width
        ax.bar(x + offset, vals, width, label=labels[j], color=colors[j % len(colors)], alpha=0.85)
    for i, (_, row) in enumerate(cand_df.iterrows()):
        cid = int(row["candidate_cell_id"])
        is_manual = int(safe_float(row.get("is_manual_mother"), 0)) == 1 or (
            manual_id is not None and cid == manual_id
        )
        if is_manual or cid == ctx.candidate_cell_id:
            ax.axvline(i, color=COLOR_BUD, ls="--", lw=1.2, alpha=0.85)
    ax.set_xticks(x, [str(int(r["candidate_cell_id"])) for _, r in cand_df.iterrows()])
    ax.set_xlabel("candidate cell id")
    ax.set_ylabel("feature value")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="best", fontsize=7)
    ax.grid(True, alpha=0.25)


def _bud_site_angle(ctx: MovieContext) -> float | None:
    bmask = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, ctx.t_birth)
    cmask = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, ctx.t_birth, ctx.candidate_cell_id)
    if bmask is None or cmask is None:
        return None
    bcent = iv2.mask_centroid(bmask)
    if bcent is None:
        return None
    _, normal = iv2.local_boundary_normal_toward_bud(cmask, bcent)
    if float(np.linalg.norm(normal)) <= iv2.EPS:
        return None
    return float(math.atan2(float(normal[0]), float(normal[1])))


def _other_candidate_masks(ctx: MovieContext, frame: int) -> list[np.ndarray | None]:
    masks: list[np.ndarray | None] = []
    if ctx.event_candidates.empty:
        return masks
    for _, row in ctx.event_candidates.iterrows():
        cid = int(row["candidate_cell_id"])
        if cid == ctx.candidate_cell_id:
            continue
        masks.append(iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, frame, cid))
    return masks


def render_contact_geometry_triptych(ctx: MovieContext, out_path: Path) -> None:
    last_frame = None
    if ctx.data.image is not None:
        last_frame = int(ctx.data.image.shape[0]) - 1
    pre, birth, early = plan_temporal_frames(ctx.t_birth, last_frame=last_frame)
    frames = [pre, birth, early]
    titles = ["pre-birth", "birth", "early post-birth"]

    fig = plt.figure(figsize=(12.5, 6.2), facecolor="white", constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[3.0, 1.35], hspace=0.22, wspace=0.10)
    ys, xs = ctx.crop_ys, ctx.crop_xs
    for i, (frame, title) in enumerate(zip(frames, titles)):
        ax = fig.add_subplot(gs[0, i])
        bg = background_frame(ctx, frame)
        bmask = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, frame)
        cmask = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, frame, ctx.candidate_cell_id)
        draw_base_overlay(
            ax,
            bg,
            ys,
            xs,
            bud_mask=bmask,
            focal_mask=None,
            title=f"{title} (f={frame})",
            fill_masks=True,
            ctx=ctx,
            frame=frame,
            show_shortlist_legend=(i == 0),
        )
        if cmask is not None:
            band = iv2.boundary_band(
                cmask,
                inner_iters=int(ctx.interp_cfg.get("boundary_band_inner_iters", 1)),
                outer_iters=int(ctx.interp_cfg.get("boundary_band_outer_iters", 3)),
            )
            ax.imshow(np.where(band[ys, xs], 1.0, np.nan), cmap="Greens", alpha=0.20, vmin=0, vmax=1)
            if bmask is not None:
                overlap = band & bmask
                if np.any(overlap):
                    ax.imshow(np.where(overlap[ys, xs], 1.0, np.nan), cmap="YlGn", alpha=0.28, vmin=0, vmax=1)
        if frame == birth and bmask is not None and cmask is not None:
            bcent = iv2.mask_centroid(bmask)
            nearest = iv2.nearest_boundary_point(bcent, cmask) if bcent is not None else None
            if bcent is not None and nearest is not None:
                x0, y0 = local_coords(bcent, ys, xs)
                x1, y1 = local_coords(nearest, ys, xs)
                ax.plot([x0, x1], [y0, y1], color=COLOR_CORRIDOR, lw=1.5)
        annotate_ids(ax, ctx)

    ax_bar = fig.add_subplot(gs[1, :])
    _render_candidate_comparison_bars(
        ax_bar,
        ctx,
        feature_cols=["birth_band_overlap", "contact_support"],
        labels=["birth band overlap", "contact support"],
        title="Contact geometry across shortlist",
    )

    row = ctx.candidate_row
    fig.suptitle(
        (
            f"Contact geometry | {ctx.movie} | birth_band_overlap={fmt_feature(row.get('birth_band_overlap'))} "
            f"| contact_support={fmt_feature(row.get('contact_support'))}"
        ),
        fontsize=11,
        y=1.02,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _draw_motion_on_axis(ax: plt.Axes, ctx: MovieContext, frame: int, *, show_track: bool) -> None:
    ys, xs = ctx.crop_ys, ctx.crop_xs
    bg = background_frame(ctx, frame)
    bmask = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, frame)
    cmask = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, frame, ctx.candidate_cell_id)
    draw_base_overlay(
        ax,
        bg,
        ys,
        xs,
        bud_mask=bmask,
        focal_mask=None,
        title=f"frame {frame}",
        fill_masks=True,
        ctx=ctx,
        frame=frame,
    )

    motion_future = int(ctx.interp_cfg.get("motion_future_frames", 3))
    motion_frames = list(range(ctx.t_birth, ctx.t_birth + motion_future + 1))
    bcentroids = iv2.centroid_series_for_masks(
        [iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, f) for f in motion_frames]
    )
    ccentroids = iv2.centroid_series_for_masks(
        [
            iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, f, ctx.candidate_cell_id)
            for f in motion_frames
        ]
    )
    if show_track:
        pts = [c for c in bcentroids if c is not None]
        if len(pts) >= 2:
            xs_pts = [local_coords(p, ys, xs)[0] for p in pts]
            ys_pts = [local_coords(p, ys, xs)[1] for p in pts]
            ax.plot(xs_pts, ys_pts, color=COLOR_MOTION, lw=1.8, marker="o", markersize=3)

    b_birth = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, ctx.t_birth)
    c_birth = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, ctx.t_birth, ctx.candidate_cell_id)
    if b_birth is None or c_birth is None:
        return
    vb, vb_ok = iv2.motion_vector_from_centroids(bcentroids)
    vc, vc_ok = iv2.motion_vector_from_centroids(ccentroids)
    if not (vb_ok and vc_ok):
        return
    b0 = iv2.mask_centroid(b_birth)
    if b0 is None:
        return
    vr = vb - vc
    _, normal = iv2.local_boundary_normal_toward_bud(c_birth, b0)
    bx, by = local_coords(b0, ys, xs)
    ax.arrow(bx, by, float(vr[1]), float(vr[0]), color=COLOR_MOTION, width=0.3, length_includes_head=True, zorder=6)
    if float(np.linalg.norm(normal)) > iv2.EPS:
        proj = float(np.dot(vr, normal)) * normal
        ax.arrow(bx, by, float(proj[1]), float(proj[0]), color=COLOR_MOTION, width=0.35, alpha=0.85, length_includes_head=True)
    annotate_ids(ax, ctx)


def render_motion_visuals(
    ctx: MovieContext,
    gif_path: Path,
    triptych_path: Path,
    *,
    pad_before: int = 3,
    pad_after: int = 5,
    fps: int = 4,
) -> None:
    last_frame = None
    if ctx.data.image is not None:
        last_frame = int(ctx.data.image.shape[0]) - 1
    pre, birth, early = plan_temporal_frames(ctx.t_birth, last_frame=last_frame)
    triptych_frames = [pre, birth, early]
    triptych_titles = ["pre-birth", "birth", "early post-birth"]

    fig = plt.figure(figsize=(12.5, 6.2), facecolor="white", constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[3.0, 1.35], hspace=0.22, wspace=0.10)
    for i, (frame, title) in enumerate(zip(triptych_frames, triptych_titles)):
        ax = fig.add_subplot(gs[0, i])
        _draw_motion_on_axis(ax, ctx, frame, show_track=frame >= birth)
        ax.set_title(f"{title} (f={frame})", fontsize=11)
        if i == 0:
            add_mask_color_legend(ax)

    ax_bar = fig.add_subplot(gs[1, :])
    _render_candidate_comparison_bars(
        ax_bar,
        ctx,
        feature_cols=["relative_outward_motion_support", "motion_validity"],
        labels=["outward motion support", "motion validity"],
        title="Motion features across shortlist",
    )

    row = ctx.candidate_row
    fig.suptitle(
        (
            f"Motion | {ctx.movie} | outward_support={fmt_feature(row.get('relative_outward_motion_support'))} "
            f"| motion_validity={fmt_feature(row.get('motion_validity'))}"
        ),
        fontsize=11,
        y=1.02,
    )
    triptych_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(triptych_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    frame_start = max(0, ctx.t_birth - pad_before)
    frame_end = ctx.t_birth + pad_after
    if last_frame is not None:
        frame_end = min(last_frame, frame_end)
    gif_frames: list[np.ndarray] = []
    ys, xs = ctx.crop_ys, ctx.crop_xs
    for frame in range(frame_start, frame_end + 1):
        fig, ax = plt.subplots(figsize=(5.0, 5.0), facecolor="white")
        _draw_motion_on_axis(ax, ctx, frame, show_track=True)
        ax.set_title(f"Motion | frame {frame}", fontsize=10)
        fig.tight_layout()
        gif_frames.append(figure_to_rgb(fig))
        plt.close(fig)
    write_gif(gif_frames, gif_path, fps=fps)


def render_mother_plausibility_composite(ctx: MovieContext, out_path: Path) -> None:
    frame = ctx.t_birth
    ys, xs = ctx.crop_ys, ctx.crop_xs
    bg = background_frame(ctx, frame)
    bmask = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, frame)

    cand_df = ctx.event_candidates.copy()
    if cand_df.empty:
        cand_df = pd.DataFrame([ctx.candidate_row])

    fig = plt.figure(figsize=(11.5, 4.8), facecolor="white")
    ax_img = fig.add_subplot(1, 2, 1)
    draw_base_overlay(
        ax_img,
        bg,
        ys,
        xs,
        bud_mask=bmask,
        focal_mask=None,
        title=f"birth frame {frame}",
        fill_masks=True,
        ctx=ctx,
        frame=frame,
        show_shortlist_legend=True,
    )
    annotate_ids(ax_img, ctx)

    ax_bar = fig.add_subplot(1, 2, 2)
    plot_df = _shortlist_candidate_rows(ctx).head(6).copy()
    labels = [str(int(r["candidate_cell_id"])) for _, r in plot_df.iterrows()]
    x = np.arange(len(labels))
    width = 0.35
    age = [safe_float(r.get("mother_age_norm")) for _, r in plot_df.iterrows()]
    area = [safe_float(r.get("candidate_area_birth_norm", r.get("candidate_area_plausibility"))) for _, r in plot_df.iterrows()]
    ax_bar.bar(x - width / 2, age, width, label="mother_age_norm", color=COLOR_FOCAL, alpha=0.85)
    ax_bar.bar(x + width / 2, area, width, label="candidate_area_birth_norm", color=COLOR_CORRIDOR, alpha=0.85)
    manual_id = _manual_mother_cell_id(plot_df)
    for i, (_, row) in enumerate(plot_df.iterrows()):
        cid = int(row["candidate_cell_id"])
        is_manual = int(safe_float(row.get("is_manual_mother"), 0)) == 1 or (
            manual_id is not None and cid == manual_id
        )
        if is_manual:
            ax_bar.axvline(i, color=COLOR_BUD, ls="--", lw=1.2, alpha=0.8)
    ax_bar.set_xticks(x, labels)
    ax_bar.set_xlabel("candidate cell id")
    ax_bar.set_title("Mother plausibility comparison", fontsize=11)
    ax_bar.legend(loc="best", fontsize=8)
    ax_bar.grid(True, alpha=0.25)

    row = ctx.candidate_row
    fig.suptitle(
        (
            f"Mother plausibility | {ctx.movie} | mother_age_norm={fmt_feature(row.get('mother_age_norm'))} "
            f"| candidate_area_birth_norm={fmt_feature(row.get('candidate_area_birth_norm'))}"
        ),
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_image_neck_overlay(ctx: MovieContext, out_path: Path) -> None:
    frame = ctx.t_birth
    ys, xs = ctx.crop_ys, ctx.crop_xs
    bg = background_frame(ctx, frame)
    bmask = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, frame)
    cmask = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, frame, ctx.candidate_cell_id)

    fig = plt.figure(figsize=(13.5, 4.8), facecolor="white", constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.0], wspace=0.18)
    ax_img = fig.add_subplot(gs[0, 0])
    ax_edge = fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[0, 2])

    draw_base_overlay(
        ax_img,
        bg,
        ys,
        xs,
        bud_mask=bmask,
        focal_mask=None,
        title=f"corridor on brightfield (f={frame})",
        fill_masks=True,
        ctx=ctx,
        frame=frame,
        show_shortlist_legend=True,
    )

    neck_feats: dict[str, float] = {}
    if cmask is not None and ctx.data.image is not None:
        idx = frame_to_index(frame, int(ctx.data.image.shape[0]))
        image_frame = np.asarray(ctx.data.image[idx], dtype=float) if idx is not None else None
        bcent = iv2.mask_centroid(bmask) if bmask is not None else None
        if bcent is None:
            birth_b = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, ctx.t_birth)
            bcent = iv2.mask_centroid(birth_b) if birth_b is not None else None
        if bcent is not None and image_frame is not None:
            boundary, normal = iv2.local_boundary_normal_toward_bud(cmask, bcent)
            if boundary is not None and float(np.linalg.norm(normal)) > iv2.EPS:
                start, end = _corridor_segment(boundary, normal, ctx.interp_cfg)
                half_w = int(ctx.interp_cfg.get("neck_corridor_half_width_px", 2))
                tube_full = _corridor_tube_mask(ctx.data.image_shape_hw, start, end, half_w)
                tube = tube_full[ys, xs]
                ax_img.imshow(np.where(tube, 1.0, np.nan), cmap="YlOrBr", alpha=0.42, vmin=0, vmax=1)
                bx, by = local_coords(boundary, ys, xs)
                ax_img.scatter([bx], [by], c=COLOR_CORRIDOR, s=36, zorder=7, edgecolors="white", linewidths=0.6)
                nx, ny = float(normal[1]), float(normal[0])
                ax_img.arrow(bx, by, 14.0 * nx, 14.0 * ny, color=COLOR_CORRIDOR, width=0.35, zorder=7)
                cc = iv2.mask_centroid(cmask)
                if cc is not None:
                    cx, cy = local_coords(cc, ys, xs)
                    ax_img.plot([cx, bx], [cy, by], color=COLOR_FOCAL, lw=1.0, alpha=0.7)

                blockers = iv2.union_other_cell_masks(
                    ctx.data,
                    ctx.cell_by_key,
                    frame,
                    exclude_cell_ids=[ctx.candidate_cell_id],
                )
                if bmask is not None:
                    blockers = blockers & ~bmask
                nf = iv2.corridor_neck_features_for_frame(
                    image_frame,
                    cmask,
                    bcent,
                    blockers,
                    ctx.interp_cfg,
                )
                neck_feats = {k: float(v) for k, v in nf.items()}

                edge_crop = normalize_crop(image_frame, ys, xs)
                ax_edge.imshow(edge_crop, cmap="gray", vmin=0.0, vmax=1.0)
                if np.any(tube):
                    ax_edge.imshow(np.where(tube, 1.0, np.nan), cmap="YlOrBr", alpha=0.40, vmin=0, vmax=1)
                ease = neck_feats.get("ease", safe_float(ctx.candidate_row.get("neck_corridor_ease_mean")))
                cost = neck_feats.get("cost", safe_float(ctx.candidate_row.get("neck_corridor_cost_mean")))
                ax_edge.set_title(
                    f"edge image + corridor | ease={fmt_feature(ease)} cost={fmt_feature(cost)}",
                    fontsize=9,
                )
                ax_edge.set_xticks([])
                ax_edge.set_yticks([])

    annotate_ids(ax_img, ctx)
    _render_candidate_comparison_bars(
        ax_bar,
        ctx,
        feature_cols=["neck_corridor_ease_max", "neck_corridor_ease_mean"],
        labels=["corridor ease max", "corridor ease mean"],
        title="Neck features across shortlist",
    )

    row = ctx.candidate_row
    fig.suptitle(
        (
            f"Image neck | {ctx.movie} | GT ease_max={fmt_feature(row.get('neck_corridor_ease_max'))} "
            f"| ease_mean={fmt_feature(row.get('neck_corridor_ease_mean'))} "
            f"| birth ease={fmt_feature(neck_feats.get('ease'))}"
        ),
        fontsize=10.5,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_candidate_deformation_triptych(ctx: MovieContext, out_path: Path) -> None:
    last_frame = None
    if ctx.data.image is not None:
        last_frame = int(ctx.data.image.shape[0]) - 1
    pre, birth, early = plan_temporal_frames(
        ctx.t_birth,
        pre_offset=int(ctx.interp_cfg.get("deformation_pre_frames", 4)),
        early_offset=int(ctx.interp_cfg.get("deformation_post_frames", 4)),
        last_frame=last_frame,
    )
    bud_site_angle = _bud_site_angle(ctx)
    sector_half = float(ctx.interp_cfg.get("deformation_sector_half_angle_deg", 45.0))

    fig = plt.figure(figsize=(12.5, 7.2), facecolor="white", constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[3.0, 1.35, 1.35], hspace=0.24, wspace=0.12)
    ys, xs = ctx.crop_ys, ctx.crop_xs
    for i, (frame, title) in enumerate(zip([pre, birth, early], ["pre-birth", "birth", "early post-birth"])):
        ax = fig.add_subplot(gs[0, i])
        bg = background_frame(ctx, frame)
        bmask = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, frame)
        cmask = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, frame, ctx.candidate_cell_id)
        draw_base_overlay(
            ax,
            bg,
            ys,
            xs,
            bud_mask=bmask,
            focal_mask=None,
            title=f"{title} (f={frame})",
            fill_masks=True,
            ctx=ctx,
            frame=frame,
            show_shortlist_legend=False,
        )
        if cmask is not None and bud_site_angle is not None:
            cent = iv2.mask_centroid(cmask)
            if cent is not None:
                wedge = Wedge(
                    (local_coords(cent, ys, xs)[0], local_coords(cent, ys, xs)[1]),
                    28.0,
                    math.degrees(bud_site_angle) - sector_half,
                    math.degrees(bud_site_angle) + sector_half,
                    facecolor=COLOR_DEFORM,
                    alpha=0.15,
                    edgecolor=COLOR_DEFORM,
                    lw=1.2,
                )
                ax.add_patch(wedge)
        if bmask is not None:
            bcent = iv2.mask_centroid(bmask)
            if bcent is not None:
                ax.scatter([local_coords(bcent, ys, xs)[0]], [local_coords(bcent, ys, xs)[1]], c=COLOR_BUD, s=20)
        annotate_ids(ax, ctx)

    ax_bar = fig.add_subplot(gs[1, :])
    _render_candidate_comparison_bars(
        ax_bar,
        ctx,
        feature_cols=["deform_local_birth", "deform_local_pre_mean"],
        labels=["deform at birth", "deform pre mean"],
        title="Candidate deformation across shortlist",
    )

    ax_trace = fig.add_subplot(gs[2, :])
    frames: list[int] = []
    deform_vals: list[float] = []
    for frame in range(pre, early + 1):
        cmask = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, frame, ctx.candidate_cell_id)
        val = float("nan")
        if cmask is not None and bud_site_angle is not None:
            radial = iv2.boundary_radial_deformation_stats(
                cmask,
                bud_site_angle_rad=bud_site_angle,
                sector_half_angle_deg=sector_half,
                min_sector_pixels=int(ctx.interp_cfg.get("deformation_min_sector_boundary_pixels", 5)),
                min_reference_pixels=int(ctx.interp_cfg.get("deformation_min_reference_boundary_pixels", 12)),
            )
            val = float(radial.get("deform_local", float("nan")))
        frames.append(frame)
        deform_vals.append(val)
    ax_trace.plot(frames, deform_vals, color=COLOR_DEFORM, marker="o", lw=1.8, label="deform_local")
    ax_trace.axvline(ctx.t_birth, color=COLOR_BUD, ls="--", lw=1.2, label="t_birth")
    ax_trace.set_xlabel("frame")
    ax_trace.set_ylabel("deform_local")
    ax_trace.set_title("Local deformation near bud site", fontsize=10)
    ax_trace.grid(True, alpha=0.25)
    ax_trace.legend(loc="best", fontsize=8)

    row = ctx.candidate_row
    fig.suptitle(
        (
            f"Candidate deformation | {ctx.movie} | deform_local_birth={fmt_feature(row.get('deform_local_birth'))} "
            f"| alignment_birth={fmt_feature(row.get('shape_major_axis_bud_alignment_birth'))}"
        ),
        fontsize=11,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _merged_deriv_cfg(interp_cfg: Mapping[str, Any]) -> dict[str, Any]:
    cfg = dict(DEFAULT_DERIV_COUPLING)
    cfg.update(interp_cfg or {})
    return cfg


def _deriv_normalize_image(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    if arr.size == 0:
        return arr
    p1, p99 = np.percentile(arr, [1, 99])
    den = max(1e-9, float(p99 - p1))
    return np.clip((arr - p1) / den, 0.0, 1.0)


def _deriv_eroded_core(mask: np.ndarray, radius_px: int) -> np.ndarray:
    if mask.sum() == 0:
        return np.zeros_like(mask, dtype=bool)
    iters = max(1, int(radius_px))
    core = ndi.binary_erosion(mask.astype(bool), iterations=iters)
    return core if core.sum() > 0 else mask.astype(bool)


def _deriv_bud_core(mask: np.ndarray | None, *, erode_px: int, disk_radius_px: int) -> np.ndarray:
    h, w = mask.shape if mask is not None else (0, 0)
    if mask is None or mask.sum() == 0:
        return np.zeros((h, w), dtype=bool)
    core = _deriv_eroded_core(mask.astype(bool), erode_px)
    if core.sum() >= 3:
        return core
    centroid = iv2.mask_centroid(mask)
    if centroid is None:
        return core
    yy, xx = np.ogrid[:h, :w]
    r2 = (yy - centroid[0]) ** 2 + (xx - centroid[1]) ** 2
    disk = r2 <= float(disk_radius_px) ** 2
    disk_mask = disk & mask.astype(bool)
    return disk_mask if disk_mask.any() else disk


def _deriv_corridor_mask(
    shape: tuple[int, int],
    start_yx: np.ndarray,
    end_yx: np.ndarray,
    half_width: int,
) -> np.ndarray:
    h, w = shape
    corridor = np.zeros((h, w), dtype=bool)
    vec = end_yx - start_yx
    dist = float(np.linalg.norm(vec))
    if dist <= iv2.EPS:
        cy, cx = int(round(start_yx[0])), int(round(start_yx[1]))
        y0, y1 = max(0, cy - half_width), min(h, cy + half_width + 1)
        x0, x1 = max(0, cx - half_width), min(w, cx + half_width + 1)
        corridor[y0:y1, x0:x1] = True
        return corridor
    direction = vec / dist
    perp = np.array([-direction[1], direction[0]], dtype=float)
    n_steps = max(2, int(math.ceil(dist)) + 1)
    for frac in np.linspace(0.0, 1.0, n_steps):
        base = start_yx + frac * vec
        for off in range(-int(half_width), int(half_width) + 1):
            p = base + float(off) * perp
            y = int(round(float(p[0])))
            x = int(round(float(p[1])))
            if 0 <= y < h and 0 <= x < w:
                corridor[y, x] = True
    return ndi.binary_dilation(corridor, iterations=1)


def _deriv_seed_point(core: np.ndarray, target_yx: np.ndarray) -> tuple[int, int] | None:
    ys, xs = np.nonzero(core)
    if ys.size == 0:
        return None
    pts = np.column_stack([ys.astype(float), xs.astype(float)])
    d2 = np.sum((pts - target_yx[None, :]) ** 2, axis=1)
    idx = int(np.argmin(d2))
    return int(ys[idx]), int(xs[idx])


def _deriv_find_path(
    cost_map: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
) -> tuple[list[tuple[int, int]], float]:
    if route_through_array is None:
        return [], float("inf")
    h, w = cost_map.shape
    if not (0 <= start[0] < h and 0 <= start[1] < w and 0 <= end[0] < h and 0 <= end[1] < w):
        return [], float("inf")
    try:
        indices, weight = route_through_array(cost_map, start, end, fully_connected=True)
    except Exception:
        return [], float("inf")
    path = [(int(y), int(x)) for y, x in indices]
    return path, float(weight) / max(1, len(path))


def _deriv_reference_band(
    shape: tuple[int, int],
    cand_yx: np.ndarray,
    bud_yx: np.ndarray,
    *,
    half_width: int,
) -> np.ndarray:
    h, w = shape
    mid = 0.5 * (cand_yx + bud_yx)
    vec = bud_yx - cand_yx
    norm = float(np.linalg.norm(vec))
    if norm <= iv2.EPS:
        return np.zeros(shape, dtype=bool)
    axis = vec / norm
    perp = np.array([-axis[1], axis[0]], dtype=float)
    band = np.zeros(shape, dtype=bool)
    for sign in (-1.0, 1.0):
        base = mid + sign * perp * float(max(half_width, 6))
        for off in range(-half_width, half_width + 1):
            p = base + off * axis
            y = int(round(float(p[0])))
            x = int(round(float(p[1])))
            if 0 <= y < h and 0 <= x < w:
                band[y, x] = True
    return ndi.binary_dilation(band, iterations=max(1, half_width // 3))


def _deriv_crop_slices(ctx: MovieContext, cfg: Mapping[str, Any], candidate_cell_id: int) -> tuple[slice, slice]:
    t_birth = ctx.t_birth
    pre_lo = t_birth - int(cfg["deriv_pre_frames"])
    early_hi = t_birth + int(cfg["deriv_post_frames"])
    h, w = ctx.data.image_shape_hw
    masks: list[np.ndarray | None] = []
    for frame in range(int(pre_lo), int(early_hi) + 1):
        masks.append(iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, frame))
        masks.append(
            iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, frame, int(candidate_cell_id))
        )
    return crop_box_many(masks, h, w, int(cfg["deriv_crop_pad_px"]))


def _deriv_birth_metrics(ctx: MovieContext, candidate_cell_id: int) -> dict[str, float]:
    """Birth-frame derivative-coupling metrics for one event-candidate pair."""
    zero = {
        "deriv_path_cost_early": 0.0,
        "deriv_gradient_barrier_early": 0.0,
        "deriv_axis_derivative_alignment_early": 0.0,
        "deriv_laplacian_neck_structure_early": 0.0,
        "deriv_contact_stability_early": 0.0,
        "deriv_valid_fraction": 0.0,
        "deriv_path_ease_early": 0.0,
    }
    if ctx.data.image is None:
        return zero

    cfg = _merged_deriv_cfg(ctx.interp_cfg)
    crop_ys, crop_xs = _deriv_crop_slices(ctx, cfg, candidate_cell_id)
    stack = np.asarray(ctx.data.image)
    idx = frame_to_index(ctx.t_birth, int(stack.shape[0]))
    if idx is None:
        return zero

    crop = np.asarray(stack[idx], dtype=np.float32)[crop_ys, crop_xs]
    norm = _deriv_normalize_image(crop)
    gy, gx = np.gradient(norm.astype(np.float32))
    grad_mag = np.sqrt(gx * gx + gy * gy)

    bud_full = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, ctx.t_birth)
    cand_full = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, ctx.t_birth, int(candidate_cell_id))
    if bud_full is None or cand_full is None or bud_full.sum() == 0 or cand_full.sum() == 0:
        return zero

    bud_crop = bud_full[crop_ys, crop_xs]
    cand_crop = cand_full[crop_ys, crop_xs]

    cand_core = _deriv_eroded_core(cand_crop.astype(bool), int(cfg["deriv_candidate_erode_px"]))
    bud_core = _deriv_bud_core(
        bud_crop.astype(bool),
        erode_px=int(cfg["deriv_bud_erode_px"]),
        disk_radius_px=int(cfg["deriv_bud_core_radius_px"]),
    )
    cand_cent = iv2.mask_centroid(cand_core)
    bud_cent = iv2.mask_centroid(bud_core)
    if cand_cent is None or bud_cent is None:
        return zero

    corridor = _deriv_corridor_mask(
        norm.shape,
        np.asarray(cand_cent, dtype=float),
        np.asarray(bud_cent, dtype=float),
        int(cfg["deriv_corridor_half_width_px"]),
    )
    ref_band = _deriv_reference_band(
        norm.shape,
        np.asarray(cand_cent, dtype=float),
        np.asarray(bud_cent, dtype=float),
        half_width=6,
    )
    ref_band = ref_band & ~corridor

    cost_map = grad_mag.astype(np.float32).copy()
    cost_map[~corridor] = float(cfg["deriv_outside_corridor_cost"])
    cost_map += 0.02

    start = _deriv_seed_point(cand_core, np.asarray(bud_cent, dtype=float))
    end = _deriv_seed_point(bud_core, np.asarray(cand_cent, dtype=float))
    path, path_cost = (
        _deriv_find_path(cost_map, start, end)
        if start is not None and end is not None
        else ([], float("nan"))
    )

    axis = np.asarray(bud_cent, dtype=float) - np.asarray(cand_cent, dtype=float)
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm > iv2.EPS:
        axis = axis / axis_norm
        d_axis = np.abs(gx * axis[1] + gy * axis[0])
        axis_alignment = float(np.mean(d_axis[corridor]) / (np.mean(grad_mag[corridor]) + iv2.EPS))
    else:
        axis_alignment = float("nan")

    lap = ndi.laplace(norm.astype(np.float32))
    lap_neck = (
        float(abs(float(np.mean(lap[corridor])) - float(np.mean(lap[ref_band]))))
        if ref_band.any()
        else 0.0
    )
    dil = max(1, int(cfg["deriv_contact_dilate_px"]))
    c_d = ndi.binary_dilation(cand_crop.astype(bool), iterations=dil)
    b_d = ndi.binary_dilation(bud_crop.astype(bool), iterations=dil)
    contact = float((c_d & b_d).sum() / (float(bud_crop.sum()) + iv2.EPS))
    barrier = (
        float(max(float(grad_mag[y, x]) for y, x in path))
        if path
        else float("nan")
    )
    path_cost_f = float(path_cost) if np.isfinite(path_cost) else float("nan")
    path_ease = iv2.clip01(1.0 / (1.0 + path_cost_f)) if np.isfinite(path_cost_f) and path_cost_f < 100.0 else 0.0

    return {
        "deriv_path_cost_early": path_cost_f if np.isfinite(path_cost_f) else 0.0,
        "deriv_gradient_barrier_early": barrier if np.isfinite(barrier) else 0.0,
        "deriv_axis_derivative_alignment_early": axis_alignment if np.isfinite(axis_alignment) else 0.0,
        "deriv_laplacian_neck_structure_early": lap_neck,
        "deriv_contact_stability_early": contact,
        "deriv_valid_fraction": 1.0 if path else 0.0,
        "deriv_path_ease_early": path_ease,
    }


def _deriv_birth_scene(ctx: MovieContext) -> dict[str, Any]:
    cfg = _merged_deriv_cfg(ctx.interp_cfg)
    if ctx.data.image is None:
        raise RuntimeError(f"No image movie loaded for {ctx.movie!r}")

    crop_ys, crop_xs = _deriv_crop_slices(ctx, cfg, ctx.candidate_cell_id)
    stack = np.asarray(ctx.data.image)
    idx = frame_to_index(ctx.t_birth, int(stack.shape[0]))
    if idx is None:
        raise RuntimeError(f"Birth frame {ctx.t_birth} is outside image stack")

    crop = np.asarray(stack[idx], dtype=np.float32)[crop_ys, crop_xs]
    norm = _deriv_normalize_image(crop)
    gy, gx = np.gradient(norm.astype(np.float32))
    grad_mag = np.sqrt(gx * gx + gy * gy)

    bud_full = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, ctx.t_birth)
    cand_full = iv2.get_cell_mask_at(ctx.data, ctx.cell_by_key, ctx.t_birth, ctx.candidate_cell_id)
    bud_crop = bud_full[crop_ys, crop_xs] if bud_full is not None else np.zeros_like(norm, dtype=bool)
    cand_crop = cand_full[crop_ys, crop_xs] if cand_full is not None else np.zeros_like(norm, dtype=bool)

    cand_core = _deriv_eroded_core(cand_crop.astype(bool), int(cfg["deriv_candidate_erode_px"]))
    bud_core = _deriv_bud_core(
        bud_crop.astype(bool),
        erode_px=int(cfg["deriv_bud_erode_px"]),
        disk_radius_px=int(cfg["deriv_bud_core_radius_px"]),
    )
    cand_cent = iv2.mask_centroid(cand_core)
    bud_cent = iv2.mask_centroid(bud_core)
    if cand_cent is None or bud_cent is None:
        raise RuntimeError("Could not compute candidate/bud cores for derivative visual")

    corridor = _deriv_corridor_mask(
        norm.shape,
        np.asarray(cand_cent, dtype=float),
        np.asarray(bud_cent, dtype=float),
        int(cfg["deriv_corridor_half_width_px"]),
    )
    ref_band = _deriv_reference_band(
        norm.shape,
        np.asarray(cand_cent, dtype=float),
        np.asarray(bud_cent, dtype=float),
        half_width=6,
    )
    ref_band = ref_band & ~corridor

    cost_map = grad_mag.astype(np.float32).copy()
    outside = float(cfg["deriv_outside_corridor_cost"])
    cost_map[~corridor] = outside
    cost_map += 0.02

    start = _deriv_seed_point(cand_core, np.asarray(bud_cent, dtype=float))
    end = _deriv_seed_point(bud_core, np.asarray(cand_cent, dtype=float))
    path, path_cost = (
        _deriv_find_path(cost_map, start, end)
        if start is not None and end is not None
        else ([], float("nan"))
    )

    metrics = _deriv_birth_metrics(ctx, ctx.candidate_cell_id)

    return {
        "cfg": cfg,
        "crop_ys": crop_ys,
        "crop_xs": crop_xs,
        "norm": norm,
        "grad_mag": grad_mag,
        "bud_crop": bud_crop,
        "cand_crop": cand_crop,
        "corridor": corridor,
        "ref_band": ref_band,
        "path": path,
        "path_cost": metrics["deriv_path_cost_early"],
        "axis_alignment": metrics["deriv_axis_derivative_alignment_early"],
        "lap_neck": metrics["deriv_laplacian_neck_structure_early"],
        "contact": metrics["deriv_contact_stability_early"],
        "barrier": metrics["deriv_gradient_barrier_early"],
    }


def _render_deriv_candidate_bars(ax: plt.Axes, ctx: MovieContext) -> None:
    cand_df = ctx.event_candidates.copy()
    if cand_df.empty:
        cand_df = pd.DataFrame([ctx.candidate_row])
    cand_df = cand_df.sort_values("candidate_generation_rank", ascending=True, na_position="last").head(6)

    enriched_rows: list[dict[str, Any]] = []
    for _, row in cand_df.iterrows():
        cid = int(row["candidate_cell_id"])
        metrics = _deriv_birth_metrics(ctx, cid)
        enriched_rows.append({**row.to_dict(), **metrics, "candidate_cell_id": cid})
    plot_df = pd.DataFrame(enriched_rows)

    manual_id = None
    if "manual_mother_cell_id" in plot_df.columns:
        manual_vals = plot_df["manual_mother_cell_id"].dropna().unique()
        if len(manual_vals):
            manual_id = int(manual_vals[0])

    feature_cols = [
        "deriv_axis_derivative_alignment_early",
        "deriv_contact_stability_early",
        "deriv_path_ease_early",
    ]
    labels = ["axis alignment", "contact stability", "path ease"]
    colors = [COLOR_FOCAL, COLOR_CORRIDOR, COLOR_MOTION]
    x = np.arange(len(plot_df))
    width = 0.8 / len(feature_cols)
    for j, (col, label, color) in enumerate(zip(feature_cols, labels, colors)):
        vals = [safe_float(r.get(col)) for r in enriched_rows]
        offset = (j - (len(feature_cols) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width, label=label, color=color, alpha=0.85)

    for i, row in enumerate(enriched_rows):
        cid = int(row["candidate_cell_id"])
        is_manual = int(safe_float(row.get("is_manual_mother"), 0)) == 1 or (
            manual_id is not None and cid == manual_id
        )
        if is_manual or cid == ctx.candidate_cell_id:
            ax.axvline(i, color=COLOR_BUD, ls="--", lw=1.2, alpha=0.85)

    ax.set_xticks(x, [str(int(r["candidate_cell_id"])) for r in enriched_rows])
    ax.set_xlabel("candidate cell id")
    ax.set_ylabel("feature value")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Derivative coupling across shortlist", fontsize=10)
    ax.legend(loc="best", fontsize=7)
    ax.grid(True, alpha=0.25)


def _draw_deriv_norm_panel(
    ax: plt.Axes,
    ctx: MovieContext,
    scene: Mapping[str, Any],
    *,
    show_legend: bool = True,
) -> None:
    """Normalized brightfield crop with full shortlist masks and corridor overlay."""
    norm = np.asarray(scene["norm"], dtype=float)
    crop_ys = scene["crop_ys"]
    crop_xs = scene["crop_xs"]
    ax.imshow(norm, cmap="gray", vmin=0.0, vmax=1.0)
    draw_shortlist_candidate_masks(ax, ctx, ctx.t_birth, crop_ys, crop_xs)
    bmask = iv2.get_bud_mask_at(ctx.data, ctx.bud_by_frame, ctx.t_birth)
    if bmask is not None:
        draw_bud_mask(ax, bmask, crop_ys, crop_xs, fill_alpha=0.24, label="bud")
    corridor = scene["corridor"]
    ref_band = scene["ref_band"]
    if np.any(corridor):
        ax.imshow(np.where(corridor, 1.0, np.nan), cmap="YlOrBr", alpha=0.22, vmin=0, vmax=1)
    if np.any(ref_band):
        ax.imshow(np.where(ref_band, 1.0, np.nan), cmap="Greys", alpha=0.18, vmin=0, vmax=1)
    path = scene["path"]
    if path:
        xs_path = [p[1] for p in path]
        ys_path = [p[0] for p in path]
        ax.plot(xs_path, ys_path, color=COLOR_CORRIDOR, lw=2.2, zorder=6)
    ax.set_title(f"birth frame {ctx.t_birth} (normalized brightfield)", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    if show_legend:
        add_mask_color_legend(ax)


def _draw_deriv_panel(
    ax: plt.Axes,
    scene: Mapping[str, Any],
    *,
    background_key: str,
    cmap: str,
    title: str,
    vmax: float | None = None,
) -> None:
    bg = np.asarray(scene[background_key], dtype=float)
    ax.imshow(bg, cmap=cmap, vmin=0.0, vmax=vmax if vmax is not None else (1.0 if background_key == "norm" else None))
    cand_crop = scene["cand_crop"]
    bud_crop = scene["bud_crop"]
    if np.any(cand_crop):
        ax.contour(np.where(cand_crop, 1.0, 0.0), levels=[0.5], colors=[COLOR_FOCAL], linewidths=1.4)
    if np.any(bud_crop):
        ax.contour(np.where(bud_crop, 1.0, 0.0), levels=[0.5], colors=[COLOR_BUD], linewidths=1.4)
    corridor = scene["corridor"]
    ref_band = scene["ref_band"]
    if np.any(corridor):
        ax.imshow(np.where(corridor, 1.0, np.nan), cmap="YlOrBr", alpha=0.22, vmin=0, vmax=1)
    if np.any(ref_band):
        ax.imshow(np.where(ref_band, 1.0, np.nan), cmap="Greys", alpha=0.18, vmin=0, vmax=1)
    path = scene["path"]
    if path:
        xs_path = [p[1] for p in path]
        ys_path = [p[0] for p in path]
        ax.plot(xs_path, ys_path, color=COLOR_CORRIDOR, lw=2.2, zorder=6)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def render_derivative_coupling_overlay(ctx: MovieContext, out_path: Path) -> dict[str, float]:
    scene = _deriv_birth_scene(ctx)
    metrics = _deriv_birth_metrics(ctx, ctx.candidate_cell_id)

    fig = plt.figure(figsize=(13.5, 4.8), facecolor="white", constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.0], wspace=0.18)
    ax_norm = fig.add_subplot(gs[0, 0])
    ax_grad = fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[0, 2])

    _draw_deriv_norm_panel(ax_norm, ctx, scene, show_legend=True)
    _draw_deriv_panel(
        ax_grad,
        scene,
        background_key="grad_mag",
        cmap="magma",
        title="gradient magnitude + least-cost path",
    )
    annotate_ids(ax_norm, ctx)
    _render_deriv_candidate_bars(ax_bar, ctx)

    fig.suptitle(
        (
            f"Derivative coupling | {ctx.movie} | axis_align={fmt_feature(metrics['deriv_axis_derivative_alignment_early'])} "
            f"| contact={fmt_feature(metrics['deriv_contact_stability_early'])} "
            f"| path_ease={fmt_feature(metrics['deriv_path_ease_early'])}"
        ),
        fontsize=10.5,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return metrics


def write_caption(
    out_path: Path,
    *,
    family: str,
    ctx: MovieContext,
    selection: SelectionResult,
) -> None:
    row = ctx.candidate_row
    lines = [
        f"Family: {family}",
        f"Movie: {ctx.movie}",
        f"Event: {ctx.event_id}",
        f"Candidate cell id: {ctx.candidate_cell_id}",
        f"t_birth: {ctx.t_birth}",
        f"Selection mode: {selection.selection_mode}",
        "",
        FAMILY_INTERPRETATION.get(family, ""),
        "",
        "Key feature values:",
    ]
    for key in KEY_FEATURES.get(family, []):
        lines.append(f"  - {key}: {fmt_feature(row.get(key))}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def manifest_row(
    family: str,
    output_path: Path,
    selection: SelectionResult,
    *,
    notes: str = "",
) -> dict[str, Any]:
    return {
        "family": family,
        "output_path": str(output_path),
        "movie": selection.movie,
        "event_id": selection.event_id,
        "candidate_cell_id": selection.candidate_cell_id,
        "t_birth": selection.t_birth,
        "selection_mode": selection.selection_mode,
        "key_feature_1": selection.key_feature_1,
        "key_feature_2": selection.key_feature_2,
        "key_value_1": selection.key_value_1,
        "key_value_2": selection.key_value_2,
        "notes": notes or selection.notes,
    }


def selection_to_json(selections: Sequence[SelectionResult]) -> list[dict[str, Any]]:
    return [
        {
            "family": s.family,
            "movie": s.movie,
            "event_id": s.event_id,
            "candidate_cell_id": s.candidate_cell_id,
            "t_birth": s.t_birth,
            "selection_mode": s.selection_mode,
            "key_feature_1": s.key_feature_1,
            "key_feature_2": s.key_feature_2,
            "key_value_1": s.key_value_1,
            "key_value_2": s.key_value_2,
            "notes": s.notes,
            "example_index": s.example_index,
            "feature_margin": s.feature_margin,
            "runner_up_value": s.runner_up_value,
        }
        for s in selections
    ]


def write_selection_summary(path: Path, selections: Sequence[SelectionResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(selection_to_json(selections), indent=2), encoding="utf-8")
