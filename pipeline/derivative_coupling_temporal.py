"""Temporal derivative-coupling features for bud–candidate pairs."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from pipeline.bud_candidate_pair_temporal_average import _pair_crop_slices
from pipeline.lineages.mother_assignment.features.derivative_coupling_constants import (
    DEFAULT_DERIV_COUPLING,
    DERIV_COUPLING_FEATURE_COLUMNS,
)
from pipeline.lineages.mother_assignment.features import interpretable_v2 as iv2
from pipeline.lineages.mother_assignment.features.interior_path_neck import (
    _bud_core,
    _corridor_mask,
    _eroded_core,
    _find_path,
    _normalize_image,
    _seed_point,
)
from pipeline.pair_masked_temporal_coupling import birth_bud_overlap_frac_of_cell

logger = logging.getLogger(__name__)

EPS = iv2.EPS

DERIV_COUPLING_EARLY_FEATURES: tuple[str, ...] = tuple(
    c for c in DERIV_COUPLING_FEATURE_COLUMNS if c.endswith("_early")
)
DERIV_COUPLING_DELTA_FEATURES: tuple[str, ...] = tuple(
    c for c in DERIV_COUPLING_FEATURE_COLUMNS if c.endswith("_pre_to_early_delta")
)

LOWER_IS_BETTER: frozenset[str] = frozenset(
    {
        "deriv_path_cost_early",
        "deriv_path_cost_pre_to_early_delta",
        "deriv_gradient_barrier_early",
        "deriv_gradient_barrier_pre_to_early_delta",
    }
)
HIGHER_IS_BETTER: frozenset[str] = frozenset(
    {
        "deriv_axis_derivative_alignment_early",
        "deriv_axis_derivative_alignment_pre_to_early_delta",
        "deriv_contact_stability_early",
        "deriv_contact_stability_pre_to_early_delta",
        "deriv_laplacian_neck_structure_early",
        "deriv_laplacian_neck_structure_pre_to_early_delta",
    }
)

DEFAULT_DERIV_COUPLING = dict(DEFAULT_DERIV_COUPLING)


def merged_deriv_coupling_config(cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    out = dict(DEFAULT_DERIV_COUPLING)
    if cfg:
        out.update(cfg)
    return out


def _frame_to_index(frame: int, n_frames: int) -> int | None:
    frame = int(frame)
    if 0 <= frame < n_frames:
        return frame
    if 0 <= frame - 1 < n_frames:
        return frame - 1
    return None


def _safe_mean(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=float)
    ok = np.isfinite(arr)
    if ok.sum() == 0:
        return float("nan")
    return float(np.mean(arr[ok]))


def _axis_unit(cand_yx: np.ndarray, bud_yx: np.ndarray) -> np.ndarray | None:
    vec = bud_yx - cand_yx
    norm = float(np.linalg.norm(vec))
    if norm <= EPS:
        return None
    return vec / norm


def _reference_band(
    shape: tuple[int, int],
    cand_yx: np.ndarray,
    bud_yx: np.ndarray,
    *,
    half_width: int,
) -> np.ndarray:
    h, w = shape
    mid = 0.5 * (cand_yx + bud_yx)
    axis = _axis_unit(cand_yx, bud_yx)
    if axis is None:
        return np.zeros(shape, dtype=bool)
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


@dataclass(frozen=True)
class FrameDerivMeasurements:
    path_cost: float
    gradient_barrier: float
    axis_alignment: float
    laplacian_neck: float
    contact: float
    valid: bool


def _per_frame_measurements(
    norm_img: np.ndarray,
    cand_mask: np.ndarray,
    bud_mask: np.ndarray,
    *,
    cfg: Mapping[str, Any],
    measurements: frozenset[str] | None = None,
) -> FrameDerivMeasurements:
    need = measurements if measurements is not None else frozenset(
        {"path", "barrier", "axis", "laplacian", "contact"}
    )
    invalid = FrameDerivMeasurements(
        path_cost=float("nan"),
        gradient_barrier=float("nan"),
        axis_alignment=float("nan"),
        laplacian_neck=float("nan"),
        contact=float("nan"),
        valid=False,
    )
    if norm_img.size == 0 or cand_mask.sum() == 0 or bud_mask.sum() == 0:
        return invalid

    cand_core = _eroded_core(cand_mask.astype(bool), int(cfg["deriv_candidate_erode_px"]))
    bud_core = _bud_core(
        bud_mask.astype(bool),
        erode_px=int(cfg["deriv_bud_erode_px"]),
        disk_radius_px=int(cfg["deriv_bud_core_radius_px"]),
    )
    cand_cent = iv2.mask_centroid(cand_core)
    bud_cent = iv2.mask_centroid(bud_core)
    if cand_cent is None or bud_cent is None:
        return invalid

    corridor = _corridor_mask(
        norm_img.shape,
        np.asarray(cand_cent, dtype=float),
        np.asarray(bud_cent, dtype=float),
        int(cfg["deriv_corridor_half_width_px"]),
    )
    if not corridor.any():
        return invalid

    gy, gx = np.gradient(norm_img.astype(np.float32))
    grad_mag = np.sqrt(gx * gx + gy * gy)
    lap = ndi.laplace(norm_img.astype(np.float32))

    axis = _axis_unit(np.asarray(cand_cent, dtype=float), np.asarray(bud_cent, dtype=float))
    if axis is not None:
        d_axis = np.abs(gx * axis[1] + gy * axis[0])
    else:
        d_axis = grad_mag

    neck = corridor
    ref = _reference_band(
        norm_img.shape,
        np.asarray(cand_cent, dtype=float),
        np.asarray(bud_cent, dtype=float),
        half_width=6,
    )
    ref = ref & ~neck

    axis_alignment = float(np.mean(d_axis[corridor]) / (np.mean(grad_mag[corridor]) + EPS))
    lap_neck = (
        float(abs(float(np.mean(lap[neck])) - float(np.mean(lap[ref]))))
        if ref.any()
        else 0.0
    )

    path_cost = float("nan")
    gradient_barrier = float("nan")
    if "path" in need or "barrier" in need:
        cost_map = grad_mag.astype(np.float32).copy()
        outside = float(cfg["deriv_outside_corridor_cost"])
        cost_map[~corridor] = outside
        cost_map += 0.02

        start = _seed_point(cand_core, np.asarray(bud_cent, dtype=float))
        end = _seed_point(bud_core, np.asarray(cand_cent, dtype=float))
        if start is None or end is None:
            return invalid

        path, path_cost = _find_path(cost_map, start, end)
        if not path:
            return invalid

        if "barrier" in need:
            barrier_vals = [float(grad_mag[y, x]) for y, x in path]
            gradient_barrier = float(max(barrier_vals)) if barrier_vals else float("nan")

    contact = float("nan")
    if "contact" in need:
        dil = max(1, int(cfg["deriv_contact_dilate_px"]))
        c_d = ndi.binary_dilation(cand_mask.astype(bool), iterations=dil)
        b_d = ndi.binary_dilation(bud_mask.astype(bool), iterations=dil)
        inter = float((c_d & b_d).sum())
        contact = inter / (float(bud_mask.sum()) + EPS)

    if "axis" not in need:
        axis_alignment = float("nan")
    if "laplacian" not in need:
        lap_neck = float("nan")

    return FrameDerivMeasurements(
        path_cost=float(path_cost),
        gradient_barrier=gradient_barrier,
        axis_alignment=axis_alignment,
        laplacian_neck=lap_neck,
        contact=contact,
        valid=True,
    )


def _zero_features() -> dict[str, float]:
    return {name: 0.0 for name in DERIV_COUPLING_FEATURE_COLUMNS}


def _collect_window(
    per_frame: dict[int, FrameDerivMeasurements],
    frames: Sequence[int],
    attr: str,
) -> tuple[float, int]:
    vals: list[float] = []
    for frame in frames:
        m = per_frame.get(int(frame))
        if m is None or not m.valid:
            continue
        val = getattr(m, attr)
        if np.isfinite(val):
            vals.append(float(val))
    return _safe_mean(vals), len(vals)


def _aggregate_temporal(
    per_frame: dict[int, FrameDerivMeasurements],
    *,
    t_birth: int,
    cfg: Mapping[str, Any],
    columns: Sequence[str] | None = None,
) -> dict[str, float]:
    pre_frames = list(range(int(t_birth) - int(cfg["deriv_pre_frames"]), int(t_birth)))
    early_frames = list(range(int(t_birth), int(t_birth) + int(cfg["deriv_post_frames"]) + 1))
    all_frames = pre_frames + early_frames

    valid_count = sum(1 for f in all_frames if per_frame.get(f) is not None and per_frame[f].valid)
    valid_fraction = float(valid_count / max(1, len(all_frames)))

    want = set(columns) if columns is not None else set(DERIV_COUPLING_FEATURE_COLUMNS)
    if valid_count < int(cfg["deriv_min_valid_frames"]):
        out = _zero_features()
        if "deriv_valid_fraction" in want:
            out["deriv_valid_fraction"] = valid_fraction
        return {k: out.get(k, 0.0) for k in want}

    pre_path, n_pre_path = _collect_window(per_frame, pre_frames, "path_cost")
    early_path, _ = _collect_window(per_frame, early_frames, "path_cost")
    pre_barrier, n_pre_barrier = _collect_window(per_frame, pre_frames, "gradient_barrier")
    early_barrier, _ = _collect_window(per_frame, early_frames, "gradient_barrier")
    pre_axis, n_pre_axis = _collect_window(per_frame, pre_frames, "axis_alignment")
    early_axis, _ = _collect_window(per_frame, early_frames, "axis_alignment")
    pre_lap, n_pre_lap = _collect_window(per_frame, pre_frames, "laplacian_neck")
    early_lap, _ = _collect_window(per_frame, early_frames, "laplacian_neck")
    pre_contact, n_pre_contact = _collect_window(per_frame, pre_frames, "contact")
    early_contact, _ = _collect_window(per_frame, early_frames, "contact")

    n_pre_valid = max(n_pre_path, n_pre_barrier, n_pre_axis, n_pre_lap, n_pre_contact)

    def delta(pre_val: float, early_val: float) -> float:
        if n_pre_valid <= 0 or not np.isfinite(pre_val) or not np.isfinite(early_val):
            return 0.0
        return float(early_val - pre_val)

    full = {
        "deriv_path_cost_early": float(early_path) if np.isfinite(early_path) else 0.0,
        "deriv_path_cost_pre_to_early_delta": delta(pre_path, early_path),
        "deriv_gradient_barrier_early": float(early_barrier) if np.isfinite(early_barrier) else 0.0,
        "deriv_gradient_barrier_pre_to_early_delta": delta(pre_barrier, early_barrier),
        "deriv_axis_derivative_alignment_early": float(early_axis) if np.isfinite(early_axis) else 0.0,
        "deriv_axis_derivative_alignment_pre_to_early_delta": delta(pre_axis, early_axis),
        "deriv_laplacian_neck_structure_early": float(early_lap) if np.isfinite(early_lap) else 0.0,
        "deriv_laplacian_neck_structure_pre_to_early_delta": delta(pre_lap, early_lap),
        "deriv_contact_stability_early": float(early_contact) if np.isfinite(early_contact) else 0.0,
        "deriv_contact_stability_pre_to_early_delta": delta(pre_contact, early_contact),
        "deriv_valid_fraction": valid_fraction,
    }
    return {k: full.get(k, 0.0) for k in want}


def extract_derivative_coupling_temporal_features(
    data: iv2.MovieData,
    *,
    event_id: int,
    candidate_cell_id: int,
    t_birth: int | None = None,
    cfg: Mapping[str, Any] | None = None,
    columns: Sequence[str] | None = None,
    measurements: frozenset[str] | None = None,
) -> dict[str, float]:
    cfg = merged_deriv_coupling_config(cfg)
    want = set(columns) if columns is not None else set(DERIV_COUPLING_FEATURE_COLUMNS)
    zero = {name: 0.0 for name in want}

    if data.image is None:
        return zero

    bud_by_frame = {inst.frame: inst for inst in iv2.event_bud_instances(data, int(event_id))}
    if not bud_by_frame:
        return zero

    cell_by_key = iv2.build_instances_by_frame_and_id(data.cell_regions, data.cell_masks, "cell_id")
    t_birth = int(min(bud_by_frame) if t_birth is None else t_birth)

    overlap = birth_bud_overlap_frac_of_cell(
        data,
        event_id=int(event_id),
        candidate_cell_id=int(candidate_cell_id),
        t_birth=t_birth,
    )
    if overlap >= float(cfg["deriv_max_bud_overlap_frac_cell"]):
        return zero

    pre_lo = t_birth - int(cfg["deriv_pre_frames"])
    early_hi = t_birth + int(cfg["deriv_post_frames"])

    crop_ys, crop_xs = _pair_crop_slices(
        data,
        bud_by_frame=bud_by_frame,
        cell_by_key=cell_by_key,
        candidate_cell_id=int(candidate_cell_id),
        frame_lo=pre_lo,
        frame_hi=early_hi,
        crop_pad=int(cfg["deriv_crop_pad_px"]),
    )

    birth_bud_full = iv2.get_bud_mask_at(data, bud_by_frame, t_birth)
    stack = np.asarray(data.image)
    n_movie_frames = int(stack.shape[0])

    per_frame: dict[int, FrameDerivMeasurements] = {}
    for frame in range(pre_lo, early_hi + 1):
        idx = _frame_to_index(frame, n_movie_frames)
        if idx is None:
            continue
        crop = np.asarray(stack[idx], dtype=np.float32)[crop_ys, crop_xs]
        norm = _normalize_image(crop)

        if int(frame) >= t_birth:
            bud_full = iv2.get_bud_mask_at(data, bud_by_frame, int(frame))
        else:
            bud_full = birth_bud_full
        cand_full = iv2.get_cell_mask_at(data, cell_by_key, int(frame), int(candidate_cell_id))
        bud_crop = bud_full[crop_ys, crop_xs] if bud_full is not None else np.zeros_like(norm, dtype=bool)
        cand_crop = cand_full[crop_ys, crop_xs] if cand_full is not None else np.zeros_like(norm, dtype=bool)

        per_frame[int(frame)] = _per_frame_measurements(
            norm, cand_crop, bud_crop, cfg=cfg, measurements=measurements
        )

    return _aggregate_temporal(per_frame, t_birth=t_birth, cfg=cfg, columns=want)


def extract_derivative_coupling_table(
    *,
    eval_dir: str,
    movie: str,
    movie_cfg: Mapping[str, str],
    event_ids: Sequence[int] | None = None,
    top_candidates: int = 4,
    cfg: Mapping[str, Any] | None = None,
    channel_index: int = 0,
) -> pd.DataFrame:
    from pathlib import Path

    eval_dir = Path(eval_dir)
    cfg = merged_deriv_coupling_config(cfg)
    candidates_csv = eval_dir / "lineages" / "interpretable_candidates.csv"
    if not candidates_csv.is_file():
        candidates_csv = eval_dir / "lineages" / "interpretable_candidates_unlabelled.csv"
    candidates = pd.read_csv(candidates_csv)
    candidates = candidates.loc[candidates["movie"].astype(str) == str(movie)].copy()
    if event_ids is not None:
        keep = {int(e) for e in event_ids}
        candidates = candidates.loc[candidates["event_id"].astype(int).isin(keep)]

    budding = pd.read_csv(eval_dir / "annotations" / "budding_annotations.csv")
    data = iv2.load_movie_data(
        movie,
        movie_cfg,
        {"image_channel_index": int(channel_index), "interpretable_features": {}},
    )

    rows: list[dict[str, Any]] = []
    for event_id, event_rows in candidates.groupby("event_id"):
        event_id = int(event_id)
        event_rows = event_rows.copy()
        if "candidate_generation_rank" in event_rows.columns:
            event_rows = event_rows.sort_values("candidate_generation_rank")
        event_rows = event_rows.drop_duplicates(subset=["candidate_cell_id"]).head(int(top_candidates))

        birth_rows = budding.loc[budding["event_id"].astype(int) == event_id]
        if birth_rows.empty:
            continue
        t_birth = int(birth_rows.iloc[0]["min_frame"])

        for _, row in event_rows.iterrows():
            cid = int(row["candidate_cell_id"])
            feats = extract_derivative_coupling_temporal_features(
                data,
                event_id=event_id,
                candidate_cell_id=cid,
                t_birth=t_birth,
                cfg=cfg,
            )
            rows.append(
                {
                    "movie": movie,
                    "event_id": event_id,
                    "candidate_cell_id": cid,
                    "candidate_generation_rank": int(row.get("candidate_generation_rank", 0)),
                    "t_birth": t_birth,
                    **feats,
                }
            )
    return pd.DataFrame(rows)
