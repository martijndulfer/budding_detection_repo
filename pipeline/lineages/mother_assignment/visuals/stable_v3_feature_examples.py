#!/usr/bin/env python3
"""Build thesis-oriented visual audits for ``stable_features_v3``.

This module is diagnostic-only. It reads existing candidate feature tables and
render paths and does not modify model training/inference artifacts.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Wedge

from mother_assignment.experiments.feature_validity import EXPECTED_DIRECTIONS
from mother_assignment.features import interpretable_v2 as iv2
from mother_assignment.models.feature_sets import DEFAULT_PIPELINE_FEATURE_SET, FEATURE_FAMILIES, get_feature_set


EXAMPLE_CLASS_ORDER = [
    "good_true_mother",
    "average_true_mother",
    "bad_true_mother",
    "strong_false_positive_nonmother",
    "typical_nonmother",
    "easy_negative_nonmother",
]

PRIORITY_MAP: dict[str, str] = {
    # Very high
    "deform_local_birth": "very_high",
    "deform_local_pre_mean": "very_high",
    "deform_local_roughness_birth": "very_high",
    "deform_local_roughness_pre_to_early_delta": "very_high",
    "shape_major_axis_bud_alignment_birth": "very_high",
    "shape_major_axis_bud_alignment_early_mean": "very_high",
    "neck_corridor_ease_max": "very_high",
    "neck_corridor_ease_mean": "very_high",
    "relative_outward_motion_support": "very_high",
    "relative_inward_motion_contradiction": "very_high",
    # High
    "contact_support": "high",
    "birth_boundary_distance_norm": "high",
    "early_boundary_distance_min_norm": "high",
    "birth_band_overlap": "high",
    "early_band_overlap_mean": "high",
    "early_neck_corridor_ease_mean": "high",
    "post_birth_neck_corridor_ease_mean": "high",
    "neck_corridor_persistent_fraction": "high",
    "neck_corridor_cost_mean": "high",
    "line_of_sight_clear_fraction": "high",
    "line_of_sight_blocked_fraction": "high",
    "shape_axis_ratio_pre_to_early_delta": "high",
    "shape_major_axis_bud_alignment_pre_to_early_delta": "high",
    "shape_circularity_drop_pre_to_early": "high",
    # Medium
    "early_boundary_distance_mean_norm": "medium",
    "centroid_proximity_norm": "medium",
    "boundary_distance_slope_norm": "medium",
    "early_close_then_separating": "medium",
    "relative_tangential_motion_norm": "medium",
    "relative_motion_magnitude_norm": "medium",
    "bud_motion_magnitude_norm": "medium",
    "candidate_motion_magnitude_norm": "medium",
    "deform_local_bud_area_corr": "medium",
    "candidate_area_plausibility": "medium",
    # Low / QC
    "early_bud_overlap_positive_fraction": "low_qc",
    "lifetime_bud_overlap_positive_fraction": "low_qc",
    "neck_corridor_occluded_fraction_mean": "low_qc",
    "neck_corridor_valid_frame_fraction": "low_qc",
    "neck_reference_cost_mean": "low_qc",
    "neck_reference_n_valid_mean": "low_qc",
    "mother_age_norm": "low_qc",
    "candidate_too_young_penalty": "low_qc",
    "candidate_area_birth_norm": "low_qc",
}

SUMMARY_REPRESENTATIVE_FEATURE: dict[str, str] = {
    "contact_geometry": "contact_support",
    "motion": "relative_outward_motion_support",
    "image_neck": "neck_corridor_ease_max",
    "candidate_deformation": "deform_local_birth",
}

FOCUSED_THESIS_FEATURES: dict[str, list[str]] = {
    "contact_geometry": [
        "contact_support",
        "early_boundary_distance_min_norm",
    ],
    "motion": [
        "relative_outward_motion_support",
        "relative_inward_motion_contradiction",
    ],
    "image_neck": [
        "neck_corridor_ease_max",
        "line_of_sight_blocked_fraction",
    ],
    "candidate_deformation": [
        "deform_local_birth",
        "shape_major_axis_bud_alignment_birth",
    ],
    "mother_plausibility": [
        "candidate_area_plausibility",
    ],
}

FOCUSED_FEATURE_METADATA: dict[str, dict[str, str]] = {
    "contact_support": {
        "what_is_measured": "Composite support that the bud physically contacts or lies near the candidate cortex during early budding.",
        "visual_cue_true_mother": "Bud touches/overlaps the candidate boundary band around emergence.",
        "visual_cue_nonmother": "Nearby cell exists but direct bud-cortex contact is weaker or absent.",
        "recommended_panel": "Birth + early overlay with bud mask, candidate outline, cortical band, nearest-boundary cue.",
        "thesis_message": "Physical attachment at emergence is the baseline biological signal.",
    },
    "early_boundary_distance_min_norm": {
        "what_is_measured": "Closest early-frame bud-centroid distance to candidate boundary (higher means closer).",
        "visual_cue_true_mother": "Bud centroid approaches candidate boundary tightly in early frames.",
        "visual_cue_nonmother": "Bud remains offset from candidate boundary despite proximity.",
        "recommended_panel": "Early-frame strip with nearest-boundary arrow.",
        "thesis_message": "True mothers are boundary-close where budding initiates.",
    },
    "relative_outward_motion_support": {
        "what_is_measured": "Candidate-subtracted bud motion projected onto local bud-facing outward boundary normal.",
        "visual_cue_true_mother": "Relative motion vector points outward through the candidate boundary.",
        "visual_cue_nonmother": "Relative motion direction does not match candidate outward normal.",
        "recommended_panel": "Birth/future frames with bud, candidate, relative-motion and boundary-normal arrows.",
        "thesis_message": "Dynamic motion supports mother identity beyond static contact.",
    },
    "relative_inward_motion_contradiction": {
        "what_is_measured": "Contradictory inward component of candidate-subtracted bud motion (lower is better).",
        "visual_cue_true_mother": "Minimal inward/toward-candidate contradiction.",
        "visual_cue_nonmother": "Pronounced inward/tangential contradiction for wrong candidates.",
        "recommended_panel": "Same motion vector panel emphasizing contradictory direction.",
        "thesis_message": "Wrong candidates can be rejected by contradiction, not only by missing support.",
    },
    "neck_corridor_ease_max": {
        "what_is_measured": "Best-frame low-cost corridor evidence through the candidate-facing neck direction.",
        "visual_cue_true_mother": "Visible corridor-like route from candidate boundary toward bud.",
        "visual_cue_nonmother": "No clear low-cost path or path traverses implausible membrane route.",
        "recommended_panel": "Edge image with corridor illustration and blockers.",
        "thesis_message": "Image-neck morphology provides intuitive mother-bud linkage evidence.",
    },
    "line_of_sight_blocked_fraction": {
        "what_is_measured": "Fraction of frames where direct candidate-to-bud line is occluded by other cells (lower is better).",
        "visual_cue_true_mother": "Direct route mostly unobstructed.",
        "visual_cue_nonmother": "Route frequently crosses occluding cells.",
        "recommended_panel": "Corridor/occlusion overlay with blocker mask.",
        "thesis_message": "Occlusions explain why some geometrically close cells are not true mothers.",
    },
    "deform_local_birth": {
        "what_is_measured": "Bud-facing boundary sector protrusion at birth relative to non-bud-facing reference boundary.",
        "visual_cue_true_mother": "Local bud-facing boundary deformation/protrusion at emergence.",
        "visual_cue_nonmother": "No localized bud-facing deformation in competing cells.",
        "recommended_panel": "Pre/birth/early frames with fixed bud-facing sector and deformation traces.",
        "thesis_message": "Local boundary deformation is the key novel morphology cue.",
    },
    "shape_major_axis_bud_alignment_birth": {
        "what_is_measured": "Alignment of candidate major axis with bud-site direction at birth.",
        "visual_cue_true_mother": "Major axis aligns with budding direction.",
        "visual_cue_nonmother": "Alignment weak or incidental.",
        "recommended_panel": "Birth-frame shape-axis + bud-direction overlay within deformation panel.",
        "thesis_message": "Global candidate orientation supports local deformation evidence.",
    },
    "candidate_area_plausibility": {
        "what_is_measured": "Whether candidate size lies in plausible mother-cell range.",
        "visual_cue_true_mother": "True-mother size distribution remains in plausible mature-cell range.",
        "visual_cue_nonmother": "Non-mothers include implausibly tiny/fragmented or oversized candidates.",
        "recommended_panel": "Histogram/boxplot rather than heavy image panel.",
        "thesis_message": "Plausibility acts as supportive prior, not primary visual mechanism.",
    },
}


@dataclass
class MovieCache:
    data: iv2.MovieData
    cell_by_key: dict[tuple[int, int], iv2.MaskInstance]
    interp_cfg: Mapping[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create visual audits and thesis panels for stable_features_v3.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--candidates", required=True, type=Path, help="interpretable_candidates.csv")
    parser.add_argument("--config", required=True, type=Path, help="Feature config with raw_movies paths")
    parser.add_argument("--feature-set", default=DEFAULT_PIPELINE_FEATURE_SET, help="Named feature set from feature_sets.py")
    parser.add_argument("--out", required=True, type=Path, help="Output root for visuals and csv files")
    parser.add_argument(
        "--examples-per-feature",
        type=int,
        default=5,
        help="How many example classes to keep per feature (ordered by thesis importance).",
    )
    parser.add_argument("--crop-padding-px", type=int, default=36)
    parser.add_argument(
        "--focused-thesis-features",
        action="store_true",
        help="Render only curated representative thesis features per family.",
    )
    return parser.parse_args()


def _safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        v = float(x)
    except Exception:
        return default
    return v if np.isfinite(v) else default


def _family_lookup(features: Iterable[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for family, cols in FEATURE_FAMILIES.items():
        for c in cols:
            if c in features:
                out[c] = family
    for c in features:
        out.setdefault(c, "unknown")
    return out


def _visual_type_for_family(family: str) -> str:
    if family == "contact_geometry":
        return "contact_geometry_panel"
    if family == "motion":
        return "motion_vector_panel"
    if family == "image_neck":
        return "neck_corridor_panel"
    if family == "candidate_deformation":
        return "deformation_panel"
    if family == "mother_plausibility":
        return "distribution_plot"
    return "generic_panel"


def _thesis_use(priority: str, family: str) -> str:
    if priority == "very_high":
        return "primary"
    if priority == "high":
        return "supporting"
    if priority == "medium":
        return "contextual_qc_overlay"
    if family == "mother_plausibility":
        return "context_histogram"
    return "qc_only"


def _priority_rank(feature: str) -> int:
    priority = PRIORITY_MAP.get(feature, "medium")
    order = {
        "very_high": 0,
        "high": 1,
        "medium": 2,
        "low_qc": 3,
    }
    return int(order.get(priority, 4))


def build_feature_visual_audit(stable_features: list[str]) -> pd.DataFrame:
    fam_map = _family_lookup(stable_features)
    rows: list[dict[str, Any]] = []
    for feature in stable_features:
        family = fam_map.get(feature, "unknown")
        priority = PRIORITY_MAP.get(feature, "medium")
        direction = EXPECTED_DIRECTIONS.get(feature, "learned_or_contextual")
        if priority in {"very_high", "high"}:
            class_bucket = "must_be_visually_inspectable"
        elif priority in {"medium", "low_qc"}:
            class_bucket = "useful_contextual_qc_overlay"
        else:
            class_bucket = "do_not_need_direct_visual"
        if family == "mother_plausibility":
            class_bucket = "do_not_need_direct_visual"
        rows.append(
            {
                "feature": feature,
                "family": family,
                "in_stable_v3": True,
                "expected_direction": direction,
                "visual_priority": priority,
                "visual_type": _visual_type_for_family(family),
                "thesis_use": _thesis_use(priority, family),
                "notes": class_bucket,
            }
        )
    return pd.DataFrame(rows)


def _flatten_focused_features() -> list[str]:
    out: list[str] = []
    for cols in FOCUSED_THESIS_FEATURES.values():
        out.extend(cols)
    return out


def build_focused_feature_explanations(features: list[str]) -> pd.DataFrame:
    fam_map = _family_lookup(features)
    rows: list[dict[str, Any]] = []
    for feature in features:
        meta = FOCUSED_FEATURE_METADATA.get(feature, {})
        rows.append(
            {
                "feature": feature,
                "family": fam_map.get(feature, "unknown"),
                "what_is_measured": meta.get("what_is_measured", ""),
                "visual_cue_true_mother": meta.get("visual_cue_true_mother", ""),
                "visual_cue_nonmother": meta.get("visual_cue_nonmother", ""),
                "recommended_panel": meta.get("recommended_panel", ""),
                "thesis_message": meta.get("thesis_message", ""),
            }
        )
    return pd.DataFrame(rows)


def write_focused_explanations(expl: pd.DataFrame, out_root: Path) -> None:
    csv_path = out_root / "focused_feature_explanations.csv"
    md_path = out_root / "focused_feature_explanations.md"
    expl.to_csv(csv_path, index=False)

    lines = [
        "# Focused Feature Explanations",
        "",
        "This report documents the curated thesis feature set and the biological interpretation intended for visual defence.",
        "",
    ]
    for _, row in expl.iterrows():
        lines.extend(
            [
                f"## `{row['feature']}` ({row['family']})",
                f"- What is measured: {row['what_is_measured']}",
                f"- Expected true-mother cue: {row['visual_cue_true_mother']}",
                f"- Expected non-mother cue: {row['visual_cue_nonmother']}",
                f"- Recommended panel: {row['recommended_panel']}",
                f"- Thesis message: {row['thesis_message']}",
                "",
            ]
        )
    md_path.write_text("\n".join(lines), encoding="utf-8")


def write_thesis_visual_guide(out_root: Path) -> None:
    guide = [
        "# Thesis Visual Guide",
        "",
        "1. We do not visually defend every engineered feature.",
        "2. We defend one or two representative features per biological evidence family.",
        "3. The production stable_v3 model still uses a broader stable feature set.",
        "4. Figures are chosen to show what each family measures and the expected true-mother vs non-mother cue.",
        "",
        "Families covered in focused mode:",
        "- Contact / geometry",
        "- Motion",
        "- Image neck / corridor",
        "- Candidate deformation",
        "- Mother plausibility (supporting histogram prior)",
        "",
    ]
    (out_root / "thesis_visual_guide.md").write_text("\n".join(guide), encoding="utf-8")


def _supportive_transform(values: pd.Series, direction: str) -> pd.Series:
    raw = pd.to_numeric(values, errors="coerce")
    if direction == "lower":
        return -raw
    if direction in {"higher", "abs_higher"}:
        return raw if direction == "higher" else raw.abs()
    center = raw.median(skipna=True)
    return -(raw - center).abs()


def _pick_unique(
    df: pd.DataFrame,
    *,
    score: pd.Series,
    mode: str,
    used: set[tuple[str, int, int]],
) -> pd.Series | None:
    work = df.copy()
    work = work[np.isfinite(pd.to_numeric(score, errors="coerce"))].copy()
    if work.empty:
        return None
    work["_score"] = pd.to_numeric(score.loc[work.index], errors="coerce")
    if mode == "max":
        work = work.sort_values("_score", ascending=False)
    elif mode == "min":
        work = work.sort_values("_score", ascending=True)
    else:
        med = float(work["_score"].median())
        work["_dist"] = (work["_score"] - med).abs()
        work = work.sort_values("_dist", ascending=True)
    for _, row in work.iterrows():
        key = (str(row["movie"]), int(row["event_id"]), int(row["candidate_cell_id"]))
        if key in used:
            continue
        used.add(key)
        return row
    return None


def _infer_optional_score_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    model_score_col = next(
        (c for c in ["model_score", "pred_score", "decision_score", "score"] if c in df.columns),
        None,
    )
    pred_rank_col = next(
        (c for c in ["pred_rank", "rank", "candidate_rank", "model_rank"] if c in df.columns),
        None,
    )
    return model_score_col, pred_rank_col


def select_examples(
    df: pd.DataFrame,
    stable_features: list[str],
    *,
    examples_per_feature: int,
) -> pd.DataFrame:
    base = df.copy()
    if "event_has_manual" in base.columns:
        base = base.loc[pd.to_numeric(base["event_has_manual"], errors="coerce").fillna(0) > 0].copy()
    base["is_manual_mother"] = pd.to_numeric(base.get("is_manual_mother"), errors="coerce").fillna(0).astype(int)
    model_score_col, pred_rank_col = _infer_optional_score_columns(base)

    classes = EXAMPLE_CLASS_ORDER[: max(1, int(examples_per_feature))]
    rows: list[dict[str, Any]] = []
    fam_map = _family_lookup(stable_features)
    for feature in stable_features:
        if feature not in base.columns:
            continue
        direction = EXPECTED_DIRECTIONS.get(feature, "learned_or_contextual")
        support = _supportive_transform(base[feature], direction)
        true_df = base.loc[base["is_manual_mother"] == 1].copy()
        non_df = base.loc[base["is_manual_mother"] == 0].copy()

        used: set[tuple[str, int, int]] = set()
        class_plan = {
            "good_true_mother": (true_df, "max"),
            "average_true_mother": (true_df, "median"),
            "bad_true_mother": (true_df, "min"),
            "strong_false_positive_nonmother": (non_df, "max"),
            "typical_nonmother": (non_df, "median"),
            "easy_negative_nonmother": (non_df, "min"),
        }
        for cls in classes:
            target_df, mode = class_plan[cls]
            if target_df.empty:
                continue
            picked = _pick_unique(target_df, score=support, mode=mode, used=used)
            if picked is None:
                continue
            out = {
                "feature": feature,
                "family": fam_map.get(feature, "unknown"),
                "example_class": cls,
                "movie": str(picked["movie"]),
                "event_id": int(picked["event_id"]),
                "candidate_cell_id": int(picked["candidate_cell_id"]),
                "is_manual_mother": int(picked["is_manual_mother"]),
                "feature_value": _safe_float(picked.get(feature)),
                "candidate_generation_rank": _safe_float(picked.get("candidate_generation_rank")),
                "model_score": _safe_float(picked.get(model_score_col)) if model_score_col else float("nan"),
                "pred_rank": _safe_float(picked.get(pred_rank_col)) if pred_rank_col else float("nan"),
                "expected_direction": direction,
                "interpretation_note": (
                    "Feature-wise exemplar only; good/average/bad here are not model-level prediction quality labels."
                ),
                "render_status": "pending",
                "render_path": "",
                "render_error": "",
            }
            rows.append(out)
    return pd.DataFrame(rows)


def _frame_to_index(frame: int, n_frames: int) -> int | None:
    if 0 <= frame < n_frames:
        return frame
    if 0 <= frame - 1 < n_frames:
        return frame - 1
    return None


def _crop_box_many(masks: list[np.ndarray | None], h: int, w: int, pad: int) -> tuple[slice, slice]:
    union = np.zeros((h, w), dtype=bool)
    for m in masks:
        if m is not None:
            union |= m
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


def _normalize_crop(img: np.ndarray, ys: slice, xs: slice) -> np.ndarray:
    crop = img[ys, xs]
    if crop.size == 0:
        return np.zeros((max(1, ys.stop - ys.start), max(1, xs.stop - xs.start)), dtype=float)
    p1, p99 = np.percentile(crop, [1, 99])
    den = max(1e-9, float(p99 - p1))
    return np.clip((crop - p1) / den, 0.0, 1.0)


def _draw_base_overlay(
    ax: plt.Axes,
    img: np.ndarray,
    ys: slice,
    xs: slice,
    *,
    bud_mask: np.ndarray | None,
    cand_mask: np.ndarray | None,
    title: str,
) -> None:
    ax.imshow(_normalize_crop(img, ys, xs), cmap="gray")
    if cand_mask is not None:
        cm = cand_mask[ys, xs]
        ax.imshow(np.where(cm, 1.0, np.nan), cmap="Blues", alpha=0.16, vmin=0, vmax=1)
        if np.any(cm):
            ax.contour(np.where(cm, 1.0, 0.0), levels=[0.5], colors=["cyan"], linewidths=1.5)
    if bud_mask is not None:
        bm = bud_mask[ys, xs]
        ax.imshow(np.where(bm, 1.0, np.nan), cmap="magma", alpha=0.22, vmin=0, vmax=1)
        if np.any(bm):
            ax.contour(np.where(bm, 1.0, 0.0), levels=[0.5], colors=["magenta"], linewidths=1.6)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def _render_contact_geometry(
    *,
    out_path: Path,
    row: Mapping[str, Any],
    cache: MovieCache,
    pad: int,
) -> None:
    event_id = int(row["event_id"])
    cell_id = int(row["candidate_cell_id"])
    feature = str(row["feature"])
    data = cache.data
    bud_insts = iv2.event_bud_instances(data, event_id)
    if not bud_insts:
        raise RuntimeError("No bud instances for event.")
    bud_by_frame = {inst.frame: inst for inst in bud_insts}
    t_birth = min(bud_by_frame)
    frames = [max(0, t_birth - 1), t_birth, t_birth + 1]
    b_birth = iv2.get_bud_mask_at(data, bud_by_frame, t_birth)
    c_birth = iv2.get_cell_mask_at(data, cache.cell_by_key, t_birth, cell_id)
    h, w = data.image_shape_hw
    ys, xs = _crop_box_many([b_birth, c_birth], h, w, pad)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for i, frame in enumerate(frames):
        idx = _frame_to_index(frame, data.image.shape[0]) if data.image is not None else None
        img = data.image[idx] if (data.image is not None and idx is not None) else np.zeros((h, w), dtype=float)
        bmask = iv2.get_bud_mask_at(data, bud_by_frame, frame)
        cmask = iv2.get_cell_mask_at(data, cache.cell_by_key, frame, cell_id)
        _draw_base_overlay(axes[i], img, ys, xs, bud_mask=bmask, cand_mask=cmask, title=f"frame={frame}")
        if frame == t_birth and bmask is not None and cmask is not None:
            bcent = iv2.mask_centroid(bmask)
            p = iv2.nearest_boundary_point(bcent, cmask) if bcent is not None else None
            if bcent is not None:
                axes[i].scatter([bcent[1] - xs.start], [bcent[0] - ys.start], c="yellow", s=18)
            if p is not None and bcent is not None:
                axes[i].plot(
                    [bcent[1] - xs.start, p[1] - xs.start],
                    [bcent[0] - ys.start, p[0] - ys.start],
                    color="yellow",
                    lw=1.3,
                )
            if cmask is not None:
                band = iv2.boundary_band(cmask)
                axes[i].imshow(np.where(band[ys, xs], 1.0, np.nan), cmap="Greens", alpha=0.15, vmin=0, vmax=1)
    fig.suptitle(
        f"{row['movie']} event={event_id} cand={cell_id} {feature}={_safe_float(row['feature_value']):.4f}",
        fontsize=10,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _render_motion(
    *,
    out_path: Path,
    row: Mapping[str, Any],
    cache: MovieCache,
    pad: int,
) -> None:
    event_id = int(row["event_id"])
    cell_id = int(row["candidate_cell_id"])
    feature = str(row["feature"])
    data = cache.data
    bud_insts = iv2.event_bud_instances(data, event_id)
    if not bud_insts:
        raise RuntimeError("No bud instances for event.")
    bud_by_frame = {inst.frame: inst for inst in bud_insts}
    t_birth = min(bud_by_frame)
    motion_future = int(cache.interp_cfg.get("motion_future_frames", 3))
    final_frame = t_birth + motion_future
    h, w = data.image_shape_hw
    b_birth = iv2.get_bud_mask_at(data, bud_by_frame, t_birth)
    c_birth = iv2.get_cell_mask_at(data, cache.cell_by_key, t_birth, cell_id)
    ys, xs = _crop_box_many([b_birth, c_birth], h, w, pad)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for i, frame in enumerate([t_birth, final_frame]):
        idx = _frame_to_index(frame, data.image.shape[0]) if data.image is not None else None
        img = data.image[idx] if (data.image is not None and idx is not None) else np.zeros((h, w), dtype=float)
        bmask = iv2.get_bud_mask_at(data, bud_by_frame, frame)
        cmask = iv2.get_cell_mask_at(data, cache.cell_by_key, frame, cell_id)
        _draw_base_overlay(axes[i], img, ys, xs, bud_mask=bmask, cand_mask=cmask, title=f"frame={frame}")

    ax = axes[2]
    idx = _frame_to_index(t_birth, data.image.shape[0]) if data.image is not None else None
    img = data.image[idx] if (data.image is not None and idx is not None) else np.zeros((h, w), dtype=float)
    _draw_base_overlay(ax, img, ys, xs, bud_mask=b_birth, cand_mask=c_birth, title="motion vectors")
    motion_frames = list(range(t_birth, final_frame + 1))
    bcentroids = iv2.centroid_series_for_masks([iv2.get_bud_mask_at(data, bud_by_frame, f) for f in motion_frames])
    ccentroids = iv2.centroid_series_for_masks(
        [iv2.get_cell_mask_at(data, cache.cell_by_key, f, cell_id) for f in motion_frames]
    )
    vb, vb_ok = iv2.motion_vector_from_centroids(bcentroids)
    vc, vc_ok = iv2.motion_vector_from_centroids(ccentroids)
    if b_birth is not None and c_birth is not None and vb_ok and vc_ok:
        b0 = iv2.mask_centroid(b_birth)
        c0 = iv2.mask_centroid(c_birth)
        if b0 is not None and c0 is not None:
            vr = vb - vc
            _, nvec = iv2.local_boundary_normal_toward_bud(c_birth, b0)
            ax.arrow(
                b0[1] - xs.start,
                b0[0] - ys.start,
                vb[1],
                vb[0],
                color="magenta",
                width=0.25,
                length_includes_head=True,
            )
            ax.arrow(
                c0[1] - xs.start,
                c0[0] - ys.start,
                vc[1],
                vc[0],
                color="cyan",
                width=0.25,
                length_includes_head=True,
            )
            ax.arrow(
                b0[1] - xs.start,
                b0[0] - ys.start,
                vr[1],
                vr[0],
                color="yellow",
                width=0.25,
                length_includes_head=True,
            )
            ax.arrow(
                b0[1] - xs.start,
                b0[0] - ys.start,
                nvec[1] * 14.0,
                nvec[0] * 14.0,
                color="lime",
                width=0.25,
                length_includes_head=True,
            )
    fig.suptitle(
        f"{row['movie']} event={event_id} cand={cell_id} {feature}={_safe_float(row['feature_value']):.4f}",
        fontsize=10,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _render_neck(
    *,
    out_path: Path,
    row: Mapping[str, Any],
    cache: MovieCache,
    pad: int,
) -> None:
    event_id = int(row["event_id"])
    cell_id = int(row["candidate_cell_id"])
    feature = str(row["feature"])
    data = cache.data
    bud_insts = iv2.event_bud_instances(data, event_id)
    if not bud_insts:
        raise RuntimeError("No bud instances for event.")
    bud_by_frame = {inst.frame: inst for inst in bud_insts}
    t_birth = min(bud_by_frame)
    h, w = data.image_shape_hw
    b_birth = iv2.get_bud_mask_at(data, bud_by_frame, t_birth)
    c_birth = iv2.get_cell_mask_at(data, cache.cell_by_key, t_birth, cell_id)
    ys, xs = _crop_box_many([b_birth, c_birth], h, w, pad)
    idx = _frame_to_index(t_birth, data.image.shape[0]) if data.image is not None else None
    img = data.image[idx] if (data.image is not None and idx is not None) else np.zeros((h, w), dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    _draw_base_overlay(axes[0], img, ys, xs, bud_mask=b_birth, cand_mask=c_birth, title=f"birth frame={t_birth}")
    _draw_base_overlay(axes[1], img, ys, xs, bud_mask=b_birth, cand_mask=c_birth, title="corridor illustration + blockers")
    if b_birth is not None and c_birth is not None:
        bcent = iv2.mask_centroid(b_birth)
        if bcent is not None:
            boundary, normal = iv2.local_boundary_normal_toward_bud(c_birth, bcent)
            if boundary is not None and np.linalg.norm(normal) > 1e-9:
                inner = float(cache.interp_cfg.get("neck_corridor_inner_px", 5.0))
                outer = float(cache.interp_cfg.get("neck_corridor_outer_px", 8.0))
                start = boundary - inner * normal
                end = boundary + outer * normal
                axes[1].plot(
                    [start[1] - xs.start, end[1] - xs.start],
                    [start[0] - ys.start, end[0] - ys.start],
                    color="yellow",
                    lw=2.0,
                )
                blockers = iv2.union_other_cell_masks(data, cache.cell_by_key, t_birth, exclude_cell_ids=[cell_id])
                blockers = blockers & ~(b_birth if b_birth is not None else False)
                axes[1].imshow(np.where(blockers[ys, xs], 1.0, np.nan), cmap="Reds", alpha=0.20, vmin=0, vmax=1)
    fig.suptitle(
        f"{row['movie']} event={event_id} cand={cell_id} {feature}={_safe_float(row['feature_value']):.4f} (illustrative corridor view)",
        fontsize=10,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _render_deformation(
    *,
    out_path: Path,
    row: Mapping[str, Any],
    cache: MovieCache,
    pad: int,
) -> None:
    event_id = int(row["event_id"])
    cell_id = int(row["candidate_cell_id"])
    feature = str(row["feature"])
    data = cache.data
    bud_insts = iv2.event_bud_instances(data, event_id)
    if not bud_insts:
        raise RuntimeError("No bud instances for event.")
    bud_by_frame = {inst.frame: inst for inst in bud_insts}
    t_birth = min(bud_by_frame)
    pre = max(0, t_birth - int(cache.interp_cfg.get("deformation_pre_frames", 4)))
    early = t_birth + int(cache.interp_cfg.get("deformation_post_frames", 4))
    frames = [pre, t_birth, early]
    h, w = data.image_shape_hw
    b_birth = iv2.get_bud_mask_at(data, bud_by_frame, t_birth)
    c_birth = iv2.get_cell_mask_at(data, cache.cell_by_key, t_birth, cell_id)
    birth_cent = iv2.mask_centroid(c_birth) if c_birth is not None else None
    birth_bud_cent = iv2.mask_centroid(b_birth) if b_birth is not None else None
    birth_bud_site_angle: float | None = None
    if birth_cent is not None and birth_bud_cent is not None:
        birth_bud_site_angle = float(math.atan2(float((birth_bud_cent - birth_cent)[0]), float((birth_bud_cent - birth_cent)[1])))
    ys, xs = _crop_box_many([b_birth, c_birth], h, w, pad)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for i, frame in enumerate(frames):
        ax = axes.flat[i]
        idx = _frame_to_index(frame, data.image.shape[0]) if data.image is not None else None
        img = data.image[idx] if (data.image is not None and idx is not None) else np.zeros((h, w), dtype=float)
        bmask = iv2.get_bud_mask_at(data, bud_by_frame, frame)
        cmask = iv2.get_cell_mask_at(data, cache.cell_by_key, frame, cell_id)
        _draw_base_overlay(ax, img, ys, xs, bud_mask=bmask, cand_mask=cmask, title=f"frame={frame}")
        if cmask is not None:
            cent = iv2.mask_centroid(cmask)
            if cent is not None and birth_bud_site_angle is not None:
                theta = math.degrees(birth_bud_site_angle)
                half = float(cache.interp_cfg.get("deformation_sector_half_angle_deg", 45.0))
                wedge = Wedge(
                    (cent[1] - xs.start, cent[0] - ys.start),
                    24.0,
                    theta - half,
                    theta + half,
                    facecolor="yellow",
                    alpha=0.18,
                    edgecolor="yellow",
                    lw=1.1,
                )
                ax.add_patch(wedge)
                arrow_len = 24.0
                dir_y = math.sin(birth_bud_site_angle)
                dir_x = math.cos(birth_bud_site_angle)
                ax.plot(
                    [cent[1] - xs.start, cent[1] - xs.start + arrow_len * dir_x],
                    [cent[0] - ys.start, cent[0] - ys.start + arrow_len * dir_y],
                    color="yellow",
                    lw=1.3,
                )

    ax_trace = axes[1, 1]
    deform_series = {"frame": [], "deform_local": [], "roughness_local": [], "axis_alignment": [], "bud_area": []}
    for frame in range(pre, early + 1):
        cmask = iv2.get_cell_mask_at(data, cache.cell_by_key, frame, cell_id)
        bmask = iv2.get_bud_mask_at(data, bud_by_frame, frame)
        deform_val = float("nan")
        rough_val = float("nan")
        axis_align = float("nan")
        bud_area = float(bmask.sum()) if bmask is not None else 0.0
        if cmask is not None and birth_bud_site_angle is not None:
                radial = iv2.boundary_radial_deformation_stats(
                    cmask,
                    bud_site_angle_rad=birth_bud_site_angle,
                    sector_half_angle_deg=float(cache.interp_cfg.get("deformation_sector_half_angle_deg", 45.0)),
                    min_sector_pixels=int(cache.interp_cfg.get("deformation_min_sector_boundary_pixels", 5)),
                    min_reference_pixels=int(cache.interp_cfg.get("deformation_min_reference_boundary_pixels", 12)),
                )
                deform_val = float(radial.get("deform_local", float("nan")))
                rough_val = float(radial.get("roughness_local", float("nan")))
                axis = iv2.mask_axis_properties(cmask)
                axis_align = float(iv2.major_axis_alignment_to_bud(axis["orientation_rad"], birth_bud_site_angle))
        deform_series["frame"].append(frame)
        deform_series["deform_local"].append(deform_val)
        deform_series["roughness_local"].append(rough_val)
        deform_series["axis_alignment"].append(axis_align)
        deform_series["bud_area"].append(bud_area)

    bud_area_arr = np.asarray(deform_series["bud_area"], dtype=float)
    if np.any(np.isfinite(bud_area_arr)):
        max_area = float(np.nanmax(bud_area_arr))
        bud_area_norm = (bud_area_arr / max(1e-9, max_area)).tolist()
    else:
        bud_area_norm = [float("nan")] * len(deform_series["bud_area"])

    ax_trace.plot(deform_series["frame"], deform_series["deform_local"], color="yellow", label="deform_local")
    ax_trace.plot(deform_series["frame"], deform_series["roughness_local"], color="red", label="roughness_local")
    ax_trace.plot(deform_series["frame"], deform_series["axis_alignment"], color="cyan", label="axis_alignment")
    ax_trace.plot(deform_series["frame"], bud_area_norm, color="magenta", label="bud_area_norm")
    ax_trace.set_title("Temporal deformation traces", fontsize=9)
    ax_trace.grid(True, alpha=0.25)
    ax_trace.legend(loc="best", fontsize=7)

    fig.suptitle(
        f"{row['movie']} event={event_id} cand={cell_id} {feature}={_safe_float(row['feature_value']):.4f}",
        fontsize=10,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _render_plausibility_distribution(
    *,
    out_path: Path,
    row: Mapping[str, Any],
    feature_df: pd.DataFrame,
) -> None:
    feature = str(row["feature"])
    vals = pd.to_numeric(feature_df.get(feature), errors="coerce")
    y = pd.to_numeric(feature_df.get("is_manual_mother"), errors="coerce").fillna(0).astype(int)
    true_vals = vals[y == 1].dropna().to_numpy(dtype=float)
    false_vals = vals[y == 0].dropna().to_numpy(dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
    bins = 30
    if true_vals.size:
        axes[0].hist(true_vals, bins=bins, alpha=0.55, color="lime", label="true mother")
    if false_vals.size:
        axes[0].hist(false_vals, bins=bins, alpha=0.55, color="cyan", label="non-mother")
    axes[0].set_title(f"{feature} distribution", fontsize=9)
    axes[0].legend(loc="best", fontsize=7)
    axes[0].grid(True, alpha=0.25)
    axes[1].boxplot(
        [true_vals if true_vals.size else np.array([np.nan]), false_vals if false_vals.size else np.array([np.nan])],
        labels=["true", "non"],
    )
    axes[1].set_title("Boxplot", fontsize=9)
    axes[1].grid(True, alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _render_one_example(
    *,
    row: Mapping[str, Any],
    out_path: Path,
    cache: MovieCache,
    pad: int,
    feature_df: pd.DataFrame,
) -> None:
    family = str(row["family"])
    if family == "contact_geometry":
        _render_contact_geometry(out_path=out_path, row=row, cache=cache, pad=pad)
        return
    if family == "motion":
        _render_motion(out_path=out_path, row=row, cache=cache, pad=pad)
        return
    if family == "image_neck":
        _render_neck(out_path=out_path, row=row, cache=cache, pad=pad)
        return
    if family == "candidate_deformation":
        _render_deformation(out_path=out_path, row=row, cache=cache, pad=pad)
        return
    _render_plausibility_distribution(out_path=out_path, row=row, feature_df=feature_df)


def _update_render_result(selected: pd.DataFrame, idx: int, *, ok: bool, out_path: Path, error: str = "") -> None:
    selected.at[idx, "render_status"] = "ok" if ok else "error"
    selected.at[idx, "render_path"] = str(out_path) if ok else ""
    selected.at[idx, "render_error"] = error


def _load_movie_cache(cfg: Mapping[str, Any], movie: str) -> MovieCache:
    raw_movies = cfg.get("raw_movies", {})
    if movie not in raw_movies:
        raise KeyError(f"Movie {movie!r} missing in config raw_movies")
    data = iv2.load_movie_data(movie, raw_movies[movie], cfg)
    cell_by_key = iv2.build_instances_by_frame_and_id(data.cell_regions, data.cell_masks, "cell_id")
    return MovieCache(data=data, cell_by_key=cell_by_key, interp_cfg=iv2.merged_interpretable_config(cfg))


def _family_output_dir(out_root: Path, family: str) -> Path:
    return out_root / family


def render_examples(
    *,
    cfg: Mapping[str, Any],
    selected: pd.DataFrame,
    out_root: Path,
    pad: int,
    feature_df: pd.DataFrame,
) -> pd.DataFrame:
    caches: dict[str, MovieCache] = {}
    for idx, row in selected.iterrows():
        movie = str(row["movie"])
        family = str(row["family"])
        feature = str(row["feature"])
        ex_class = str(row["example_class"])
        out_path = _family_output_dir(out_root, family) / feature / f"{ex_class}.png"
        try:
            if movie not in caches:
                caches[movie] = _load_movie_cache(cfg, movie)
            _render_one_example(
                row=row,
                out_path=out_path,
                cache=caches[movie],
                pad=pad,
                feature_df=feature_df,
            )
            _update_render_result(selected, idx, ok=True, out_path=out_path)
        except Exception as exc:  # pylint: disable=broad-except
            _update_render_result(selected, idx, ok=False, out_path=out_path, error=str(exc))
    return selected


def _alignment_note(family: str) -> str:
    if family == "contact_geometry":
        return (
            "Aligned with feature intent: overlays show bud-candidate boundary proximity/contact cues. "
            "Difference: panel is per-frame illustrative, while some features aggregate multiple early/lifetime frames."
        )
    if family == "motion":
        return (
            "Aligned with feature intent: shows bud/candidate displacements, relative motion, and local boundary normal. "
            "Difference: exact feature values use robust centroid-window aggregation and cosine projections."
        )
    if family == "image_neck":
        return (
            "Aligned with feature intent: highlights corridor direction and occluding cells. "
            "Difference: this is an illustrative corridor view and does not fully reproduce reference-sector cost sampling."
        )
    if family == "candidate_deformation":
        return (
            "Aligned with feature intent: uses fixed birth-frame bud-site sector, deformation traces, and bud-direction alignment. "
            "Difference: diagnostic traces are simplified compared with full feature-engineering summaries."
        )
    if family == "mother_plausibility":
        return (
            "Aligned with feature intent: uses distribution plots for scalar priors. "
            "Difference: no direct image cue is claimed; these are contextual priors."
        )
    return "Diagnostic rendering for this family is illustrative and may simplify full feature computation details."


def write_feature_folder_descriptions(selected: pd.DataFrame, out_root: Path) -> None:
    rendered = selected[selected["render_status"] == "ok"].copy()
    if rendered.empty:
        return
    pairs = rendered[["family", "feature"]].drop_duplicates()
    for _, row in pairs.iterrows():
        family = str(row["family"])
        feature = str(row["feature"])
        meta = FOCUSED_FEATURE_METADATA.get(feature, {})
        text = [
            f"# `{feature}` Visual Description",
            "",
            f"- Family: `{family}`",
            f"- What is displayed: {meta.get('recommended_panel', 'Feature-family diagnostic panel.')}",
            f"- Feature intent: {meta.get('what_is_measured', 'See feature specification.')}",
            f"- Expected true-mother cue: {meta.get('visual_cue_true_mother', 'Higher support for true mothers.')}",
            f"- Expected non-mother cue: {meta.get('visual_cue_nonmother', 'Lower or contradictory support for non-mothers.')}",
            f"- Alignment note: {_alignment_note(family)}",
            "",
        ]
        desc_path = out_root / family / feature / "feature_visual_description.md"
        desc_path.parent.mkdir(parents=True, exist_ok=True)
        desc_path.write_text("\n".join(text), encoding="utf-8")


def _make_summary_grid(
    *,
    selected: pd.DataFrame,
    family: str,
    out_path: Path,
    preferred_features: list[str] | None = None,
) -> None:
    wanted = [
        "good_true_mother",
        "average_true_mother",
        "bad_true_mother",
        "strong_false_positive_nonmother",
    ]
    sub = selected[(selected["family"] == family) & (selected["render_status"] == "ok")].copy()
    if sub.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for i, cls in enumerate(wanted):
        ax = axes.flat[i]
        rows = sub[sub["example_class"] == cls]
        if rows.empty:
            ax.axis("off")
            ax.set_title(f"{cls} (missing)", fontsize=9)
            continue
        preferred = preferred_features or [SUMMARY_REPRESENTATIVE_FEATURE.get(family, "")]
        rows = rows.copy()
        rows["_preferred"] = rows["feature"].astype(str).isin([str(x) for x in preferred]).astype(int)
        rows["_priority_rank"] = rows["feature"].astype(str).map(_priority_rank)
        rows = rows.sort_values(
            by=["_preferred", "_priority_rank", "feature", "movie", "event_id", "candidate_cell_id"],
            ascending=[False, True, True, True, True, True],
        )
        item = rows.iloc[0]
        img = plt.imread(str(item["render_path"]))
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(
            f"{cls}\n{item['feature']} | {item['movie']} e{int(item['event_id'])} c{int(item['candidate_cell_id'])}",
            fontsize=8,
        )
    fig.suptitle(f"{family} thesis examples", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def write_thesis_summary_grids(selected: pd.DataFrame, out_root: Path, *, focused_mode: bool = False) -> None:
    contact_name = "thesis_contact_panel.png" if focused_mode else "thesis_contact_examples.png"
    motion_name = "thesis_motion_panel.png" if focused_mode else "thesis_motion_examples.png"
    neck_name = "thesis_neck_panel.png" if focused_mode else "thesis_neck_examples.png"
    deform_name = "thesis_deformation_panel.png" if focused_mode else "thesis_deformation_examples.png"
    _make_summary_grid(
        selected=selected,
        family="contact_geometry",
        out_path=out_root / contact_name,
        preferred_features=FOCUSED_THESIS_FEATURES.get("contact_geometry") if focused_mode else None,
    )
    _make_summary_grid(
        selected=selected,
        family="motion",
        out_path=out_root / motion_name,
        preferred_features=FOCUSED_THESIS_FEATURES.get("motion") if focused_mode else None,
    )
    _make_summary_grid(
        selected=selected,
        family="image_neck",
        out_path=out_root / neck_name,
        preferred_features=FOCUSED_THESIS_FEATURES.get("image_neck") if focused_mode else None,
    )
    _make_summary_grid(
        selected=selected,
        family="candidate_deformation",
        out_path=out_root / deform_name,
        preferred_features=FOCUSED_THESIS_FEATURES.get("candidate_deformation") if focused_mode else None,
    )
    # Preserve broad-mode filenames for backwards compatibility.
    if focused_mode:
        for src, dst in [
            (contact_name, "thesis_contact_examples.png"),
            (motion_name, "thesis_motion_examples.png"),
            (neck_name, "thesis_neck_examples.png"),
            (deform_name, "thesis_deformation_examples.png"),
        ]:
            src_path = out_root / src
            if src_path.exists():
                (out_root / dst).write_bytes(src_path.read_bytes())


def main() -> None:
    args = parse_args()
    out_root = args.out
    out_root.mkdir(parents=True, exist_ok=True)

    cfg = iv2.load_config(args.config)
    candidates = pd.read_csv(args.candidates)

    stable_features = get_feature_set(str(args.feature_set), available_columns=candidates.columns)
    if args.focused_thesis_features:
        focused = [f for f in _flatten_focused_features() if f in stable_features]
        stable_features = focused
        if not stable_features:
            raise RuntimeError("Focused thesis mode resolved no available curated features in candidate table.")

    audit = build_feature_visual_audit(stable_features)
    audit_name = "focused_feature_visual_audit.csv" if args.focused_thesis_features else "feature_visual_audit_table.csv"
    audit.to_csv(out_root / audit_name, index=False)
    if args.focused_thesis_features:
        # Keep legacy broad filename available for downstream scripts.
        audit.to_csv(out_root / "feature_visual_audit_table.csv", index=False)
        expl = build_focused_feature_explanations(stable_features)
        write_focused_explanations(expl, out_root)
        # Alias requested in some prompts.
        (out_root / "thesis_feature_explanation.md").write_text(
            (out_root / "focused_feature_explanations.md").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        write_thesis_visual_guide(out_root)

    selected = select_examples(
        candidates,
        stable_features=stable_features,
        examples_per_feature=int(args.examples_per_feature),
    )
    if selected.empty:
        raise RuntimeError("No examples selected. Check candidates and event_has_manual labels.")

    selected = render_examples(
        cfg=cfg,
        selected=selected,
        out_root=out_root,
        pad=int(args.crop_padding_px),
        feature_df=candidates,
    )
    selected_name = "focused_selected_examples.csv" if args.focused_thesis_features else "selected_examples.csv"
    selected.to_csv(out_root / selected_name, index=False)
    if args.focused_thesis_features:
        selected.to_csv(out_root / "selected_examples.csv", index=False)
    write_feature_folder_descriptions(selected, out_root)
    write_thesis_summary_grids(selected, out_root, focused_mode=bool(args.focused_thesis_features))

    print(f"Wrote audit table: {out_root / audit_name}")
    print(f"Wrote selected examples: {out_root / selected_name}")
    if args.focused_thesis_features:
        print(f"Wrote focused explanations: {out_root / 'focused_feature_explanations.csv'}")
        print(f"Wrote focused guide: {out_root / 'thesis_visual_guide.md'}")
    print(f"Wrote thesis grids under: {out_root}")


if __name__ == "__main__":
    main()

