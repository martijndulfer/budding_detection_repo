"""Masked temporal coupling features for bud–candidate pairs (simple pilot experiment)."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from pipeline.bud_candidate_pair_temporal_average import _pair_crop_slices
from pipeline.candidate_neighbourhood_movie import plan_candidate_neighbourhood
from pipeline.lineages.mother_assignment.features import interpretable_v2 as iv2

logger = logging.getLogger(__name__)

PAIR_COUPLING_FEATURE_COLUMNS: tuple[str, ...] = (
    "pair_fg_deriv_energy",
    "pair_bud_cand_deriv_corr",
    "pair_bud_cand_mean_corr",
)

COLOR_BUD = "#e63946"
COLOR_FOCAL = "#00b4d8"


def _frame_to_index(frame: int, n_frames: int) -> int | None:
    frame = int(frame)
    if 0 <= frame < n_frames:
        return frame
    if 0 <= frame - 1 < n_frames:
        return frame - 1
    return None


def _normalize_image(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    if arr.size == 0:
        return arr
    p1, p99 = np.percentile(arr, [1, 99])
    den = max(1e-9, float(p99 - p1))
    return np.clip((arr - p1) / den, 0.0, 1.0)


def _dilated_union(bud: np.ndarray | None, candidate: np.ndarray | None, *, dilate_px: int) -> np.ndarray:
    h = w = 0
    if bud is not None:
        h, w = bud.shape
    elif candidate is not None:
        h, w = candidate.shape
    if h == 0:
        return np.zeros((1, 1), dtype=bool)
    union = np.zeros((h, w), dtype=bool)
    if bud is not None:
        union |= bud.astype(bool)
    if candidate is not None:
        union |= candidate.astype(bool)
    if not union.any():
        return union
    iters = max(1, int(dilate_px))
    return ndi.binary_dilation(union, iterations=iters)


def _region_mean(image: np.ndarray, mask: np.ndarray | None) -> float:
    if mask is None or not np.any(mask):
        return float("nan")
    vals = image[mask.astype(bool)]
    if vals.size == 0:
        return float("nan")
    return float(np.mean(vals))


def _masked_mean_abs_diff(image_a: np.ndarray, image_b: np.ndarray, foreground: np.ndarray) -> float:
    diff = np.abs(image_b.astype(np.float32) - image_a.astype(np.float32))
    fg = foreground.astype(bool)
    if not fg.any():
        return 0.0
    return float(np.mean(diff[fg]))


def birth_bud_overlap_frac_of_cell(
    data: iv2.MovieData,
    *,
    event_id: int,
    candidate_cell_id: int,
    t_birth: int,
) -> float:
    """Fraction of candidate mask pixels overlapping the bud at birth.

    Values near 1.0 indicate a cell track that lies inside the bud (not a mother).
    """
    bud_by_frame = {inst.frame: inst for inst in iv2.event_bud_instances(data, int(event_id))}
    cell_by_key = iv2.build_instances_by_frame_and_id(data.cell_regions, data.cell_masks, "cell_id")
    bud_mask = iv2.get_bud_mask_at(data, bud_by_frame, int(t_birth))
    cand_mask = iv2.get_cell_mask_at(data, cell_by_key, int(t_birth), int(candidate_cell_id))
    if cand_mask is None or cand_mask.sum() <= 0:
        return 0.0
    if bud_mask is None or bud_mask.sum() <= 0:
        return 0.0
    inter = float((bud_mask.astype(bool) & cand_mask.astype(bool)).sum())
    return inter / float(cand_mask.sum())


@dataclass(frozen=True)
class PairMaskedCouplingResult:
    movie: str
    event_id: int
    candidate_cell_id: int
    candidate_generation_rank: int
    is_manual_mother: bool
    t_birth: int
    frame_lo: int
    frame_hi: int
    n_frames_used: int
    crop_y0: int
    crop_y1: int
    crop_x0: int
    crop_x1: int
    pair_fg_deriv_energy: float
    pair_bud_cand_deriv_corr: float
    pair_bud_cand_mean_corr: float
    birth_bud_overlap_frac_cell: float
    mean_abs_diff_map_path: str
    diff_map_png_path: str


def compute_pair_masked_temporal_coupling(
    data: iv2.MovieData,
    *,
    event_id: int,
    candidate_cell_id: int,
    frame_lo: int,
    frame_hi: int,
    t_birth: int,
    crop_pad: int = 28,
    dilate_px: int = 3,
    min_corr_frames: int = 4,
) -> tuple[
    dict[str, float],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    slice,
    slice,
    int,
]:
    """Return features, mean |dI/dt| map, display mean, bud/cand/fg viz masks, crop slices."""
    if data.image is None:
        raise ValueError(f"No image stack loaded for movie={data.movie!r}")

    bud_by_frame = {inst.frame: inst for inst in iv2.event_bud_instances(data, event_id)}
    if not bud_by_frame:
        raise ValueError(f"No bud instances for event_id={event_id}")

    cell_by_key = iv2.build_instances_by_frame_and_id(data.cell_regions, data.cell_masks, "cell_id")
    crop_ys, crop_xs = _pair_crop_slices(
        data,
        bud_by_frame=bud_by_frame,
        cell_by_key=cell_by_key,
        candidate_cell_id=int(candidate_cell_id),
        frame_lo=int(frame_lo),
        frame_hi=int(frame_hi),
        crop_pad=int(crop_pad),
    )

    birth_bud_full = iv2.get_bud_mask_at(data, bud_by_frame, int(t_birth))
    stack = np.asarray(data.image)
    n_movie_frames = int(stack.shape[0])

    frame_indices: list[int] = []
    norm_crops: list[np.ndarray] = []
    bud_masks: list[np.ndarray] = []
    cand_masks: list[np.ndarray] = []
    fg_masks: list[np.ndarray] = []

    for frame in range(int(frame_lo), int(frame_hi) + 1):
        idx = _frame_to_index(frame, n_movie_frames)
        if idx is None:
            continue
        crop = np.asarray(stack[idx], dtype=np.float32)[crop_ys, crop_xs]
        norm = _normalize_image(crop)

        if int(frame) >= int(t_birth):
            bud_full = iv2.get_bud_mask_at(data, bud_by_frame, int(frame))
        else:
            bud_full = birth_bud_full
        cand_full = iv2.get_cell_mask_at(data, cell_by_key, int(frame), int(candidate_cell_id))

        bud_crop = bud_full[crop_ys, crop_xs] if bud_full is not None else np.zeros_like(norm, dtype=bool)
        cand_crop = cand_full[crop_ys, crop_xs] if cand_full is not None else np.zeros_like(norm, dtype=bool)
        fg_crop = _dilated_union(bud_crop, cand_crop, dilate_px=int(dilate_px))

        frame_indices.append(int(frame))
        norm_crops.append(norm)
        bud_masks.append(bud_crop.astype(bool))
        cand_masks.append(cand_crop.astype(bool))
        fg_masks.append(fg_crop)

    if len(norm_crops) < 2:
        zero = {c: 0.0 for c in PAIR_COUPLING_FEATURE_COLUMNS}
        empty = np.zeros(norm_crops[0].shape if norm_crops else (1, 1), dtype=np.float32)
        return zero, empty, empty, empty, empty, empty, crop_ys, crop_xs, len(norm_crops)

    h, w = norm_crops[0].shape
    diff_accum = np.zeros((h, w), dtype=np.float64)
    diff_count = np.zeros((h, w), dtype=np.int32)
    deriv_fg: list[float] = []
    bud_deriv: list[float] = []
    cand_deriv: list[float] = []
    bud_mean: list[float] = []
    cand_mean: list[float] = []

    for i in range(1, len(norm_crops)):
        diff = np.abs(norm_crops[i] - norm_crops[i - 1])
        fg = fg_masks[i]
        diff_accum[fg] += diff[fg]
        diff_count[fg] += 1

        deriv_fg.append(_masked_mean_abs_diff(norm_crops[i - 1], norm_crops[i], fg))
        bud_deriv.append(_masked_mean_abs_diff(norm_crops[i - 1], norm_crops[i], bud_masks[i]))
        cand_deriv.append(_masked_mean_abs_diff(norm_crops[i - 1], norm_crops[i], cand_masks[i]))

    for i in range(len(norm_crops)):
        bud_mean.append(_region_mean(norm_crops[i], bud_masks[i]))
        cand_mean.append(_region_mean(norm_crops[i], cand_masks[i]))

    valid_diff = diff_count > 0
    mean_abs_diff = np.zeros((h, w), dtype=np.float32)
    mean_abs_diff[valid_diff] = (diff_accum[valid_diff] / diff_count[valid_diff]).astype(np.float32)

    pair_fg_deriv_energy = float(np.mean(deriv_fg)) if deriv_fg else 0.0
    deriv_corr, _ = iv2.safe_corr(bud_deriv, cand_deriv, min_n=int(min_corr_frames))
    mean_corr, _ = iv2.safe_corr(bud_mean, cand_mean, min_n=int(min_corr_frames))

    display_mean = np.mean(np.stack(norm_crops, axis=0), axis=0).astype(np.float32)
    bud_viz = np.any(np.stack(bud_masks, axis=0), axis=0)
    cand_viz = np.any(np.stack(cand_masks, axis=0), axis=0)
    fg_viz = np.any(np.stack(fg_masks, axis=0), axis=0)

    features = {
        "pair_fg_deriv_energy": pair_fg_deriv_energy,
        "pair_bud_cand_deriv_corr": float(deriv_corr),
        "pair_bud_cand_mean_corr": float(mean_corr),
    }
    return (
        features,
        mean_abs_diff,
        display_mean,
        bud_viz,
        cand_viz,
        fg_viz,
        crop_ys,
        crop_xs,
        len(norm_crops),
    )


def _draw_contour(ax: plt.Axes, mask: np.ndarray, color: str, *, linewidth: float) -> None:
    if not np.any(mask):
        return
    ax.contour(np.where(mask, 1.0, 0.0), levels=[0.5], colors=[color], linewidths=linewidth)


def save_diff_map_figure(
    *,
    mean_abs_diff: np.ndarray,
    display_mean: np.ndarray,
    foreground: np.ndarray,
    bud_mask: np.ndarray,
    candidate_mask: np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    diff_show = np.ma.masked_where(~foreground.astype(bool), mean_abs_diff)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4), dpi=150)
    axes[0].imshow(display_mean, cmap="gray", vmin=0.0, vmax=1.0)
    _draw_contour(axes[0], bud_mask, COLOR_BUD, linewidth=1.5)
    _draw_contour(axes[0], candidate_mask, COLOR_FOCAL, linewidth=1.5)
    axes[0].set_title("mean intensity")
    axes[0].axis("off")

    im = axes[1].imshow(diff_show, cmap="magma", vmin=0.0)
    _draw_contour(axes[1], bud_mask, COLOR_BUD, linewidth=1.2)
    _draw_contour(axes[1], candidate_mask, COLOR_FOCAL, linewidth=1.2)
    axes[1].set_title("mean |frame diff| (foreground)")
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def _save_event_feature_montage(
    rows: Sequence[PairMaskedCouplingResult],
    *,
    out_path: Path,
    event_id: int,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    fig, axes = plt.subplots(n, 3, figsize=(9, 2.6 * n), dpi=140)
    if n == 1:
        axes = np.asarray([axes])

    feature_cols = list(PAIR_COUPLING_FEATURE_COLUMNS)
    for i, row in enumerate(rows):
        diff = np.load(row.mean_abs_diff_map_path)
        label = f"cell {row.candidate_cell_id}"
        if row.is_manual_mother:
            label += " *"
        axes[i, 0].imshow(diff, cmap="magma")
        axes[i, 0].set_title(f"{label}\nmean |ΔI| map")
        axes[i, 0].axis("off")

        vals = [getattr(row, col) for col in feature_cols]
        axes[i, 1].barh(feature_cols, vals, color=["#457b9d", "#e9c46a", "#2a9d8f"])
        axes[i, 1].set_xlim(-1.05, max(0.05, max(vals) * 1.2 + 0.05))
        axes[i, 1].set_title("features")
        axes[i, 1].tick_params(axis="y", labelsize=7)

        axes[i, 2].axis("off")
        axes[i, 2].text(
            0.0,
            0.8,
            f"rank {row.candidate_generation_rank}",
            fontsize=9,
            transform=axes[i, 2].transAxes,
        )
        axes[i, 2].text(
            0.0,
            0.55,
            f"frames {row.frame_lo}–{row.frame_hi}\nt_birth={row.t_birth}",
            fontsize=8,
            transform=axes[i, 2].transAxes,
        )
        for j, col in enumerate(feature_cols):
            axes[i, 2].text(
                0.0,
                0.35 - 0.12 * j,
                f"{col}: {getattr(row, col):.3f}",
                fontsize=8,
                transform=axes[i, 2].transAxes,
            )

    fig.suptitle(f"event {event_id}: masked temporal coupling", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out_path


def run_events_pair_masked_coupling(
    *,
    eval_dir: str | Path,
    event_ids: Sequence[int],
    movie_cfg: Mapping[str, str],
    output_dir: str | Path,
    top_candidates: int = 4,
    crop_pad: int = 28,
    pad_before: int = 8,
    pad_after: int = 0,
    dilate_px: int = 3,
    channel_index: int = 0,
    max_bud_overlap_frac_cell: float = 0.5,
) -> list[dict[str, Any]]:
    eval_dir = Path(eval_dir)
    output_dir = Path(output_dir)
    manifests: list[dict[str, Any]] = []
    shared_data: iv2.MovieData | None = None

    for event_id in event_ids:
        plan = plan_candidate_neighbourhood(
            eval_dir=eval_dir,
            event_id=int(event_id),
            top_candidates=int(top_candidates),
            pad_before=int(pad_before),
            pad_after=int(pad_after),
        )
        if shared_data is None or shared_data.movie != plan.movie:
            shared_data = iv2.load_movie_data(
                plan.movie,
                movie_cfg,
                {"image_channel_index": int(channel_index), "interpretable_features": {}},
            )

        candidates_csv = eval_dir / "lineages" / "interpretable_candidates.csv"
        if not candidates_csv.is_file():
            candidates_csv = eval_dir / "lineages" / "interpretable_candidates_unlabelled.csv"
        event_rows = pd.read_csv(candidates_csv)
        event_rows = event_rows.loc[event_rows["event_id"].astype(int) == int(event_id)].copy()
        if "candidate_generation_rank" in event_rows.columns:
            event_rows = event_rows.sort_values("candidate_generation_rank")
        event_rows = event_rows.drop_duplicates(subset=["candidate_cell_id"]).head(int(top_candidates))

        event_out = output_dir / f"{plan.movie}_event_{event_id:04d}"
        event_out.mkdir(parents=True, exist_ok=True)
        pair_results: list[PairMaskedCouplingResult] = []
        excluded: list[dict[str, Any]] = []

        for _, row in event_rows.iterrows():
            cid = int(row["candidate_cell_id"])
            rank = int(row.get("candidate_generation_rank", len(pair_results) + 1))
            is_manual = bool(int(row.get("is_manual_mother", 0) or 0))
            overlap_frac = birth_bud_overlap_frac_of_cell(
                shared_data,
                event_id=int(event_id),
                candidate_cell_id=cid,
                t_birth=int(plan.t_birth),
            )
            if overlap_frac >= float(max_bud_overlap_frac_cell):
                excluded.append(
                    {
                        "candidate_cell_id": cid,
                        "candidate_generation_rank": rank,
                        "birth_bud_overlap_frac_cell": overlap_frac,
                        "reason": "bud_contained_cell",
                    }
                )
                logger.info(
                    "event=%d skip candidate=%d (%.0f%% of cell mask inside bud at birth)",
                    event_id,
                    cid,
                    overlap_frac * 100.0,
                )
                continue

            features, mean_abs_diff, display_mean, bud_viz, cand_viz, fg_viz, crop_ys, crop_xs, n_used = (
                compute_pair_masked_temporal_coupling(
                    shared_data,
                    event_id=int(event_id),
                    candidate_cell_id=cid,
                    frame_lo=int(plan.frame_lo),
                    frame_hi=int(plan.frame_hi),
                    t_birth=int(plan.t_birth),
                    crop_pad=int(crop_pad),
                    dilate_px=int(dilate_px),
                )
            )

            stem = f"{plan.movie}_event_{int(event_id):04d}_rank{rank:02d}_cell{cid:03d}"
            npy_path = event_out / f"{stem}_mean_abs_diff.npy"
            png_path = event_out / f"{stem}_diff_map.png"
            np.save(npy_path, mean_abs_diff)

            title = f"event {event_id} · cell {cid} · rank {rank}"
            if is_manual:
                title += " *"
            save_diff_map_figure(
                mean_abs_diff=mean_abs_diff,
                display_mean=display_mean,
                foreground=fg_viz,
                bud_mask=bud_viz,
                candidate_mask=cand_viz,
                out_path=png_path,
                title=title,
            )

            pair_results.append(
                PairMaskedCouplingResult(
                    movie=plan.movie,
                    event_id=int(event_id),
                    candidate_cell_id=cid,
                    candidate_generation_rank=rank,
                    is_manual_mother=is_manual,
                    t_birth=int(plan.t_birth),
                    frame_lo=int(plan.frame_lo),
                    frame_hi=int(plan.frame_hi),
                    n_frames_used=n_used,
                    crop_y0=int(crop_ys.start or 0),
                    crop_y1=int(crop_ys.stop or 0),
                    crop_x0=int(crop_xs.start or 0),
                    crop_x1=int(crop_xs.stop or 0),
                    pair_fg_deriv_energy=float(features["pair_fg_deriv_energy"]),
                    pair_bud_cand_deriv_corr=float(features["pair_bud_cand_deriv_corr"]),
                    pair_bud_cand_mean_corr=float(features["pair_bud_cand_mean_corr"]),
                    birth_bud_overlap_frac_cell=float(overlap_frac),
                    mean_abs_diff_map_path=str(npy_path),
                    diff_map_png_path=str(png_path),
                )
            )
            logger.info(
                "event=%d candidate=%d deriv_energy=%.4f deriv_corr=%.3f mean_corr=%.3f",
                event_id,
                cid,
                features["pair_fg_deriv_energy"],
                features["pair_bud_cand_deriv_corr"],
                features["pair_bud_cand_mean_corr"],
            )

        feature_csv = event_out / f"{plan.movie}_event_{event_id:04d}_features.csv"
        pd.DataFrame([asdict(r) for r in pair_results]).to_csv(feature_csv, index=False)
        montage_path = _save_event_feature_montage(
            pair_results,
            out_path=event_out / f"{plan.movie}_event_{event_id:04d}_coupling_montage.png",
            event_id=int(event_id),
        )
        manifests.append(
            {
                "eval_dir": str(eval_dir),
                "movie": plan.movie,
                "event_id": int(event_id),
                "t_birth": int(plan.t_birth),
                "frame_lo": int(plan.frame_lo),
                "frame_hi": int(plan.frame_hi),
                "feature_csv": str(feature_csv),
                "montage_path": str(montage_path),
                "excluded_candidates": excluded,
                "pairs": [asdict(r) for r in pair_results],
            }
        )
    return manifests


def extract_coupling_features_table(
    *,
    eval_dir: str | Path,
    movie: str,
    movie_cfg: Mapping[str, str],
    event_ids: Sequence[int] | None = None,
    top_candidates: int = 4,
    crop_pad: int = 28,
    pad_before: int = 8,
    pad_after: int = 0,
    dilate_px: int = 3,
    channel_index: int = 0,
    max_bud_overlap_frac_cell: float = 0.5,
) -> pd.DataFrame:
    """Extract coupling features for many events (no figure output)."""
    eval_dir = Path(eval_dir)
    candidates_csv = eval_dir / "lineages" / "interpretable_candidates.csv"
    if not candidates_csv.is_file():
        candidates_csv = eval_dir / "lineages" / "interpretable_candidates_unlabelled.csv"
    candidates = pd.read_csv(candidates_csv)
    candidates = candidates.loc[candidates["movie"].astype(str) == str(movie)].copy()

    if event_ids is not None:
        keep = {int(e) for e in event_ids}
        candidates = candidates.loc[candidates["event_id"].astype(int).isin(keep)]

    data = iv2.load_movie_data(
        movie,
        movie_cfg,
        {"image_channel_index": int(channel_index), "interpretable_features": {}},
    )

    rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    for event_id, event_rows in candidates.groupby("event_id"):
        event_id = int(event_id)
        try:
            plan = plan_candidate_neighbourhood(
                eval_dir=eval_dir,
                event_id=event_id,
                top_candidates=int(top_candidates),
                pad_before=int(pad_before),
                pad_after=int(pad_after),
            )
        except (ValueError, FileNotFoundError) as exc:
            logger.warning("skip event %d: %s", event_id, exc)
            continue

        event_rows = event_rows.copy()
        if "candidate_generation_rank" in event_rows.columns:
            event_rows = event_rows.sort_values("candidate_generation_rank")
        event_rows = event_rows.drop_duplicates(subset=["candidate_cell_id"]).head(int(top_candidates))

        for _, row in event_rows.iterrows():
            cid = int(row["candidate_cell_id"])
            overlap_frac = birth_bud_overlap_frac_of_cell(
                data,
                event_id=event_id,
                candidate_cell_id=cid,
                t_birth=int(plan.t_birth),
            )
            base = {
                "movie": movie,
                "event_id": event_id,
                "candidate_cell_id": cid,
                "candidate_generation_rank": int(row.get("candidate_generation_rank", 0)),
                "t_birth": int(plan.t_birth),
                "frame_lo": int(plan.frame_lo),
                "frame_hi": int(plan.frame_hi),
                "birth_bud_overlap_frac_cell": float(overlap_frac),
                "is_manual_mother": int(row.get("is_manual_mother", 0) or 0),
                "manual_mother_cell_id": row.get("manual_mother_cell_id"),
                "event_has_manual": int(row.get("event_has_manual", 0) or 0),
            }
            if overlap_frac >= float(max_bud_overlap_frac_cell):
                excluded_rows.append({**base, "excluded": 1, "reason": "bud_contained_cell"})
                continue
            try:
                features, *_rest = compute_pair_masked_temporal_coupling(
                    data,
                    event_id=event_id,
                    candidate_cell_id=cid,
                    frame_lo=int(plan.frame_lo),
                    frame_hi=int(plan.frame_hi),
                    t_birth=int(plan.t_birth),
                    crop_pad=int(crop_pad),
                    dilate_px=int(dilate_px),
                )
            except (ValueError, KeyError) as exc:
                logger.warning("skip event %d candidate %d: %s", event_id, cid, exc)
                continue
            rows.append({**base, "excluded": 0, **features})

    out = pd.DataFrame(rows)
    if excluded_rows:
        logger.info("%s: excluded %d bud-contained candidate rows", movie, len(excluded_rows))
    return out
