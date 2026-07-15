"""Before/during/after event panels and montages."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .config import ThesisResultsConfig
    from .discovery import ConditionInputs

logger = logging.getLogger(__name__)


def _margin_thresholds(margins: pd.Series) -> tuple[float, float]:
    """Return (high_confidence, ambiguous) thresholds adapted to score scale."""
    m = margins.astype(float).dropna()
    if m.empty:
        return 2.0, 0.5
    if float(m.max()) <= 1.5:
        return float(m.quantile(0.75)), float(m.quantile(0.25))
    return 2.0, 0.5


def select_panel_events(
    event_pred: pd.DataFrame,
    *,
    n_each: int = 2,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if event_pred.empty:
        return rows

    margins = event_pred.get("top1_minus_top2_margin", pd.Series(dtype=float)).astype(float)
    hi_thresh, amb_thresh = _margin_thresholds(margins)

    correct_hi = event_pred[
        (event_pred.get("top1_correct", 0) == 1)
        & (margins >= hi_thresh)
    ].head(n_each)
    for _, r in correct_hi.iterrows():
        rows.append({**r.to_dict(), "reason_for_selection": "high_confidence_correct"})

    wrong_hi = event_pred[
        (event_pred.get("top1_correct", 0) == 0)
        & (margins >= hi_thresh)
    ].head(n_each)
    for _, r in wrong_hi.iterrows():
        rows.append({**r.to_dict(), "reason_for_selection": "high_confidence_wrong"})

    ambiguous = event_pred[margins <= amb_thresh].head(n_each)
    for _, r in ambiguous.iterrows():
        rows.append({**r.to_dict(), "reason_for_selection": "low_margin_ambiguous"})
    return rows


def _load_movie_stack(path: Path) -> np.ndarray:
    import tifffile as tiff

    arr = tiff.imread(str(path))
    if arr.ndim == 4:
        arr = arr[:, 0]
    if arr.ndim != 3:
        raise ValueError(f"Expected (T,H,W) movie, got shape {arr.shape} from {path}")
    return arr


def _normalize_crop(img: np.ndarray, ys: slice, xs: slice) -> np.ndarray:
    crop = img[ys, xs]
    if crop.size == 0:
        return np.zeros((max(1, ys.stop - ys.start), max(1, xs.stop - xs.start)), dtype=float)
    p1, p99 = np.percentile(crop, [1, 99])
    den = max(1e-9, float(p99 - p1))
    return np.clip((crop - p1) / den, 0.0, 1.0)


def _crop_box_from_masks(
    masks: Sequence[Optional[np.ndarray]],
    shape_hw: Tuple[int, int],
    *,
    pad: int = 24,
) -> Tuple[slice, slice]:
    h, w = shape_hw
    ys_all: List[np.ndarray] = []
    xs_all: List[np.ndarray] = []
    for mask in masks:
        if mask is None or not np.any(mask):
            continue
        ys, xs = np.where(mask)
        ys_all.append(ys)
        xs_all.append(xs)
    if not ys_all:
        cy, cx = h // 2, w // 2
        r = min(h, w) // 6
        return slice(max(0, cy - r), min(h, cy + r)), slice(max(0, cx - r), min(w, cx + r))
    ys = np.concatenate(ys_all)
    xs = np.concatenate(xs_all)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    return slice(y0, y1), slice(x0, x1)


def _draw_base_overlay(
    ax: plt.Axes,
    img: np.ndarray,
    ys: slice,
    xs: slice,
    *,
    bud_mask: Optional[np.ndarray],
    cand_mask: Optional[np.ndarray],
) -> None:
    ax.imshow(_normalize_crop(img, ys, xs), cmap="gray", vmin=0.0, vmax=1.0)
    if cand_mask is not None:
        cm = cand_mask[ys, xs]
        ax.imshow(np.where(cm, 1.0, np.nan), cmap="Blues", alpha=0.16, vmin=0, vmax=1)
        if np.any(cm):
            ax.contour(np.where(cm, 1.0, 0.0), levels=[0.5], colors=["cyan"], linewidths=1.4)
    if bud_mask is not None:
        bm = bud_mask[ys, xs]
        ax.imshow(np.where(bm, 1.0, np.nan), cmap="magma", alpha=0.22, vmin=0, vmax=1)
        if np.any(bm):
            ax.contour(np.where(bm, 1.0, 0.0), levels=[0.5], colors=["magenta"], linewidths=1.6)


def _region_frame(t_birth: float, offset: int) -> int:
    return int(round(float(t_birth))) + int(offset)


def _frame_index(
    t_birth: float,
    offset: int,
    *,
    n_frames: int,
    frame_base: int = 1,
) -> int:
    t0 = int(round(float(t_birth))) - int(frame_base)
    idx = t0 + int(offset)
    return int(max(0, min(idx, n_frames - 1)))


def _candidate_cell_id(item: Mapping[str, Any]) -> Optional[int]:
    for key in ("predicted_mother_cell_id", "top1_candidate_cell_id"):
        val = item.get(key)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        return int(val)
    return None


def _build_overlay_movie_cfg(
    cfg: "ThesisResultsConfig",
    condition: "ConditionInputs",
    movie: str,
    movie_paths: Mapping[str, Mapping[str, str]],
) -> Optional[Dict[str, str]]:
    from pipeline.validation_paths import resolve_bud_masks_npz, resolve_bud_regions_csv

    from .bud_recall import movie_eval_stem, resolve_movie_eval_dir

    paths = movie_paths.get(movie, {})
    image_path = paths.get("input_data_segmentation") or paths.get("mother_image_movie")
    if not image_path:
        return None

    eval_dir = resolve_movie_eval_dir(cfg, crop_detail=condition.crop_detail, movie=movie)
    movie_stem = movie_eval_stem(cfg, movie)

    # Overlays need per-movie regions+masks from the same eval tree (not pooled all-movies CSV).
    cell_regions = eval_dir / "segmentation" / "regions.csv"
    if condition.track_version == "merged":
        stitched = (
            condition.crop_root
            / "features_merged"
            / "staging"
            / f"eval_{movie_stem}"
            / "segmentation"
            / "regions.csv"
        )
        if stitched.is_file():
            cell_regions = stitched
    cell_masks = eval_dir / "segmentation" / "cell_detection_masks.npz"
    if not cell_regions.is_file() or not cell_masks.is_file():
        return None

    return {
        "bud_regions_csv": str(resolve_bud_regions_csv(eval_dir)),
        "bud_masks_npz": str(resolve_bud_masks_npz(eval_dir)),
        "cell_regions_csv": str(cell_regions),
        "cell_masks_npz": str(cell_masks),
        "image_movie_tif": str(image_path),
    }


class _OverlayMovieCache:
    """Lazy cache of MovieData + cell index for panel overlays."""

    def __init__(
        self,
        cfg: "ThesisResultsConfig",
        condition: "ConditionInputs",
        movie_paths: Mapping[str, Mapping[str, str]],
    ) -> None:
        self._cfg = cfg
        self._condition = condition
        self._movie_paths = movie_paths
        self._cache: Dict[str, Any] = {}

    def get(self, movie: str):
        if movie in self._cache:
            return self._cache[movie]
        from mother_assignment.features import interpretable_v2 as iv2

        movie_cfg = _build_overlay_movie_cfg(
            self._cfg, self._condition, movie, self._movie_paths
        )
        if movie_cfg is None:
            self._cache[movie] = None
            return None
        try:
            global_cfg = {"image_channel_index": 0}
            data = iv2.load_movie_data(movie, movie_cfg, global_cfg)
            cell_by_key = iv2.build_instances_by_frame_and_id(
                data.cell_regions, data.cell_masks, "cell_id"
            )
            self._cache[movie] = (data, cell_by_key)
        except Exception as exc:
            logger.warning("Overlay movie load failed for %s: %s", movie, exc)
            self._cache[movie] = None
        return self._cache[movie]


def _render_panel_png(
    *,
    movie_path: Path,
    t_birth: float,
    offsets: Sequence[int],
    out_png: Path,
    title: str,
    dpi: int,
    overlay: Optional[Tuple[Any, Any, int, int]] = None,
) -> bool:
    if not movie_path.is_file():
        return False
    try:
        stack = _load_movie_stack(movie_path)
    except Exception as exc:
        logger.warning("Could not load movie %s: %s", movie_path, exc)
        return False

    from mother_assignment.features import interpretable_v2 as iv2

    n_frames = int(stack.shape[0])
    fig, axes = plt.subplots(1, len(offsets), figsize=(3 * len(offsets), 3))
    if len(offsets) == 1:
        axes = [axes]

    data = cell_by_key = event_id = candidate_cell_id = None
    if overlay is not None:
        data, cell_by_key, event_id, candidate_cell_id = overlay

    for ax, offset in zip(axes, offsets):
        idx = _frame_index(t_birth, offset, n_frames=n_frames)
        frame = stack[idx]
        region_frame = _region_frame(t_birth, offset)
        if data is not None and cell_by_key is not None and event_id is not None:
            bud_by_frame = {inst.frame: inst for inst in iv2.event_bud_instances(data, event_id)}
            bmask = iv2.get_bud_mask_at(data, bud_by_frame, region_frame)
            cmask = (
                iv2.get_cell_mask_at(data, cell_by_key, region_frame, candidate_cell_id)
                if candidate_cell_id is not None
                else None
            )
            ys, xs = _crop_box_from_masks([bmask, cmask], data.image_shape_hw)
            _draw_base_overlay(ax, frame, ys, xs, bud_mask=bmask, cand_mask=cmask)
        else:
            lo, hi = np.percentile(frame, (1, 99))
            if hi <= lo:
                lo, hi = float(frame.min()), float(frame.max())
            shown = (
                np.zeros_like(frame, dtype=np.uint8)
                if hi <= lo
                else (np.clip((frame.astype(float) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
            )
            ax.imshow(shown, cmap="gray")
        ax.set_title(f"t={region_frame}")
        ax.axis("off")

    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return True


def make_before_during_after_event_panels(
    raw_or_edge_movie_path: Optional[Path],
    bud_masks: Any,
    cell_masks: Any,
    predictions: pd.DataFrame,
    out_dir: Path,
    *,
    offsets: Sequence[int] = (-3, 0, 3),
    movie_paths: Optional[Dict[str, Dict[str, str]]] = None,
    n_examples: int = 6,
    dpi: int = 150,
    frame_tolerance: int = 1,
    cfg: Optional["ThesisResultsConfig"] = None,
    condition: Optional["ConditionInputs"] = None,
) -> pd.DataFrame:
    """Write event panel manifest and render before/during/after PNG montages."""
    del bud_masks, cell_masks, frame_tolerance  # legacy positional args
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_each = max(1, int(n_examples) // 3)
    selected = select_panel_events(predictions, n_each=n_each)
    manifest_rows: List[Dict[str, Any]] = []
    rendered = 0
    overlay_cache = (
        _OverlayMovieCache(cfg, condition, movie_paths or {})
        if cfg is not None and condition is not None and movie_paths
        else None
    )

    for item in selected:
        movie = str(item.get("movie", ""))
        event_id = int(item.get("event_id", -1))
        t_birth = item.get("t_birth")
        reason = item.get("reason_for_selection", "")
        image_path = None
        if movie_paths and movie in movie_paths:
            image_path = movie_paths[movie].get("input_data_segmentation") or movie_paths[movie].get(
                "input_data"
            )
        if image_path is None and raw_or_edge_movie_path is not None:
            image_path = str(raw_or_edge_movie_path)

        skipped = ""
        panel_name = f"event_{movie}_{event_id:04d}_{reason}.png"
        panel_path = out_dir / panel_name
        overlay_tuple = None
        if overlay_cache is not None:
            loaded = overlay_cache.get(movie)
            cell_id = _candidate_cell_id(item)
            if loaded is not None and cell_id is not None:
                data, cell_by_key = loaded
                overlay_tuple = (data, cell_by_key, event_id, cell_id)

        if not image_path:
            skipped = "missing_image_path"
        elif t_birth is None or (isinstance(t_birth, float) and np.isnan(t_birth)):
            skipped = "missing_t_birth"
        else:
            ok = _render_panel_png(
                movie_path=Path(image_path),
                t_birth=float(t_birth),
                offsets=offsets,
                out_png=panel_path,
                title=f"{movie} event {event_id} ({reason})",
                dpi=dpi,
                overlay=overlay_tuple,
            )
            if ok:
                rendered += 1
            else:
                skipped = "render_failed"

        manifest_rows.append(
            {
                "movie": movie,
                "event_id": event_id,
                "t_birth": t_birth,
                "reason_for_selection": reason,
                "image_path": image_path,
                "panel_png": str(panel_path) if not skipped else "",
                "skipped_reason": skipped,
                "offsets": list(offsets),
                "overlay_enabled": int(overlay_tuple is not None),
            }
        )

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(out_dir / "event_panel_manifest.csv", index=False)
    logger.info("Rendered %d / %d event panels → %s", rendered, len(selected), out_dir)
    return manifest


def write_panel_montages_placeholder(panels_dir: Path) -> None:
    """Write index note when no panels were rendered."""
    montage_dir = Path(panels_dir) / "thesis_montages"
    montage_dir.mkdir(parents=True, exist_ok=True)
    note = montage_dir / "README.txt"
    if not note.is_file():
        note.write_text(
            "Event panel PNGs live in before_during_after/. See event_panel_manifest.csv.\n",
            encoding="utf-8",
        )
