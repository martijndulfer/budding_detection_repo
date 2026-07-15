"""Optional post-tracking merge of fragmented **cell** tracks (segmentation only).

Rewrites ``segmentation/regions.csv`` with merged ``cell_id`` values. Budding
annotation tracks under ``annotations/`` are never modified.
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from .config import TrackStitchConfig
from .experiments.crop_detail_threshold.track_stitching.apply_split_merges import (
    apply_split_track_merges,
    compute_movie_split_predictions,
    summarize_stitch_impact,
)
from .paths import expand_path
from .pipeline_cascade import STEP_ANNOTATION, PipelineCascade
from .phases import phase_timer_label
from .step_cache import save_step_run_config, step_cache_is_valid
from .timing import StepTimer

logger = logging.getLogger(__name__)


def _resolve_cell_regions_baseline(
    segmentation_dir: Path,
    *,
    refresh_baseline: bool,
) -> tuple[pd.DataFrame, Path]:
    """Load unstitched cell regions; preserve baseline copy when stitching."""
    regions_csv = segmentation_dir / "regions.csv"
    baseline_csv = segmentation_dir / "regions_unstitched.csv"
    if not regions_csv.is_file():
        raise FileNotFoundError(f"Missing cell regions table: {regions_csv}")

    if refresh_baseline or not baseline_csv.is_file():
        shutil.copy2(regions_csv, baseline_csv)
        baseline = pd.read_csv(regions_csv, low_memory=False)
    else:
        baseline = pd.read_csv(baseline_csv, low_memory=False)
    return baseline, baseline_csv


def _load_or_compute_merge_predictions(
    *,
    baseline_regions: pd.DataFrame,
    movie_id: str,
    masks_npz: Path,
    cfg: TrackStitchConfig,
) -> pd.DataFrame:
    if cfg.merge_predictions_csv:
        preds_path = Path(expand_path(cfg.merge_predictions_csv))
        if not preds_path.is_file():
            raise FileNotFoundError(f"merge_predictions_csv not found: {preds_path}")
        all_preds = pd.read_csv(preds_path, low_memory=False)
        lookup_ids = [movie_id]
        if cfg.movie_id and cfg.movie_id not in lookup_ids:
            lookup_ids.append(cfg.movie_id)
        for lookup in lookup_ids:
            sub = all_preds.loc[all_preds["movie"].astype(str) == lookup]
            if not sub.empty:
                return sub.copy()
        raise ValueError(
            f"No merge predictions for movie_id={movie_id!r} "
            f"(also tried track_stitch.movie_id={cfg.movie_id!r}) in {preds_path}"
        )

    logger.info("Computing cell track split predictions for %s", movie_id)
    _, top_preds = compute_movie_split_predictions(
        baseline_regions,
        movie=movie_id,
        masks_npz=masks_npz,
        min_probability=float(cfg.min_probability),
    )
    return top_preds


def apply_cell_track_stitch(
    *,
    segmentation_dir: str | Path,
    movie_id: str,
    cfg: TrackStitchConfig,
    refresh_baseline: bool = False,
) -> dict[str, Any]:
    """Merge predicted cell-track handoffs and write stitched ``regions.csv``."""
    if not cfg.enabled:
        return {"enabled": False, "applied_merges": 0}

    segmentation_dir = Path(segmentation_dir)
    stitch_dir = segmentation_dir / "track_stitch"
    stitch_dir.mkdir(parents=True, exist_ok=True)

    masks_npz = segmentation_dir / "cell_detection_masks.npz"
    if not masks_npz.is_file():
        raise FileNotFoundError(f"Missing cell detection masks: {masks_npz}")

    baseline_regions, baseline_csv = _resolve_cell_regions_baseline(
        segmentation_dir,
        refresh_baseline=refresh_baseline,
    )
    merge_classes = tuple(cfg.merge_classes)

    top_preds = _load_or_compute_merge_predictions(
        baseline_regions=baseline_regions,
        movie_id=movie_id,
        masks_npz=masks_npz,
        cfg=cfg,
    )
    top_preds.to_csv(stitch_dir / "top_predictions.csv", index=False)

    stitched_regions, applied = apply_split_track_merges(
        baseline_regions,
        top_preds,
        merge_classes=merge_classes,
        condition_name=str(cfg.condition_name),
    )
    applied.to_csv(stitch_dir / "applied_merges.csv", index=False)

    regions_csv = segmentation_dir / "regions.csv"
    stitched_regions.to_csv(regions_csv, index=False)

    impact = summarize_stitch_impact(baseline_regions, stitched_regions, applied_links=applied)
    summary = {
        "enabled": True,
        "movie_id": movie_id,
        "merge_classes": list(merge_classes),
        "min_probability": float(cfg.min_probability),
        "baseline_regions_csv": str(baseline_csv.resolve()),
        "stitched_regions_csv": str(regions_csv.resolve()),
        "applied_merges": int(len(applied)),
        **impact,
    }
    if not applied.empty and "predicted_handoff_class" in applied.columns:
        summary["merge_class_counts"] = (
            applied["predicted_handoff_class"].value_counts().astype(int).to_dict()
        )
    (stitch_dir / "track_stitch_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "Cell track stitch: applied %d merges (%d -> %d tracks)",
        summary["applied_merges"],
        int(impact["tracks_before"]),
        int(impact["tracks_after"]),
    )
    return summary


def run_cell_track_stitch_phase(
    *,
    segmentation_dir: str | Path,
    movie_id: str,
    cfg: TrackStitchConfig,
    cascade: PipelineCascade,
    timer: StepTimer,
    upstream_ran: bool = False,
) -> bool:
    """Run optional cell-track stitch with step cache and cascade semantics."""
    if not cfg.enabled:
        timer.skip(
            phase_timer_label(STEP_ANNOTATION, "cell track stitch (disabled)"),
            log=logger,
        )
        return False

    segmentation_dir = Path(segmentation_dir)
    stitch_dir = segmentation_dir / "track_stitch"
    applied_csv = stitch_dir / "applied_merges.csv"
    summary_json = stitch_dir / "track_stitch_summary.json"
    cache_path = stitch_dir / "run_config.yaml"
    regions_csv = segmentation_dir / "regions.csv"

    run_cfg = {
        "step": "cell_track_stitch",
        "track_stitch": asdict(cfg),
        "movie_id": movie_id,
        "regions_csv": str(regions_csv),
    }
    stitch_cached = step_cache_is_valid(
        outputs=[applied_csv, summary_json, regions_csv],
        config_path=cache_path,
        current_payload=run_cfg,
    ) and not upstream_ran

    label = phase_timer_label(
        STEP_ANNOTATION,
        f"cell track stitch ({','.join(cfg.merge_classes)})",
    )
    if cascade.should_skip(STEP_ANNOTATION, stitch_cached):
        timer.skip(label, log=logger)
        return False

    with timer.step(label, log=logger):
        apply_cell_track_stitch(
            segmentation_dir=segmentation_dir,
            movie_id=movie_id,
            cfg=cfg,
            refresh_baseline=upstream_ran,
        )
        save_step_run_config(cache_path, run_cfg)
    cascade.note_step_ran(STEP_ANNOTATION)
    return True
