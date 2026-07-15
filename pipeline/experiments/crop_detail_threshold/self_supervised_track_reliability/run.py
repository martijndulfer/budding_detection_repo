#!/usr/bin/env python3
"""Run self-supervised track reliability + biological-interest selection experiment."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from pipeline.experiments.crop_detail_threshold.research_inference.budfinder_plots import (
    build_mother_label_free_features,
    extract_gt_mother_bud_frames,
    extract_pred_mother_bud_frames,
    load_event_summary_from_inference_root,
)
from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.plots import (
    plot_experiment_dashboard,
    write_report_md,
)
from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.scoring import (
    TrackReliabilityConfig,
    assign_analysis_flags,
    summarize_experiment,
    validation_overlay,
)
from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.temporal_error_analysis import (
    run_temporal_analysis,
)

logger = logging.getLogger(__name__)


def run_experiment(
    *,
    event_summary: pd.DataFrame,
    cell_level_metrics: pd.DataFrame | None,
    out_dir: Path,
    model_name: str,
    labelled_csv: Path | None = None,
    inference_root: Path | None = None,
    cfg: TrackReliabilityConfig | None = None,
    crop_run_root: Path | None = None,
    approach: str = "crop_otsu",
) -> dict[str, Any]:
    cfg = cfg or TrackReliabilityConfig()
    out_dir.mkdir(parents=True, exist_ok=True)

    features = build_mother_label_free_features(
        event_summary,
        cell_level_metrics=cell_level_metrics,
        frame_interval_min=cfg.frame_interval_min,
    )
    tracks = assign_analysis_flags(features, cfg=cfg)

    if labelled_csv is not None and Path(labelled_csv).is_file():
        gt = extract_gt_mother_bud_frames(Path(labelled_csv))
        pred_buds = extract_pred_mother_bud_frames(event_summary)
        tracks = validation_overlay(tracks, gt, pred_buds, cfg=cfg)
        logger.info("Attached manual validation metrics (%d labelled mothers)", int(tracks["has_manual_gt"].sum()))
        temporal_dir = out_dir / "temporal_analysis"
        run_temporal_analysis(
            gt=gt,
            pred=pred_buds,
            track_meta=tracks,
            cell_level_metrics=cell_level_metrics,
            out_dir=temporal_dir,
            max_dt=cfg.frame_tolerance,
            model_name=model_name,
            inference_root=inference_root,
            frame_interval_min=cfg.frame_interval_min,
            crop_run_root=crop_run_root,
            approach=approach,
        )
        logger.info("Wrote temporal error analysis to %s", temporal_dir)
    else:
        tracks["has_manual_gt"] = False

    summary = summarize_experiment(tracks, cfg=cfg, model_name=model_name)

    tracks.to_csv(out_dir / "track_selection_all.csv", index=False)
    tracks.loc[tracks["include_in_analysis"]].to_csv(out_dir / "track_selection_analysis_ready.csv", index=False)
    (out_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    write_report_md(summary, out_dir / "REPORT.md")
    plot_experiment_dashboard(tracks, summary=summary, model_name=model_name, out_dir=out_dir)

    logger.info(
        "Analysis-ready: %d / %d tracks (%.0f%%)",
        int(tracks["include_in_analysis"].sum()),
        len(tracks),
        100 * tracks["include_in_analysis"].mean(),
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inference-root", type=Path, required=True, help="Research inference output root")
    p.add_argument("--model-name", default=None, help="Label for plots/reports")
    p.add_argument("--cell-level-metrics", type=Path, default=None, help="cell_level_metrics.csv")
    p.add_argument(
        "--labelled-csv",
        type=Path,
        default=None,
        help="Optional manual labels for validation overlay only",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--modest-coverage", type=float, default=0.65)
    p.add_argument("--bio-quantile", type=float, default=0.60)
    p.add_argument("--min-track-duration-h", type=float, default=4.0)
    p.add_argument("--min-relative-lifespan", type=float, default=0.35)
    p.add_argument("--rate-reliability-half-h", type=float, default=4.0)
    p.add_argument(
        "--crop-run-root",
        type=Path,
        default=None,
        help="Crop-detail eval root (for cell mask NPZs when building track spatial maps)",
    )
    p.add_argument(
        "--approach",
        default="crop_otsu",
        help="Approach subdir under --crop-run-root (default: crop_otsu)",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("MPLBACKEND", "Agg")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    root = Path(args.inference_root)
    event_summary = load_event_summary_from_inference_root(root)
    model_name = args.model_name or root.name

    crop_run_root = args.crop_run_root
    if crop_run_root is None:
        import os

        crop_run_root = os.environ.get("CROP_RUN_ROOT")
        if crop_run_root:
            crop_run_root = Path(crop_run_root)

    clm = None
    clm_path = args.cell_level_metrics or (root / "biological_metrics" / "cell_level_metrics.csv")
    if clm_path.is_file():
        clm = pd.read_csv(clm_path, low_memory=False)

    cfg = TrackReliabilityConfig(
        modest_coverage_frac=args.modest_coverage,
        bio_interest_quantile=args.bio_quantile,
        min_track_duration_h=args.min_track_duration_h,
        min_relative_lifespan=args.min_relative_lifespan,
        rate_reliability_half_h=args.rate_reliability_half_h,
    )
    summary = run_experiment(
        event_summary=event_summary,
        cell_level_metrics=clm,
        out_dir=Path(args.out),
        model_name=model_name,
        labelled_csv=args.labelled_csv,
        inference_root=root,
        cfg=cfg,
        crop_run_root=crop_run_root,
        approach=args.approach,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
