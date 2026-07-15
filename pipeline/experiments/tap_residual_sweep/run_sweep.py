#!/usr/bin/env python3
"""Phased TAP residual sweep: masks, TrackPy, postfilter, and dual winners."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.bud_preprocess_optimization import validate_movie_specs
from pipeline.experiments.tap_residual_sweep.analyze_size import analyze_and_write_size_report
from pipeline.experiments.tap_residual_sweep.evaluate import (
    build_movie_specs,
    evaluate_trial,
    load_base_preprocess_and_annotation,
    select_best_trial,
)
from pipeline.experiments.tap_residual_sweep.blur_cache import materialize_blur_cache
from pipeline.experiments.tap_residual_sweep.evaluate_postfilter import evaluate_postfilter_grid_trial
from pipeline.experiments.tap_residual_sweep.evaluate_threshold import evaluate_threshold_trial
from pipeline.experiments.tap_residual_sweep.evaluate_trackpy import evaluate_trackpy_trial
from pipeline.experiments.tap_residual_sweep.grid import (
    DEFAULT_POSTFILTER_GRID,
    DEFAULT_SWEEP_GRID,
    DEFAULT_TRACKPY_GRID,
    iter_grid,
    iter_threshold_grid,
)
from pipeline.experiments.tap_residual_sweep.prior_sweep import load_prior_sweep_best
from pipeline.experiments.tap_residual_sweep.summarize import log_phase_summary, log_winners_summary
from pipeline.experiments.tap_residual_sweep.winners import select_trials_by_objective, winner_payload

logger = logging.getLogger(__name__)

PHASES = ("baseline", "threshold", "trackpy", "postfilter", "refine", "all")


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Phased TAP residual sweep: mask grid, TrackPy relink, size-aware postfilter, "
            "recall/precision/joint winners"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base-config", type=str, default="configs/pipeline_config_delta_1_base.yaml")
    parser.add_argument("--experiment-dir", type=str, default=None)
    parser.add_argument("--movies", nargs="+", default=["mov1", "mov2", "mov3", "mov4", "mov5", "mov6"])
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument(
        "--phase",
        choices=PHASES,
        default="all",
        help="baseline=mask grid; trackpy/postfilter require --anchor-trial-dir unless phase=all",
    )
    parser.add_argument(
        "--anchor-trial-dir",
        type=str,
        default=None,
        help="Completed trial dir for trackpy/postfilter phases",
    )
    parser.add_argument(
        "--trackpy-phase-dir",
        type=str,
        default="phase_trackpy",
        help="Output subdirectory under --out for trackpy trials (e.g. phase_trackpy_joint)",
    )
    parser.add_argument(
        "--prior-sweep-dir",
        type=str,
        default=None,
        help="Finished sweep root (e.g. v1/) to reuse best blur sigma without re-running baseline",
    )
    parser.add_argument(
        "--blur-sigma",
        type=float,
        default=None,
        help="Override blur sigma for threshold/refine (default: from prior sweep or config)",
    )
    parser.add_argument("--max-dist", type=float, default=10.0)
    parser.add_argument("--max-dt", type=float, default=10.0)
    parser.add_argument("--parallel-workers", type=int, default=None)
    parser.add_argument("--movie-parallel-workers", type=int, default=1)
    parser.add_argument("--keep-trial-artifacts", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--export-event-labels",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--save-visualizations", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--min-precision-target", type=float, default=0.88)
    parser.add_argument("--min-recall-floor", type=float, default=0.55)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _write_trials_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(path, index=False)


def _write_winners(
    out_dir: Path,
    *,
    phase: str,
    rows: list[dict[str, Any]],
    min_precision_target: float,
    min_recall_floor: float,
) -> dict[str, Any]:
    winners = select_trials_by_objective(
        rows,
        min_precision_target=min_precision_target,
        min_recall_floor=min_recall_floor,
    )
    payload: dict[str, Any] = {"phase": phase}
    for role, row in winners.items():
        if row is None:
            payload[role] = None
            continue
        short_role = role.replace("_optimum", "")
        payload[role] = winner_payload(short_role, row, phase=phase)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "best_winners.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _load_prior_context(args: argparse.Namespace) -> dict[str, Any] | None:
    if not args.prior_sweep_dir:
        return None
    prior = load_prior_sweep_best(args.prior_sweep_dir)
    logger.info(
        "Prior sweep %s: trial_id=%s sigma=%.2f mode=%s dir=%s",
        prior.get("source"),
        prior.get("trial_id"),
        float(prior.get("blur_sigma", float("nan"))),
        prior.get("threshold_mode"),
        prior.get("trial_dir"),
    )
    return prior


def _resolve_blur_sigma(
    args: argparse.Namespace,
    prior: dict[str, Any] | None,
    base_fp,
) -> float:
    if args.blur_sigma is not None:
        return float(args.blur_sigma)
    if prior is not None:
        return float(prior["blur_sigma"])
    return float(base_fp.tap_residual_blur_sigma)


def _resolve_anchor(
    args: argparse.Namespace,
    trial_rows: list[dict[str, Any]],
    *,
    prior: dict[str, Any] | None = None,
) -> Path:
    if args.anchor_trial_dir:
        anchor = Path(args.anchor_trial_dir)
        if not anchor.is_dir():
            raise FileNotFoundError(f"Anchor trial dir not found: {anchor}")
        return anchor
    if trial_rows:
        anchor_row = select_best_trial(trial_rows)
        return Path(str(anchor_row["trial_dir"]))
    if prior is not None:
        trial_dir = Path(str(prior["trial_dir"]))
        if trial_dir.is_dir():
            return trial_dir
    raise ValueError("No anchor trial available; pass --anchor-trial-dir or --prior-sweep-dir")


def run_threshold_phase(
    *,
    args: argparse.Namespace,
    movies: list[str],
    movie_specs: list,
    base_fp,
    annotation,
    seed: int,
    out_dir: Path,
    blur_sigma: float,
    prior: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], Path]:
    phase_dir = out_dir / "phase_threshold"
    phase_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = materialize_blur_cache(
        movie_specs=movie_specs,
        blur_sigma=blur_sigma,
        feature_channel=base_fp.feature_channel,
        out_dir=out_dir,
        source=str(prior.get("source")) if prior else None,
    )
    trials = iter_threshold_grid(smoke_test=bool(args.smoke_test))
    logger.info(
        "Threshold phase: %d trials on cached blur sigma=%.2f at %s",
        len(trials),
        blur_sigma,
        cache_dir,
    )

    rows: list[dict[str, Any]] = []
    for trial_id, params in enumerate(trials):
        logger.info("Threshold trial %d/%d START: %s", trial_id + 1, len(trials), params)
        rows.append(
            evaluate_threshold_trial(
                trial_id=trial_id,
                trial_params=params,
                movies=movie_specs,
                blur_cache_dir=cache_dir,
                feature_preprocess=base_fp,
                annotation=annotation,
                out_dir=phase_dir,
                seed=seed,
                max_dist=float(args.max_dist),
                max_dt=float(args.max_dt),
                export_event_labels=bool(args.export_event_labels),
            )
        )

    _write_trials_csv(rows, phase_dir / "trials.csv")
    winners = _write_winners(
        phase_dir,
        phase="threshold",
        rows=rows,
        min_precision_target=float(args.min_precision_target),
        min_recall_floor=float(args.min_recall_floor),
    )
    log_phase_summary(
        phase="threshold",
        rows=rows,
        winners=winners,
        movies=movies,
        out_dir=phase_dir,
        logger=logger,
    )
    return rows, cache_dir


def run_baseline_phase(
    *,
    args: argparse.Namespace,
    movies: list[str],
    movie_specs: list,
    base_fp,
    annotation,
    seed: int,
    out_dir: Path,
) -> list[dict[str, Any]]:
    phase_dir = out_dir / "phase_baseline"
    phase_dir.mkdir(parents=True, exist_ok=True)

    grid = dict(DEFAULT_SWEEP_GRID)
    if args.smoke_test:
        grid = {
            "tap_residual_blur_sigma": [5.78],
            "tap_residual_threshold_mode": ["stack_percentile"],
            "tap_residual_threshold_percentile": [0.07],
        }
    trials = iter_grid(grid)
    logger.info("Baseline phase: %d mask trials", len(trials))

    rows: list[dict[str, Any]] = []
    for trial_id, params in enumerate(trials):
        logger.info(
            "Baseline trial %d/%d START: sigma=%.2f mode=%s top=%.4f%%",
            trial_id + 1,
            len(trials),
            float(params["tap_residual_blur_sigma"]),
            params["tap_residual_threshold_mode"],
            float(params.get("tap_residual_threshold_percentile", 0.07)),
        )
        rows.append(
            evaluate_trial(
                trial_id=trial_id,
                trial_params=params,
                movies=movie_specs,
                base_feature_preprocess=base_fp,
                annotation=annotation,
                out_dir=phase_dir,
                seed=seed,
                max_dist=float(args.max_dist),
                max_dt=float(args.max_dt),
                parallel_workers=args.parallel_workers,
                movie_parallel_workers=int(args.movie_parallel_workers),
                save_visualizations=bool(args.save_visualizations),
                keep_trial_artifacts=bool(args.keep_trial_artifacts),
                export_event_labels=bool(args.export_event_labels),
            )
        )

    _write_trials_csv(rows, phase_dir / "trials.csv")
    winners = _write_winners(
        phase_dir,
        phase="baseline",
        rows=rows,
        min_precision_target=float(args.min_precision_target),
        min_recall_floor=float(args.min_recall_floor),
    )
    log_phase_summary(phase="baseline", rows=rows, winners=winners, movies=movies, out_dir=phase_dir, logger=logger)
    return rows


def run_trackpy_phase(
    *,
    args: argparse.Namespace,
    movies: list[str],
    movie_specs: list,
    annotation,
    seed: int,
    out_dir: Path,
    anchor_trial_dir: Path,
    phase_dir_name: str = "phase_trackpy",
) -> list[dict[str, Any]]:
    phase_dir = out_dir / phase_dir_name
    phase_dir.mkdir(parents=True, exist_ok=True)

    grid = dict(DEFAULT_TRACKPY_GRID)
    if args.smoke_test:
        grid = {"max_area_ratio": [4.0, "none"], "max_dist": [7]}
    trials = iter_grid(grid)
    logger.info("TrackPy phase: %d trials anchored at %s", len(trials), anchor_trial_dir)

    rows: list[dict[str, Any]] = []
    for trial_id, params in enumerate(trials):
        logger.info("TrackPy trial %d/%d START: %s", trial_id + 1, len(trials), params)
        rows.append(
            evaluate_trackpy_trial(
                trial_id=trial_id,
                trial_params=params,
                movies=movie_specs,
                anchor_trial_dir=anchor_trial_dir,
                base_annotation=annotation,
                out_dir=phase_dir,
                seed=seed,
                max_dist=float(args.max_dist),
                max_dt=float(args.max_dt),
            )
        )

    _write_trials_csv(rows, phase_dir / "trials.csv")
    winners = _write_winners(
        phase_dir,
        phase="trackpy",
        rows=rows,
        min_precision_target=float(args.min_precision_target),
        min_recall_floor=float(args.min_recall_floor),
    )
    log_phase_summary(phase="trackpy", rows=rows, winners=winners, movies=movies, out_dir=phase_dir, logger=logger)
    return rows


def run_postfilter_phase(
    *,
    args: argparse.Namespace,
    movies: list[str],
    movie_specs: list,
    out_dir: Path,
    anchor_trial_dir: Path,
) -> list[dict[str, Any]]:
    phase_dir = out_dir / "phase_postfilter"
    phase_dir.mkdir(parents=True, exist_ok=True)

    manual_by_movie = {m.name: m.manual_buds_csv for m in movie_specs}
    size_payload = analyze_and_write_size_report(
        trial_dir=anchor_trial_dir,
        movies=movies,
        manual_buds_by_movie=manual_by_movie,
        max_dist=float(args.max_dist),
        max_dt=float(args.max_dt),
    )
    tp_reference = size_payload["reference"]
    (phase_dir / "tp_size_reference.json").write_text(
        json.dumps(tp_reference, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Postfilter TP reference: median_mean_area=%.1f (n_tp=%d)",
        float(tp_reference.get("median_mean_area", float("nan"))),
        int(tp_reference.get("n_tp", 0)),
    )

    grid = dict(DEFAULT_POSTFILTER_GRID)
    if args.smoke_test:
        grid = {
            "min_mean_area_factor": [0.0, 0.8],
            "max_area_cv": [1.0],
            "min_duration": [2],
        }
    trials = iter_grid(grid)
    logger.info("Postfilter phase: %d trials anchored at %s", len(trials), anchor_trial_dir)

    rows: list[dict[str, Any]] = []
    for trial_id, params in enumerate(trials):
        logger.info("Postfilter trial %d/%d START: %s", trial_id + 1, len(trials), params)
        rows.append(
            evaluate_postfilter_grid_trial(
                trial_id=trial_id,
                trial_params=params,
                movies=movie_specs,
                anchor_trial_dir=anchor_trial_dir,
                tp_reference=tp_reference,
                out_dir=phase_dir,
                max_dist=float(args.max_dist),
                max_dt=float(args.max_dt),
                export_event_labels=bool(args.export_event_labels),
            )
        )

    _write_trials_csv(rows, phase_dir / "trials.csv")
    winners = _write_winners(
        phase_dir,
        phase="postfilter",
        rows=rows,
        min_precision_target=float(args.min_precision_target),
        min_recall_floor=float(args.min_recall_floor),
    )
    log_phase_summary(phase="postfilter", rows=rows, winners=winners, movies=movies, out_dir=phase_dir, logger=logger)
    return rows


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    _configure_logging(args.verbose)

    base_config = Path(args.base_config)
    experiment_dir = Path(
        args.experiment_dir
        or "/scratch/p324228/runtime_data/yeast/experiments/delta_1_27206857"
    )
    movies = ["mov1"] if args.smoke_test else list(args.movies)
    movie_specs = build_movie_specs(
        base_config_path=base_config,
        experiment_dir=experiment_dir,
        movies=movies,
    )
    validate_movie_specs(movie_specs)

    base_fp, annotation, seed = load_base_preprocess_and_annotation(base_config)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "TAP residual sweep phase=%s movies=%s out=%s",
        args.phase,
        movies,
        out_dir,
    )

    prior = _load_prior_context(args)
    blur_sigma = _resolve_blur_sigma(args, prior, base_fp)

    baseline_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    trackpy_rows: list[dict[str, Any]] = []
    postfilter_rows: list[dict[str, Any]] = []
    blur_cache_dir: Path | None = None

    if args.phase in {"baseline", "all"} and prior is None:
        baseline_rows = run_baseline_phase(
            args=args,
            movies=movies,
            movie_specs=movie_specs,
            base_fp=base_fp,
            annotation=annotation,
            seed=seed,
            out_dir=out_dir,
        )

    if args.phase in {"threshold", "refine"} or (args.phase == "all" and prior is not None):
        threshold_rows, blur_cache_dir = run_threshold_phase(
            args=args,
            movies=movies,
            movie_specs=movie_specs,
            base_fp=base_fp,
            annotation=annotation,
            seed=seed,
            out_dir=out_dir,
            blur_sigma=blur_sigma,
            prior=prior,
        )

    anchor_source_rows = threshold_rows or baseline_rows
    anchor_trial_dir: Path | None = None
    postfilter_anchor: Path | None = None

    if args.phase in {"trackpy", "postfilter", "refine", "all"} and (
        anchor_source_rows or args.anchor_trial_dir
    ):
        anchor_trial_dir = _resolve_anchor(args, anchor_source_rows, prior=prior)

    if args.phase in {"trackpy", "refine"} or (args.phase == "all" and anchor_trial_dir is not None):
        assert anchor_trial_dir is not None
        trackpy_rows = run_trackpy_phase(
            args=args,
            movies=movies,
            movie_specs=movie_specs,
            annotation=annotation,
            seed=seed,
            out_dir=out_dir,
            anchor_trial_dir=anchor_trial_dir,
            phase_dir_name=str(args.trackpy_phase_dir),
        )

    if args.phase == "postfilter" and args.anchor_trial_dir:
        postfilter_anchor = Path(args.anchor_trial_dir)
    elif args.phase in {"postfilter", "all"} and anchor_trial_dir is not None and not threshold_rows:
        postfilter_anchor = anchor_trial_dir
    elif trackpy_rows:
        postfilter_anchor = Path(str(select_best_trial(trackpy_rows)["trial_dir"]))
    elif threshold_rows:
        postfilter_anchor = Path(str(select_best_trial(threshold_rows)["trial_dir"]))
    elif args.phase == "refine" and out_dir.is_dir():
        trackpy_phase = out_dir / "phase_trackpy" / "trials.csv"
        if trackpy_phase.is_file():
            trackpy_df = pd.read_csv(trackpy_phase)
            if not trackpy_df.empty:
                postfilter_anchor = Path(str(select_best_trial(trackpy_df.to_dict("records"))["trial_dir"]))

    if args.phase in {"postfilter", "refine"} or (args.phase == "all" and postfilter_anchor):
        assert postfilter_anchor is not None
        postfilter_rows = run_postfilter_phase(
            args=args,
            movies=movies,
            movie_specs=movie_specs,
            out_dir=out_dir,
            anchor_trial_dir=postfilter_anchor,
        )

    all_rows = baseline_rows + threshold_rows + trackpy_rows + postfilter_rows
    if all_rows:
        _write_trials_csv(all_rows, out_dir / "trials_all_phases.csv")
        overall_winners = _write_winners(
            out_dir,
            phase="all",
            rows=all_rows,
            min_precision_target=float(args.min_precision_target),
            min_recall_floor=float(args.min_recall_floor),
        )
        summary = {
            "prior_sweep_dir": str(args.prior_sweep_dir) if args.prior_sweep_dir else None,
            "blur_sigma": blur_sigma,
            "blur_cache_dir": str(blur_cache_dir) if blur_cache_dir else None,
            "anchor_trial_dir": str(anchor_trial_dir) if anchor_trial_dir else None,
            "postfilter_anchor_trial_dir": str(postfilter_anchor) if postfilter_anchor else None,
            "phases_run": [p for p, rows in (
                ("baseline", baseline_rows),
                ("threshold", threshold_rows),
                ("trackpy", trackpy_rows),
                ("postfilter", postfilter_rows),
            ) if rows],
            "winners": overall_winners,
        }
        (out_dir / "sweep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("================================================================================")
        logger.info("OVERALL WINNERS (all phases)")
        log_winners_summary(overall_winners, logger=logger)
        logger.info("Wrote %s", out_dir / "trials_all_phases.csv")
        logger.info("Wrote %s", out_dir / "best_winners.json")
        logger.info("================================================================================")


if __name__ == "__main__":
    main()
