#!/usr/bin/env python3
"""Sweep TAP residual seeded-detail mask extraction parameters."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from pipeline.bud_preprocess_optimization import build_movie_eval_spec, validate_movie_specs
from pipeline.config import load_pipeline_config
from pipeline.experiments.tap_residual_seeded_detail.evaluate import evaluate_seeded_detail_trial
from pipeline.experiments.tap_residual_seeded_detail.grid import build_smoke_grid
from pipeline.experiments.tap_residual_seeded_detail.winners import (
    select_trials_by_role,
    winner_payload,
)
from pipeline.experiments.tap_residual_sweep.evaluate import (
    build_movie_specs,
    load_base_preprocess_and_annotation,
)
from pipeline.paths import expand_path

logger = logging.getLogger(__name__)


def _infer_delta_pattern(config_path: Path) -> str:
    stem = config_path.stem
    if stem.startswith("pipeline_config_"):
        body = stem[len("pipeline_config_") :]
        if body.endswith("_base"):
            return body[: -len("_base")]
        if "_mov" in body:
            return body.rsplit("_mov", 1)[0]
        return body
    return "delta_1"


def build_movie_specs_for_config(
    *,
    config_path: Path,
    movies: Sequence[str],
    experiment_dir: Path,
) -> list:
    """Resolve per-movie eval specs from base or per-movie YAML config."""
    delta_pattern = _infer_delta_pattern(config_path)
    config_dir = config_path.parent
    specs = []
    for movie in movies:
        movie_cfg = config_dir / f"pipeline_config_{delta_pattern}_{movie}.yaml"
        if not movie_cfg.is_file():
            raise FileNotFoundError(
                f"Missing movie config for {movie}: {movie_cfg}\n"
                f"Expected configs/pipeline_config_{delta_pattern}_<movie>.yaml"
            )
        specs.append(
            build_movie_eval_spec(
                movie_config_path=movie_cfg,
                experiment_dir=experiment_dir,
                name=movie,
            )
        )
    return specs


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep TAP residual seeded-detail bud mask extraction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, required=True, help="Base or movie pipeline YAML")
    parser.add_argument("--movies", nargs="+", default=["mov1", "mov2"])
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--feature-channel", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-workers", type=int, default=None, help="Stage-3 parallel frame workers")
    parser.add_argument("--movie-parallel-workers", type=int, default=1)
    parser.add_argument("--save-overlays", action="store_true")
    parser.add_argument("--overlay-max-tp", type=int, default=50)
    parser.add_argument("--trackpy-max-area-ratio", type=float, default=8.0)
    parser.add_argument("--trackpy-max-dist", type=float, default=9.0)
    parser.add_argument("--max-dist", type=float, default=10.0, help="Bud match distance for evaluation")
    parser.add_argument("--max-dt", type=float, default=10.0, help="Bud match max frame offset for evaluation")
    parser.add_argument("--experiment-dir", type=str, default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )

    config_path = Path(args.config)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")

    pipeline_cfg = load_pipeline_config(config_path)
    experiment_dir = expand_path(args.experiment_dir or pipeline_cfg.tarrow.experiment_dir)
    if experiment_dir is None:
        raise ValueError("experiment_dir must be set via --experiment-dir or tarrow.experiment_dir in config")

    base_bud_extraction, base_bud_tracking, seed = load_base_preprocess_and_annotation(config_path)
    if args.feature_channel is not None:
        base_bud_extraction.feature_channel = int(args.feature_channel)

    movies = list(args.movies)
    movie_specs = build_movie_specs_for_config(
        config_path=config_path,
        movies=movies,
        experiment_dir=Path(experiment_dir),
    )
    validate_movie_specs(movie_specs)

    grid = build_smoke_grid(
        production_threshold_percentile=float(base_bud_extraction.tap_residual_threshold_percentile),
        default_min_region_area=int(base_bud_extraction.min_region_area),
        default_max_region_area=int(base_bud_extraction.max_region_area),
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print(f"Would run {len(grid)} trials on movies {movies}")
        print(f"Output root: {out_dir}")
        print(f"Experiment dir (features): {experiment_dir}")
        print(f"TrackPy frozen: max_area_ratio={args.trackpy_max_area_ratio}, max_dist={args.trackpy_max_dist}")
        for trial_id, params in enumerate(grid):
            print(f"  trial_{trial_id:03d}: {params}")
        return 0

    rows: list[dict[str, Any]] = []
    for trial_id, params in enumerate(grid):
        rows.append(
            evaluate_seeded_detail_trial(
                trial_id=trial_id,
                trial_params=params,
                movies=movie_specs,
                base_bud_extraction=base_bud_extraction,
                base_bud_tracking=base_bud_tracking,
                out_dir=out_dir,
                seed=seed,
                max_dist=float(args.max_dist),
                max_dt=float(args.max_dt),
                trackpy_max_area_ratio=float(args.trackpy_max_area_ratio),
                trackpy_max_dist=float(args.trackpy_max_dist),
                parallel_workers=args.max_workers,
                movie_parallel_workers=int(args.movie_parallel_workers),
                save_overlays=bool(args.save_overlays),
                overlay_max_tp=int(args.overlay_max_tp),
                feature_channel=args.feature_channel,
            )
        )

    summary_csv = out_dir / "sweep_summary.csv"
    summary_json = out_dir / "sweep_summary.json"
    pd.DataFrame(rows).to_csv(summary_csv, index=False)
    summary_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    winners = select_trials_by_role(rows)
    best_payload = {
        role: winner_payload(role, row) if row is not None else None
        for role, row in winners.items()
    }
    (out_dir / "best_by_role.json").write_text(json.dumps(best_payload, indent=2), encoding="utf-8")

    logger.info("Wrote %s (%d trials)", summary_csv, len(rows))
    logger.info("Best joint F1_micro=%.3f", best_payload["joint_optimum"]["metrics"]["F1_micro"] if best_payload["joint_optimum"] else float("nan"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
