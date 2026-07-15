#!/usr/bin/env python3
"""Grid sweep for nearest budding-site candidate generation recall."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.experiments.candidate_generation_sweep.evaluate import (
    build_raw_movies_from_experiment_dir,
    evaluate_trial,
    load_sweep_base_config,
)
from pipeline.experiments.candidate_generation_sweep.grid import DEFAULT_SWEEP_GRID, iter_grid

logger = logging.getLogger(__name__)


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep nearest budding-site candidate generation (initial recall only)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="pipeline/experiments/candidate_generation_sweep/delta_1_mov16.json",
        help="Base JSON config (annotation filters, fixed candidate_generation defaults)",
    )
    parser.add_argument(
        "--experiment-dir",
        type=str,
        default=None,
        help="Override experiment root containing eval_mov* directories",
    )
    parser.add_argument(
        "--image-root",
        type=str,
        default="/scratch/p324228/data/yeast",
        help="Directory with movX_edge_2.tif images",
    )
    parser.add_argument(
        "--movies",
        nargs="+",
        default=["mov1", "mov2", "mov3", "mov4", "mov5", "mov6"],
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output directory for trials.csv and best_params.json",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a tiny 2-trial grid on mov1 only",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _write_best(out_dir: Path, trials: pd.DataFrame) -> None:
    if trials.empty:
        return
    best = trials.sort_values(
        ["initial_candidate_recall_macro", "max_candidates"],
        ascending=[False, True],
    ).iloc[0]
    payload = {
        "initial_candidate_recall_macro": float(best["initial_candidate_recall_macro"]),
        "params": {
            "max_candidates": int(best["max_candidates"]),
            "candidate_frame_pad": int(best["candidate_frame_pad"]),
            "max_centroid_dist_px": None
            if pd.isna(best.get("max_centroid_dist_px"))
            else float(best["max_centroid_dist_px"]),
        },
        "trial_id": int(best["trial_id"]),
    }
    (out_dir / "best_params.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    _configure_logging(args.verbose)

    base_cfg = load_sweep_base_config(Path(args.config))
    experiment_dir = Path(
        args.experiment_dir
        or base_cfg.get("experiment_dir")
        or "/scratch/p324228/runtime_data/yeast/experiments/delta_1_27206857"
    )
    image_root = Path(args.image_root)
    movies = ["mov1"] if args.smoke_test else list(args.movies)
    raw_movies = build_raw_movies_from_experiment_dir(experiment_dir, movies, image_root=image_root)

    grid = dict(DEFAULT_SWEEP_GRID)
    if args.smoke_test:
        grid = {
            "max_candidates": [4, 8],
            "candidate_frame_pad": [2],
            "max_centroid_dist_px": [None],
        }

    trials = iter_grid(grid)
    logger.info(
        "Starting candidate-generation sweep: %d trials, movies=%s, experiment_dir=%s",
        len(trials),
        movies,
        experiment_dir,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for trial_id, params in enumerate(trials):
        row = evaluate_trial(
            trial_id=trial_id,
            trial_params=params,
            raw_movies=raw_movies,
            base_cfg=base_cfg,
            experiment_dir=experiment_dir,
        )
        rows.append(row)
        logger.info(
            "Trial %d/%d recall_macro=%.3f params=%s",
            trial_id + 1,
            len(trials),
            float(row.get("initial_candidate_recall_macro", float("nan"))),
            params,
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "trials.csv", index=False)
    _write_best(out_dir, df)
    logger.info("Wrote %s", out_dir / "trials.csv")
    logger.info("Wrote %s", out_dir / "best_params.json")


if __name__ == "__main__":
    main()
