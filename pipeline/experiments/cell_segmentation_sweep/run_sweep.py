#!/usr/bin/env python3
"""Small Optuna sweep for cell segmentation with frozen bud-preprocess winner."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.config import load_pipeline_config
from pipeline.experiments.bud_detection_sweep.config import load_base_config
from pipeline.experiments.bud_detection_sweep.parallelism import resolve_sweep_parallelism
from pipeline.experiments.bud_detection_sweep.apply_winner import (
    DEFAULT_POSTFILTER_JSON,
    DEFAULT_TRACKPY_CONFIG,
)
from pipeline.experiments.cell_segmentation_sweep.ensure_frozen_bud import ensure_bud_anchor
from pipeline.experiments.cell_segmentation_sweep.evaluate_trial import evaluate_trial, resolve_movies
from pipeline.experiments.cell_segmentation_sweep.trial_params import flatten_trial_params, suggest_cell_seg_params

logger = logging.getLogger(__name__)

DEFAULT_FROZEN_PREPROCESS = (
    "/scratch/p324228/runtime_data/yeast/bud_detection_sweep/mov123_v1/phase_rescue/best_params.json"
)
BUD_ANCHOR_MODES = ("trackpy_postfilter", "rescue_preprocess")


def _configure_logging(verbose: bool) -> None:
    """Configure root logging for cell-segmentation sweep CLI."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for cell-segmentation sweep execution."""
    parser = argparse.ArgumentParser(
        description="Cell segmentation parameter sweep (frozen bud-detection anchor)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base-config", type=str, default="configs/pipeline_config_delta_1_base.yaml")
    parser.add_argument("--experiment-dir", type=str, required=True)
    parser.add_argument("--movie-config-dir", type=str, default="configs")
    parser.add_argument("--movies", nargs="+", default=["mov1", "mov2", "mov3", "mov4", "mov5", "mov6"])
    parser.add_argument("--n-trials", type=int, default=18)
    parser.add_argument("--study-name", type=str, default="cell_seg_v1")
    parser.add_argument("--out", type=str, required=True, help="Sweep output root")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--bud-anchor-mode",
        choices=BUD_ANCHOR_MODES,
        default="trackpy_postfilter",
        help="Phase 0 bud anchor: mov16 trackpy+postfilter stack or rescue preprocess only",
    )
    parser.add_argument(
        "--trackpy-config",
        type=str,
        default=str(DEFAULT_TRACKPY_CONFIG),
        help="TrackPy joint winner JSON (feature_preprocess + annotation)",
    )
    parser.add_argument(
        "--postfilter-json",
        type=str,
        default=str(DEFAULT_POSTFILTER_JSON),
        help="Postfilter winner JSON (applied after Step 5 in trackpy_postfilter mode)",
    )
    parser.add_argument(
        "--frozen-preprocess-json",
        type=str,
        default=DEFAULT_FROZEN_PREPROCESS,
        help="Rescue/bud-preprocess winner (rescue_preprocess mode only)",
    )
    parser.add_argument("--experiments-config", type=str, default="pipeline/lineages/mother_assignment/experiments_config.json")
    parser.add_argument("--cellpose-model-path", type=str, default=None)
    parser.add_argument("--optuna-n-jobs", type=int, default=1)
    parser.add_argument("--movie-parallel-workers", type=int, default=1)
    parser.add_argument("--skip-frozen-bud", action="store_true", help="Skip Phase 0 bud anchor refresh")
    parser.add_argument("--keep-trial-artifacts", action="store_true")
    parser.add_argument("--fresh-study", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _repo_root() -> Path:
    """Return repository root inferred from this module location."""
    return Path(__file__).resolve().parents[3]


def _write_best_artifacts(out_dir: Path, *, best_trial: dict[str, Any]) -> None:
    """Write concise best-trial artifacts under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    params = best_trial.get("params") or best_trial.get("param_overrides") or {}
    with (out_dir / "best_params.json").open("w", encoding="utf-8") as handle:
        json.dump(params, handle, indent=2)
    with (out_dir / "best_trial_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "number": best_trial.get("number"),
                "objective_value": best_trial.get("objective_value"),
                "initial_candidate_recall_macro": best_trial.get("initial_candidate_recall_macro"),
                "frame_coverage_macro": best_trial.get("frame_coverage_macro"),
                "trial_dir": best_trial.get("trial_dir"),
            },
            handle,
            indent=2,
        )


def _trials_to_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten completed trial rows into a reporting DataFrame."""
    records: list[dict[str, Any]] = []
    for row in rows:
        flat = flatten_trial_params(row.get("params", {}))
        records.append(
            {
                "number": row.get("number"),
                "objective_value": row.get("objective_value"),
                "initial_candidate_recall_macro": row.get("initial_candidate_recall_macro"),
                "frame_coverage_macro": row.get("frame_coverage_macro"),
                "frame_coverage_min_worst_movie": row.get("frame_coverage_min_worst_movie"),
                "trial_dir": row.get("trial_dir"),
                **flat,
            }
        )
    return pd.DataFrame(records)


def main(argv: list[str] | None = None) -> int:
    """Run cell-segmentation sweep including frozen-bud anchor preparation."""
    args = _parse_args(argv)
    _configure_logging(args.verbose)

    repo = _repo_root()
    base_config_path = Path(args.base_config)
    if not base_config_path.is_absolute():
        base_config_path = repo / base_config_path

    out_root = Path(args.out)
    phase_dir = out_root / "phase_cell_seg"
    trials_root = phase_dir / "trials"
    phase_dir.mkdir(parents=True, exist_ok=True)
    trials_root.mkdir(parents=True, exist_ok=True)

    movies = list(args.movies)
    if args.smoke_test:
        movies = movies[:1]
        args.n_trials = 1

    movie_config_dir = Path(args.movie_config_dir)
    if not movie_config_dir.is_absolute():
        movie_config_dir = repo / movie_config_dir

    experiments_cfg = Path(args.experiments_config)
    if not experiments_cfg.is_absolute():
        experiments_cfg = repo / experiments_cfg

    base_config_dict = load_base_config(base_config_path)
    _ = load_pipeline_config(base_config_path)

    movie_specs = resolve_movies(
        experiment_dir=args.experiment_dir,
        movie_names=movies,
        movie_config_dir=movie_config_dir,
    )

    parallelism = resolve_sweep_parallelism(
        n_movies=len(movies),
        optuna_n_jobs=args.optuna_n_jobs,
        movie_parallel_workers=args.movie_parallel_workers,
    )

    if args.dry_run:
        logger.info(
            "Dry run: movies=%s out=%s anchor_mode=%s n_trials=%d",
            movies,
            out_root,
            args.bud_anchor_mode,
            args.n_trials,
        )
        if args.bud_anchor_mode == "trackpy_postfilter":
            logger.info("  trackpy_config=%s postfilter_json=%s", args.trackpy_config, args.postfilter_json)
        else:
            logger.info("  frozen_preprocess_json=%s", args.frozen_preprocess_json)
        return 0

    if not args.skip_frozen_bud:
        ensure_bud_anchor(
            movie_specs,
            base_config_dict=base_config_dict,
            mode=args.bud_anchor_mode,
            trackpy_config=args.trackpy_config,
            postfilter_json=args.postfilter_json if args.bud_anchor_mode == "trackpy_postfilter" else None,
            frozen_preprocess_json=args.frozen_preprocess_json,
            cellpose_model_path=args.cellpose_model_path,
            out_summary=phase_dir / "bud_anchor.json",
        )
    else:
        logger.info("Skipping bud anchor Phase 0 (--skip-frozen-bud)")

    try:
        import optuna
    except ImportError:
        logger.error("Optuna required: pip install optuna")
        return 1

    storage_path = phase_dir / "study.sqlite3"
    if args.fresh_study and storage_path.exists():
        storage_path.unlink()

    study = optuna.create_study(
        study_name=args.study_name,
        storage=f"sqlite:///{storage_path}",
        load_if_exists=not args.fresh_study,
        direction="maximize",
    )

    base_cellpose = dict(base_config_dict.get("cellpose", {}))
    base_tracking = dict(base_config_dict.get("cell_tracking", {}))

    def objective(trial: Any) -> float:
        trial_params = suggest_cell_seg_params(
            trial,
            base_cellpose=base_cellpose,
            base_tracking=base_tracking,
        )
        trial_dir = trials_root / f"trial_{trial.number:04d}"
        result = evaluate_trial(
            movies=movie_specs,
            base_config_dict=base_config_dict,
            trial_params=trial_params,
            trial_dir=trial_dir,
            experiments_cfg_path=experiments_cfg,
            cellpose_model_path=args.cellpose_model_path,
            movie_parallel_workers=parallelism.movie_parallel_workers,
            keep_artifacts=args.keep_trial_artifacts,
        )
        flat = flatten_trial_params(trial_params)
        for key, value in flat.items():
            trial.set_user_attr(key, value)
        for key in (
            "initial_candidate_recall_macro",
            "frame_coverage_macro",
            "frame_coverage_min_worst_movie",
            "objective_value",
            "warning_flags",
        ):
            trial.set_user_attr(key, result.get(key))
        trial.set_user_attr("trial_dir", result["trial_dir"])
        trial.set_user_attr("per_movie", result["per_movie"])
        trial.set_user_attr("params", trial_params)
        return float(result["objective_value"])

    study.optimize(
        objective,
        n_trials=args.n_trials,
        n_jobs=parallelism.optuna_n_jobs,
        show_progress_bar=not args.verbose,
    )

    completed_rows: list[dict[str, Any]] = []
    for trial in study.trials:
        if trial.state.name != "COMPLETE":
            continue
        completed_rows.append(
            {
                "number": trial.number,
                "objective_value": trial.value,
                "initial_candidate_recall_macro": trial.user_attrs.get("initial_candidate_recall_macro"),
                "frame_coverage_macro": trial.user_attrs.get("frame_coverage_macro"),
                "frame_coverage_min_worst_movie": trial.user_attrs.get("frame_coverage_min_worst_movie"),
                "trial_dir": trial.user_attrs.get("trial_dir"),
                "params": trial.user_attrs.get("params", {}),
            }
        )

    df = _trials_to_dataframe(completed_rows)
    df.to_csv(phase_dir / "trials.csv", index=False)

    if completed_rows:
        best = max(completed_rows, key=lambda row: float(row.get("objective_value") or -1e9))
        _write_best_artifacts(phase_dir, best_trial=best)
        _write_best_artifacts(out_root, best_trial=best)
        logger.info(
            "Best trial=%s recall=%.3f coverage=%.3f objective=%.3f dir=%s",
            best.get("number"),
            float(best.get("initial_candidate_recall_macro") or 0),
            float(best.get("frame_coverage_macro") or 0),
            float(best.get("objective_value") or 0),
            best.get("trial_dir"),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
