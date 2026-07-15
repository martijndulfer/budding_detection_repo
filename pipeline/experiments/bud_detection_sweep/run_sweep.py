#!/usr/bin/env python3
"""Phased Optuna sweeps for bud detection parameters."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.bud_event_labels import export_labeled_events_for_trial
from pipeline.config import load_pipeline_config
from pipeline.experiments.bud_detection_sweep.config import load_base_config, write_trial_config
from pipeline.experiments.bud_detection_sweep.evaluate_trial import evaluate_trial, resolve_movies
from pipeline.experiments.bud_detection_sweep.parallelism import resolve_sweep_parallelism
from pipeline.experiments.bud_detection_sweep.postfilter import evaluate_postfilter_trial, suggest_postfilter_params
from pipeline.experiments.bud_detection_sweep.summarize_sweep import (
    export_pareto_trials,
    select_best_trial,
    select_trials_by_objective,
    trials_to_dataframe,
    write_best_artifacts,
    write_multi_best_artifacts,
)
from pipeline.experiments.bud_detection_sweep.trial_params import (
    DEFAULT_STAGE1_ANCHOR,
    flatten_trial_params,
    suggest_joint_params,
    suggest_rescue_params,
    suggest_trackpy_params,
)

logger = logging.getLogger(__name__)

PHASES = ("rescue", "joint", "trackpy", "trackpy_mo", "postfilter", "baseline")
MO_PHASES = frozenset({"trackpy_mo"})


def _configure_logging(verbose: bool) -> None:
    """Configure root logging for sweep CLI execution."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for phased bud-detection sweep execution."""
    parser = argparse.ArgumentParser(
        description="Phased bud detection parameter sweep (isolated experiment framework)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base-config", type=str, default="configs/pipeline_config_delta_1_base.yaml")
    parser.add_argument("--experiment-dir", type=str, required=True)
    parser.add_argument("--movie-config-dir", type=str, default="configs")
    parser.add_argument("--movies", nargs="+", default=["mov1", "mov2", "mov3", "mov4", "mov5", "mov6"])
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--n-trials", type=int, default=40)
    parser.add_argument("--study-name", type=str, default=None)
    parser.add_argument("--out", type=str, required=True, help="Experiment output root")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-dist", type=float, default=10.0)
    parser.add_argument("--max-dt", type=float, default=10.0)
    parser.add_argument("--parallel-workers", type=int, default=None, help="Per-movie frame workers (auto from CPU budget if omitted)")
    parser.add_argument("--movie-parallel-workers", type=int, default=None, help="Movies evaluated concurrently per trial (default: all movies)")
    parser.add_argument("--optuna-n-jobs", type=int, default=None, help="Concurrent Optuna trials (default: 1)")
    parser.add_argument("--screen-frame-stride", type=int, default=1, help="Approximate screening: process every Nth frame (>=1)")
    parser.add_argument("--joint-tune-rescue", action="store_true", help="Joint phase: narrow-tune rescue around best rescue (default: freeze rescue when seeded)")
    parser.add_argument("--keep-trial-artifacts", action="store_true")
    parser.add_argument("--max-events-per-movie", type=int, default=None)
    parser.add_argument("--stage1-anchor-json", type=str, default=None, help="JSON with fixed Stage-1 params for rescue phase")
    parser.add_argument("--seed-from-best-rescue", type=str, default=None, help="best_params.json from rescue phase for joint")
    parser.add_argument("--frozen-preprocess-config", type=str, default=None, help="best_config.json for trackpy phase")
    parser.add_argument("--fixed-config-json", type=str, default=None, help="Full trial params JSON for baseline/fixed eval (no sampling)")
    parser.add_argument("--anchor-trial-dir", type=str, default=None, help="Completed trackpy trial dir for postfilter phase")
    parser.add_argument("--export-event-labels", action="store_true", help="Write pipeline_event_labels.csv (TP/FP features) per trial")
    parser.add_argument("--fresh-study", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _phase_dir(out: Path, phase: str) -> Path:
    """Return output directory for a single sweep phase."""
    return out / f"phase_{phase}"


def _load_json(path: str | None) -> dict[str, Any]:
    """Load JSON object from path; return empty dict when no path is provided."""
    if not path:
        return {}
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sample_params(
    phase: str,
    trial: Any,
    args: argparse.Namespace,
    fixed_rescue: dict[str, Any],
    frozen_fp: dict[str, Any],
) -> dict[str, Any]:
    """Sample/construct phase-specific trial parameters for one Optuna trial."""
    if phase == "rescue":
        anchor = dict(DEFAULT_STAGE1_ANCHOR)
        anchor.update(_load_json(args.stage1_anchor_json).get("feature_preprocess", {}))
        return suggest_rescue_params(trial, stage1_anchor=anchor)
    if phase == "joint":
        fixed = fixed_rescue.get("feature_preprocess", fixed_rescue)
        rescue_fp = dict(fixed) if fixed else None
        if rescue_fp and args.joint_tune_rescue:
            return suggest_joint_params(
                trial,
                tune_rescue=False,
                narrowed_rescue=rescue_fp,
            )
        return suggest_joint_params(
            trial,
            fixed_rescue=rescue_fp if rescue_fp else None,
            tune_rescue=not bool(rescue_fp),
        )
    if phase in {"trackpy", "trackpy_mo"}:
        params = suggest_trackpy_params(trial)
        if frozen_fp:
            params["feature_preprocess"] = dict(frozen_fp)
        return params
    if phase == "postfilter":
        return suggest_postfilter_params(trial)
    raise ValueError(phase)


def _collect_completed_trial_rows(study: Any, trials_root: Path) -> list[dict[str, Any]]:
    """Rebuild trial summaries from disk (safe with Optuna ``n_jobs > 1``)."""
    import optuna

    rows: list[dict[str, Any]] = []
    for trial in study.trials:
        if trial.state != optuna.trial.TrialState.COMPLETE:
            continue
        trial_dir = trials_root / f"trial_{trial.number:04d}"
        metrics_path = trial_dir / "trial_metrics.json"
        if not metrics_path.exists():
            continue
        with metrics_path.open("r", encoding="utf-8") as handle:
            result = json.load(handle)
        rows.append(
            {
                "number": trial.number,
                "params": result.get("param_overrides", {}),
                "status": "complete",
                **result,
            }
        )
    return rows


def _maybe_export_event_labels(
    *,
    trial_dir: Path,
    movie_specs: list[Any],
    args: argparse.Namespace,
) -> None:
    """Optionally export TP/FP event labels for downstream diagnostics."""
    if not args.export_event_labels:
        return
    labels_df = export_labeled_events_for_trial(
        trial_dir=trial_dir,
        movies=[m.name for m in movie_specs],
        max_dist=args.max_dist,
        max_dt=args.max_dt,
        manual_buds_by_movie={m.name: m.manual_buds_csv for m in movie_specs},
    )
    if not labels_df.empty:
        labels_df.to_csv(trial_dir / "pipeline_event_labels.csv", index=False)


def _run_baseline(
    *,
    args: argparse.Namespace,
    movie_specs: list[Any],
    base_config_dict: dict[str, Any],
    pipeline_config: Any,
    phase_dir: Path,
    parallelism: Any,
    screen_stride: int,
    frozen_fp: dict[str, Any],
) -> int:
    """Run one fixed-parameter baseline trial and write best artifacts."""
    fixed = _load_json(args.fixed_config_json)
    if not fixed:
        if frozen_fp:
            fixed = {"feature_preprocess": dict(frozen_fp)}
        else:
            logger.error("baseline phase requires --fixed-config-json or --frozen-preprocess-config")
            return 1

    trial_dir = phase_dir / "trial_0000"
    result = evaluate_trial(
        movies=movie_specs,
        base_config_dict=base_config_dict,
        trial_params=fixed,
        trial_dir=trial_dir,
        pipeline_config=pipeline_config,
        seed=args.seed,
        max_dist=args.max_dist,
        max_dt=args.max_dt,
        parallel_workers=parallelism.frame_parallel_workers,
        movie_parallel_workers=parallelism.movie_parallel_workers,
        keep_artifacts=True,
        save_visualizations=False,
        save_preprocess_tiff=False,
        screen_frame_stride=screen_stride,
        max_events_per_movie=args.max_events_per_movie,
    )
    _maybe_export_event_labels(trial_dir=trial_dir, movie_specs=movie_specs, args=args)

    row = {"number": 0, "params": fixed, "status": "complete", **result}
    df = trials_to_dataframe([row], phase="baseline")
    df.to_csv(phase_dir / "trials.csv", index=False)
    write_best_artifacts(out_dir=phase_dir, phase="baseline", best_trial=row, base_config=base_config_dict)
    write_best_artifacts(out_dir=Path(args.out), phase="baseline", best_trial=row, base_config=base_config_dict)
    logger.info(
        "Baseline recall_macro=%.3f precision_macro=%.3f dir=%s",
        result["recall_macro"],
        result["precision_macro"],
        trial_dir,
    )
    return 0


def _run_postfilter(
    *,
    args: argparse.Namespace,
    movie_specs: list[Any],
    base_config_dict: dict[str, Any],
    phase_dir: Path,
    trials_root: Path,
    parallelism: Any,
) -> int:
    """Run Optuna postfilter phase anchored to cached trackpy trial outputs."""
    if not args.anchor_trial_dir:
        logger.error("postfilter phase requires --anchor-trial-dir")
        return 1

    try:
        import optuna
    except ImportError:
        logger.error("Optuna required: pip install optuna")
        return 1

    storage_path = phase_dir / "study.sqlite3"
    if args.fresh_study and storage_path.exists():
        storage_path.unlink()

    study_name = args.study_name or f"postfilter_v1"
    study = optuna.create_study(
        study_name=study_name,
        storage=f"sqlite:///{storage_path}",
        load_if_exists=True,
        direction="maximize",
    )

    def objective(trial: Any) -> float:
        trial_params = _sample_params("postfilter", trial, args, {}, {})
        trial_dir = trials_root / f"trial_{trial.number:04d}"
        result = evaluate_postfilter_trial(
            movies=movie_specs,
            anchor_trial_dir=args.anchor_trial_dir,
            postfilter_params=trial_params,
            trial_dir=trial_dir,
            max_dist=args.max_dist,
            max_dt=args.max_dt,
            export_event_labels=args.export_event_labels,
        )
        flat = flatten_trial_params(trial_params)
        for key, value in flat.items():
            trial.set_user_attr(key, value)
        for key in ("recall_macro", "precision_macro", "f1_macro", "recall_min", "objective_value", "warning_flags"):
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

    completed_rows = _collect_completed_trial_rows(study, trials_root)
    df = trials_to_dataframe(completed_rows, phase="postfilter")
    df.to_csv(phase_dir / "trials.csv", index=False)

    best = select_best_trial(completed_rows)
    if best is not None:
        write_best_artifacts(out_dir=phase_dir, phase="postfilter", best_trial=best, base_config=base_config_dict)
        write_best_artifacts(out_dir=Path(args.out), phase="postfilter", best_trial=best, base_config=base_config_dict)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run selected sweep phase end-to-end and persist trial/best artifacts."""
    args = _parse_args(argv)
    _configure_logging(args.verbose)

    repo_root = Path(__file__).resolve().parents[3]
    base_config_path = Path(args.base_config)
    if not base_config_path.is_absolute():
        base_config_path = repo_root / base_config_path

    out_root = Path(args.out)
    phase_dir = _phase_dir(out_root, args.phase)
    phase_dir.mkdir(parents=True, exist_ok=True)
    trials_root = phase_dir / "trials"
    trials_root.mkdir(parents=True, exist_ok=True)

    movies = list(args.movies)
    if args.smoke_test:
        movies = movies[:1]
        args.n_trials = 1

    base_config_dict = load_base_config(base_config_path)
    pipeline_config = load_pipeline_config(base_config_path)
    movie_config_dir = Path(args.movie_config_dir)
    if not movie_config_dir.is_absolute():
        movie_config_dir = repo_root / movie_config_dir

    movie_specs = resolve_movies(
        experiment_dir=args.experiment_dir,
        movie_names=movies,
        movie_config_dir=movie_config_dir,
    )

    fixed_rescue = _load_json(args.seed_from_best_rescue)
    frozen_cfg = _load_json(args.frozen_preprocess_config)
    frozen_fp = frozen_cfg.get("feature_preprocess", frozen_cfg)

    parallelism = resolve_sweep_parallelism(
        n_movies=len(movies),
        optuna_n_jobs=args.optuna_n_jobs,
        movie_parallel_workers=args.movie_parallel_workers,
        frame_parallel_workers=args.parallel_workers,
    )
    screen_stride = max(1, int(args.screen_frame_stride))
    if args.phase in {"trackpy", "trackpy_mo", "postfilter", "baseline"} and screen_stride > 1:
        logger.warning("Ignoring screen-frame-stride=%d for phase %s (full-frame eval)", screen_stride, args.phase)
        screen_stride = 1

    study_name = args.study_name or f"mov16_{args.phase}_v1"
    storage_path = phase_dir / "study.sqlite3"

    logger.info(
        "Phase=%s movies=%s out=%s cpus=%d optuna_n_jobs=%d movie_workers=%d frame_workers=%d stride=%d",
        args.phase,
        movies,
        phase_dir,
        parallelism.total_cpus,
        parallelism.optuna_n_jobs,
        parallelism.movie_parallel_workers,
        parallelism.frame_parallel_workers,
        screen_stride,
    )

    if args.dry_run:
        print(json.dumps({
            "phase": args.phase,
            "movies": movies,
            "out": str(phase_dir),
            "study_name": study_name,
            "n_trials": args.n_trials,
            "base_config": str(base_config_path),
            "experiment_dir": args.experiment_dir,
            "fixed_rescue": fixed_rescue,
            "frozen_preprocess": frozen_fp,
            "anchor_trial_dir": args.anchor_trial_dir,
            "parallelism": parallelism.__dict__,
            "screen_frame_stride": screen_stride,
        }, indent=2))
        sample_params = {"feature_preprocess": {"multistage_enabled": True, **DEFAULT_STAGE1_ANCHOR}}
        if args.phase in {"trackpy", "trackpy_mo"}:
            sample_params = {"annotation": {"max_dist": 7}, "feature_preprocess": frozen_fp or {}}
        if args.phase == "postfilter":
            sample_params = {"postfilter": {"min_duration": 2, "max_velocity": 5.0}}
        write_trial_config(base_config_dict, sample_params, phase_dir / "dry_run_trial_config.json")
        print(f"Wrote sample config: {phase_dir / 'dry_run_trial_config.json'}")
        return 0

    if args.phase == "baseline":
        return _run_baseline(
            args=args,
            movie_specs=movie_specs,
            base_config_dict=base_config_dict,
            pipeline_config=pipeline_config,
            phase_dir=phase_dir,
            parallelism=parallelism,
            screen_stride=screen_stride,
            frozen_fp=frozen_fp,
        )

    if args.phase == "postfilter":
        return _run_postfilter(
            args=args,
            movie_specs=movie_specs,
            base_config_dict=base_config_dict,
            phase_dir=phase_dir,
            trials_root=trials_root,
            parallelism=parallelism,
        )

    try:
        import optuna
    except ImportError:
        logger.error("Optuna required: pip install optuna")
        return 1

    if args.fresh_study and storage_path.exists():
        storage_path.unlink()

    is_mo = args.phase in MO_PHASES
    if is_mo:
        study = optuna.create_study(
            study_name=study_name,
            storage=f"sqlite:///{storage_path}",
            load_if_exists=True,
            directions=["maximize", "maximize"],
        )
    else:
        study = optuna.create_study(
            study_name=study_name,
            storage=f"sqlite:///{storage_path}",
            load_if_exists=True,
            direction="maximize",
        )

    def objective(trial: Any) -> float | tuple[float, float]:
        trial_params = _sample_params(args.phase, trial, args, fixed_rescue, frozen_fp)
        trial_number = trial.number
        trial_dir = trials_root / f"trial_{trial_number:04d}"
        result = evaluate_trial(
            movies=movie_specs,
            base_config_dict=base_config_dict,
            trial_params=trial_params,
            trial_dir=trial_dir,
            pipeline_config=pipeline_config,
            seed=args.seed,
            max_dist=args.max_dist,
            max_dt=args.max_dt,
            parallel_workers=parallelism.frame_parallel_workers,
            movie_parallel_workers=parallelism.movie_parallel_workers,
            keep_artifacts=args.keep_trial_artifacts or args.export_event_labels,
            save_visualizations=False,
            save_preprocess_tiff=False,
            screen_frame_stride=screen_stride,
            max_events_per_movie=args.max_events_per_movie,
        )
        _maybe_export_event_labels(trial_dir=trial_dir, movie_specs=movie_specs, args=args)

        flat = flatten_trial_params(trial_params)
        for key, value in flat.items():
            trial.set_user_attr(key, value)
        for key in ("recall_macro", "precision_macro", "f1_macro", "recall_min", "objective_value", "warning_flags"):
            trial.set_user_attr(key, result.get(key))
        trial.set_user_attr("trial_dir", result["trial_dir"])
        trial.set_user_attr("per_movie", result["per_movie"])
        trial.set_user_attr("params", trial_params)

        logger.info(
            "Trial %d recall_macro=%.3f precision_macro=%.3f objective=%.4f warnings=%s",
            trial_number,
            result["recall_macro"],
            result["precision_macro"],
            result["objective_value"],
            result.get("warning_flags"),
        )
        if is_mo:
            return float(result["recall_macro"]), float(result["precision_macro"])
        return float(result["objective_value"])

    study.optimize(
        objective,
        n_trials=args.n_trials,
        n_jobs=parallelism.optuna_n_jobs,
        show_progress_bar=not args.verbose,
    )

    completed_rows = _collect_completed_trial_rows(study, trials_root)
    df = trials_to_dataframe(completed_rows, phase=args.phase)
    trials_csv = phase_dir / "trials.csv"
    df.to_csv(trials_csv, index=False)

    if is_mo:
        export_pareto_trials(study, phase_dir / "pareto_trials.csv")
        selections = select_trials_by_objective(completed_rows)
        write_multi_best_artifacts(
            out_dir=phase_dir,
            phase=args.phase,
            selections=selections,
            base_config=base_config_dict,
        )
        write_multi_best_artifacts(
            out_dir=out_root,
            phase=args.phase,
            selections=selections,
            base_config=base_config_dict,
        )
        for role, trial in selections.items():
            if trial is None:
                continue
            logger.info(
                "%s objective=%.4f recall=%.3f precision=%.3f dir=%s",
                role,
                trial.get("objective_value"),
                trial.get("recall_macro"),
                trial.get("precision_macro"),
                trial.get("trial_dir"),
            )
    else:
        best = select_best_trial(completed_rows)
        if best is not None:
            write_best_artifacts(out_dir=phase_dir, phase=args.phase, best_trial=best, base_config=base_config_dict)
            write_best_artifacts(out_dir=out_root, phase=args.phase, best_trial=best, base_config=base_config_dict)
            logger.info("Best trial objective=%.4f dir=%s", best.get("objective_value"), best.get("trial_dir"))

    logger.info("Wrote %s", trials_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
