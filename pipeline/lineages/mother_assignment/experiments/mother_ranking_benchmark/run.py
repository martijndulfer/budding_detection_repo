#!/usr/bin/env python3
"""Run the mother-ranking benchmark suite (thesis comparison table)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from mother_assignment.models.data import (
    apply_candidate_filter,
    candidate_recall_stats,
    load_candidate_table,
    validate_candidate_table,
)

from .evaluate import run_single_experiment
from .summarize import write_benchmark_report


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def run_benchmark(
    *,
    candidates: Path,
    out: Path,
    config_path: Path,
    candidate_filter: str = "none",
    max_iter: int = 100_000,
    class_weight: str | None = "balanced",
    C_values: list[float] | None = None,
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(config_path)

    seed = int(cfg.get("seed", 7))
    feature_sets = {str(k): list(v) for k, v in (cfg.get("feature_sets") or {}).items()}
    bio_weights = {str(k): float(v) for k, v in (cfg.get("bio_weights") or {}).items()}
    self_supervised_cfg = dict(cfg.get("self_supervised") or {})
    self_supervised_cfg["seed"] = seed
    self_supervised_cfg["bio_weight_prior"] = bio_weights
    experiments = list(cfg.get("experiments") or [])
    C_values = C_values or [0.001, 0.01, 0.1, 1.0, 10.0]

    original = load_candidate_table(candidates)
    filtered = apply_candidate_filter(original, candidate_filter)
    recall = candidate_recall_stats(original, filtered)
    recall["candidate_filter"] = candidate_filter

    all_predictions: list[pd.DataFrame] = []
    all_summaries: list[pd.DataFrame] = []
    all_coefficients: list[pd.DataFrame] = []
    metadata_rows: list[dict[str, Any]] = []

    for experiment in experiments:
        experiment_id = str(experiment["id"])
        feature_set_name = str(experiment["feature_set"])
        feature_cols = [c for c in feature_sets[feature_set_name] if c in filtered.columns]
        validate_candidate_table(filtered, feature_cols)

        exp_out = out / experiment_id
        exp_out.mkdir(parents=True, exist_ok=True)

        label = str(experiment.get("label", experiment_id))
        print(f"\n=== {label} ({experiment_id}) ===")
        print(f"  model:       {experiment['model']}")
        print(f"  uses labels: {experiment.get('uses_manual_labels', False)}")

        predictions, summary, coefficients = run_single_experiment(
            filtered,
            experiment,
            feature_sets,
            bio_weights=bio_weights,
            self_supervised_cfg=self_supervised_cfg,
            seed=seed,
            C_values=C_values,
            max_iter=max_iter,
            class_weight=class_weight,
            candidate_filter=candidate_filter,
        )

        if not summary.empty:
            summary = summary.merge(pd.DataFrame([recall]), on="candidate_filter", how="left")
            summary["strict_top1_estimate"] = summary["candidate_recall"] * summary["top1_accuracy"]

        predictions.to_csv(exp_out / "lomo_predictions.csv", index=False)
        summary.to_csv(exp_out / "lomo_summary.csv", index=False)
        coefficients.to_csv(exp_out / "coefficients_by_fold.csv", index=False)
        (exp_out / "experiment_metadata.json").write_text(
            json.dumps({**experiment, "candidate_filter": candidate_filter, "seed": seed}, indent=2),
            encoding="utf-8",
        )

        if not predictions.empty:
            all_predictions.append(predictions)
        if not summary.empty:
            all_summaries.append(summary)
        if not coefficients.empty:
            all_coefficients.append(coefficients)

        metadata_rows.append(
            {
                "experiment_id": experiment_id,
                "label": label,
                "model": experiment["model"],
                "model_type": experiment.get("model_type", ""),
                "feature_set": feature_set_name,
                "uses_manual_labels": bool(experiment.get("uses_manual_labels", False)),
                "n_features": len(feature_cols),
            }
        )

        if not summary.empty:
            overall = summary[summary["test_movie"] == "ALL"]
            if not overall.empty:
                print(f"  macro top-1 = {overall.iloc[0]['top1_accuracy']:.3f}")

    combined_predictions = pd.concat(all_predictions, ignore_index=True) if all_predictions else pd.DataFrame()
    combined_summary = pd.concat(all_summaries, ignore_index=True) if all_summaries else pd.DataFrame()
    combined_coefficients = (
        pd.concat(all_coefficients, ignore_index=True) if all_coefficients else pd.DataFrame()
    )

    combined_predictions.to_csv(out / "combined_predictions.csv", index=False)
    combined_summary.to_csv(out / "combined_summary.csv", index=False)
    combined_coefficients.to_csv(out / "combined_coefficients.csv", index=False)
    (out / "experiment_index.json").write_text(json.dumps(metadata_rows, indent=2), encoding="utf-8")

    comparison = write_benchmark_report(
        combined_summary,
        metadata_rows,
        out / "MOTHER_RANKING_BENCHMARK.md",
        config_path=config_path,
        candidates_path=candidates,
    )
    comparison.to_csv(out / "benchmark_comparison.csv", index=False)

    return {"out": str(out), "comparison": comparison}


def build_candidates_from_crop_baseline(
    *,
    crop_run_root: Path,
    production_experiment_dir: Path,
    out_dir: Path,
    config_dir: Path,
    delta_pattern: str,
    movies: list[str],
) -> Path:
    """Build labelled candidates from main pipeline baseline eval trees."""
    from pipeline.experiments.crop_detail_threshold.run_lomo import (
        DEFAULT_MOVIES,
        _build_labelled_for_approach,
        _movie_config_path,
    )

    movies = movies if movies else DEFAULT_MOVIES
    movie_config_paths = {
        movie: _movie_config_path(config_dir, delta_pattern, movie) for movie in movies
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    _build_labelled_for_approach(
        approach="baseline",
        crop_run_root=crop_run_root,
        production_experiment_dir=production_experiment_dir,
        movies=movies,
        movie_config_paths=movie_config_paths,
        out_dir=out_dir,
    )
    path = out_dir / "candidates_labelled.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Expected labelled candidates at {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--candidates", type=Path, default=None)
    parser.add_argument("--crop-run-root", type=Path, default=None)
    parser.add_argument("--production-experiment-dir", type=Path, default=None)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--delta-pattern", type=str, default="delta_1")
    parser.add_argument("--movies", nargs="+", default=None)
    parser.add_argument("--candidate-filter", default="none")
    parser.add_argument("--max-iter", type=int, default=100_000)
    parser.add_argument("--class-weight", default="balanced")
    args = parser.parse_args()

    class_weight = None if str(args.class_weight).lower() in {"none", "null"} else str(args.class_weight)

    if args.candidates is not None:
        candidates = args.candidates
    elif args.crop_run_root is not None:
        if args.production_experiment_dir is None:
            raise SystemExit("--production-experiment-dir required with --crop-run-root")
        candidates = build_candidates_from_crop_baseline(
            crop_run_root=args.crop_run_root,
            production_experiment_dir=args.production_experiment_dir,
            out_dir=args.out / "features",
            config_dir=args.config_dir,
            delta_pattern=args.delta_pattern,
            movies=list(args.movies) if args.movies else [],
        )
        print(f"Built candidates: {candidates}")
    else:
        raise SystemExit("Provide --candidates or --crop-run-root")

    result = run_benchmark(
        candidates=candidates,
        out=args.out,
        config_path=args.config,
        candidate_filter=args.candidate_filter,
        max_iter=int(args.max_iter),
        class_weight=class_weight,
    )
    print(f"\nWrote {result['out']}/benchmark_comparison.csv")
    print(f"Wrote {result['out']}/MOTHER_RANKING_BENCHMARK.md")


if __name__ == "__main__":
    main()
