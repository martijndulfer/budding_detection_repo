#!/usr/bin/env python3
"""Run the isolated label-free mother-ranking experiment suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml

from mother_assignment.models.data import (
    apply_candidate_filter,
    candidate_recall_stats,
    load_candidate_table,
    validate_candidate_table,
)

from .evaluate import run_single_experiment
from .summarize import write_suite_report


def load_config(path: Path) -> Dict[str, Any]:
    """Load YAML experiment configuration."""
    text = path.read_text(encoding="utf-8")
    return yaml.safe_load(text) or {}


def run_experiments(
    *,
    candidates: Path,
    out: Path,
    config_path: Path,
    candidate_filter: str = "none",
    C_values: List[float] | None = None,
    max_iter: int = 100000,
    class_weight: str | None = "balanced",
) -> Dict[str, Any]:
    """Execute all configured experiments and write per-experiment outputs."""
    cfg = load_config(config_path)
    out.mkdir(parents=True, exist_ok=True)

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

    all_predictions: List[pd.DataFrame] = []
    all_summaries: List[pd.DataFrame] = []
    all_coefficients: List[pd.DataFrame] = []
    metadata_rows: List[Dict[str, Any]] = []

    for experiment in experiments:
        experiment_id = str(experiment["id"])
        feature_set_name = str(experiment["feature_set"])
        feature_cols = [c for c in feature_sets[feature_set_name] if c in filtered.columns]
        validate_candidate_table(filtered, feature_cols)

        exp_out = out / experiment_id
        exp_out.mkdir(parents=True, exist_ok=True)

        print(f"\n=== Experiment: {experiment_id} ===")
        print(f"  model:        {experiment['model']}")
        print(f"  feature_set:  {feature_set_name} ({len(feature_cols)} features)")
        print(f"  uses labels:  {experiment.get('uses_manual_labels', False)}")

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

        pred_path = exp_out / "lomo_predictions.csv"
        summary_path = exp_out / "lomo_summary.csv"
        coef_path = exp_out / "coefficients_by_fold.csv"
        meta_path = exp_out / "experiment_metadata.json"

        predictions.to_csv(pred_path, index=False)
        summary.to_csv(summary_path, index=False)
        coefficients.to_csv(coef_path, index=False)
        meta_path.write_text(
            json.dumps(
                {
                    "experiment_id": experiment_id,
                    "model": experiment["model"],
                    "feature_set": feature_set_name,
                    "feature_columns": feature_cols,
                    "uses_manual_labels": bool(experiment.get("uses_manual_labels", False)),
                    "candidate_filter": candidate_filter,
                    "seed": seed,
                    "inputs": {"candidates": str(candidates)},
                },
                indent=2,
            ),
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
                "model": experiment["model"],
                "feature_set": feature_set_name,
                "uses_manual_labels": bool(experiment.get("uses_manual_labels", False)),
                "n_features": len(feature_cols),
            }
        )

        if not summary.empty:
            all_row = summary[summary["test_movie"] == "ALL"]
            if not all_row.empty:
                row = all_row.iloc[0]
                print(
                    f"  top1={row.get('top1_accuracy', float('nan')):.3f} "
                    f"top2={row.get('top2_accuracy', float('nan')):.3f} "
                    f"events={row.get('n_events', 0)}"
                )

    combined_predictions = (
        pd.concat(all_predictions, ignore_index=True) if all_predictions else pd.DataFrame()
    )
    combined_summary = (
        pd.concat(all_summaries, ignore_index=True) if all_summaries else pd.DataFrame()
    )
    combined_coefficients = (
        pd.concat(all_coefficients, ignore_index=True) if all_coefficients else pd.DataFrame()
    )

    combined_predictions.to_csv(out / "combined_predictions.csv", index=False)
    combined_summary.to_csv(out / "combined_summary.csv", index=False)
    combined_coefficients.to_csv(out / "combined_coefficients.csv", index=False)
    (out / "experiment_index.json").write_text(
        json.dumps(metadata_rows, indent=2),
        encoding="utf-8",
    )

    write_suite_report(
        combined_summary,
        out / "LABEL_FREE_RANKING_MATRIX.md",
        config_path=config_path,
    )

    return {
        "out": str(out),
        "n_experiments": len(experiments),
        "combined_summary": combined_summary,
    }


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.yaml"),
        help="YAML config defining experiments and feature sets",
    )
    parser.add_argument("--candidate-filter", default="none")
    parser.add_argument("--max-iter", type=int, default=100000)
    parser.add_argument("--class-weight", default="balanced")
    args = parser.parse_args()

    class_weight = None if str(args.class_weight).lower() in {"none", "null"} else str(args.class_weight)

    result = run_experiments(
        candidates=args.candidates,
        out=args.out,
        config_path=args.config,
        candidate_filter=args.candidate_filter,
        max_iter=int(args.max_iter),
        class_weight=class_weight,
    )

    print("\nWrote suite outputs to:")
    print(f"  {result['out']}")
    print(f"  {Path(result['out']) / 'LABEL_FREE_RANKING_MATRIX.md'}")


if __name__ == "__main__":
    main()
