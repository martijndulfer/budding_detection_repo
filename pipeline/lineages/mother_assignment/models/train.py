#!/usr/bin/env python3
"""
Train/evaluate isolated mother-assignment rankers from an interpretable candidate table.

This module consumes `interpretable_candidates.csv` and never regenerates features.

Example
-------
python -m mother_assignment.models.train \
    --candidates results/thesis_experiments/interpretable_features_v2/interpretable_candidates.csv \
    --model extra_trees \
    --feature-set full_v2 \
    --candidate-filter top4_area_plaus_ge_0.50 \
    --out results/thesis_experiments/interpretable_ranker_v2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from .data import (
    apply_candidate_filter,
    candidate_recall_stats,
    load_candidate_table,
    restrict_to_ranker_trainable_events,
    validate_candidate_table,
)
from .candidate_geometry_filter import (
    geometry_filter_kwargs_from_paths,
    requires_geometry_filter,
)
from .evaluate import (
    coefficient_summary,
    evaluate_lomo,
    margin_calibration_table,
)
from .feature_policy import (
    NORMALIZED_FEATURE_SET,
    resolve_trained_feature_policy,
    uses_normalized_pairwise_training,
)
from .feature_sets import available_feature_sets, get_feature_set, DEFAULT_PIPELINE_FEATURE_SET
from .feature_normalization import resolve_normalized_allowlist
from .rankers import build_ranker, model_uses_c_tuning
from ..validation.track_metrics import compute_step8_track_metrics


def load_model_config(path: Path | None) -> Dict[str, Any]:
    """Load optional JSON/YAML training config; return empty dict when omitted."""
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".json"}:
        return json.loads(text)
    try:
        import yaml
    except Exception as exc:
        raise RuntimeError("Reading YAML config requires pyyaml: pip install pyyaml") from exc
    return yaml.safe_load(text) or {}


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write a JSON payload to disk with stable indentation."""
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def train_final_model(
    df: pd.DataFrame,
    feature_cols: List[str],
    *,
    model_name: str,
    C: float,
    seed: int,
    max_iter: int,
    class_weight: str | None,
):
    """Fit a ranker on labelled rows and return the trained model object."""
    ranker = build_ranker(
        model_name,
        C=C,
        seed=seed,
        max_iter=max_iter,
        class_weight=class_weight,
    )
    labelled = restrict_to_ranker_trainable_events(df[df["event_has_manual"] == 1].copy())
    ranker.fit(labelled, feature_cols)
    return ranker


def main() -> None:
    """CLI entrypoint for filtering, LOMO evaluation, and final bundle training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, type=Path, help="Path to interpretable_candidates.csv")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML/JSON model config")
    parser.add_argument(
        "--model",
        default=None,
        choices=[
            "logreg_classifier",
            "linear_svm",
            "pairwise_logreg",
            "extra_trees",
            "logreg",
            "svm",
            "pairwise",
        ],
    )
    parser.add_argument("--feature-set", default=None, choices=available_feature_sets())
    parser.add_argument(
        "--normalized-feature-set",
        default=None,
        help="Train-fold normalization policy for thesis_final_13 trained models "
        f"(default: {NORMALIZED_FEATURE_SET})",
    )
    parser.add_argument("--candidate-filter", default=None)
    parser.add_argument("--C", type=float, nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-iter", type=int, default=None)
    parser.add_argument("--no-tune-c", action="store_true")
    parser.add_argument("--class-weight", default=None, help="'balanced' or 'none'. Pairwise model ignores this.")
    parser.add_argument(
        "--cell-regions",
        type=Path,
        default=None,
        help="Cell regions CSV (or eval dir) for geometry filters and track metrics",
    )
    parser.add_argument(
        "--bud-regions",
        type=Path,
        default=None,
        help="Optional bud regions CSV for geometry filters (fair_adult_disk_pm1)",
    )
    parser.add_argument(
        "--crop-run-root",
        type=Path,
        default=None,
        help="Crop eval root for per-condition bud regions (fair_adult_disk_pm1)",
    )
    parser.add_argument(
        "--crop-detail",
        type=str,
        default=None,
        help="Crop detail subdirectory under --crop-run-root",
    )
    parser.add_argument(
        "--production-experiment-dir",
        type=Path,
        default=None,
        help="Fallback production eval root when crop-detail bud regions are missing",
    )
    args = parser.parse_args()

    cfg = load_model_config(args.config)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    model_name = args.model or cfg.get("model", "extra_trees")
    if args.feature_set is not None:
        feature_set = args.feature_set
    elif cfg.get("feature_set") is not None:
        feature_set = str(cfg.get("feature_set"))
    elif model_name in {"pairwise_logreg", "pairwise", "extra_trees", "extra_trees_normalized"}:
        feature_set = DEFAULT_PIPELINE_FEATURE_SET
    else:
        feature_set = "full_v2"
    candidate_filter = args.candidate_filter or cfg.get("candidate_filter", "fair_adult_disk_pm1")
    C_values = args.C or cfg.get("C", [0.001, 0.01, 0.1, 1.0, 10.0])
    C_values = [float(c) for c in C_values]
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 7))
    max_iter = int(args.max_iter if args.max_iter is not None else cfg.get("max_iter", 100000))
    tune_c = (
        not args.no_tune_c
        and bool(cfg.get("tune_C", True))
        and model_uses_c_tuning(model_name)
    )

    class_weight_cfg = args.class_weight if args.class_weight is not None else cfg.get("class_weight", "balanced")
    class_weight = None if str(class_weight_cfg).lower() in {"none", "null", "false"} else str(class_weight_cfg)

    original = load_candidate_table(args.candidates)
    geo_kwargs: dict[str, Any] = {}
    if requires_geometry_filter(candidate_filter):
        cell_regions_csv = args.cell_regions or cfg.get("cell_regions_csv")
        if cell_regions_csv is None:
            sibling = Path(args.candidates).resolve().parent / "cell_regions.csv"
            if sibling.is_file():
                cell_regions_csv = sibling
        if cell_regions_csv is None:
            raise ValueError(
                f"Filter {candidate_filter!r} requires --cell-regions or cell_regions_csv in config."
            )
        geo_kwargs = geometry_filter_kwargs_from_paths(
            original,
            cell_regions_csv=cell_regions_csv,
            bud_regions_csv=args.bud_regions or cfg.get("bud_regions_csv"),
            crop_run_root=args.crop_run_root or cfg.get("crop_run_root"),
            crop_detail=args.crop_detail or cfg.get("crop_detail"),
            daughter_inference=(
                str(cfg.get("daughter_inference"))
                if cfg.get("daughter_inference") is not None
                else None
            ),
            production_experiment_dir=(
                args.production_experiment_dir or cfg.get("production_experiment_dir")
            ),
        )
    filtered = apply_candidate_filter(original, candidate_filter, **geo_kwargs)
    raw_feature_set, normalized_policy = resolve_trained_feature_policy(
        feature_set,
        normalized_feature_set=args.normalized_feature_set,
    )
    use_normalized_pairwise = uses_normalized_pairwise_training(feature_set, model_name)
    uses_thesis_normalization = normalized_policy is not None and model_name in {
        "pairwise_logreg",
        "pairwise",
        "extra_trees",
        "extra_trees_normalized",
    }
    stored_feature_set = normalized_policy if uses_thesis_normalization else feature_set

    if use_normalized_pairwise:
        from pipeline.experiments.crop_detail_threshold.normalized_pairwise_ranker import (
            NormalizedPairwiseLogisticRanker,
            evaluate_normalized_pairwise_lomo,
        )

        assert normalized_policy is not None
        predictions, summary, coefficients = evaluate_normalized_pairwise_lomo(
            filtered,
            normalized_feature_set=normalized_policy,
            C_values=C_values,
            seed=seed,
            max_iter=max_iter,
            tune_c=tune_c,
        )
        feature_cols = list(
            resolve_normalized_allowlist(normalized_policy, filtered)
            or get_feature_set(raw_feature_set, filtered.columns)
        )
    else:
        feature_cols = get_feature_set(raw_feature_set if normalized_policy else feature_set, filtered.columns)
        predictions, summary, coefficients = evaluate_lomo(
            filtered,
            feature_cols,
            model_name=model_name,
            feature_set=stored_feature_set,
            candidate_filter=candidate_filter,
            C_values=C_values,
            seed=seed,
            max_iter=max_iter,
            class_weight=class_weight,
            tune_c=tune_c,
        )
    validate_candidate_table(filtered, feature_cols)

    recall = candidate_recall_stats(original, filtered)
    recall["candidate_filter"] = candidate_filter

    print(f"Loaded candidate table: {args.candidates}")
    print(f"Rows before filter: {len(original)}")
    print(f"Rows after filter:  {len(filtered)}")
    print(f"Candidate recall (filter survival): {recall.get('candidate_recall_filter_survival', recall['candidate_recall']):.3f}")
    if np.isfinite(recall.get("candidate_recall_anchor_shortlist", np.nan)):
        print(
            f"Candidate recall (anchor shortlist): {recall['candidate_recall_anchor_shortlist']:.3f} "
            f"({int(recall.get('n_anchor_mother_in_shortlist', 0))}/"
            f"{int(recall.get('n_anchor_bud_matched_evaluable', 0))})"
        )
    print(f"Model:              {model_name}")
    print(f"Feature set:        {stored_feature_set} ({len(feature_cols)} features)")
    if use_normalized_pairwise:
        print(f"Raw columns:        {raw_feature_set}")
        print(f"Normalization:      {normalized_policy}")
    print(f"Candidate filter:   {candidate_filter}")

    if not summary.empty:
        summary = summary.merge(pd.DataFrame([recall]), on="candidate_filter", how="left")
        summary["strict_top1_estimate"] = summary["candidate_recall"] * summary["top1_accuracy"]
        summary["strict_top2_estimate"] = summary["candidate_recall"] * summary["top2_accuracy"]
        summary["strict_top3_estimate"] = summary["candidate_recall"] * summary["top3_accuracy"]

    pred_path = out / "lomo_predictions.csv"
    summary_path = out / "lomo_summary.csv"
    coef_path = out / "coefficients_by_fold.csv"
    coef_summary_path = out / "coefficient_summary.csv"
    calibration_path = out / "margin_calibration.csv"
    recall_path = out / "candidate_recall.json"
    metadata_path = out / "model_metadata.json"
    bundle_path = out / "model_bundle.joblib"

    predictions.to_csv(pred_path, index=False)
    summary.to_csv(summary_path, index=False)
    coefficients.to_csv(coef_path, index=False)
    coefficient_summary(coefficients).to_csv(coef_summary_path, index=False)
    margin_calibration_table(predictions).to_csv(calibration_path, index=False)
    write_json(recall_path, recall)

    track_metrics_path = out / "per_mother_track_metrics.csv"
    track_conf_path = out / "track_confidence_summary.json"
    if args.cell_regions is not None and not predictions.empty:
        track_result = compute_step8_track_metrics(
            predictions,
            cell_regions_csv=args.cell_regions,
        )
        if track_result is not None:
            if not track_result.per_track.empty:
                track_result.per_track.to_csv(track_metrics_path, index=False)
            write_json(track_conf_path, track_result.summary)

    # Train a final model on all surviving labelled rows. Use median selected C if
    # CV selected several values; otherwise use the first configured C.
    if not summary.empty and "best_C" in summary.columns:
        best_cs = summary.loc[summary["test_movie"] != "ALL", "best_C"].dropna().astype(float)
        final_C = float(best_cs.median()) if len(best_cs) else float(C_values[0])
    else:
        final_C = float(C_values[0])

    final_ranker: Any
    if use_normalized_pairwise:
        labelled = restrict_to_ranker_trainable_events(
            filtered[filtered["event_has_manual"] == 1].copy()
        )
        allowlist = list(
            resolve_normalized_allowlist(normalized_policy, filtered)
            or get_feature_set(raw_feature_set, filtered.columns)
        )
        final_ranker = NormalizedPairwiseLogisticRanker(
            C=final_C,
            seed=seed,
            max_iter=max_iter,
            feature_allowlist=allowlist,
        )
        final_ranker.fit(labelled)
        feature_cols = list(final_ranker.feature_cols)
    else:
        final_ranker = train_final_model(
            filtered,
            feature_cols,
            model_name=model_name,
            C=final_C,
            seed=seed,
            max_iter=max_iter,
            class_weight=class_weight,
        )
    bundle_payload: Dict[str, Any] = {
        "ranker": final_ranker,
        "model": model_name,
        "feature_set": stored_feature_set,
        "feature_columns": feature_cols,
        "candidate_filter": candidate_filter,
        "C": final_C,
        "seed": seed,
        "max_iter": max_iter,
        "class_weight": class_weight,
    }
    if normalized_policy is not None and model_name in {"extra_trees", "extra_trees_normalized", "pairwise_logreg", "pairwise"}:
        bundle_payload["normalized_feature_set"] = normalized_policy
    joblib.dump(bundle_payload, bundle_path)

    write_json(
        metadata_path,
        {
            "model": model_name,
            "feature_set": stored_feature_set,
            "feature_columns": feature_cols,
            "candidate_filter": candidate_filter,
            "C_values": C_values,
            "final_C": final_C,
            "seed": seed,
            "max_iter": max_iter,
            "class_weight": class_weight,
            "raw_feature_set": raw_feature_set if use_normalized_pairwise else feature_set,
            "normalized_feature_set": normalized_policy,
            "inputs": {"candidates": str(args.candidates)},
            "outputs": {
                "predictions": str(pred_path),
                "summary": str(summary_path),
                "coefficients_by_fold": str(coef_path),
                "coefficient_summary": str(coef_summary_path),
                "margin_calibration": str(calibration_path),
                "model_bundle": str(bundle_path),
            },
        },
    )

    print("\nWrote:")
    for p in [
        pred_path,
        summary_path,
        coef_path,
        coef_summary_path,
        calibration_path,
        recall_path,
        metadata_path,
        bundle_path,
    ]:
        print(f"  {p}")

    if not summary.empty:
        all_rows = summary[summary["test_movie"] == "ALL"]
        print("\n=== ALL summary ===")
        cols = [
            "model",
            "feature_set",
            "candidate_filter",
            "n_events",
            "mean_candidates_per_event",
            "top1_accuracy",
            "top2_accuracy",
            "top3_accuracy",
            "candidate_recall",
            "strict_top1_estimate",
        ]
        print(all_rows[[c for c in cols if c in all_rows.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
