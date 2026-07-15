#!/usr/bin/env python3
"""Export deployable research bundles (hybrid / supervised) from labelled training data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from pipeline.experiments.crop_detail_threshold.model_bundle_io import save_bundle_artifacts
from pipeline.experiments.crop_detail_threshold.model_diagnostics import evaluate_bundle_predictions
from pipeline.lineages.mother_assignment.models.data import events_with_manual_present, load_candidate_table
from pipeline.experiments.crop_detail_threshold.run_hybrid_pseudo_label_lomo import (
    _build_hybrid_train_df,
    _train_extra_trees_hybrid,
)
from pipeline.experiments.crop_detail_threshold.run_pseudo_label_lomo import (
    PAIRWISE_FEATURE_SET,
    THRESHOLD_QUANTILES,
    _event_table_from_predictions,
    _fold_margin_threshold,
    _pseudo_selection,
    _score_equal_energy,
)
from pipeline.experiments.crop_detail_threshold.train_standard_model_bundles import (
    score_with_ranker,
    train_model,
)
from pipeline.lineages.mother_assignment.models.feature_sets import get_feature_set


def export_hybrid_bundle(
    labelled_csv: Path,
    out_dir: Path,
    *,
    seed: int = 7,
    pseudo_weight: float = 0.5,
    threshold: str = "Q75",
) -> Path:
    df = events_with_manual_present(load_candidate_table(labelled_csv))
    feature_cols = get_feature_set(PAIRWISE_FEATURE_SET, df.columns)
    teacher = _score_equal_energy(df, feature_cols)
    events = _event_table_from_predictions(teacher)
    quantile = THRESHOLD_QUANTILES[threshold]
    thr = _fold_margin_threshold(events, quantile)
    selected, _ = _pseudo_selection(events, threshold_value=thr)
    hybrid_train = _build_hybrid_train_df(df, selected, pseudo_weight=pseudo_weight)
    ranker = _train_extra_trees_hybrid(hybrid_train, seed=seed)
    pred = score_with_ranker(df, ranker, list(ranker.feature_cols), model_type="extra_trees")
    diag = evaluate_bundle_predictions(pred)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "bundle_name": "hybrid_extra_trees_q75_w05",
        "model_type": "extra_trees",
        "feature_set": "thesis_final_13_normalized",
        "training_scheme": "hybrid_manual_plus_pseudo",
        "pseudo_threshold": threshold,
        "pseudo_weight": pseudo_weight,
        "seed": seed,
        "labelled_csv": str(labelled_csv),
    }
    save_bundle_artifacts(
        out_dir,
        ranker=ranker,
        feature_columns=list(ranker.feature_cols),
        manifest=manifest,
        diagnostics=diag,
        model_type="extra_trees",
    )
    return out_dir


def export_supervised_bundle(labelled_csv: Path, out_dir: Path, *, seed: int = 7) -> Path:
    df = events_with_manual_present(load_candidate_table(labelled_csv))
    feature_cols = get_feature_set(PAIRWISE_FEATURE_SET, df.columns)
    ranker, cols, _ = train_model(
        df,
        model_type="extra_trees",
        feature_set_name="thesis_final_13_normalized",
        feature_cols=feature_cols,
        seed=seed,
    )
    pred = score_with_ranker(df, ranker, cols, model_type="extra_trees")
    diag = evaluate_bundle_predictions(pred)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "bundle_name": "supervised_extra_trees_pooled",
        "model_type": "extra_trees",
        "feature_set": "thesis_final_13_normalized",
        "training_scheme": "supervised_pooled",
        "seed": seed,
        "labelled_csv": str(labelled_csv),
    }
    save_bundle_artifacts(
        out_dir,
        ranker=ranker,
        feature_columns=cols,
        manifest=manifest,
        diagnostics=diag,
        model_type="extra_trees",
    )
    return out_dir


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labelled-csv", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--export", choices=["hybrid", "supervised", "both"], default="both")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    if args.export in ("hybrid", "both"):
        path = export_hybrid_bundle(
            args.labelled_csv,
            args.out_root / "_canonical" / "hybrid_extra_trees_q75_w05",
            seed=args.seed,
        )
        print("hybrid bundle:", path)
    if args.export in ("supervised", "both"):
        path = export_supervised_bundle(
            args.labelled_csv,
            args.out_root / "_canonical" / "supervised_extra_trees_pooled",
            seed=args.seed,
        )
        print("supervised bundle:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
