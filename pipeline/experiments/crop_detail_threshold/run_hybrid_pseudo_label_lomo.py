#!/usr/bin/env python3
"""
Hybrid LOMO: supervised manual labels + weighted equal-energy pseudo labels.

Trains ExtraTrees on concatenated manual-labelled rows (weight 1.0) and
teacher pseudo-labelled rows (weight 0.2–0.5) per fold. Margin quantiles are
computed on train movies only.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from pipeline.experiments.crop_detail_threshold.model_diagnostics import summarize_event_metrics
from pipeline.experiments.crop_detail_threshold.run_nonlinear_lomo import resolve_labelled_csv
from pipeline.experiments.crop_detail_threshold.run_pseudo_label_lomo import (
    EXTRA_TREES_FEATURE_SET,
    PAIRWISE_FEATURE_SET,
    THRESHOLD_QUANTILES,
    _apply_pseudo_labels,
    _event_table_from_predictions,
    _false_attractor_count,
    _fold_margin_threshold,
    _pseudo_diagnostics,
    _pseudo_selection,
    _score_equal_energy,
    _train_extra_trees_pseudo,
)
from pipeline.experiments.crop_detail_threshold.train_standard_model_bundles import (
    score_with_ranker,
    train_model,
)
from pipeline.lineages.mother_assignment.models.data import (
    events_with_manual_present,
    load_candidate_table,
)
from pipeline.lineages.mother_assignment.models.evaluate import summarize_ranked_predictions
from pipeline.lineages.mother_assignment.models.feature_sets import get_feature_set

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HybridSpec:
    experiment_id: str
    training_signal: str
    threshold: str | None = None
    pseudo_weight: float = 0.0
    disagreement_filter: bool = False


def _default_hybrid_specs() -> list[HybridSpec]:
    return [
        HybridSpec("equal_energy_teacher", "equal_energy_teacher"),
        HybridSpec("pseudo_extra_trees_Q50_hard", "pseudo_only", "Q50"),
        HybridSpec("supervised_extra_trees", "supervised_only"),
        HybridSpec("hybrid_Q50_w02", "hybrid", "Q50", pseudo_weight=0.2),
        HybridSpec("hybrid_Q50_w03", "hybrid", "Q50", pseudo_weight=0.3),
        HybridSpec("hybrid_Q50_w05", "hybrid", "Q50", pseudo_weight=0.5),
        HybridSpec("hybrid_Q75_w05", "hybrid", "Q75", pseudo_weight=0.5),
        HybridSpec(
            "hybrid_Q50_disagreement_w05",
            "hybrid",
            "Q50",
            pseudo_weight=0.5,
            disagreement_filter=True,
        ),
    ]


def _build_hybrid_train_df(
    train_df: pd.DataFrame,
    selected_events: pd.DataFrame,
    *,
    pseudo_weight: float,
) -> pd.DataFrame:
    manual = train_df.copy()
    manual["_hybrid_source"] = "manual"
    manual["_hybrid_weight"] = 1.0

    pseudo = _apply_pseudo_labels(train_df, selected_events)
    pseudo["_hybrid_source"] = "pseudo"
    pseudo["_hybrid_weight"] = float(pseudo_weight)

    return pd.concat([manual, pseudo], ignore_index=True)


def _train_extra_trees_hybrid(
    hybrid_df: pd.DataFrame,
    *,
    feature_set_name: str,
    seed: int,
) -> Any:
    from pipeline.lineages.mother_assignment.models.feature_normalization import (
        event_balanced_weights,
        make_feature_preprocessor,
        prepare_xy,
        resolve_normalized_allowlist,
    )
    from pipeline.experiments.crop_detail_threshold.train_standard_model_bundles import (
        StandardExtraTreesRanker,
    )

    allowlist = resolve_normalized_allowlist(feature_set_name, hybrid_df)
    ranker = StandardExtraTreesRanker(seed=seed, feature_allowlist=allowlist)
    preprocessor, used = make_feature_preprocessor(hybrid_df, feature_allowlist=allowlist)
    X_train, y_train = prepare_xy(hybrid_df, feature_allowlist=allowlist)
    preprocessor.fit(X_train)
    ranker.preprocessor = preprocessor
    ranker.feature_cols = used
    weights = event_balanced_weights(hybrid_df) * hybrid_df["_hybrid_weight"].to_numpy(dtype=float)
    X_norm = preprocessor.transform(X_train)
    ranker.classifier.fit(X_norm, y_train, sample_weight=weights)
    return ranker


def _run_hybrid_fold(
    spec: HybridSpec,
    *,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pairwise_feature_cols: list[str],
    seed: int,
    extra_trees_feature_set: str = EXTRA_TREES_FEATURE_SET,
    manual_train_df: pd.DataFrame | None = None,
    label_free_pseudo: bool = False,
    manual_event_keys: set[tuple[str, int]] | None = None,
    return_artifacts: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]] | tuple[pd.DataFrame, dict[str, Any], dict[str, Any] | None]:
    test_movie = str(test_df["movie"].iloc[0])

    if spec.training_signal == "equal_energy_teacher":
        pred = _score_equal_energy(test_df, pairwise_feature_cols)
        pred["experiment_id"] = spec.experiment_id
        pred["test_movie"] = test_movie
        summary = summarize_ranked_predictions(
            pred,
            model_name="untrained_equal_energy",
            feature_set=PAIRWISE_FEATURE_SET,
            candidate_filter="none",
            test_movie=test_movie,
        )
        summary.update(
            {
                "experiment_id": spec.experiment_id,
                "training_signal": spec.training_signal,
                "threshold": spec.threshold,
                "pseudo_weight": spec.pseudo_weight,
                "disagreement_filter": spec.disagreement_filter,
                "pseudo_coverage": np.nan,
                "pseudo_precision": np.nan,
                "false_attractors": _false_attractor_count(pred),
            }
        )
        return (pred, summary, None) if return_artifacts else (pred, summary)

    if spec.training_signal == "supervised_only":
        ranker, saved_cols, _ = train_model(
            train_df,
            model_type="extra_trees",
            feature_set_name=extra_trees_feature_set,
            feature_cols=pairwise_feature_cols,
            seed=seed,
        )
        pred = score_with_ranker(test_df, ranker, saved_cols, model_type="extra_trees")
        pred["experiment_id"] = spec.experiment_id
        pred["test_movie"] = test_movie
        summary = summarize_ranked_predictions(
            pred,
            model_name="extra_trees",
            feature_set=extra_trees_feature_set,
            candidate_filter="none",
            test_movie=test_movie,
        )
        summary.update(
            {
                "experiment_id": spec.experiment_id,
                "training_signal": spec.training_signal,
                "threshold": spec.threshold,
                "pseudo_weight": spec.pseudo_weight,
                "disagreement_filter": spec.disagreement_filter,
                "pseudo_coverage": np.nan,
                "pseudo_precision": np.nan,
                "false_attractors": _false_attractor_count(pred),
            }
        )
        artifacts = {
            "ranker": ranker,
            "feature_cols": list(saved_cols),
            "model_type": "extra_trees",
            "feature_set": extra_trees_feature_set,
        }
        return (pred, summary, artifacts) if return_artifacts else (pred, summary)

    assert spec.threshold is not None
    quantile = THRESHOLD_QUANTILES[spec.threshold]
    teacher_train = _score_equal_energy(train_df, pairwise_feature_cols)
    train_events = _event_table_from_predictions(teacher_train, label_free=label_free_pseudo)
    threshold_value = _fold_margin_threshold(train_events, quantile)
    selected_events, soft_weights = _pseudo_selection(
        train_events, threshold_value=threshold_value
    )
    if spec.disagreement_filter:
        selected_events = selected_events[selected_events["top1_correct"] == 1].copy()

    pseudo_diag = _pseudo_diagnostics(
        train_events,
        selected_events,
        manual_event_keys=manual_event_keys,
    )
    if selected_events.empty:
        raise ValueError(f"No pseudo events for {spec.experiment_id} fold {test_movie}")

    if spec.training_signal == "pseudo_only":
        event_weights = {key: 1.0 for key in soft_weights}
        pseudo_train = _apply_pseudo_labels(train_df, selected_events)
        ranker = _train_extra_trees_pseudo(
            pseudo_train,
            pairwise_feature_cols,
            extra_trees_feature_set,
            event_weights,
            seed=seed,
        )
    elif spec.training_signal == "hybrid":
        hybrid_manual = manual_train_df if manual_train_df is not None else train_df
        hybrid_train = _build_hybrid_train_df(
            hybrid_manual,
            selected_events,
            pseudo_weight=spec.pseudo_weight,
        )
        ranker = _train_extra_trees_hybrid(
            hybrid_train,
            feature_set_name=extra_trees_feature_set,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown training_signal {spec.training_signal!r}")

    pred = score_with_ranker(test_df, ranker, list(ranker.feature_cols), model_type="extra_trees")
    pred["experiment_id"] = spec.experiment_id
    pred["test_movie"] = test_movie
    pred["pseudo_margin_threshold"] = threshold_value
    summary = summarize_ranked_predictions(
        pred,
        model_name="extra_trees",
        feature_set=extra_trees_feature_set,
        candidate_filter="none",
        test_movie=test_movie,
    )
    summary.update(
        {
            "experiment_id": spec.experiment_id,
            "training_signal": spec.training_signal,
            "threshold": spec.threshold,
            "pseudo_weight": spec.pseudo_weight,
            "disagreement_filter": spec.disagreement_filter,
            "false_attractors": _false_attractor_count(pred),
            **pseudo_diag,
        }
    )
    artifacts = {
        "ranker": ranker,
        "feature_cols": list(ranker.feature_cols),
        "model_type": "extra_trees",
        "feature_set": extra_trees_feature_set,
    }
    return (pred, summary, artifacts) if return_artifacts else (pred, summary)


def run_hybrid_pseudo_label_lomo(
    labelled_csv: Path,
    out_root: Path,
    *,
    specs: Sequence[HybridSpec] | None = None,
    seed: int = 7,
    teacher_feature_set: str = PAIRWISE_FEATURE_SET,
    extra_trees_feature_set: str = EXTRA_TREES_FEATURE_SET,
) -> dict[str, Path]:
    out_root.mkdir(parents=True, exist_ok=True)
    specs = list(specs or _default_hybrid_specs())
    labelled = events_with_manual_present(load_candidate_table(labelled_csv))
    movies = sorted(labelled["movie"].astype(str).unique())
    pairwise_feature_cols = get_feature_set(teacher_feature_set, labelled.columns)

    all_preds: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []

    for test_movie in movies:
        train_df = labelled[labelled["movie"].astype(str) != test_movie].copy()
        test_df = labelled[labelled["movie"].astype(str) == test_movie].copy()
        if train_df["is_manual_mother"].nunique() < 2 or test_df.empty:
            continue
        logger.info("Hybrid LOMO fold held-out=%s", test_movie)
        for spec in specs:
            try:
                pred, summary = _run_hybrid_fold(
                    spec,
                    train_df=train_df,
                    test_df=test_df,
                    pairwise_feature_cols=pairwise_feature_cols,
                    seed=seed,
                    extra_trees_feature_set=extra_trees_feature_set,
                )
            except ValueError as exc:
                logger.warning("Skipping %s fold %s: %s", spec.experiment_id, test_movie, exc)
                continue
            all_preds.append(pred)
            fold_rows.append(summary)

    pred_all = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    fold_df = pd.DataFrame(fold_rows)
    pred_all.to_csv(out_root / "lomo_predictions.csv", index=False)
    fold_df.to_csv(out_root / "lomo_fold_summary.csv", index=False)

    rows: list[dict[str, Any]] = []
    for spec in specs:
        sub = fold_df[fold_df["experiment_id"] == spec.experiment_id]
        pooled = pred_all[pred_all["experiment_id"] == spec.experiment_id]
        metrics = summarize_event_metrics(pooled) if not pooled.empty else {}
        rows.append(
            {
                "experiment_id": spec.experiment_id,
                "training_signal": spec.training_signal,
                "threshold": spec.threshold,
                "pseudo_weight": spec.pseudo_weight,
                "disagreement_filter": spec.disagreement_filter,
                "pseudo_coverage_mean": float(sub["pseudo_coverage"].mean()) if "pseudo_coverage" in sub else np.nan,
                "pseudo_precision_mean": float(sub["pseudo_precision"].mean()) if "pseudo_precision" in sub else np.nan,
                "top1_accuracy": metrics.get("top1_accuracy"),
                "top2_accuracy": metrics.get("top2_accuracy"),
                "top3_accuracy": metrics.get("top3_accuracy"),
                "false_attractors_total": int(sub["false_attractors"].sum()) if "false_attractors" in sub else 0,
                "n_folds": int(len(sub)),
            }
        )

    comparison = pd.DataFrame(rows)
    supervised_top1 = comparison.loc[
        comparison["experiment_id"] == "supervised_extra_trees", "top1_accuracy"
    ]
    baseline = float(supervised_top1.iloc[0]) if len(supervised_top1) else float("nan")
    comparison["beats_supervised"] = comparison["top1_accuracy"] > baseline
    comparison.to_csv(out_root / "comparison.csv", index=False)

    report = [
        "# Hybrid manual + pseudo-label LOMO (ExtraTrees)",
        "",
        f"Supervised-only baseline top-1: **{baseline:.4f}**",
        "",
        "```",
        comparison.to_string(index=False),
        "```",
        "",
    ]
    improved = comparison[
        comparison["beats_supervised"] & (comparison["training_signal"] == "hybrid")
    ]
    if improved.empty:
        report.append("_No hybrid setting beat supervised-only ExtraTrees._")
    else:
        report.append("Hybrid settings beating supervised-only:")
        for _, row in improved.iterrows():
            report.append(
                f"- {row['experiment_id']}: top-1 {row['top1_accuracy']:.4f}"
            )
    (out_root / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    (out_root / "run_metadata.json").write_text(
        json.dumps(
            {
                "labelled_csv": str(labelled_csv),
                "supervised_baseline_top1": baseline,
                "teacher_feature_set": teacher_feature_set,
                "extra_trees_feature_set": extra_trees_feature_set,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(comparison.to_string(index=False))
    return {"comparison": out_root / "comparison.csv", "report": out_root / "REPORT.md"}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labelled-csv", type=Path, default=None)
    p.add_argument("--lomo-source-dir", type=Path, default=None)
    p.add_argument("--approach", default="crop_otsu")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--teacher-feature-set",
        default=PAIRWISE_FEATURE_SET,
        help="Raw columns for equal-energy teacher scoring",
    )
    p.add_argument(
        "--extra-trees-feature-set",
        default=EXTRA_TREES_FEATURE_SET,
        help="Normalized policy for hybrid ExtraTrees student",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    labelled_csv = resolve_labelled_csv(
        labelled_csv=args.labelled_csv,
        lomo_source_dir=args.lomo_source_dir,
        approach=args.approach,
    )
    run_hybrid_pseudo_label_lomo(
        labelled_csv,
        args.out,
        seed=args.seed,
        teacher_feature_set=args.teacher_feature_set,
        extra_trees_feature_set=args.extra_trees_feature_set,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
