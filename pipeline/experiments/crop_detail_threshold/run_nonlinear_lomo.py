#!/usr/bin/env python3
"""
Non-linear mother-candidate LOMO experiment on crop_otsu interpretable features.

Uses an explicit feature-normalization policy (fit scalers on training folds only),
event-balanced sample weights, and compares:

  A. pairwise_logreg on the same normalized feature policy (fair baseline)
  B. HistGradientBoosting on normalized features
  C. ExtraTrees on normalized features
  D. MLP / SVM (secondary, with same normalization policy)

Designed as an isolated experiment that reuses labelled candidate tables from a
prior crop_otsu / crop-detail LOMO run rather than rebuilding pipeline artifacts.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from pipeline.experiments.crop_detail_threshold.feature_normalization import (
    NORMALIZED_FEATURE_SET_ALL,
    NORMALIZED_FEATURE_SET_THESIS13,
    event_balanced_weights,
    feature_policy_summary,
    make_feature_preprocessor,
    prepare_xy,
    resolve_normalized_allowlist,
)
from pipeline.experiments.crop_detail_threshold.normalized_pairwise_ranker import (
    evaluate_normalized_pairwise_lomo,
)
from pipeline.lineages.mother_assignment.models.data import events_with_manual_present
from pipeline.lineages.mother_assignment.models.evaluate import (
    margin_calibration_table,
    summarize_ranked_predictions,
)
from pipeline.paths import expand_path

logger = logging.getLogger(__name__)

DEFAULT_BASELINE_MODEL = "pairwise_logreg"
DEFAULT_NORMALIZED_FEATURE_SET = NORMALIZED_FEATURE_SET_ALL

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "hist_gradient_boosting": {
        "display": "HistGradientBoosting",
        "builder": lambda seed: HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.03,
            max_leaf_nodes=15,
            l2_regularization=0.1,
            random_state=seed,
        ),
        "secondary": False,
    },
    "extra_trees": {
        "display": "ExtraTrees",
        "builder": lambda seed: ExtraTreesClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            class_weight=None,
            random_state=seed,
            n_jobs=1,
        ),
        "secondary": False,
    },
    "mlp": {
        "display": "MLP",
        "builder": lambda seed: MLPClassifier(
            hidden_layer_sizes=(64, 32),
            alpha=0.01,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=seed,
        ),
        "secondary": True,
    },
    "svm_rbf": {
        "display": "SVM-RBF",
        "builder": lambda seed: SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=seed,
        ),
        "secondary": True,
    },
}


def build_normalized_classifier_pipeline(
    train_df: pd.DataFrame,
    classifier,
    *,
    feature_allowlist: list[str] | None,
) -> tuple[Pipeline, list[str]]:
    """Build a sklearn pipeline with train-fold feature policy + classifier."""
    preprocessor, used_features = make_feature_preprocessor(
        train_df,
        feature_allowlist=feature_allowlist,
    )
    model = Pipeline(
        steps=[
            ("features", preprocessor),
            ("clf", classifier),
        ]
    )
    return model, used_features


def score_normalized_pipeline(
    model: Pipeline,
    df: pd.DataFrame,
    *,
    feature_allowlist: list[str] | None,
) -> np.ndarray:
    """Return positive-class scores for ranking."""
    X, _ = prepare_xy(df, feature_allowlist=feature_allowlist)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1].astype(float)
    if hasattr(model, "decision_function"):
        return model.decision_function(X).astype(float)
    raise TypeError("Classifier does not expose predict_proba or decision_function")


def evaluate_normalized_lomo(
    candidates: pd.DataFrame,
    *,
    model_name: str,
    normalized_feature_set: str,
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Leave-one-movie-out evaluation for normalized non-linear classifiers."""
    if model_name not in MODEL_SPECS:
        raise KeyError(f"Unknown model {model_name!r}. Options: {sorted(MODEL_SPECS)}")

    labelled = events_with_manual_present(candidates)
    feature_allowlist = resolve_normalized_allowlist(normalized_feature_set, labelled)
    movies = sorted(labelled["movie"].unique())
    spec = MODEL_SPECS[model_name]
    builder: Callable[[int], Any] = spec["builder"]

    predictions: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    importances: list[pd.DataFrame] = []

    for fold_idx, test_movie in enumerate(movies, start=1):
        train_df = labelled[labelled["movie"] != test_movie].copy()
        test_df = labelled[labelled["movie"] == test_movie].copy()
        if train_df["is_manual_mother"].nunique() < 2:
            continue

        logger.info(
            "[%s] LOMO fold %d/%d: train=%d test=%d (held-out %s)",
            model_name,
            fold_idx,
            len(movies),
            len(train_df),
            len(test_df),
            test_movie,
        )
        model, used_features = build_normalized_classifier_pipeline(
            train_df,
            builder(seed),
            feature_allowlist=feature_allowlist,
        )
        weights = event_balanced_weights(train_df)
        X_train, y_train = prepare_xy(train_df, feature_allowlist=feature_allowlist)
        model.fit(X_train, y_train, clf__sample_weight=weights)

        pred = test_df.copy()
        pred["model_score"] = score_normalized_pipeline(
            model,
            test_df,
            feature_allowlist=feature_allowlist,
        )
        pred = pred.sort_values(
            ["movie", "event_id", "model_score"],
            ascending=[True, True, False],
        ).copy()
        pred["pred_rank"] = pred.groupby(["movie", "event_id"]).cumcount() + 1
        pred["model"] = model_name
        pred["feature_set"] = normalized_feature_set
        pred["candidate_filter"] = "none"
        pred["test_movie"] = test_movie
        pred["best_C"] = np.nan
        pred["n_features"] = len(used_features)
        predictions.append(pred)

        summaries.append(
            summarize_ranked_predictions(
                pred,
                model_name=model_name,
                feature_set=normalized_feature_set,
                candidate_filter="none",
                test_movie=test_movie,
            )
        )

        clf = model.named_steps["clf"]
        if hasattr(clf, "feature_importances_"):
            importances.append(
                pd.DataFrame(
                    {
                        "feature": used_features,
                        "importance": clf.feature_importances_,
                        "model": model_name,
                        "feature_set": normalized_feature_set,
                        "test_movie": test_movie,
                    }
                )
            )

    pred_all = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
    summary = pd.DataFrame(summaries)
    imp_all = pd.concat(importances, ignore_index=True) if importances else pd.DataFrame()

    if not pred_all.empty:
        overall = summarize_ranked_predictions(
            pred_all,
            model_name=model_name,
            feature_set=normalized_feature_set,
            candidate_filter="none",
            test_movie="ALL",
        )
        overall["best_C"] = np.nan
        summary = pd.concat([summary, pd.DataFrame([overall])], ignore_index=True)

    return pred_all, summary, imp_all


def run_baseline_lomo(
    candidates: pd.DataFrame,
    *,
    normalized_feature_set: str,
    seed: int,
    max_iter: int,
    tune_c: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run pairwise_logreg on the same normalized feature policy as other models."""
    return evaluate_normalized_pairwise_lomo(
        candidates,
        normalized_feature_set=normalized_feature_set,
        seed=seed,
        max_iter=max_iter,
        tune_c=tune_c,
    )


def write_model_outputs(
    *,
    out_dir: Path,
    model_name: str,
    pred_all: pd.DataFrame,
    summary: pd.DataFrame,
    extras: pd.DataFrame | None = None,
    extra_name: str = "feature_importances.csv",
) -> dict[str, Any]:
    """Persist predictions, summary, and optional extras for one model."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "lomo_predictions.csv"
    summary_path = out_dir / "lomo_summary.csv"
    margin_path = out_dir / "margin_calibration.csv"

    pred_all.to_csv(pred_path, index=False)
    summary.to_csv(summary_path, index=False)
    margin_calibration_table(pred_all).to_csv(margin_path, index=False)

    if extras is not None and not extras.empty:
        extras.to_csv(out_dir / extra_name, index=False)

    overall = summary.loc[summary["test_movie"] == "ALL"]
    macro_top1 = float(overall["top1_accuracy"].iloc[0]) if not overall.empty else float("nan")
    macro_top2 = float(overall["top2_accuracy"].iloc[0]) if not overall.empty else float("nan")
    fold = summary.loc[summary["test_movie"] != "ALL"].copy()
    fold_top1 = fold.set_index("test_movie")["top1_accuracy"].to_dict() if not fold.empty else {}

    row: dict[str, Any] = {
        "model_name": model_name,
        "feature_set": pred_all["feature_set"].iloc[0] if not pred_all.empty else "",
        "lomo_macro_top1": macro_top1,
        "lomo_macro_top2": macro_top2,
        "fold_top1_by_movie": fold_top1,
        "predictions_path": str(pred_path.resolve()),
        "summary_path": str(summary_path.resolve()),
        "margin_calibration_path": str(margin_path.resolve()),
    }
    (out_dir / "lomo_result.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def comparison_row(result: dict[str, Any]) -> dict[str, Any]:
    """Flatten one model result into a comparison-table row."""
    base = {
        "model_name": result["model_name"],
        "feature_set": result["feature_set"],
        "lomo_macro_top1": result["lomo_macro_top1"],
        "lomo_macro_top2": result["lomo_macro_top2"],
    }
    for movie, acc in result.get("fold_top1_by_movie", {}).items():
        base[f"fold_{movie}"] = acc
    return base


def resolve_labelled_csv(
    *,
    labelled_csv: Path | None,
    lomo_source_dir: Path | None,
    approach: str,
) -> Path:
    """Resolve labelled candidates CSV from explicit path or prior LOMO run."""
    if labelled_csv is not None:
        path = Path(labelled_csv)
        if not path.is_file():
            raise FileNotFoundError(f"Missing labelled CSV: {path}")
        return path

    if lomo_source_dir is None:
        raise ValueError("Provide --labelled-csv or --lomo-source-dir")

    path = Path(lomo_source_dir) / approach / "features" / "candidates_labelled.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing labelled CSV from prior LOMO run: {path}")
    return path


def run_experiment(
    *,
    labelled_csv: Path,
    out_root: Path,
    approach: str,
    models: list[str],
    include_baseline: bool,
    normalized_feature_set: str,
    seed: int,
    max_iter: int,
    tune_c: bool,
    lomo_source_dir: Path | None,
) -> list[dict[str, Any]]:
    """Run the full non-linear LOMO comparison."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    candidates = pd.read_csv(labelled_csv)
    policy = feature_policy_summary(candidates, normalized_feature_set=normalized_feature_set)

    meta = {
        "experiment": "crop_detail_nonlinear_lomo",
        "approach": approach,
        "labelled_csv": str(labelled_csv.resolve()),
        "lomo_source_dir": str(lomo_source_dir) if lomo_source_dir else None,
        "seed": seed,
        "models": models,
        "include_baseline": include_baseline,
        "baseline_model": DEFAULT_BASELINE_MODEL,
        "normalized_feature_set": normalized_feature_set,
        "tune_c": tune_c,
        "event_balanced_weights": True,
        "feature_policy": policy,
    }
    (out_root / "experiment_config.yaml").write_text(
        yaml.safe_dump(meta, sort_keys=False),
        encoding="utf-8",
    )

    results: list[dict[str, Any]] = []

    if include_baseline:
        logger.info("Running baseline pairwise_logreg + %s", normalized_feature_set)
        pred, summary, coef = run_baseline_lomo(
            candidates,
            normalized_feature_set=normalized_feature_set,
            seed=seed,
            max_iter=max_iter,
            tune_c=tune_c,
        )
        baseline_dir = out_root / f"baseline_pairwise_logreg_{normalized_feature_set}"
        results.append(
            write_model_outputs(
                out_dir=baseline_dir,
                model_name=DEFAULT_BASELINE_MODEL,
                pred_all=pred,
                summary=summary,
                extras=coef,
                extra_name="lomo_coefficients.csv",
            )
        )

    for model_name in models:
        if model_name not in MODEL_SPECS:
            raise KeyError(f"Unknown model {model_name!r}")
        logger.info("Running normalized LOMO: %s", model_name)
        pred, summary, importances = evaluate_normalized_lomo(
            candidates,
            model_name=model_name,
            normalized_feature_set=normalized_feature_set,
            seed=seed,
        )
        results.append(
            write_model_outputs(
                out_dir=out_root / model_name,
                model_name=model_name,
                pred_all=pred,
                summary=summary,
                extras=importances,
            )
        )

    comparison = pd.DataFrame([comparison_row(r) for r in results]).sort_values(
        "lomo_macro_top1",
        ascending=False,
    )
    comparison_path = out_root / "comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    (out_root / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Wrote %s", comparison_path)
    return results


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    primary = [k for k, v in MODEL_SPECS.items() if not v["secondary"]]
    secondary = [k for k, v in MODEL_SPECS.items() if v["secondary"]]
    default_models = primary + secondary

    parser = argparse.ArgumentParser(
        description="Non-linear LOMO on crop_otsu interpretable features with explicit normalization",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--labelled-csv", type=str, default=None)
    parser.add_argument(
        "--lomo-source-dir",
        type=str,
        default="/scratch/$USER/runtime_data/yeast/crop_detail_threshold/lomo_stable_v3_29511427",
        help="Prior crop-detail LOMO run with features/candidates_labelled.csv per approach",
    )
    parser.add_argument("--approach", type=str, default="crop_otsu")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        default=default_models,
        choices=sorted(MODEL_SPECS),
    )
    parser.add_argument("--primary-only", action="store_true", help="Run only HistGBM and ExtraTrees")
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument(
        "--normalized-feature-set",
        type=str,
        default=DEFAULT_NORMALIZED_FEATURE_SET,
        choices=sorted(
            {
                NORMALIZED_FEATURE_SET_ALL,
                NORMALIZED_FEATURE_SET_THESIS13,
            }
        ),
        help="Normalized feature policy (all interpretable features or thesis_final_13 subset)",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-iter", type=int, default=100_000)
    parser.add_argument("--no-tune-c", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )

    labelled_csv = (
        Path(expand_path(args.labelled_csv)) if args.labelled_csv else None
    )
    lomo_source_dir = (
        Path(expand_path(args.lomo_source_dir)) if args.lomo_source_dir else None
    )
    labelled_path = resolve_labelled_csv(
        labelled_csv=labelled_csv,
        lomo_source_dir=lomo_source_dir,
        approach=args.approach,
    )

    models = list(args.models)
    if args.primary_only:
        models = [m for m in models if not MODEL_SPECS[m]["secondary"]]

    results = run_experiment(
        labelled_csv=labelled_path,
        out_root=Path(expand_path(args.out)),
        approach=args.approach,
        models=models,
        include_baseline=not args.no_baseline,
        normalized_feature_set=args.normalized_feature_set,
        seed=args.seed,
        max_iter=args.max_iter,
        tune_c=not args.no_tune_c,
        lomo_source_dir=lomo_source_dir,
    )

    print("\n=== Non-linear LOMO comparison (crop_otsu) ===")
    for row in results:
        print(
            f"{row['model_name']:28s}  "
            f"top1={row['lomo_macro_top1']:.3f}  "
            f"top2={row['lomo_macro_top2']:.3f}  "
            f"features={row['feature_set']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
