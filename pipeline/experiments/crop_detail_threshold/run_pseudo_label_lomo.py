#!/usr/bin/env python3
"""
LOMO pseudo-label experiment: train students from equal-energy teacher margins.

For each held-out movie:
  1. Score train-movie events with equal-energy teacher.
  2. Compute Q50/Q75/Q90 margin thresholds on train events only.
  3. Pseudo-label selected train events (hard or soft).
  4. Train ExtraTrees or pairwise logreg on pseudo labels.
  5. Evaluate on held-out manual labels.

Also runs equal-energy teacher and supervised manual-label baselines.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from pipeline.experiments.crop_detail_threshold.model_diagnostics import (
    evaluate_bundle_predictions,
    summarize_event_metrics,
)
from pipeline.experiments.crop_detail_threshold.run_nonlinear_lomo import resolve_labelled_csv
from pipeline.experiments.crop_detail_threshold.train_standard_model_bundles import (
    StandardExtraTreesRanker,
    TrainFoldSpec,
    generate_ladder_folds,
    score_with_ranker,
)
from pipeline.lineages.mother_assignment.experiments.label_free_ranking.rankers import (
    build_label_free_ranker,
)
from pipeline.lineages.mother_assignment.models.data import (
    clean_feature_matrix,
    event_universe_table,
    events_with_manual_present,
    load_candidate_table,
)
from pipeline.lineages.mother_assignment.models.evaluate import (
    score_and_rank,
    summarize_ranked_predictions,
)
from pipeline.lineages.mother_assignment.models.feature_normalization import (
    event_balanced_weights,
    normalize_fold_frames,
    resolve_normalized_allowlist,
)
from pipeline.lineages.mother_assignment.models.feature_sets import get_feature_set
from pipeline.lineages.mother_assignment.validation.track_metrics import add_event_margins

logger = logging.getLogger(__name__)

THRESHOLD_QUANTILES = {"Q50": 0.5, "Q75": 0.75, "Q90": 0.9}
PAIRWISE_FEATURE_SET = "thesis_final_13"  # raw columns for equal-energy teacher only
EXTRA_TREES_FEATURE_SET = "thesis_final_13_normalized"  # trained models


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    training_signal: str
    student_model: str | None
    threshold: str | None
    mode: str | None


def _experiment_specs(
    thresholds: Sequence[str],
    students: Sequence[str],
    modes: Sequence[str],
    *,
    include_supervised: bool,
) -> list[ExperimentSpec]:
    specs = [
        ExperimentSpec(
            experiment_id="equal_energy_teacher",
            training_signal="equal_energy_teacher",
            student_model=None,
            threshold=None,
            mode=None,
        )
    ]
    if include_supervised:
        specs.extend(
            [
                ExperimentSpec(
                    experiment_id="supervised_pairwise",
                    training_signal="manual_labels",
                    student_model="pairwise_logreg",
                    threshold=None,
                    mode=None,
                ),
                ExperimentSpec(
                    experiment_id="supervised_extra_trees",
                    training_signal="manual_labels",
                    student_model="extra_trees",
                    threshold=None,
                    mode=None,
                ),
            ]
        )
    for thr in thresholds:
        for student in students:
            for mode in modes:
                specs.append(
                    ExperimentSpec(
                        experiment_id=f"pseudo_{student}_{thr}_{mode}",
                        training_signal="equal_energy_pseudo",
                        student_model=student,
                        threshold=thr,
                        mode=mode,
                    )
                )
    return specs


def _score_equal_energy(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Score with untrained equal-energy teacher on **raw** thesis_final_13 columns."""
    ranker = build_label_free_ranker("untrained_equal_energy")
    pred = score_and_rank(df, ranker, feature_cols)
    pred["model"] = "untrained_equal_energy"
    return pred


def _event_table_from_predictions(pred: pd.DataFrame, *, label_free: bool = False) -> pd.DataFrame:
    if label_free:
        from pipeline.experiments.crop_detail_threshold.research_inference.metrics import (
            add_event_margins_label_free,
        )

        events = add_event_margins_label_free(pred)
        if not events.empty:
            events["margin_top1_top2"] = events["margin"]
        return events
    return add_event_margins(pred)


def _evaluation_predictions(pred: pd.DataFrame) -> pd.DataFrame:
    """Restrict ranked predictions to manually labelled events for held-out metrics."""
    if pred.empty:
        return pred
    return pred[pred["event_has_manual"].astype(int) == 1].copy()


def _fold_margin_threshold(train_events: pd.DataFrame, quantile: float) -> float:
    margins = train_events["margin_top1_top2"].dropna()
    if margins.empty:
        return float("nan")
    return float(margins.quantile(quantile))


def _pseudo_selection(
    train_events: pd.DataFrame,
    *,
    threshold_value: float,
) -> tuple[pd.DataFrame, dict[tuple[str, int], float]]:
    """Return selected events and per-event soft weights in [0, 1]."""
    finite = train_events.dropna(subset=["margin_top1_top2"]).copy()
    selected = finite[finite["margin_top1_top2"] >= float(threshold_value)].copy()
    if selected.empty:
        return selected, {}

    max_margin = float(selected["margin_top1_top2"].max())
    span = max(max_margin - float(threshold_value), 1e-6)
    weights: dict[tuple[str, int], float] = {}
    for row in selected.itertuples():
        key = (str(row.movie), int(row.event_id))
        soft = (float(row.margin_top1_top2) - float(threshold_value)) / span
        weights[key] = float(np.clip(0.25 + 0.75 * soft, 0.25, 1.0))
    return selected, weights


def _apply_pseudo_labels(
    train_df: pd.DataFrame,
    selected_events: pd.DataFrame,
) -> pd.DataFrame:
    """Replace manual mother flags with teacher top-1 on selected train events."""
    if selected_events.empty:
        return train_df.iloc[0:0].copy()

    keys = {
        (str(r.movie), int(r.event_id)): int(r.top1_candidate_cell_id)
        for r in selected_events.itertuples()
    }
    out = train_df.copy()
    out["is_manual_mother"] = 0
    out["event_has_manual"] = 0
    keep_mask = [
        (str(m), int(e)) in keys
        for m, e in zip(out["movie"], out["event_id"])
    ]
    out = out.loc[keep_mask].copy()
    out["event_has_manual"] = 1
    out["is_manual_mother"] = [
        int(cid) == int(keys[(str(m), int(e))])
        for m, e, cid in zip(out["movie"], out["event_id"], out["candidate_cell_id"])
    ]
    return out


def _build_pairwise_matrix_with_event_weights(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    event_weights: dict[tuple[str, int], float],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    from pipeline.lineages.mother_assignment.models.data import events_with_manual_present

    labelled = events_with_manual_present(df)
    X_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    w_rows: list[float] = []

    for (movie, event_id), g in labelled.groupby(["movie", "event_id"], sort=False):
        key = (str(movie), int(event_id))
        pair_weight = float(event_weights.get(key, 0.0))
        if pair_weight <= 0 or g["is_manual_mother"].sum() != 1:
            continue
        X = clean_feature_matrix(g, feature_cols).to_numpy(dtype=float)
        y = g["is_manual_mother"].astype(int).to_numpy()
        m_idx = int(np.where(y == 1)[0][0])
        x_m = X[m_idx]
        for j in range(X.shape[0]):
            if j == m_idx:
                continue
            delta = x_m - X[j]
            X_rows.append(delta)
            y_rows.append(1)
            w_rows.append(pair_weight)
            X_rows.append(-delta)
            y_rows.append(0)
            w_rows.append(pair_weight)

    if not X_rows:
        raise ValueError("No pairwise pseudo-label training examples could be constructed.")

    X_pair = pd.DataFrame(np.vstack(X_rows), columns=list(feature_cols))
    return X_pair, np.asarray(y_rows, dtype=int), np.asarray(w_rows, dtype=float)


def _train_pairwise_pseudo(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    event_weights: dict[tuple[str, int], float],
    *,
    seed: int,
) -> Any:
    from pipeline.lineages.mother_assignment.models.rankers import PairwiseLogisticRanker, RankerConfig

    ranker = PairwiseLogisticRanker(RankerConfig(C=1.0, seed=seed))
    X_pair, y_pair, weights = _build_pairwise_matrix_with_event_weights(
        train_df, feature_cols, event_weights
    )
    ranker.model.fit(X_pair, y_pair, logisticregression__sample_weight=weights)
    return ranker


def _extra_trees_sample_weights(
    df: pd.DataFrame,
    event_weights: dict[tuple[str, int], float],
) -> np.ndarray:
    base = event_balanced_weights(df)
    mult = np.ones(len(df), dtype=float)
    for i, row in df.reset_index(drop=True).iterrows():
        key = (str(row["movie"]), int(row["event_id"]))
        if key in event_weights:
            mult[i] = float(event_weights[key])
        else:
            mult[i] = 0.0
    return base * mult


def _train_extra_trees_pseudo(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    feature_set_name: str,
    event_weights: dict[tuple[str, int], float],
    *,
    seed: int,
) -> StandardExtraTreesRanker:
    from pipeline.lineages.mother_assignment.models.feature_normalization import (
        make_feature_preprocessor,
        prepare_xy,
    )

    allowlist = resolve_normalized_allowlist(feature_set_name, train_df)
    ranker = StandardExtraTreesRanker(seed=seed, feature_allowlist=allowlist)
    preprocessor, used = make_feature_preprocessor(train_df, feature_allowlist=allowlist)
    X_train, y_train = prepare_xy(train_df, feature_allowlist=allowlist)
    preprocessor.fit(X_train)
    ranker.preprocessor = preprocessor
    ranker.feature_cols = used
    weights = _extra_trees_sample_weights(train_df, event_weights)
    X_norm = preprocessor.transform(X_train)
    ranker.classifier.fit(X_norm, y_train, sample_weight=weights)
    return ranker


def _pseudo_diagnostics(
    train_events: pd.DataFrame,
    selected_events: pd.DataFrame,
    *,
    manual_event_keys: set[tuple[str, int]] | None = None,
) -> dict[str, float]:
    n_train = int(len(train_events))
    n_sel = int(len(selected_events))
    coverage = float(n_sel / n_train) if n_train else float("nan")
    precision = float("nan")
    n_sel_labelled = float("nan")
    if n_sel and "top1_correct" in selected_events.columns:
        precision = float(selected_events["top1_correct"].mean())
    elif n_sel and manual_event_keys:
        labelled_sel = selected_events[
            selected_events.apply(
                lambda r: (str(r["movie"]), int(r["event_id"])) in manual_event_keys,
                axis=1,
            )
        ]
        n_sel_labelled = float(len(labelled_sel))
    return {
        "n_train_events": n_train,
        "n_pseudo_events": n_sel,
        "n_pseudo_events_labelled": n_sel_labelled,
        "pseudo_coverage": coverage,
        "pseudo_precision": precision,
        "margin_threshold": float(selected_events["margin_top1_top2"].min()) if n_sel else float("nan"),
    }


def _false_attractor_count(pred: pd.DataFrame) -> int:
    diag = evaluate_bundle_predictions(_evaluation_predictions(pred))
    if diag.per_track_reliability.empty:
        return 0
    return int((diag.per_track_reliability["track_error_type"] == "false_attractor").sum())


def _manual_event_keys(df: pd.DataFrame) -> set[tuple[str, int]]:
    manual = events_with_manual_present(df)
    if manual.empty:
        return set()
    return {(str(m), int(e)) for m, e in zip(manual["movie"], manual["event_id"])}


def _run_specs_on_folds(
    *,
    raw_df: pd.DataFrame,
    fold_specs: list[tuple[list[str], list[str], str, dict[str, Any]]],
    specs: list[ExperimentSpec],
    pairwise_feature_cols: list[str],
    teacher_feature_cols: list[str],
    extra_trees_feature_set: str,
    event_universe: str,
    seed: int,
) -> tuple[list[pd.DataFrame], list[dict[str, Any]]]:
    """Run experiment specs across train/validation movie splits."""
    universe_df = event_universe_table(raw_df, universe=event_universe)
    manual_df = events_with_manual_present(raw_df)
    manual_keys = _manual_event_keys(raw_df)
    label_free_pseudo = event_universe == "all_detected"

    all_preds: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []

    for train_movies, val_movies, fold_label, fold_meta in fold_specs:
        if event_universe == "all_detected":
            train_df = universe_df[universe_df["movie"].astype(str).isin(train_movies)].copy()
            test_df = universe_df[universe_df["movie"].astype(str).isin(val_movies)].copy()
        else:
            train_df = manual_df[manual_df["movie"].astype(str).isin(train_movies)].copy()
            test_df = manual_df[manual_df["movie"].astype(str).isin(val_movies)].copy()

        fold_meta = {
            **fold_meta,
            "event_universe": event_universe,
            "n_train_events_all": int(train_df.groupby(["movie", "event_id"]).ngroups),
            "n_val_events_all": int(test_df.groupby(["movie", "event_id"]).ngroups),
            "n_val_events_labelled": int(
                _evaluation_predictions(test_df).groupby(["movie", "event_id"]).ngroups
            ),
        }

        if test_df.empty:
            continue

        for spec in specs:
            spec_train = train_df
            if spec.training_signal == "manual_labels":
                spec_train = manual_df[manual_df["movie"].astype(str).isin(train_movies)].copy()
                if spec_train["is_manual_mother"].nunique() < 2:
                    continue
            elif spec.training_signal == "equal_energy_pseudo" and spec_train.empty:
                continue

            quantile = THRESHOLD_QUANTILES.get(spec.threshold) if spec.threshold else None
            try:
                pred, summary = _run_fold(
                    spec,
                    train_df=spec_train,
                    test_df=test_df,
                    pairwise_feature_cols=pairwise_feature_cols,
                    extra_trees_feature_set=extra_trees_feature_set,
                    seed=seed,
                    quantile=quantile,
                    teacher_feature_cols=teacher_feature_cols,
                    fold_label=fold_label,
                    fold_meta=fold_meta,
                    label_free_pseudo=label_free_pseudo and spec.training_signal == "equal_energy_pseudo",
                    manual_event_keys=manual_keys,
                )
            except ValueError as exc:
                logger.warning("Skipping %s fold %s: %s", spec.experiment_id, fold_label, exc)
                continue
            all_preds.append(pred)
            fold_rows.append(summary)

    return all_preds, fold_rows


def _fold_label_from_test(test_df: pd.DataFrame) -> str:
    movies = sorted(test_df["movie"].astype(str).unique())
    if len(movies) == 1:
        return movies[0]
    return "val_" + "+".join(movies)


def _run_fold(
    spec: ExperimentSpec,
    *,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pairwise_feature_cols: list[str],
    extra_trees_feature_set: str,
    seed: int,
    quantile: float | None,
    teacher_feature_cols: list[str] | None = None,
    fold_label: str | None = None,
    fold_meta: dict[str, Any] | None = None,
    label_free_pseudo: bool = False,
    manual_event_keys: set[tuple[str, int]] | None = None,
    return_artifacts: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]] | tuple[pd.DataFrame, dict[str, Any], dict[str, Any] | None]:
    fold_label = fold_label or _fold_label_from_test(test_df)
    fold_meta = fold_meta or {}
    teacher_cols = list(teacher_feature_cols or pairwise_feature_cols)

    if spec.training_signal == "equal_energy_teacher":
        pred = _score_equal_energy(test_df, teacher_cols)
        pred["experiment_id"] = spec.experiment_id
        pred["test_movie"] = fold_label
        pred_eval = _evaluation_predictions(pred)
        summary = summarize_ranked_predictions(
            pred_eval,
            model_name="untrained_equal_energy",
            feature_set=PAIRWISE_FEATURE_SET,
            candidate_filter="none",
            test_movie=fold_label,
        )
        summary.update(
            {
                "experiment_id": spec.experiment_id,
                "training_signal": spec.training_signal,
                "student_model": spec.student_model,
                "threshold": spec.threshold,
                "mode": spec.mode,
                "pseudo_coverage": np.nan,
                "pseudo_precision": np.nan,
                "false_attractors": _false_attractor_count(pred),
                **fold_meta,
            }
        )
        return (pred, summary, None) if return_artifacts else (pred, summary)

    if spec.training_signal == "manual_labels":
        from pipeline.experiments.crop_detail_threshold.train_standard_model_bundles import train_model

        model_type = str(spec.student_model)
        feature_set = extra_trees_feature_set
        if model_type == "pairwise_logreg":
            from pipeline.experiments.crop_detail_threshold.normalized_pairwise_ranker import (
                NormalizedPairwiseLogisticRanker,
                score_and_rank_normalized,
            )

            allowlist = resolve_normalized_allowlist(feature_set, train_df)
            ranker = NormalizedPairwiseLogisticRanker(
                seed=seed,
                feature_allowlist=allowlist,
            )
            ranker.fit(train_df)
            pred = score_and_rank_normalized(test_df, ranker)
            saved_cols = list(ranker.feature_cols)
        elif model_type == "extra_trees":
            feature_cols = resolve_normalized_allowlist(feature_set, train_df) or pairwise_feature_cols
            ranker, saved_cols, _ = train_model(
                train_df,
                model_type=model_type,
                feature_set_name=feature_set,
                feature_cols=list(feature_cols),
                seed=seed,
            )
            pred = score_with_ranker(test_df, ranker, saved_cols, model_type=model_type)
        else:
            raise ValueError(f"Unsupported student model {model_type!r}")
        pred["experiment_id"] = spec.experiment_id
        pred["test_movie"] = fold_label
        pred_eval = _evaluation_predictions(pred)
        summary = summarize_ranked_predictions(
            pred_eval,
            model_name=model_type,
            feature_set=feature_set,
            candidate_filter="none",
            test_movie=fold_label,
        )
        summary.update(
            {
                "experiment_id": spec.experiment_id,
                "training_signal": spec.training_signal,
                "student_model": spec.student_model,
                "threshold": spec.threshold,
                "mode": spec.mode,
                "pseudo_coverage": np.nan,
                "pseudo_precision": np.nan,
                "false_attractors": _false_attractor_count(pred),
                **fold_meta,
            }
        )
        artifacts = {
            "ranker": ranker,
            "feature_cols": list(saved_cols),
            "model_type": model_type,
            "feature_set": feature_set,
        }
        return (pred, summary, artifacts) if return_artifacts else (pred, summary)

    # Pseudo-label training
    assert spec.threshold is not None and spec.student_model is not None and quantile is not None
    teacher_train = _score_equal_energy(train_df, teacher_cols)
    train_events = _event_table_from_predictions(teacher_train, label_free=label_free_pseudo)
    threshold_value = _fold_margin_threshold(train_events, quantile)
    selected_events, soft_weights = _pseudo_selection(
        train_events, threshold_value=threshold_value
    )
    pseudo_diag = _pseudo_diagnostics(
        train_events,
        selected_events,
        manual_event_keys=manual_event_keys,
    )

    if selected_events.empty:
        raise ValueError(
            f"No pseudo-labeled train events for {spec.experiment_id} fold {fold_label}"
        )

    if spec.mode == "hard":
        event_weights = {key: 1.0 for key in soft_weights}
    else:
        event_weights = soft_weights

    pseudo_train = _apply_pseudo_labels(train_df, selected_events)
    model_type = str(spec.student_model)
    if model_type == "pairwise_logreg":
        train_norm, test_norm, used_cols = normalize_fold_frames(
            pseudo_train,
            test_df,
            normalized_feature_set=extra_trees_feature_set,
        )
        ranker = _train_pairwise_pseudo(
            train_norm, used_cols, event_weights, seed=seed
        )
        pred = score_with_ranker(test_norm, ranker, used_cols, model_type=model_type)
        feature_set = extra_trees_feature_set
    elif model_type == "extra_trees":
        ranker = _train_extra_trees_pseudo(
            pseudo_train,
            pairwise_feature_cols,
            extra_trees_feature_set,
            event_weights,
            seed=seed,
        )
        pred = score_with_ranker(test_df, ranker, list(ranker.feature_cols), model_type=model_type)
        feature_set = extra_trees_feature_set
    else:
        raise ValueError(f"Unsupported student model {model_type!r}")

    pred["experiment_id"] = spec.experiment_id
    pred["test_movie"] = fold_label
    pred["pseudo_margin_threshold"] = threshold_value
    pred_eval = _evaluation_predictions(pred)
    summary = summarize_ranked_predictions(
        pred_eval,
        model_name=model_type,
        feature_set=feature_set,
        candidate_filter="none",
        test_movie=fold_label,
    )
    summary.update(
        {
            "experiment_id": spec.experiment_id,
            "training_signal": spec.training_signal,
            "student_model": spec.student_model,
            "threshold": spec.threshold,
            "mode": spec.mode,
            "false_attractors": _false_attractor_count(pred),
            **pseudo_diag,
            **fold_meta,
        }
    )
    artifacts = {
        "ranker": ranker,
        "feature_cols": (
            list(used_cols)
            if model_type == "pairwise_logreg"
            else list(ranker.feature_cols)
        ),
        "model_type": model_type,
        "feature_set": feature_set,
    }
    return (pred, summary, artifacts) if return_artifacts else (pred, summary)


def run_pseudo_label_lomo(
    labelled_csv: Path,
    out_root: Path,
    *,
    thresholds: Sequence[str] = ("Q50", "Q75", "Q90"),
    students: Sequence[str] = ("extra_trees", "pairwise_logreg"),
    modes: Sequence[str] = ("hard", "soft"),
    include_supervised: bool = True,
    seed: int = 7,
    event_universe: str = "manual_present",
    teacher_feature_set: str = PAIRWISE_FEATURE_SET,
    extra_trees_feature_set: str = EXTRA_TREES_FEATURE_SET,
) -> dict[str, Path]:
    out_root.mkdir(parents=True, exist_ok=True)
    raw_df = load_candidate_table(labelled_csv)
    universe_df = event_universe_table(raw_df, universe=event_universe)
    movies = sorted(universe_df["movie"].astype(str).unique())
    pairwise_feature_cols = get_feature_set(teacher_feature_set, universe_df.columns)
    teacher_feature_cols = list(pairwise_feature_cols)

    specs = _experiment_specs(
        thresholds, students, modes, include_supervised=include_supervised
    )

    fold_specs = [
        (
            [m for m in movies if m != test_movie],
            [test_movie],
            test_movie,
            {"training_scheme": "lomo"},
        )
        for test_movie in movies
    ]
    all_preds, fold_rows = _run_specs_on_folds(
        raw_df=raw_df,
        fold_specs=fold_specs,
        specs=specs,
        pairwise_feature_cols=pairwise_feature_cols,
        teacher_feature_cols=teacher_feature_cols,
        extra_trees_feature_set=extra_trees_feature_set,
        event_universe=event_universe,
        seed=seed,
    )

    pred_all = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    fold_df = pd.DataFrame(fold_rows)
    pred_path = out_root / "lomo_predictions.csv"
    fold_path = out_root / "lomo_fold_summary.csv"
    pred_all.to_csv(pred_path, index=False)
    fold_df.to_csv(fold_path, index=False)

    comparison_rows: list[dict[str, Any]] = []
    for spec in specs:
        sub = fold_df[fold_df["experiment_id"] == spec.experiment_id]
        if sub.empty:
            continue
        pooled_pred = _evaluation_predictions(pred_all[pred_all["experiment_id"] == spec.experiment_id])
        metrics = summarize_event_metrics(pooled_pred) if not pooled_pred.empty else {}
        comparison_rows.append(
            {
                "experiment_id": spec.experiment_id,
                "training_signal": spec.training_signal,
                "student_model": spec.student_model,
                "threshold": spec.threshold,
                "mode": spec.mode,
                "pseudo_coverage_mean": float(sub["pseudo_coverage"].mean()) if "pseudo_coverage" in sub else np.nan,
                "pseudo_precision_mean": float(sub["pseudo_precision"].mean()) if "pseudo_precision" in sub else np.nan,
                "student_top1": metrics.get("top1_accuracy"),
                "student_top2": metrics.get("top2_accuracy"),
                "student_top3": metrics.get("top3_accuracy"),
                "false_attractors_total": int(sub["false_attractors"].sum()) if "false_attractors" in sub else 0,
                "n_folds": int(len(sub)),
            }
        )

    comparison = pd.DataFrame(comparison_rows)
    comparison = comparison.sort_values(
        ["training_signal", "threshold", "student_model", "mode"],
        na_position="first",
    )
    comparison_path = out_root / "comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    teacher_top1 = comparison.loc[
        comparison["experiment_id"] == "equal_energy_teacher", "student_top1"
    ]
    teacher_val = float(teacher_top1.iloc[0]) if len(teacher_top1) else float("nan")
    comparison["beats_teacher_top1"] = comparison["student_top1"] > teacher_val

    report_lines = [
        "# Pseudo-label LOMO experiment",
        "",
        f"- labelled_csv: `{labelled_csv}`",
        f"- teacher equal-energy pooled top-1: **{teacher_val:.4f}**",
        "",
        "## Comparison",
        "",
        "```",
        comparison.to_string(index=False),
        "```",
        "",
        "## Key question",
        "",
        "Does any pseudo-trained student beat the equal-energy teacher on held-out manual labels?",
        "",
    ]
    beats = comparison[comparison["beats_teacher_top1"] & (comparison["training_signal"] == "equal_energy_pseudo")]
    if beats.empty:
        report_lines.append("_No pseudo-trained configuration beat the teacher in this run._")
    else:
        report_lines.append("Configurations beating teacher:")
        for _, row in beats.iterrows():
            report_lines.append(
                f"- {row['experiment_id']}: top-1 {row['student_top1']:.4f} "
                f"(coverage {row['pseudo_coverage_mean']:.3f}, precision {row['pseudo_precision_mean']:.3f})"
            )

    report_path = out_root / "REPORT.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    meta = {
        "labelled_csv": str(labelled_csv),
        "out_root": str(out_root),
        "thresholds": list(thresholds),
        "students": list(students),
        "modes": list(modes),
        "teacher_feature_set": teacher_feature_set,
        "extra_trees_feature_set": extra_trees_feature_set,
        "teacher_top1": teacher_val,
    }
    (out_root / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(comparison.to_string(index=False))
    return {
        "predictions": pred_path,
        "fold_summary": fold_path,
        "comparison": comparison_path,
        "report": report_path,
    }


def run_pseudo_label_ladder(
    labelled_csv: Path,
    out_root: Path,
    *,
    thresholds: Sequence[str] = ("Q50",),
    students: Sequence[str] = ("extra_trees",),
    modes: Sequence[str] = ("hard",),
    include_supervised: bool = True,
    seed: int = 7,
    movies: Sequence[str] | None = None,
    min_train_movies: int = 1,
    max_train_movies: int = 5,
    event_universe: str = "manual_present",
    sequential_only: bool = False,
    teacher_feature_set: str = PAIRWISE_FEATURE_SET,
    extra_trees_feature_set: str = EXTRA_TREES_FEATURE_SET,
) -> dict[str, Path]:
    """Movie ladder: all train/validation splits (default) or sequential mov1..movk only."""
    out_root.mkdir(parents=True, exist_ok=True)
    raw_df = load_candidate_table(labelled_csv)
    universe_df = event_universe_table(raw_df, universe=event_universe)
    all_movies = sorted(universe_df["movie"].astype(str).unique())
    if movies:
        movies_list = [str(m) for m in movies]
        missing = sorted(set(movies_list) - set(all_movies))
        if missing:
            raise ValueError(f"Movies not in candidate table: {missing}")
    else:
        movies_list = all_movies

    folds = generate_ladder_folds(
        movies_list,
        min_train=min_train_movies,
        max_train=min(max_train_movies, len(movies_list) - 1),
        sequential_only=sequential_only,
    )
    if not folds:
        raise ValueError("No ladder folds generated (need at least 2 movies).")

    logger.info(
        "Ladder: %d folds (%s), movies=%s, train sizes %d..%d",
        len(folds),
        "sequential" if sequential_only else "combinatorial",
        movies_list,
        min_train_movies,
        min(max_train_movies, len(movies_list) - 1),
    )

    pairwise_feature_cols = get_feature_set(teacher_feature_set, universe_df.columns)
    teacher_feature_cols = list(pairwise_feature_cols)
    specs = _experiment_specs(
        thresholds, students, modes, include_supervised=include_supervised
    )

    fold_specs = [
        (
            fold.train_movies,
            fold.validation_movies,
            f"train_{'+'.join(fold.train_movies)}",
            {
                "training_scheme": "ladder",
                "train_movies": ",".join(fold.train_movies),
                "validation_movies": ",".join(fold.validation_movies),
                "train_movie_count": len(fold.train_movies),
            },
        )
        for fold in folds
    ]
    all_preds, fold_rows = _run_specs_on_folds(
        raw_df=raw_df,
        fold_specs=fold_specs,
        specs=specs,
        pairwise_feature_cols=pairwise_feature_cols,
        teacher_feature_cols=teacher_feature_cols,
        extra_trees_feature_set=extra_trees_feature_set,
        event_universe=event_universe,
        seed=seed,
    )

    pred_all = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    fold_df = pd.DataFrame(fold_rows)
    pred_path = out_root / "ladder_predictions.csv"
    fold_path = out_root / "ladder_fold_summary.csv"
    pred_all.to_csv(pred_path, index=False)
    fold_df.to_csv(fold_path, index=False)

    comparison_rows: list[dict[str, Any]] = []
    for spec in specs:
        sub = fold_df[fold_df["experiment_id"] == spec.experiment_id]
        if sub.empty:
            continue
        pooled_pred = _evaluation_predictions(pred_all[pred_all["experiment_id"] == spec.experiment_id])
        metrics = summarize_event_metrics(pooled_pred) if not pooled_pred.empty else {}
        comparison_rows.append(
            {
                "experiment_id": spec.experiment_id,
                "training_signal": spec.training_signal,
                "student_model": spec.student_model,
                "threshold": spec.threshold,
                "mode": spec.mode,
                "pseudo_coverage_mean": float(sub["pseudo_coverage"].mean()) if "pseudo_coverage" in sub else np.nan,
                "pseudo_precision_mean": float(sub["pseudo_precision"].mean()) if "pseudo_precision" in sub else np.nan,
                "student_top1": metrics.get("top1_accuracy"),
                "student_top2": metrics.get("top2_accuracy"),
                "student_top3": metrics.get("top3_accuracy"),
                "false_attractors_total": int(sub["false_attractors"].sum()) if "false_attractors" in sub else 0,
                "n_folds": int(len(sub)),
            }
        )

    comparison = pd.DataFrame(comparison_rows)
    comparison_path = out_root / "comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    teacher_top1 = comparison.loc[
        comparison["experiment_id"] == "equal_energy_teacher", "student_top1"
    ]
    teacher_val = float(teacher_top1.iloc[0]) if len(teacher_top1) else float("nan")
    comparison["beats_teacher_top1"] = comparison["student_top1"] > teacher_val

    pseudo_spec = "pseudo_extra_trees_Q50_hard"
    pseudo_rows = fold_df[fold_df["experiment_id"] == pseudo_spec].sort_values("train_movie_count")
    report_lines = [
        "# Pseudo-label progressive ladder experiment",
        "",
        f"- labelled_csv: `{labelled_csv}`",
        f"- event_universe: **{event_universe}**",
        f"- ladder mode: **{'sequential' if sequential_only else 'combinatorial (all train subsets)'}**",
        f"- n_folds: **{len(folds)}**",
        f"- teacher equal-energy pooled top-1 (manual eval only): **{teacher_val:.4f}**",
        "",
    ]
    if event_universe == "all_detected":
        report_lines.extend(
            [
                "Training includes **all detected budding events** (with or without manual labels).",
                "Held-out metrics are computed **only on manually labelled validation events**.",
                "",
            ]
        )
    report_lines.extend(
        [
        "## pseudo_extra_trees_Q50_hard by training size",
        "",
        ]
    )
    if not pseudo_rows.empty:
        report_lines.append("| train movies | n | top-1 | pseudo coverage | teacher precision on pseudo |")
        report_lines.append("|---|---:|---:|---:|---:|")
        for _, row in pseudo_rows.iterrows():
            report_lines.append(
                f"| {row['train_movies']} | {int(row['n_events'])} | "
                f"{row.get('top1_accuracy', float('nan')):.4f} | "
                f"{row.get('pseudo_coverage', float('nan')):.3f} | "
                f"{row.get('pseudo_precision', float('nan')):.3f} |"
            )
    else:
        report_lines.append("_No pseudo_extra_trees_Q50_hard ladder folds completed._")

    report_lines.extend(
        [
            "",
            "## Full comparison (pooled validation)",
            "",
            "```",
            comparison.to_string(index=False),
            "```",
            "",
            "Manual labels are used **only** for held-out evaluation metrics.",
            "Pseudo targets come from the equal-energy teacher on train movies only.",
        ]
    )
    if event_universe == "manual_present":
        report_lines.append(
            "Training pool is restricted to events with a manual mother assignment present."
        )
    else:
        report_lines.append(
            "Training pool includes all detected budding events; unlabelled events receive teacher pseudo-labels."
        )
    report_path = out_root / "REPORT.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    meta = {
        "labelled_csv": str(labelled_csv),
        "out_root": str(out_root),
        "training_scheme": "ladder",
        "event_universe": event_universe,
        "sequential_only": sequential_only,
        "n_ladder_folds": len(folds),
        "movies": movies_list,
        "min_train_movies": min_train_movies,
        "max_train_movies": max_train_movies,
        "thresholds": list(thresholds),
        "students": list(students),
        "modes": list(modes),
        "teacher_feature_set": teacher_feature_set,
        "extra_trees_feature_set": extra_trees_feature_set,
        "teacher_top1": teacher_val,
    }
    (out_root / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    from pipeline.experiments.crop_detail_threshold.plot_pseudo_ladder_generalization import (
        plot_pseudo_ladder_generalization,
    )

    ladder_mode = "sequential" if sequential_only else "combinatorial"
    plot_paths = plot_pseudo_ladder_generalization(
        fold_path,
        out_dir=out_root,
        title_prefix=f"{event_universe} {ladder_mode} ladder",
    )
    logger.info("Wrote training-size plots to %s", out_root)

    print(comparison.to_string(index=False))
    return {
        "predictions": pred_path,
        "fold_summary": fold_path,
        "comparison": comparison_path,
        "report": report_path,
        **plot_paths,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labelled-csv", type=Path, default=None)
    p.add_argument("--lomo-source-dir", type=Path, default=None)
    p.add_argument("--approach", default="crop_otsu")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--thresholds", nargs="+", default=["Q50", "Q75", "Q90"])
    p.add_argument("--students", nargs="+", default=["extra_trees", "pairwise_logreg"])
    p.add_argument("--modes", nargs="+", default=["hard", "soft"])
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--no-supervised-baselines", action="store_true")
    p.add_argument(
        "--training-scheme",
        choices=("lomo", "ladder"),
        default="lomo",
        help="lomo: leave-one-movie-out; ladder: sequential train mov1..movk validate rest",
    )
    p.add_argument("--movies", nargs="+", default=None, help="Movie order for ladder (default: sorted mov1..mov6)")
    p.add_argument("--min-train-movies", type=int, default=1)
    p.add_argument("--max-train-movies", type=int, default=5)
    p.add_argument(
        "--event-universe",
        choices=("manual_present", "all_detected"),
        default="manual_present",
        help="manual_present: train/eval pool requires manual mother; all_detected: train on all budding events",
    )
    p.add_argument(
        "--sequential-only",
        action="store_true",
        help="Ladder: train mov1, mov1-2, … only. Default: all combinatorial train/val splits.",
    )
    p.add_argument(
        "--teacher-feature-set",
        default=PAIRWISE_FEATURE_SET,
        help="Raw columns for equal-energy teacher scoring (default: thesis_final_13)",
    )
    p.add_argument(
        "--extra-trees-feature-set",
        default=EXTRA_TREES_FEATURE_SET,
        help="Normalized policy for trained ExtraTrees / pairwise students (default: thesis_final_13_normalized)",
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
    feature_kwargs = dict(
        teacher_feature_set=args.teacher_feature_set,
        extra_trees_feature_set=args.extra_trees_feature_set,
    )
    if args.training_scheme == "ladder":
        run_pseudo_label_ladder(
            labelled_csv,
            args.out,
            thresholds=args.thresholds,
            students=args.students,
            modes=args.modes,
            include_supervised=not args.no_supervised_baselines,
            seed=args.seed,
            movies=args.movies,
            min_train_movies=args.min_train_movies,
            max_train_movies=args.max_train_movies,
            event_universe=args.event_universe,
            sequential_only=args.sequential_only,
            **feature_kwargs,
        )
    else:
        run_pseudo_label_lomo(
            labelled_csv,
            args.out,
            thresholds=args.thresholds,
            students=args.students,
            modes=args.modes,
            include_supervised=not args.no_supervised_baselines,
            seed=args.seed,
            event_universe=args.event_universe,
            **feature_kwargs,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
