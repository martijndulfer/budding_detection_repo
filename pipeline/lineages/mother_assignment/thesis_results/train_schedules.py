"""Training schedules: full-all and combinatorial holdout with per-split bundles.

ExtraTrees paths use event-balanced ``sample_weight`` (not sklearn ``class_weight``).
Hybrid training concatenates manual rows (weight 1.0) with Q75 pseudo rows
(``pseudo_weight``, default 0.5).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from mother_assignment.experiments.splits import heldout_combinations
from mother_assignment.models.data import (
    apply_candidate_filter,
    candidate_recall_stats,
    event_universe_table,
    events_with_manual_present,
    load_candidate_table,
    validate_candidate_table,
)
from mother_assignment.models.derivative_features import enrich_derivative_coupling_features
from mother_assignment.models.evaluate import (
    choose_c_by_inner_lomo,
    coefficient_summary,
    margin_calibration_table,
    score_and_rank,
)
from mother_assignment.models.feature_sets import get_feature_set
from mother_assignment.models.rankers import build_ranker
from mother_assignment.models.train import train_final_model, write_json

from .candidate_loading import geometry_kwargs_from_inputs
from .discovery import ConditionInputs
from .feature_norm import (
    EXPECTED_NORMALIZED_FEATURE_SET,
    normalize_fold_frames,
    resolve_raw_feature_set,
)
from mother_assignment.models.feature_normalization import NORMALIZED_FEATURE_SET_REGISTRY

logger = logging.getLogger(__name__)


def _prepare_candidate_table(
    candidates_csv: Path,
    candidate_filter: str,
    *feature_set_names: str | None,
    inputs: ConditionInputs | None = None,
    crop_run_root: Path | str | None = None,
    daughter_inference: str | None = None,
) -> pd.DataFrame:
    original = load_candidate_table(candidates_csv)
    geo: dict[str, Any] = {}
    if inputs is not None:
        geo = geometry_kwargs_from_inputs(
            original,
            candidate_filter,
            inputs,
            crop_run_root=crop_run_root,
            daughter_inference=daughter_inference,
        )
    filtered = apply_candidate_filter(original, candidate_filter, **geo)
    return enrich_derivative_coupling_features(filtered, *feature_set_names)


def _class_weight(value: str) -> str | None:
    return None if str(value).lower() in {"none", "null", "false"} else str(value)


def fit_split(
    labelled: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    model_name: str,
    train_movies: Sequence[str],
    test_movies: Sequence[str],
    C_values: Sequence[float],
    seed: int,
    max_iter: int,
    class_weight: str | None,
    tune_c: bool,
) -> Tuple[pd.DataFrame, float, Any]:
    train_df = labelled[labelled["movie"].isin(train_movies)].copy()
    test_df = labelled[labelled["movie"].isin(test_movies)].copy()
    if train_df.empty or test_df.empty:
        raise ValueError("Train or test split is empty.")
    if train_df["is_manual_mother"].nunique() < 2:
        raise ValueError("Training split has fewer than two classes.")

    if tune_c and len(set(train_movies)) >= 3:
        best_C = choose_c_by_inner_lomo(
            train_df,
            feature_cols,
            model_name=model_name,
            C_values=C_values,
            seed=seed,
            max_iter=max_iter,
            class_weight=class_weight,
        )
    else:
        best_C = float(C_values[len(C_values) // 2])

    ranker = build_ranker(
        model_name,
        C=float(best_C),
        seed=seed,
        max_iter=max_iter,
        class_weight=class_weight,
    )
    ranker.fit(train_df, feature_cols)
    pred = score_and_rank(test_df, ranker, feature_cols)
    pred["best_C"] = float(best_C)
    return pred, float(best_C), ranker


def _metadata_tags(
    *,
    crop_detail: str,
    track_version: str,
    model_name: str,
    feature_set: str,
    candidate_filter: str,
    training_regime: str,
    train_movies: List[str],
    test_movies: List[str],
    candidates_path: Path,
    inference_allowed: bool,
    model_family: str,
    model_kind: str,
    split_id: str | None = None,
    heldout_k: int | None = None,
) -> Dict[str, Any]:
    return {
        "crop_detail": crop_detail,
        "track_version": track_version,
        "model": model_name,
        "model_family": model_family,
        "model_kind": model_kind,
        "feature_set": feature_set,
        "candidate_filter": candidate_filter,
        "training_regime": training_regime,
        "train_movies": list(train_movies),
        "test_movies": list(test_movies),
        "inference_allowed": inference_allowed,
        "candidates": str(candidates_path),
        "split_id": split_id,
        "heldout_k": heldout_k,
    }


def _save_bundle(
    bundle_dir: Path,
    *,
    ranker: Any,
    feature_cols: List[str],
    metadata: Dict[str, Any],
    model_name: str,
    candidate_filter: str,
    best_C: float,
    seed: int,
    max_iter: int,
    class_weight: str | None,
) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "ranker": ranker,
        "model": model_name,
        "feature_set": metadata["feature_set"],
        "feature_columns": feature_cols,
        "candidate_filter": candidate_filter,
        "C": best_C,
        "seed": seed,
        "max_iter": max_iter,
        "class_weight": class_weight,
        "metadata": metadata,
    }
    joblib.dump(payload, bundle_dir / "model_bundle.joblib")
    write_json(bundle_dir / "model_metadata.json", metadata)


def _event_topk(pred: pd.DataFrame, k: int) -> float:
    labelled = pred[pred["event_has_manual"] == 1]
    if labelled.empty:
        return float("nan")
    per = labelled[labelled["pred_rank"] <= k].groupby(["movie", "event_id"])["is_manual_mother"].max()
    return float(per.mean()) if len(per) else float("nan")


def _summarize_combo(pred: pd.DataFrame, **extra: Any) -> Dict[str, Any]:
    labelled = pred[pred["event_has_manual"] == 1]
    n_events = int(labelled.groupby(["movie", "event_id"]).ngroups) if not labelled.empty else 0
    return {
        "n_events": n_events,
        "top1_accuracy": _event_topk(pred, 1),
        "top2_accuracy": _event_topk(pred, 2),
        "top3_accuracy": _event_topk(pred, 3),
        **extra,
    }


def train_full_all_detected(
    *,
    inputs: ConditionInputs,
    out_dir: Path,
    model_name: str,
    feature_set: str,
    candidate_filter: str,
    C_values: Sequence[float],
    seed: int,
    max_iter: int,
    class_weight: str,
    movies: Sequence[str],
    crop_run_root: Path | str | None = None,
    daughter_inference: str | None = None,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    bundles_dir = out_dir / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)

    original = _prepare_candidate_table(
        inputs.candidates_csv,
        candidate_filter,
        feature_set,
        inputs=inputs,
        crop_run_root=crop_run_root,
        daughter_inference=daughter_inference,
    )
    filtered = original
    normalized_policy = (
        feature_set if feature_set in NORMALIZED_FEATURE_SET_REGISTRY else EXPECTED_NORMALIZED_FEATURE_SET
    )
    feature_cols = resolve_raw_feature_set(feature_set, filtered.columns)
    validate_candidate_table(filtered, feature_cols)
    labelled = events_with_manual_present(filtered)
    train_movies = sorted(labelled["movie"].unique())
    labelled_norm, _, used_cols = normalize_fold_frames(
        labelled,
        labelled.iloc[0:0].copy(),
        normalized_feature_set=normalized_policy,
    )

    cw = _class_weight(class_weight)
    ranker = train_final_model(
        labelled_norm,
        used_cols,
        model_name=model_name,
        C=float(C_values[len(C_values) // 2]),
        seed=seed,
        max_iter=max_iter,
        class_weight=cw,
    )
    meta = _metadata_tags(
        crop_detail=inputs.crop_detail,
        track_version=inputs.track_version,
        model_name=model_name,
        feature_set=normalized_policy,
        candidate_filter=candidate_filter,
        training_regime="full_all_detected",
        train_movies=train_movies,
        test_movies=[],
        candidates_path=inputs.candidates_csv,
        inference_allowed=False,
        model_family=model_name,
        model_kind="supervised",
        split_id="full_all_detected",
    )
    meta["n_events"] = int(
        labelled.groupby(["movie", "event_id"]).ngroups if not labelled.empty else 0
    )
    meta["n_candidates"] = int(len(filtered))
    _save_bundle(
        bundles_dir,
        ranker=ranker,
        feature_cols=used_cols,
        metadata=meta,
        model_name=model_name,
        candidate_filter=candidate_filter,
        best_C=float(C_values[len(C_values) // 2]),
        seed=seed,
        max_iter=max_iter,
        class_weight=cw,
    )
    write_json(out_dir / "model_metadata.json", meta)
    recall = candidate_recall_stats(original, filtered)
    write_json(out_dir / "candidate_recall.json", recall)
    return {"bundle_dir": str(bundles_dir), "metadata": meta}


def train_full_all_detected_for_family(
    family: "ModelFamilySpec",
    *,
    inputs: ConditionInputs,
    out_dir: Path,
    candidate_filter: str,
    C_values: Sequence[float],
    seed: int,
    max_iter: int,
    class_weight: str,
    tune_c: bool,
    movies: Sequence[str],
    event_universe: str = "all_detected",
    crop_run_root: Path | str | None = None,
    daughter_inference: str | None = None,
) -> Dict[str, Any]:
    """Train a production bundle on all movies (pseudo/hybrid self-supervised)."""
    from .model_families import ModelFamilySpec  # noqa: F401

    if family.kind not in {"pseudo", "hybrid"}:
        raise ValueError(f"full_all_detected_for_family supports pseudo/hybrid, not {family.kind}")

    out_dir = Path(out_dir)
    bundles_dir = out_dir / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)

    original = _prepare_candidate_table(
        inputs.candidates_csv,
        candidate_filter,
        family.feature_set,
        family.teacher_feature_set,
        inputs=inputs,
        crop_run_root=crop_run_root,
        daughter_inference=daughter_inference,
    )
    filtered = original
    feature_cols = list(get_feature_set(family.feature_set, filtered.columns))
    validate_candidate_table(filtered, feature_cols)
    labelled = events_with_manual_present(filtered)
    train_movies = [str(m) for m in movies]
    test_movies = train_movies

    cw = _class_weight(class_weight)
    pred, best_C, ranker, cols_used, model_type = _fit_family_split(
        family,
        filtered=filtered,
        labelled=labelled,
        feature_cols=feature_cols,
        train_movies=train_movies,
        test_movies=test_movies,
        C_values=C_values,
        seed=seed,
        max_iter=max_iter,
        class_weight=cw,
        tune_c=tune_c,
        event_universe=event_universe,
    )

    meta = _metadata_tags(
        crop_detail=inputs.crop_detail,
        track_version=inputs.track_version,
        model_name=family.model,
        feature_set=family.effective_feature_set(),
        candidate_filter=candidate_filter,
        training_regime="full_all_detected",
        train_movies=train_movies,
        test_movies=[],
        candidates_path=inputs.candidates_csv,
        inference_allowed=False,
        model_family=family.id,
        model_kind=family.kind,
        split_id="full_all_detected",
    )
    meta["model_type"] = model_type
    meta["validation_type"] = "in_sample_all_movies"
    meta["pseudo_threshold"] = family.threshold
    if family.kind == "hybrid":
        meta["pseudo_weight"] = family.pseudo_weight
    labelled_eval = labelled[labelled["movie"].astype(str).isin(train_movies)]
    meta["n_labelled_events_in_sample"] = int(
        labelled_eval.groupby(["movie", "event_id"]).ngroups if not labelled_eval.empty else 0
    )
    meta["in_sample_top1_accuracy"] = _event_topk(pred, 1)
    meta["in_sample_top2_accuracy"] = _event_topk(pred, 2)
    meta["in_sample_top3_accuracy"] = _event_topk(pred, 3)

    _save_bundle(
        bundles_dir,
        ranker=ranker,
        feature_cols=list(cols_used),
        metadata=meta,
        model_name=family.model,
        candidate_filter=candidate_filter,
        best_C=best_C,
        seed=seed,
        max_iter=max_iter,
        class_weight=cw,
    )
    write_json(out_dir / "model_metadata.json", meta)
    pred.to_csv(out_dir / "in_sample_predictions.csv", index=False)
    recall = candidate_recall_stats(original, filtered)
    write_json(out_dir / "candidate_recall.json", recall)
    return {
        "bundle_dir": str(bundles_dir),
        "metadata": meta,
        "in_sample_top1_accuracy": meta["in_sample_top1_accuracy"],
    }


def train_combinatorial_holdout(
    *,
    inputs: ConditionInputs,
    out_dir: Path,
    model_name: str,
    feature_set: str,
    candidate_filter: str,
    C_values: Sequence[float],
    seed: int,
    max_iter: int,
    class_weight: str,
    tune_c: bool,
    min_heldout: int,
    max_heldout: int,
    max_combinations: Optional[int] = None,
    crop_run_root: Path | str | None = None,
    daughter_inference: str | None = None,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    bundles_root = out_dir / "bundles_by_split"
    bundles_root.mkdir(parents=True, exist_ok=True)

    original = _prepare_candidate_table(
        inputs.candidates_csv,
        candidate_filter,
        feature_set,
        inputs=inputs,
        crop_run_root=crop_run_root,
        daughter_inference=daughter_inference,
    )
    filtered = original
    feature_cols = list(get_feature_set(feature_set, filtered.columns))
    validate_candidate_table(filtered, feature_cols)
    labelled = events_with_manual_present(filtered)
    movies = sorted(labelled["movie"].unique())
    combos = heldout_combinations(movies, min_heldout, max_heldout)
    if max_combinations is not None:
        combos = combos[: int(max_combinations)]

    cw = _class_weight(class_weight)
    all_pred: List[pd.DataFrame] = []
    combo_rows: List[Dict[str, Any]] = []
    movie_rows: List[pd.DataFrame] = []

    for i, test_tuple in enumerate(combos, start=1):
        test_movies = list(test_tuple)
        train_movies = [m for m in movies if m not in test_movies]
        heldout_k = len(test_movies)
        split_id = f"holdout_{heldout_k}__{'+'.join(test_movies)}"
        logger.info("[%d/%d] %s train=%s", i, len(combos), split_id, "+".join(train_movies))
        try:
            pred, best_C, ranker = fit_split(
                labelled,
                feature_cols,
                model_name=model_name,
                train_movies=train_movies,
                test_movies=test_movies,
                C_values=C_values,
                seed=seed,
                max_iter=max_iter,
                class_weight=cw,
                tune_c=tune_c,
            )
        except Exception as exc:
            logger.warning("SKIP split %s: %s", split_id, exc)
            continue

        pred = pred.copy()
        pred["model"] = model_name
        pred["feature_set"] = feature_set
        pred["candidate_filter"] = candidate_filter
        pred["crop_detail"] = inputs.crop_detail
        pred["track_version"] = inputs.track_version
        pred["heldout_k"] = heldout_k
        pred["heldout_movies"] = "+".join(test_movies)
        pred["train_movies"] = "+".join(train_movies)
        pred["split_id"] = split_id
        all_pred.append(pred)

        bundle_dir = bundles_root / split_id
        meta = _metadata_tags(
            crop_detail=inputs.crop_detail,
            track_version=inputs.track_version,
            model_name=model_name,
            feature_set=feature_set,
            candidate_filter=candidate_filter,
            training_regime="combinatorial_holdout_all_detected",
            train_movies=train_movies,
            test_movies=test_movies,
            candidates_path=inputs.candidates_csv,
            inference_allowed=True,
            model_family=model_name,
            model_kind="supervised",
            split_id=split_id,
            heldout_k=heldout_k,
        )
        meta["best_C"] = best_C
        _save_bundle(
            bundle_dir,
            ranker=ranker,
            feature_cols=feature_cols,
            metadata=meta,
            model_name=model_name,
            candidate_filter=candidate_filter,
            best_C=best_C,
            seed=seed,
            max_iter=max_iter,
            class_weight=cw,
        )

        combo_rows.append(
            _summarize_combo(
                pred,
                model=model_name,
                feature_set=feature_set,
                candidate_filter=candidate_filter,
                crop_detail=inputs.crop_detail,
                track_version=inputs.track_version,
                heldout_k=heldout_k,
                heldout_movies="+".join(test_movies),
                train_movies="+".join(train_movies),
                n_train_movies=len(train_movies),
                n_test_movies=len(test_movies),
                best_C=best_C,
                split_id=split_id,
            )
        )
        for movie, g in pred.groupby("movie", sort=True):
            movie_rows.append(
                pd.DataFrame(
                    [
                        _summarize_combo(
                            g,
                            model=model_name,
                            feature_set=feature_set,
                            candidate_filter=candidate_filter,
                            crop_detail=inputs.crop_detail,
                            track_version=inputs.track_version,
                            heldout_k=heldout_k,
                            heldout_movies="+".join(test_movies),
                            train_movies="+".join(train_movies),
                            test_movie=movie,
                            best_C=best_C,
                            split_id=split_id,
                        )
                    ]
                )
            )

    predictions = pd.concat(all_pred, ignore_index=True) if all_pred else pd.DataFrame()
    combo_summary = pd.DataFrame(combo_rows)
    movie_summary = pd.concat(movie_rows, ignore_index=True) if movie_rows else pd.DataFrame()

    predictions.to_csv(out_dir / "heldout_combo_predictions.csv", index=False)
    combo_summary.to_csv(out_dir / "heldout_combo_summary.csv", index=False)
    movie_summary.to_csv(out_dir / "heldout_combo_movie_summary.csv", index=False)
    if not predictions.empty:
        margin_calibration_table(predictions).to_csv(
            out_dir / "heldout_combo_margin_calibration.csv",
            index=False,
        )

    recall = candidate_recall_stats(original, filtered)
    metadata = {
        "training_regime": "combinatorial_holdout_all_detected",
        "crop_detail": inputs.crop_detail,
        "track_version": inputs.track_version,
        "model": model_name,
        "feature_set": feature_set,
        "candidate_filter": candidate_filter,
        "movies": movies,
        "n_combinations": len(combos),
        "n_completed": len(combo_rows),
        "candidate_recall": recall,
    }
    write_json(out_dir / "heldout_combo_metadata.json", metadata)

def _manual_event_keys(df: pd.DataFrame) -> set[tuple[str, int]]:
    manual = events_with_manual_present(df)
    if manual.empty:
        return set()
    return {(str(m), int(e)) for m, e in zip(manual["movie"], manual["event_id"])}


def _split_train_test_frames(
    *,
    filtered: pd.DataFrame,
    labelled: pd.DataFrame,
    train_movies: Sequence[str],
    test_movies: Sequence[str],
    event_universe: str,
    family_kind: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    """Return train_df, test_df, manual_df, label_free_pseudo for one fold."""
    train_set = {str(m) for m in train_movies}
    test_set = {str(m) for m in test_movies}
    manual_df = labelled
    use_all_detected = (
        event_universe == "all_detected" and family_kind in {"label_free", "pseudo", "hybrid"}
    )
    if use_all_detected:
        universe_df = event_universe_table(filtered, universe="all_detected")
        train_df = universe_df[universe_df["movie"].astype(str).isin(train_set)].copy()
        test_df = universe_df[universe_df["movie"].astype(str).isin(test_set)].copy()
        return train_df, test_df, manual_df, True
    train_df = manual_df[manual_df["movie"].astype(str).isin(train_set)].copy()
    test_df = manual_df[manual_df["movie"].astype(str).isin(test_set)].copy()
    return train_df, test_df, manual_df, False


def _fit_family_split(
    family: "ModelFamilySpec",
    *,
    filtered: pd.DataFrame,
    labelled: pd.DataFrame,
    feature_cols: List[str],
    train_movies: Sequence[str],
    test_movies: Sequence[str],
    C_values: Sequence[float],
    seed: int,
    max_iter: int,
    class_weight: str | None,
    tune_c: bool,
    event_universe: str = "all_detected",
) -> Tuple[pd.DataFrame, float, Any, List[str], str]:
    """Return pred, best_C, ranker, feature_cols_used, model_type."""
    train_df, test_df, manual_df, label_free_pseudo = _split_train_test_frames(
        filtered=filtered,
        labelled=labelled,
        train_movies=train_movies,
        test_movies=test_movies,
        event_universe=event_universe,
        family_kind=family.kind,
    )
    if test_df.empty:
        raise ValueError("Test split is empty.")

    if family.kind == "supervised":
        train_raw = labelled[labelled["movie"].astype(str).isin({str(m) for m in train_movies})].copy()
        test_raw = labelled[labelled["movie"].astype(str).isin({str(m) for m in test_movies})].copy()
        train_norm, test_norm, used_cols = normalize_fold_frames(
            train_raw,
            test_raw,
            normalized_feature_set=family.normalized_feature_set,
        )
        pred, best_C, ranker = fit_split(
            pd.concat([train_norm, test_norm], ignore_index=True),
            used_cols,
            model_name=family.model,
            train_movies=train_movies,
            test_movies=test_movies,
            C_values=C_values,
            seed=seed,
            max_iter=max_iter,
            class_weight=class_weight,
            tune_c=tune_c,
        )
        return pred, best_C, ranker, used_cols, family.model

    from pipeline.experiments.crop_detail_threshold.run_pseudo_label_lomo import (
        THRESHOLD_QUANTILES,
        ExperimentSpec,
        _run_fold,
    )
    from pipeline.experiments.crop_detail_threshold.run_hybrid_pseudo_label_lomo import (
        HybridSpec,
        _run_hybrid_fold,
    )
    from pipeline.experiments.crop_detail_threshold.train_standard_model_bundles import (
        score_with_ranker,
    )
    from pipeline.lineages.mother_assignment.experiments.label_free_ranking.rankers import (
        build_label_free_ranker,
    )

    pairwise_cols = list(get_feature_set(family.feature_set, filtered.columns))
    teacher_cols = list(
        get_feature_set(family.effective_teacher_feature_set(), filtered.columns)
    )
    extra_trees_set = family.normalized_feature_set
    quantile = THRESHOLD_QUANTILES.get(family.threshold)
    manual_event_keys = _manual_event_keys(filtered)
    manual_train_df = manual_df[manual_df["movie"].astype(str).isin({str(m) for m in train_movies})].copy()

    if family.kind == "label_free":
        spec = ExperimentSpec(
            experiment_id=family.id,
            training_signal="equal_energy_teacher",
            student_model=None,
            threshold=None,
            mode=None,
        )
        pred, _, artifacts = _run_fold(
            spec,
            train_df=train_df,
            test_df=test_df,
            pairwise_feature_cols=pairwise_cols,
            extra_trees_feature_set=extra_trees_set,
            seed=seed,
            quantile=None,
            return_artifacts=True,
        )
        ranker = build_label_free_ranker("untrained_equal_energy")
        return pred, 0.0, ranker, pairwise_cols, "label_free"

    if family.kind == "pseudo":
        spec = ExperimentSpec(
            experiment_id=family.id,
            training_signal="equal_energy_pseudo",
            student_model="extra_trees",
            threshold=family.threshold,
            mode="hard",
        )
        pred, _, artifacts = _run_fold(
            spec,
            train_df=train_df,
            test_df=test_df,
            pairwise_feature_cols=pairwise_cols,
            extra_trees_feature_set=extra_trees_set,
            teacher_feature_cols=teacher_cols,
            seed=seed,
            quantile=quantile,
            label_free_pseudo=label_free_pseudo,
            manual_event_keys=manual_event_keys,
            return_artifacts=True,
        )
        if not artifacts:
            raise ValueError(f"No artifacts for pseudo family {family.id}")
        ranker = artifacts["ranker"]
        cols = list(artifacts["feature_cols"])
        return pred, 0.0, ranker, cols, "extra_trees"

    if family.kind == "hybrid":
        spec = HybridSpec(
            experiment_id=family.id,
            training_signal="hybrid",
            threshold=family.threshold,
            pseudo_weight=family.pseudo_weight,
            disagreement_filter=family.disagreement_filter,
        )
        pred, _, artifacts = _run_hybrid_fold(
            spec,
            train_df=train_df,
            test_df=test_df,
            pairwise_feature_cols=pairwise_cols,
            seed=seed,
            extra_trees_feature_set=extra_trees_set,
            manual_train_df=manual_train_df if label_free_pseudo else None,
            label_free_pseudo=label_free_pseudo,
            manual_event_keys=manual_event_keys,
            return_artifacts=True,
        )
        if not artifacts:
            raise ValueError(f"No artifacts for hybrid family {family.id}")
        ranker = artifacts["ranker"]
        cols = list(artifacts["feature_cols"])
        return pred, 0.0, ranker, cols, "extra_trees"

    raise ValueError(f"Unknown model family kind: {family.kind}")


def train_combinatorial_for_family(
    family: "ModelFamilySpec",
    *,
    inputs: ConditionInputs,
    out_dir: Path,
    candidate_filter: str,
    C_values: Sequence[float],
    seed: int,
    max_iter: int,
    class_weight: str,
    tune_c: bool,
    min_heldout: int,
    max_heldout: int,
    max_combinations: Optional[int] = None,
    event_universe: str = "all_detected",
    crop_run_root: Path | str | None = None,
    daughter_inference: str | None = None,
) -> Dict[str, Any]:
    """Combinatorial held-out training + bundles for one model family."""
    from .model_families import ModelFamilySpec  # noqa: F401

    out_dir = Path(out_dir)
    bundles_root = out_dir / "bundles_by_split"
    bundles_root.mkdir(parents=True, exist_ok=True)

    original = _prepare_candidate_table(
        inputs.candidates_csv,
        candidate_filter,
        family.feature_set,
        family.teacher_feature_set,
        inputs=inputs,
        crop_run_root=crop_run_root,
        daughter_inference=daughter_inference,
    )
    filtered = original
    feature_cols = list(get_feature_set(family.feature_set, filtered.columns))
    validate_candidate_table(filtered, feature_cols)
    labelled = events_with_manual_present(filtered)
    if event_universe == "all_detected":
        universe_df = event_universe_table(filtered, universe="all_detected")
        movies = sorted(universe_df["movie"].astype(str).unique())
    else:
        movies = sorted(labelled["movie"].astype(str).unique())
    combos = heldout_combinations(movies, min_heldout, max_heldout)
    if max_combinations is not None:
        combos = combos[: int(max_combinations)]

    cw = _class_weight(class_weight)
    all_pred: List[pd.DataFrame] = []
    combo_rows: List[Dict[str, Any]] = []
    movie_rows: List[pd.DataFrame] = []

    for i, test_tuple in enumerate(combos, start=1):
        test_movies = list(test_tuple)
        train_movies = [m for m in movies if m not in test_movies]
        heldout_k = len(test_movies)
        split_id = f"holdout_{heldout_k}__{'+'.join(test_movies)}"
        logger.info(
            "[%d/%d] %s %s train=%s",
            i,
            len(combos),
            family.id,
            split_id,
            "+".join(train_movies),
        )
        try:
            pred, best_C, ranker, cols_used, model_type = _fit_family_split(
                family,
                filtered=filtered,
                labelled=labelled,
                feature_cols=feature_cols,
                train_movies=train_movies,
                test_movies=test_movies,
                C_values=C_values,
                seed=seed,
                max_iter=max_iter,
                class_weight=cw,
                tune_c=tune_c,
                event_universe=event_universe,
            )
        except Exception as exc:
            logger.warning("SKIP split %s (%s): %s", split_id, family.id, exc)
            continue

        pred = pred.copy()
        pred["model"] = family.id
        pred["model_family"] = family.id
        pred["feature_set"] = (
            family.feature_set
            if family.kind == "label_free"
            else family.effective_feature_set()
        )
        pred["candidate_filter"] = candidate_filter
        pred["crop_detail"] = inputs.crop_detail
        pred["track_version"] = inputs.track_version
        pred["heldout_k"] = heldout_k
        pred["heldout_movies"] = "+".join(test_movies)
        pred["train_movies"] = "+".join(train_movies)
        pred["split_id"] = split_id
        all_pred.append(pred)

        bundle_dir = bundles_root / split_id
        meta = _metadata_tags(
            crop_detail=inputs.crop_detail,
            track_version=inputs.track_version,
            model_name=family.model,
            feature_set=(
                family.feature_set
                if family.kind == "label_free"
                else family.effective_feature_set()
            ),
            candidate_filter=candidate_filter,
            training_regime="combinatorial_holdout_all_detected",
            train_movies=train_movies,
            test_movies=test_movies,
            candidates_path=inputs.candidates_csv,
            inference_allowed=True,
            model_family=family.id,
            model_kind=family.kind,
            split_id=split_id,
            heldout_k=heldout_k,
        )
        meta["best_C"] = best_C
        meta["model_type"] = model_type
        meta["event_universe"] = event_universe
        _save_bundle(
            bundle_dir,
            ranker=ranker,
            feature_cols=list(cols_used),
            metadata=meta,
            model_name=family.model,
            candidate_filter=candidate_filter,
            best_C=best_C,
            seed=seed,
            max_iter=max_iter,
            class_weight=cw,
        )

        combo_rows.append(
            _summarize_combo(
                pred,
                model=family.id,
                feature_set=family.effective_feature_set(),
                candidate_filter=candidate_filter,
                crop_detail=inputs.crop_detail,
                track_version=inputs.track_version,
                heldout_k=heldout_k,
                heldout_movies="+".join(test_movies),
                train_movies="+".join(train_movies),
                n_train_movies=len(train_movies),
                n_test_movies=len(test_movies),
                best_C=best_C,
                split_id=split_id,
                model_family=family.id,
            )
        )

    predictions = pd.concat(all_pred, ignore_index=True) if all_pred else pd.DataFrame()
    combo_summary = pd.DataFrame(combo_rows)
    predictions.to_csv(out_dir / "heldout_combo_predictions.csv", index=False)
    combo_summary.to_csv(out_dir / "heldout_combo_summary.csv", index=False)
    if not predictions.empty:
        margin_calibration_table(predictions).to_csv(
            out_dir / "heldout_combo_margin_calibration.csv",
            index=False,
        )
    metadata = {
        "training_regime": "combinatorial_holdout_all_detected",
        "model_family": family.id,
        "model_kind": family.kind,
        "crop_detail": inputs.crop_detail,
        "track_version": inputs.track_version,
        "model": family.model,
        "feature_set": family.effective_feature_set(),
        "candidate_filter": candidate_filter,
        "event_universe": event_universe,
        "movies": movies,
        "n_combinations": len(combos),
        "n_completed": len(combo_rows),
    }
    write_json(out_dir / "heldout_combo_metadata.json", metadata)
    return {
        "predictions_path": str(out_dir / "heldout_combo_predictions.csv"),
        "n_splits": len(combo_rows),
        "metadata": metadata,
        "combo_summary": combo_summary,
    }

