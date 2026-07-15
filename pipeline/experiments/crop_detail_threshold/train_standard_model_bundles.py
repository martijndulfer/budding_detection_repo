"""
Standard mother-assignment model bundle training for crop-detail workflows.

Trains pairwise_logreg and extra_trees bundles across ladder folds, pooled,
and hard-event schemes; writes diagnostics and SLURM-friendly reports.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

from pipeline.lineages.mother_assignment.models.data import (
    events_with_manual_present,
    load_candidate_table,
)
from pipeline.lineages.mother_assignment.models.evaluate import score_and_rank
from pipeline.lineages.mother_assignment.models.feature_normalization import (
    NORMALIZED_FEATURE_SET_REGISTRY,
    event_balanced_weights,
    make_feature_preprocessor,
    prepare_xy,
    resolve_normalized_allowlist,
)
from pipeline.lineages.mother_assignment.models.feature_sets import get_feature_set
from pipeline.lineages.mother_assignment.models.rankers import (
    PairwiseLogisticRanker,
    RankerConfig,
)

from .model_bundle_io import (
    append_index_rows,
    make_bundle_name,
    publish_bundle_to_movies,
    save_bundle_artifacts,
)
from .model_diagnostics import (
    BundleDiagnostics,
    aggregate_ladder_summary,
    aggregate_lomo_train5_summary,
    build_interpretation_section,
    build_slurm_report,
    compare_model_predictions,
    derive_hard_events,
    evaluate_bundle_predictions,
    summarize_margin_calibration_quantiles,
    summarize_track_error_counts,
    evaluate_untrained_feature_baselines,
)
from .plot_training_size_generalization import (
    plot_training_size_generalization,
    write_training_size_interpretation,
)

logger = logging.getLogger(__name__)

C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0]


@dataclass
class TrainFoldSpec:
    train_movies: list[str]
    validation_movies: list[str]
    training_scheme: str = "ladder"
    validation_type: str = "heldout_movies"


@dataclass
class TrainingContext:
    labelled_csv: Path
    out_root: Path
    approach: str
    movies: list[str]
    models: list[str]
    pairwise_feature_set: str
    extra_trees_feature_set: str
    seed: int
    overwrite: bool
    min_train_movies: int = 1
    max_train_movies: int = 5
    sequential_only: bool = False
    max_slurm_detail_rows: int = 10
    hard_events: pd.DataFrame | None = None
    hard_event_mode: str = "upweight_hard_events"
    hard_event_weight: float = 5.0
    command: str = ""
    bundle_records: list[dict[str, Any]] = field(default_factory=list)


class StandardExtraTreesRanker:
    """ExtraTrees on train-fold-normalized features with standard bundle hyperparameters."""

    model_name = "extra_trees"

    def __init__(self, *, seed: int, feature_allowlist: list[str] | None):
        self.seed = int(seed)
        self.feature_allowlist = feature_allowlist
        self.preprocessor = None
        self.feature_cols: list[str] = []
        self.classifier = ExtraTreesClassifier(
            n_estimators=1000,
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=self.seed,
            n_jobs=-1,
        )

    def _sample_weights(
        self,
        df: pd.DataFrame,
        *,
        hard_events: pd.DataFrame | None,
        hard_event_mode: str,
        hard_event_weight: float,
    ) -> np.ndarray:
        weights = event_balanced_weights(df)
        if hard_events is None or hard_events.empty or hard_event_mode != "upweight_hard_events":
            return weights
        hard_set = set(zip(hard_events["movie"].astype(str), hard_events["event_id"].astype(int)))
        mult = np.ones(len(df), dtype=float)
        for i, row in df.reset_index(drop=True).iterrows():
            if (str(row["movie"]), int(row["event_id"])) in hard_set:
                mult[i] = float(hard_event_weight)
        return weights * mult

    def fit(
        self,
        df: pd.DataFrame,
        *,
        hard_events: pd.DataFrame | None = None,
        hard_event_mode: str = "upweight_hard_events",
        hard_event_weight: float = 5.0,
    ) -> "StandardExtraTreesRanker":
        preprocessor, used = make_feature_preprocessor(df, feature_allowlist=self.feature_allowlist)
        X_train, y_train = prepare_xy(df, feature_allowlist=self.feature_allowlist)
        preprocessor.fit(X_train)
        self.preprocessor = preprocessor
        self.feature_cols = used
        weights = self._sample_weights(
            df,
            hard_events=hard_events,
            hard_event_mode=hard_event_mode,
            hard_event_weight=hard_event_weight,
        )
        X_norm = preprocessor.transform(X_train)
        self.classifier.fit(X_norm, y_train, sample_weight=weights)
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        X, _ = prepare_xy(df, feature_allowlist=self.feature_allowlist)
        X_norm = self.preprocessor.transform(X)
        return self.classifier.predict_proba(X_norm)[:, 1].astype(float)

    def feature_importance(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "feature": list(self.feature_cols),
                "importance": self.classifier.feature_importances_.astype(float),
            }
        ).sort_values("importance", ascending=False)


def _build_weighted_pairwise_matrix(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    hard_events: pd.DataFrame | None,
    hard_event_mode: str,
    hard_event_weight: float,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray | None]:
    from pipeline.lineages.mother_assignment.models.data import clean_feature_matrix

    labelled = events_with_manual_present(df)
    hard_set: set[tuple[str, int]] = set()
    if hard_events is not None and not hard_events.empty:
        hard_set = set(zip(hard_events["movie"].astype(str), hard_events["event_id"].astype(int)))

    X_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    w_rows: list[float] = []

    for (movie, event_id), g in labelled.groupby(["movie", "event_id"], sort=False):
        if g["is_manual_mother"].sum() != 1:
            continue
        X = clean_feature_matrix(g, feature_cols).to_numpy(dtype=float)
        y = g["is_manual_mother"].astype(int).to_numpy()
        m_idx = int(np.where(y == 1)[0][0])
        x_m = X[m_idx]
        is_hard = (str(movie), int(event_id)) in hard_set
        pair_weight = float(hard_event_weight) if is_hard and hard_event_mode == "upweight_hard_events" else 1.0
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
        raise ValueError("No pairwise training examples could be constructed.")

    X_pair = pd.DataFrame(np.vstack(X_rows), columns=list(feature_cols))
    y_pair = np.asarray(y_rows, dtype=int)
    weights = np.asarray(w_rows, dtype=float) if hard_event_mode == "upweight_hard_events" else None
    return X_pair, y_pair, weights


def train_pairwise_ranker(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    seed: int,
    hard_events: pd.DataFrame | None = None,
    hard_event_mode: str = "upweight_hard_events",
    hard_event_weight: float = 5.0,
    C: float = 1.0,
) -> PairwiseLogisticRanker:
    ranker = PairwiseLogisticRanker(RankerConfig(C=C, seed=seed))
    X_pair, y_pair, weights = _build_weighted_pairwise_matrix(
        train_df,
        feature_cols,
        hard_events=hard_events,
        hard_event_mode=hard_event_mode,
        hard_event_weight=hard_event_weight,
    )
    if weights is not None:
        ranker.model.fit(X_pair, y_pair, logisticregression__sample_weight=weights)
    else:
        ranker.model.fit(X_pair, y_pair)
    return ranker


def _filter_hard_train(
    train_df: pd.DataFrame,
    hard_events: pd.DataFrame,
) -> pd.DataFrame:
    keys = set(zip(hard_events["movie"].astype(str), hard_events["event_id"].astype(int)))
    mask = [
        (str(m), int(e)) in keys
        for m, e in zip(train_df["movie"], train_df["event_id"])
    ]
    return train_df.loc[mask].copy()


def train_model(
    train_df: pd.DataFrame,
    *,
    model_type: str,
    feature_set_name: str,
    feature_cols: list[str],
    seed: int,
    hard_events: pd.DataFrame | None = None,
    hard_event_mode: str = "upweight_hard_events",
    hard_event_weight: float = 5.0,
) -> tuple[Any, list[str], pd.DataFrame | None]:
    work_train = train_df
    if hard_events is not None and hard_event_mode == "train_only_hard_events":
        work_train = _filter_hard_train(train_df, hard_events)

    importance: pd.DataFrame | None = None
    if model_type == "pairwise_logreg":
        if feature_set_name in NORMALIZED_FEATURE_SET_REGISTRY:
            from pipeline.experiments.crop_detail_threshold.normalized_pairwise_ranker import (
                NormalizedPairwiseLogisticRanker,
            )

            allowlist = resolve_normalized_allowlist(feature_set_name, work_train)
            ranker = NormalizedPairwiseLogisticRanker(
                seed=seed,
                feature_allowlist=allowlist,
            )
            ranker.fit(work_train)
            return ranker, list(ranker.feature_cols), importance

        ranker = train_pairwise_ranker(
            work_train,
            feature_cols,
            seed=seed,
            hard_events=hard_events,
            hard_event_mode=hard_event_mode,
            hard_event_weight=hard_event_weight,
        )
        return ranker, feature_cols, importance

    if model_type == "extra_trees":
        allowlist = resolve_normalized_allowlist(feature_set_name, work_train)
        ranker = StandardExtraTreesRanker(seed=seed, feature_allowlist=allowlist)
        ranker.fit(
            work_train,
            hard_events=hard_events,
            hard_event_mode=hard_event_mode,
            hard_event_weight=hard_event_weight,
        )
        importance = ranker.feature_importance()
        return ranker, list(ranker.feature_cols), importance

    raise ValueError(f"Unsupported model_type={model_type!r}")


def score_with_ranker(
    val_df: pd.DataFrame,
    ranker: Any,
    feature_cols: list[str],
    *,
    model_type: str,
) -> pd.DataFrame:
    from pipeline.experiments.crop_detail_threshold.normalized_pairwise_ranker import (
        NormalizedPairwiseLogisticRanker,
        score_and_rank_normalized,
    )

    if model_type == "extra_trees":
        out = val_df.copy()
        try:
            out["model_score"] = ranker.score(out, feature_cols)
        except TypeError:
            # StandardExtraTreesRanker scores from the frame via its preprocessor.
            out["model_score"] = ranker.score(out)
        out = out.sort_values(["movie", "event_id", "model_score"], ascending=[True, True, False])
        out["pred_rank"] = out.groupby(["movie", "event_id"]).cumcount() + 1
        return out
    if isinstance(ranker, NormalizedPairwiseLogisticRanker):
        return score_and_rank_normalized(val_df, ranker)
    return score_and_rank(val_df, ranker, feature_cols)


def resolve_feature_cols(df: pd.DataFrame, model_type: str, ctx: TrainingContext) -> tuple[str, list[str]]:
    raw_cols = get_feature_set(ctx.pairwise_feature_set, df.columns)
    if model_type == "pairwise_logreg":
        allowlist = resolve_normalized_allowlist(ctx.extra_trees_feature_set, df)
        return ctx.extra_trees_feature_set, list(allowlist or raw_cols)
    allowlist = resolve_normalized_allowlist(ctx.extra_trees_feature_set, df)
    return ctx.extra_trees_feature_set, list(allowlist or raw_cols)


def generate_ladder_folds(
    movies: list[str],
    *,
    min_train: int,
    max_train: int,
    sequential_only: bool,
) -> list[TrainFoldSpec]:
    folds: list[TrainFoldSpec] = []
    n = len(movies)
    if sequential_only:
        ordered = list(movies)
        for k in range(min_train, min(max_train, n - 1) + 1):
            train = ordered[:k]
            val = ordered[k:]
            if not val:
                continue
            folds.append(TrainFoldSpec(train_movies=train, validation_movies=val))
        return folds

    for k in range(min_train, min(max_train, n - 1) + 1):
        for train in itertools.combinations(movies, k):
            train_list = sorted(train)
            val_list = sorted(set(movies) - set(train_list))
            folds.append(TrainFoldSpec(train_movies=train_list, validation_movies=val_list))
    return folds


def train_one_bundle(
    ctx: TrainingContext,
    *,
    model_type: str,
    fold: TrainFoldSpec,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    hard_events: pd.DataFrame | None = None,
) -> dict[str, Any]:
    feature_set_name, feature_cols = resolve_feature_cols(train_df, model_type, ctx)
    ranker, saved_cols, importance = train_model(
        train_df,
        model_type=model_type,
        feature_set_name=feature_set_name,
        feature_cols=feature_cols,
        seed=ctx.seed,
        hard_events=hard_events,
        hard_event_mode=ctx.hard_event_mode,
        hard_event_weight=ctx.hard_event_weight,
    )
    pred = score_with_ranker(val_df, ranker, saved_cols, model_type=model_type)
    pred["model"] = model_type
    pred["feature_set"] = feature_set_name
    diagnostics = evaluate_bundle_predictions(pred, feature_importance=importance)

    bundle_name = make_bundle_name(
        model_type=model_type,
        training_scheme=fold.training_scheme,
        train_movies=fold.train_movies,
        validation_type=fold.validation_type,
    )
    canonical_dir = ctx.out_root / "_canonical" / bundle_name
    manifest = {
        "bundle_name": bundle_name,
        "model_type": model_type,
        "feature_set": feature_set_name,
        "approach": ctx.approach,
        "train_movies": fold.train_movies,
        "validation_movies": fold.validation_movies,
        "training_scheme": fold.training_scheme,
        "validation_type": fold.validation_type,
        "labelled_csv": str(ctx.labelled_csv),
        "n_train_events": int(train_df.groupby(["movie", "event_id"]).ngroups),
        "n_train_candidates": int(len(train_df)),
        "n_validation_events": int(val_df.groupby(["movie", "event_id"]).ngroups),
        "n_validation_candidates": int(len(val_df)),
        "event_balanced_weights": True,
        "hard_event_mode": ctx.hard_event_mode if hard_events is not None else None,
        "hard_event_weight": ctx.hard_event_weight if hard_events is not None else None,
        "seed": ctx.seed,
        "command": ctx.command,
    }
    save_bundle_artifacts(
        canonical_dir,
        ranker=ranker,
        feature_columns=saved_cols,
        manifest=manifest,
        diagnostics=diagnostics,
        model_type=model_type,
    )
    target_movies = (
        fold.validation_movies
        if fold.validation_type == "heldout_movies"
        else list(ctx.movies)
    )
    publish_rows = publish_bundle_to_movies(
        canonical_dir,
        out_root=ctx.out_root,
        bundle_name=bundle_name,
        target_movies=target_movies,
        overwrite=ctx.overwrite,
    )
    record = {
        "bundle_name": bundle_name,
        "model_type": model_type,
        "feature_set": feature_set_name,
        "training_scheme": fold.training_scheme,
        "validation_type": fold.validation_type,
        "train_movie_count": len(fold.train_movies),
        "train_movies": fold.train_movies,
        "validation_movies": fold.validation_movies,
        "canonical_dir": str(canonical_dir),
        "diagnostics": diagnostics,
        "predictions": pred,
        "manifest": manifest,
        "publish_rows": publish_rows,
    }
    ctx.bundle_records.append(record)
    return record


def run_training(ctx: TrainingContext, *, schemes: set[str]) -> None:
    df = load_candidate_table(ctx.labelled_csv)
    labelled = events_with_manual_present(df)

    hard_events = ctx.hard_events
    pairwise_ladder_preds: list[pd.DataFrame] = []

    if "ladder" in schemes:
        folds = generate_ladder_folds(
            ctx.movies,
            min_train=ctx.min_train_movies,
            max_train=min(ctx.max_train_movies, len(ctx.movies) - 1),
            sequential_only=ctx.sequential_only,
        )
        for model_type in ctx.models:
            for fold in folds:
                train_df = labelled[labelled["movie"].isin(fold.train_movies)].copy()
                val_df = labelled[labelled["movie"].isin(fold.validation_movies)].copy()
                if train_df["is_manual_mother"].nunique() < 2:
                    continue
                rec = train_one_bundle(ctx, model_type=model_type, fold=fold, train_df=train_df, val_df=val_df)
                if model_type == "pairwise_logreg":
                    pairwise_ladder_preds.append(rec["predictions"])

    if hard_events is None and pairwise_ladder_preds:
        hard_events = derive_hard_events(pd.concat(pairwise_ladder_preds, ignore_index=True))
        ctx.hard_events = hard_events
        hard_path = ctx.out_root / "derived_hard_events.csv"
        hard_events.to_csv(hard_path, index=False)
        logger.info("Derived %d hard events -> %s", len(hard_events), hard_path)

    if "pooled" in schemes:
        fold = TrainFoldSpec(
            train_movies=list(ctx.movies),
            validation_movies=list(ctx.movies),
            training_scheme="pooled",
            validation_type="in_sample_all_movies",
        )
        for model_type in ctx.models:
            train_one_bundle(
                ctx,
                model_type=model_type,
                fold=fold,
                train_df=labelled,
                val_df=labelled,
            )

    if "hard_events" in schemes and hard_events is not None and not hard_events.empty:
        fold = TrainFoldSpec(
            train_movies=list(ctx.movies),
            validation_movies=list(ctx.movies),
            training_scheme="hard_events",
            validation_type="hard_event_specialist",
        )
        for model_type in ctx.models:
            train_one_bundle(
                ctx,
                model_type=model_type,
                fold=fold,
                train_df=labelled,
                val_df=labelled,
                hard_events=hard_events,
            )

    _write_summaries(ctx)


def _write_summaries(ctx: TrainingContext) -> None:
    out = ctx.out_root
    out.mkdir(parents=True, exist_ok=True)

    index_rows: list[dict[str, Any]] = []
    for rec in ctx.bundle_records:
        append_index_rows(
            index_rows,
            bundle_name=rec["bundle_name"],
            canonical_dir=Path(rec["canonical_dir"]),
            manifest=rec["manifest"],
            publish_rows=rec["publish_rows"],
        )
    if index_rows:
        pd.DataFrame(index_rows).to_csv(out / "bundle_index.csv", index=False)
        pd.DataFrame(index_rows).drop_duplicates(subset=["bundle_name", "canonical_dir"]).to_csv(
            out / "unique_bundle_index.csv",
            index=False,
        )

    ladder_rows = []
    per_movie_rows = []
    track_rows = []
    confidence_rows = []
    false_attr_rows = []
    under_rows = []
    importance_rows = []
    overall_rows = []
    auto_rows = []

    for rec in ctx.bundle_records:
        diag: BundleDiagnostics = rec["diagnostics"]
        m = diag.event_metrics
        overall_rows.append(
            {
                "model": rec["model_type"],
                "feature_set": rec["feature_set"],
                "training_scheme": rec["training_scheme"],
                "train_movie_count": rec["train_movie_count"],
                "bundle_name": rec["bundle_name"],
                "validation_type": rec["manifest"]["validation_type"],
                "n_events": m.get("n_events"),
                "top1_accuracy": m.get("top1_accuracy"),
                "top2_accuracy": m.get("top2_accuracy"),
                "top3_accuracy": m.get("top3_accuracy"),
            }
        )
        if rec["training_scheme"] == "ladder":
            ladder_rows.append(overall_rows[-1])

        pm = diag.per_movie_metrics.copy()
        if not pm.empty:
            pm["model"] = rec["model_type"]
            pm["feature_set"] = rec["feature_set"]
            pm["train_movie_count"] = rec["train_movie_count"]
            pm["bundle_name"] = rec["bundle_name"]
            per_movie_rows.append(pm)

        pt = diag.per_track_reliability.copy()
        if not pt.empty:
            vc = pt["track_error_type"].value_counts().to_dict()
            cc = pt["combined_track_class"].value_counts().to_dict()
            track_rows.append(
                {
                    "model": rec["model_type"],
                    "train_movie_count": rec["train_movie_count"],
                    "bundle_name": rec["bundle_name"],
                    "n_reliable_repeated_mother": vc.get("reliable_repeated_mother", 0),
                    "n_false_attractor": vc.get("false_attractor", 0),
                    "n_under_recovered_true_mother": vc.get("under_recovered_true_mother", 0),
                    "n_mixed_or_ambiguous": vc.get("mixed_or_ambiguous", 0),
                    "n_rare_or_insufficient_data": vc.get("rare_or_insufficient_data", 0),
                    "n_high_confidence_repeated_mother": cc.get("high_confidence_repeated_mother", 0),
                    "n_false_attractor_margin_aware": cc.get("false_attractor_margin_aware", 0),
                }
            )
            confidence_rows.append(track_rows[-1])

        fa = diag.false_attractor_tracks.copy()
        if not fa.empty:
            fa["bundle_name"] = rec["bundle_name"]
            fa["model"] = rec["model_type"]
            false_attr_rows.append(fa)
        ur = diag.under_recovered_tracks.copy()
        if not ur.empty:
            ur["bundle_name"] = rec["bundle_name"]
            ur["model"] = rec["model_type"]
            under_rows.append(ur)
        if diag.feature_importance is not None and not diag.feature_importance.empty:
            imp = diag.feature_importance.copy()
            imp["bundle_name"] = rec["bundle_name"]
            importance_rows.append(imp)

        cal = diag.confidence_calibration.copy()
        if not cal.empty and "threshold_type" in cal.columns:
            sub = cal.dropna(subset=["threshold_type"]).copy()
            sub["model"] = rec["model_type"]
            sub["train_movie_count"] = rec["train_movie_count"]
            sub["bundle_name"] = rec["bundle_name"]
            auto_rows.append(sub)

    def _save(name: str, frames: list[pd.DataFrame]) -> Path | None:
        if not frames:
            return None
        path = out / name
        pd.concat(frames, ignore_index=True).to_csv(path, index=False)
        return path

    paths = {
        "bundle_index.csv": out / "bundle_index.csv",
        "ladder_metrics_summary.csv": _save("ladder_metrics_summary.csv", [pd.DataFrame(ladder_rows)] if ladder_rows else []),
        "per_movie_metrics_summary.csv": _save("per_movie_metrics_summary.csv", per_movie_rows),
        "per_track_reliability_summary.csv": _save("per_track_reliability_summary.csv", [pd.DataFrame(track_rows)] if track_rows else []),
        "confidence_calibration_summary.csv": _save("confidence_calibration_summary.csv", [pd.DataFrame(confidence_rows)] if confidence_rows else []),
        "false_attractor_summary.csv": _save("false_attractor_summary.csv", false_attr_rows),
        "under_recovered_summary.csv": _save("under_recovered_summary.csv", under_rows),
        "feature_importance_summary.csv": _save("feature_importance_summary.csv", importance_rows),
    }
    overall_df = pd.DataFrame(overall_rows)
    overall_df.to_csv(out / "model_metrics_summary.csv", index=False)

    # Pairwise vs ExtraTrees on matching ladder folds
    comparison_frames = []
    by_key: dict[tuple, dict[str, pd.DataFrame]] = {}
    for rec in ctx.bundle_records:
        if rec["training_scheme"] != "ladder":
            continue
        key = (tuple(rec["train_movies"]), tuple(rec["validation_movies"]))
        by_key.setdefault(key, {})[rec["model_type"]] = rec["predictions"]
    for key, preds in by_key.items():
        if "pairwise_logreg" in preds and "extra_trees" in preds:
            cmp_df = compare_model_predictions(preds["pairwise_logreg"], preds["extra_trees"])
            cmp_df["train_movie_count"] = len(key[0])
            comparison_frames.append(cmp_df)
    if comparison_frames:
        pd.concat(comparison_frames, ignore_index=True).to_csv(out / "model_comparison_summary.csv", index=False)
        paths["model_comparison_summary.csv"] = out / "model_comparison_summary.csv"

    ctx.summary_paths = paths
    ctx.overall_metrics = overall_df
    ctx.ladder_summary = pd.DataFrame(ladder_rows) if ladder_rows else pd.DataFrame()
    ctx.per_movie_summary = pd.concat(per_movie_rows, ignore_index=True) if per_movie_rows else pd.DataFrame()
    ctx.track_summary = pd.DataFrame(track_rows) if track_rows else pd.DataFrame()
    ctx.confidence_summary = pd.DataFrame(confidence_rows) if confidence_rows else pd.DataFrame()
    ctx.auto_assign_summary = pd.concat(auto_rows, ignore_index=True) if auto_rows else pd.DataFrame()
    ctx.false_attractor_summary = pd.concat(false_attr_rows, ignore_index=True) if false_attr_rows else pd.DataFrame()
    ctx.under_recovered_summary = pd.concat(under_rows, ignore_index=True) if under_rows else pd.DataFrame()
    imp_all = pd.concat(importance_rows, ignore_index=True) if importance_rows else pd.DataFrame()
    if not imp_all.empty and "feature" in imp_all.columns:
        ctx.feature_importance_summary = (
            imp_all.groupby("feature", as_index=False)["importance"]
            .agg(mean="mean", std="std")
            .sort_values("mean", ascending=False)
        )
    else:
        ctx.feature_importance_summary = pd.DataFrame()
    ctx.model_comparison_summary = (
        pd.concat(comparison_frames, ignore_index=True) if comparison_frames else pd.DataFrame()
    )

    ladder_df = ctx.ladder_summary
    per_movie_df = ctx.per_movie_summary
    ctx.ladder_aggregated = aggregate_ladder_summary(ladder_df)
    ctx.lomo_train5_summary = aggregate_lomo_train5_summary(ladder_df, per_movie_df)
    if not ctx.ladder_aggregated.empty:
        ctx.ladder_aggregated.to_csv(out / "ladder_aggregated_summary.csv", index=False)
        paths["ladder_aggregated_summary.csv"] = out / "ladder_aggregated_summary.csv"
    if not ctx.lomo_train5_summary.empty:
        ctx.lomo_train5_summary.to_csv(out / "lomo_train5_summary.csv", index=False)
        paths["lomo_train5_summary.csv"] = out / "lomo_train5_summary.csv"

    fa_sort = (
        "n_predicted_top1_assignments"
        if "n_predicted_top1_assignments" in ctx.false_attractor_summary.columns
        else None
    )
    ur_sort = (
        "n_manual_mother_events"
        if "n_manual_mother_events" in ctx.under_recovered_summary.columns
        else None
    )
    ctx.false_attractor_counts = summarize_track_error_counts(
        ctx.false_attractor_summary,
        error_type="false_attractor",
        sort_col=fa_sort,
    )
    ctx.under_recovered_counts = summarize_track_error_counts(
        ctx.under_recovered_summary,
        error_type="under_recovered",
        sort_col=ur_sort,
    )

    try:
        plot_paths = plot_training_size_generalization(
            ladder_aggregated=ctx.ladder_aggregated,
            ladder_raw=ladder_df,
            out_dir=out,
        )
        for key, path in plot_paths.items():
            paths[f"training_size_generalization.{key}"] = path
        write_training_size_interpretation(
            ctx.ladder_aggregated,
            out_path=out / "training_size_generalization.txt",
        )
        paths["training_size_generalization.txt"] = out / "training_size_generalization.txt"
    except ValueError as exc:
        logger.warning("Skipping training-size plot: %s", exc)

    labelled_df = load_candidate_table(ctx.labelled_csv)
    labelled_df = events_with_manual_present(labelled_df)
    _, untrained_feature_cols = resolve_feature_cols(labelled_df, "pairwise_logreg", ctx)
    untrained_diags = evaluate_untrained_feature_baselines(
        labelled_df,
        untrained_feature_cols,
    )
    for model_name, diag in untrained_diags.items():
        diag.margin_calibration.to_csv(out / f"margin_calibration_{model_name}.csv", index=False)
        diag.confidence_calibration.to_csv(
            out / f"confidence_calibration_{model_name}.csv", index=False
        )
        paths[f"margin_calibration_{model_name}.csv"] = out / f"margin_calibration_{model_name}.csv"
        paths[f"confidence_calibration_{model_name}.csv"] = (
            out / f"confidence_calibration_{model_name}.csv"
        )

    margin_compare: dict[str, BundleDiagnostics] = dict(untrained_diags)
    for rec in ctx.bundle_records:
        if rec["training_scheme"] != "pooled":
            continue
        margin_compare[str(rec["model_type"])] = rec["diagnostics"]
    ctx.untrained_margin_summary = summarize_margin_calibration_quantiles(
        margin_compare,
        model_labels={
            "untrained_equal_energy": "untrained equal energy",
            "untrained_bio_energy": "untrained bio energy",
            "pairwise_logreg": "pairwise logreg (pooled)",
            "extra_trees": "extra trees (pooled)",
        },
    )
    if not ctx.untrained_margin_summary.empty:
        ctx.untrained_margin_summary.to_csv(
            out / "untrained_margin_calibration_summary.csv", index=False
        )
        paths["untrained_margin_calibration_summary.csv"] = (
            out / "untrained_margin_calibration_summary.csv"
        )


def _format_model_metric(model: str, feature_set: str, metric: float) -> str:
    return f"{model} ({feature_set}, {metric:.4f})"


def _compute_verdict(ctx: TrainingContext) -> dict[str, str]:
    heldout = [
        r
        for r in ctx.bundle_records
        if r["manifest"].get("validation_type") == "heldout_movies"
    ]
    if not heldout:
        heldout = [r for r in ctx.bundle_records if r["training_scheme"] == "ladder"]

    best_single = max(heldout, key=lambda r: r["diagnostics"].event_metrics.get("top1_accuracy", -1))
    best_single_top1 = float(best_single["diagnostics"].event_metrics.get("top1_accuracy", float("nan")))
    train_movies = ", ".join(best_single["train_movies"])
    val_movies = ", ".join(best_single["validation_movies"])
    best_single_fold = (
        f"{best_single['model_type']} train [{train_movies}], "
        f"validate [{val_movies}], top-1 {best_single_top1:.4f} "
        f"({best_single['bundle_name']})"
    )

    lomo = getattr(ctx, "lomo_train5_summary", pd.DataFrame())
    best_avg_train5 = "n/a"
    best_event_weighted_train5 = "n/a"
    thesis_validation_model = "n/a"
    if not lomo.empty:
        best_avg_row = lomo.loc[lomo["mean_top1"].idxmax()]
        best_avg_train5 = _format_model_metric(
            str(best_avg_row["model"]),
            str(best_avg_row["feature_set"]),
            float(best_avg_row["mean_top1"]),
        )
        best_ew_row = lomo.loc[lomo["event_weighted_top1"].idxmax()]
        best_event_weighted_train5 = _format_model_metric(
            str(best_ew_row["model"]),
            str(best_ew_row["feature_set"]),
            float(best_ew_row["event_weighted_top1"]),
        )
        thesis_validation_model = (
            f"{best_ew_row['model']} ({best_ew_row['feature_set']}), "
            f"train-5 LOMO event-weighted top-1 {float(best_ew_row['event_weighted_top1']):.4f}"
        )

    pooled_et = [
        r for r in ctx.bundle_records
        if r["model_type"] == "extra_trees" and r["training_scheme"] == "pooled"
    ]
    pooled_pw = [
        r for r in ctx.bundle_records
        if r["model_type"] == "pairwise_logreg" and r["training_scheme"] == "pooled"
    ]
    best_pooled = pooled_et[0]["bundle_name"] if pooled_et else "n/a"
    production_inference = pooled_et[0]["bundle_name"] if pooled_et else best_single["bundle_name"]

    fa_counts = getattr(ctx, "false_attractor_counts", {})
    ur_counts = getattr(ctx, "under_recovered_counts", {})
    fa_bits = []
    for model, counts in sorted(fa_counts.get("by_model", {}).items()):
        rows = counts.get("n_false_attractor_rows_across_bundles", 0)
        uniq = counts.get("n_unique_false_attractor_tracks", 0)
        fa_bits.append(f"{model}: {rows}/{uniq}")
    ur_bits = []
    for model, counts in sorted(ur_counts.get("by_model", {}).items()):
        rows = counts.get("n_under_recovered_rows_across_bundles", 0)
        uniq = counts.get("n_unique_under_recovered_tracks", 0)
        ur_bits.append(f"{model}: {rows}/{uniq}")

    return {
        "best_single_heldout_fold": best_single_fold,
        "best_avg_train5": best_avg_train5,
        "best_event_weighted_train5": best_event_weighted_train5,
        "best_pooled_production": best_pooled,
        "thesis_validation_model": thesis_validation_model,
        "production_inference_model": production_inference,
        "false_attractors": "; ".join(fa_bits) if fa_bits else "none",
        "under_recovered": "; ".join(ur_bits) if ur_bits else "none",
        # Legacy keys for any downstream readers
        "best_top1": best_single_fold,
        "production_bundle": production_inference,
        "thesis_baseline": pooled_pw[0]["bundle_name"] if pooled_pw else thesis_validation_model,
    }


def _print_report(ctx: TrainingContext, *, max_detail_rows: int = 10) -> None:
    header = {
        "labelled_csv": str(ctx.labelled_csv),
        "out_root": str(ctx.out_root),
        "movies": ctx.movies,
        "models": ctx.models,
        "pairwise_feature_set": ctx.pairwise_feature_set,
        "extra_trees_feature_set": ctx.extra_trees_feature_set,
        "seed": ctx.seed,
    }
    verdict = _compute_verdict(ctx)
    interpretation = build_interpretation_section(
        ladder_aggregated=getattr(ctx, "ladder_aggregated", pd.DataFrame()),
        lomo_train5=getattr(ctx, "lomo_train5_summary", pd.DataFrame()),
        false_attractor_counts=getattr(ctx, "false_attractor_counts", {}),
        under_recovered_counts=getattr(ctx, "under_recovered_counts", {}),
        model_comparison=getattr(ctx, "model_comparison_summary", pd.DataFrame()),
    )
    report = build_slurm_report(
        header=header,
        ladder_aggregated=getattr(ctx, "ladder_aggregated", pd.DataFrame()),
        lomo_train5=getattr(ctx, "lomo_train5_summary", pd.DataFrame()),
        model_comparison=getattr(ctx, "model_comparison_summary", pd.DataFrame()),
        false_attractor_counts=getattr(ctx, "false_attractor_counts", {}),
        under_recovered_counts=getattr(ctx, "under_recovered_counts", {}),
        feature_importance=getattr(ctx, "feature_importance_summary", pd.DataFrame()),
        untrained_margin_summary=getattr(ctx, "untrained_margin_summary", pd.DataFrame()),
        output_files={k: str(v) for k, v in getattr(ctx, "summary_paths", {}).items() if v},
        verdict=verdict,
        interpretation=interpretation,
        max_detail_rows=max_detail_rows,
    )
    report_path = ctx.out_root / "SLURM_REPORT.md"
    report_path.write_text(report, encoding="utf-8")
    print(report)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labelled-csv", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--approach", default="crop_otsu")
    p.add_argument("--movies", nargs="*", default=None)
    p.add_argument("--models", nargs="+", default=["pairwise_logreg", "extra_trees"])
    p.add_argument("--pairwise-feature-set", default="thesis_final_13")
    p.add_argument("--extra-trees-feature-set", default="thesis_final_13_normalized")
    p.add_argument(
        "--training-scheme",
        choices=["ladder", "pooled", "hard_events", "all"],
        default="all",
    )
    p.add_argument("--min-train-movies", type=int, default=1)
    p.add_argument("--max-train-movies", type=int, default=5)
    p.add_argument("--sequential-only", action="store_true")
    p.add_argument("--hard-events-csv", type=Path, default=None)
    p.add_argument(
        "--hard-event-mode",
        choices=["train_only_hard_events", "upweight_hard_events"],
        default="upweight_hard_events",
    )
    p.add_argument("--hard-event-weight", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max-slurm-detail-rows", type=int, default=10)
    p.add_argument("--permutation-importance", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    df = pd.read_csv(args.labelled_csv)
    movies = sorted(args.movies) if args.movies else sorted(df["movie"].astype(str).unique())

    hard_events = None
    if args.hard_events_csv is not None and args.hard_events_csv.exists():
        hard_events = pd.read_csv(args.hard_events_csv)

    schemes = {args.training_scheme}
    if args.training_scheme == "all":
        schemes = {"ladder", "pooled", "hard_events"}

    ctx = TrainingContext(
        labelled_csv=args.labelled_csv,
        out_root=args.out_root,
        approach=args.approach,
        movies=movies,
        models=list(args.models),
        pairwise_feature_set=args.pairwise_feature_set,
        extra_trees_feature_set=args.extra_trees_feature_set,
        seed=args.seed,
        overwrite=args.overwrite,
        min_train_movies=args.min_train_movies,
        max_train_movies=args.max_train_movies,
        sequential_only=args.sequential_only,
        max_slurm_detail_rows=args.max_slurm_detail_rows,
        hard_events=hard_events,
        hard_event_mode=args.hard_event_mode,
        hard_event_weight=args.hard_event_weight,
        command=" ".join(shlex.quote(x) for x in sys.argv),
    )

    run_training(ctx, schemes=schemes)
    _print_report(ctx, max_detail_rows=args.max_slurm_detail_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
