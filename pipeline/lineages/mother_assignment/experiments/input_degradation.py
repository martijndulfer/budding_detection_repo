"""Stress-test model robustness by degrading feature inputs in LOMO evaluation."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from mother_assignment.models.data import (
    apply_candidate_filter,
    validate_candidate_table,
)
from mother_assignment.models.feature_sets import FEATURE_SETS, DEFAULT_PIPELINE_FEATURE_SET
from mother_assignment.models.rankers import RankerConfig, build_ranker


# -----------------------------------------------------------------------------
# Ranker compatibility helpers
# -----------------------------------------------------------------------------

def make_experiment_ranker(model_name: str, random_state: int = 7):
    """Create the same ranker types used by mother_assignment.models.train.

    This wrapper is intentionally defensive because ranker factory/config APIs may
    differ slightly between local versions.
    """
    attempts = [
        lambda: build_ranker(RankerConfig(model=model_name, random_state=random_state)),
        lambda: build_ranker(RankerConfig(model_name=model_name, random_state=random_state)),
        lambda: build_ranker(RankerConfig(model=model_name, seed=random_state)),
        lambda: build_ranker(RankerConfig(model_name=model_name, seed=random_state)),
        lambda: build_ranker(model_name, random_state=random_state),
        lambda: build_ranker(model_name),
    ]

    last_exc: Exception | None = None
    for fn in attempts:
        try:
            return fn()
        except TypeError as exc:
            last_exc = exc

    raise RuntimeError(
        f"Could not construct ranker for model={model_name!r}. "
        f"Last error: {last_exc}"
    )


def prepare_model_input(df: pd.DataFrame, feature_cols: Sequence[str]) -> pd.DataFrame:
    """Return finite numeric model matrix."""
    return df[list(feature_cols)].apply(pd.to_numeric, errors="coerce").fillna(0.0)


def fit_experiment_ranker(
    ranker,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> None:
    """Fit ranker while tolerating different local ranker APIs.

    Your project rankers generally expect:
        fit(df, feature_cols)

    sklearn-like estimators expect:
        fit(X, y)

    We try the project API first because otherwise y_train can be mistaken for
    feature_cols by CandidateLogisticClassifier.
    """
    y_train = y_train.astype(int)
    groups = train_df[["movie", "event_id"]].astype(str).agg("::".join, axis=1)

    attempts = [
        # Project ranker API.
        lambda: ranker.fit(train_df, list(feature_cols)),
        lambda: ranker.fit(train_df, feature_cols=list(feature_cols)),
        lambda: ranker.fit(train_df, list(feature_cols), label_col="is_manual_mother"),
        lambda: ranker.fit(train_df, feature_cols=list(feature_cols), label_col="is_manual_mother"),

        # Event-aware sklearn-like API.
        lambda: ranker.fit(X_train, y_train, groups=groups),
        lambda: ranker.fit(X_train, y_train, event_ids=groups),

        # Plain sklearn-like API.
        lambda: ranker.fit(X_train, y_train),
    ]

    errors = []
    for fn in attempts:
        try:
            fn()
            return
        except TypeError as exc:
            errors.append(f"TypeError: {exc}")
        except KeyError as exc:
            errors.append(f"KeyError: {exc}")

    raise RuntimeError(
        f"Could not fit ranker {type(ranker).__name__}. Tried project and sklearn APIs. "
        f"Last errors: {errors[-3:]}"
    )


def score_experiment_ranker(
    ranker,
    X_test: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> np.ndarray:
    """Return one scalar score per candidate row.

    Supports the local mother_assignment ranker API and sklearn-like APIs.
    Your local rankers appear to use score(df, feature_cols).
    """
    scoring_attempts = []

    # Project ranker APIs first.
    if hasattr(ranker, "score"):
        scoring_attempts.extend([
            lambda: ranker.score(test_df, list(feature_cols)),
            lambda: ranker.score(test_df, feature_cols=list(feature_cols)),
            lambda: ranker.score(X_test, list(feature_cols)),
            lambda: ranker.score(X_test),
        ])

    if hasattr(ranker, "predict_score"):
        scoring_attempts.extend([
            lambda: ranker.predict_score(test_df, list(feature_cols)),
            lambda: ranker.predict_score(test_df, feature_cols=list(feature_cols)),
            lambda: ranker.predict_score(X_test),
        ])

    if hasattr(ranker, "score_candidates"):
        scoring_attempts.extend([
            lambda: ranker.score_candidates(test_df, list(feature_cols)),
            lambda: ranker.score_candidates(test_df, feature_cols=list(feature_cols)),
            lambda: ranker.score_candidates(X_test),
        ])

    if hasattr(ranker, "predict_scores"):
        scoring_attempts.extend([
            lambda: ranker.predict_scores(test_df, list(feature_cols)),
            lambda: ranker.predict_scores(test_df, feature_cols=list(feature_cols)),
            lambda: ranker.predict_scores(X_test),
        ])

    # Underlying sklearn pipeline/model attributes, if exposed.
    for attr in ["model", "clf", "estimator", "pipeline"]:
        obj = getattr(ranker, attr, None)
        if obj is None:
            continue

        if hasattr(obj, "decision_function"):
            scoring_attempts.append(lambda obj=obj: obj.decision_function(X_test))

        if hasattr(obj, "predict_proba"):
            scoring_attempts.append(lambda obj=obj: obj.predict_proba(X_test)[:, 1])

    # sklearn-like APIs directly on ranker.
    if hasattr(ranker, "decision_function"):
        scoring_attempts.append(lambda: ranker.decision_function(X_test))

    if hasattr(ranker, "predict_proba"):
        scoring_attempts.append(lambda: ranker.predict_proba(X_test)[:, 1])

    last_errors = []
    for fn in scoring_attempts:
        try:
            scores = fn()
            arr = np.asarray(scores, dtype=float)

            if arr.ndim == 2 and arr.shape[1] == 2:
                arr = arr[:, 1]

            arr = arr.reshape(-1)

            if arr.shape[0] == len(test_df):
                return arr

            last_errors.append(f"wrong length {arr.shape[0]} != {len(test_df)}")
        except Exception as exc:
            last_errors.append(f"{type(exc).__name__}: {exc}")

    available = [x for x in dir(ranker) if not x.startswith("_")]
    raise AttributeError(
        f"Ranker {type(ranker).__name__} has no supported row-wise scoring method. "
        f"Available public methods/attributes: {available}. "
        f"Last errors: {last_errors[-8:]}"
    )


# -----------------------------------------------------------------------------
# Degradation definitions
# -----------------------------------------------------------------------------

DEGRADATION_PRESETS: Dict[str, Dict[str, object]] = {
    "none": {"kind": "none"},

    # Random missing feature values. Values are set to NaN, then filled with 0
    # before model input. This simulates partial feature extraction failure.
    "feature_dropout_10": {"kind": "feature_dropout", "p": 0.10},
    "feature_dropout_25": {"kind": "feature_dropout", "p": 0.25},
    "feature_dropout_40": {"kind": "feature_dropout", "p": 0.40},

    # Gaussian noise proportional to each feature's training-set std.
    "feature_noise_05": {"kind": "feature_noise", "sigma_frac": 0.05},
    "feature_noise_10": {"kind": "feature_noise", "sigma_frac": 0.10},
    "feature_noise_25": {"kind": "feature_noise", "sigma_frac": 0.25},

    # Whole-family feature failures.
    "drop_motion": {
        "kind": "drop_family",
        "family_prefixes": [
            "motion_",
            "relative_outward_motion",
            "relative_inward_motion",
            "relative_tangential_motion",
            "bud_motion_",
            "candidate_motion_",
            "relative_motion_",
        ],
    },
    "drop_image_neck": {
        "kind": "drop_family",
        "family_prefixes": [
            "neck_",
            "early_neck_",
            "post_birth_neck_",
            "line_of_sight_",
        ],
    },
    "drop_deformation": {
        "kind": "drop_family",
        "family_prefixes": [
            "deform_",
            "shape_",
            "candidate_deformation",
        ],
    },
}


def feature_family_columns(feature_cols: Sequence[str], prefixes: Sequence[str]) -> List[str]:
    """Return features whose names start with any provided family prefix."""
    return [
        c for c in feature_cols
        if any(c.startswith(prefix) for prefix in prefixes)
    ]


def degrade_features(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    degradation: str,
    *,
    rng: np.random.Generator,
    reference_stats: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return a degraded copy of the candidate table.

    Candidate rows and labels are not changed. Only feature values are degraded.
    """
    if degradation not in DEGRADATION_PRESETS:
        raise KeyError(
            f"Unknown degradation {degradation!r}. "
            f"Available: {sorted(DEGRADATION_PRESETS)}"
        )

    spec = DEGRADATION_PRESETS[degradation]
    kind = str(spec["kind"])
    out = df.copy()

    if kind == "none":
        return out

    cols = [c for c in feature_cols if c in out.columns]
    if not cols:
        return out

    if kind == "feature_dropout":
        p = float(spec["p"])
        mask = rng.random((len(out), len(cols))) < p
        arr = out[cols].to_numpy(dtype=float, copy=True)
        arr[mask] = np.nan
        out.loc[:, cols] = arr
        return out

    if kind == "feature_noise":
        sigma_frac = float(spec["sigma_frac"])

        if reference_stats is not None:
            std = reference_stats.reindex(cols)["std"].fillna(0.0).to_numpy(dtype=float)
        else:
            std = out[cols].std(axis=0, ddof=0).fillna(0.0).to_numpy(dtype=float)

        noise = rng.normal(
            loc=0.0,
            scale=np.maximum(std, 1e-9) * sigma_frac,
            size=(len(out), len(cols)),
        )

        arr = out[cols].to_numpy(dtype=float, copy=True)
        arr = arr + noise

        # Most engineered features are bounded. Keep explicitly unbounded or
        # signed shape/deformation quantities unclipped.
        bounded_cols = [
            c for c in cols
            if not c.endswith("_cost_mean")
            and not c.endswith("_reference_cost_mean")
            and not c.endswith("_axis_ratio_birth")
            and "axis_ratio_pre_to_early_delta" not in c
            and "deform_local" not in c
            and "shape_circularity_drop" not in c
        ]
        bounded_idx = [cols.index(c) for c in bounded_cols]
        if bounded_idx:
            arr[:, bounded_idx] = np.clip(arr[:, bounded_idx], 0.0, 1.0)

        out.loc[:, cols] = arr
        return out

    if kind == "drop_family":
        prefixes = list(spec["family_prefixes"])
        drop_cols = feature_family_columns(cols, prefixes)
        if drop_cols:
            out.loc[:, drop_cols] = np.nan
        return out

    raise ValueError(f"Unhandled degradation kind: {kind}")


# -----------------------------------------------------------------------------
# Evaluation helpers
# -----------------------------------------------------------------------------

def split_lomo(df: pd.DataFrame) -> Iterable[Tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Yield ``(test_movie, train_df, test_df)`` for leave-one-movie-out folds."""
    movies = sorted(df["movie"].dropna().unique())
    for test_movie in movies:
        train = df[df["movie"] != test_movie].copy()
        test = df[df["movie"] == test_movie].copy()
        yield str(test_movie), train, test


def add_event_ranks(df: pd.DataFrame, score_col: str = "model_score") -> pd.DataFrame:
    """Add 1-based descending rank within each movie/event candidate set."""
    out = df.copy()
    out["_rank_sort_score"] = pd.to_numeric(out[score_col], errors="coerce").fillna(-np.inf)

    out = out.sort_values(
        ["movie", "event_id", "_rank_sort_score", "candidate_cell_id"],
        ascending=[True, True, False, True],
    ).copy()

    out["pred_rank"] = out.groupby(["movie", "event_id"]).cumcount() + 1
    out = out.drop(columns=["_rank_sort_score"])
    return out


def event_topk_accuracy(pred: pd.DataFrame, k: int, label_col: str = "is_manual_mother") -> float:
    """Compute labelled-event top-k accuracy from ranked predictions."""
    labelled = pred[pred["event_has_manual"].astype(int) == 1].copy()
    if labelled.empty:
        return float("nan")

    hit = (
        labelled[labelled["pred_rank"] <= k]
        .groupby(["movie", "event_id"])[label_col]
        .max()
    )
    if hit.empty:
        return float("nan")
    return float(hit.mean())


def summarize_predictions(
    pred: pd.DataFrame,
    *,
    model: str,
    feature_set: str,
    candidate_filter: str,
    degradation: str,
    test_movie: str,
) -> Dict[str, object]:
    """Summarize one fold/run with key ranking metrics and candidate counts."""
    labelled = pred[pred["event_has_manual"].astype(int) == 1].copy()
    n_events = labelled.groupby(["movie", "event_id"]).ngroups

    return {
        "model": model,
        "feature_set": feature_set,
        "candidate_filter": candidate_filter,
        "degradation": degradation,
        "test_movie": test_movie,
        "n_events": int(n_events),
        "mean_candidates_per_event": float(
            labelled.groupby(["movie", "event_id"]).size().mean()
        ) if n_events else np.nan,
        "top1_accuracy": event_topk_accuracy(pred, 1),
        "top2_accuracy": event_topk_accuracy(pred, 2),
        "top3_accuracy": event_topk_accuracy(pred, 3),
    }


# -----------------------------------------------------------------------------
# Main LOMO degradation experiment
# -----------------------------------------------------------------------------

def train_and_score_lomo(
    df: pd.DataFrame,
    *,
    model_name: str,
    feature_set_name: str,
    candidate_filter: str,
    degradation: str,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run degraded-input LOMO training/evaluation and return predictions + summary."""
    if feature_set_name not in FEATURE_SETS:
        raise KeyError(
            f"Unknown feature set {feature_set_name!r}. "
            f"Available: {sorted(FEATURE_SETS)}"
        )

    feature_cols = [c for c in FEATURE_SETS[feature_set_name] if c in df.columns]
    if not feature_cols:
        raise ValueError(f"No feature columns available for feature set {feature_set_name!r}")

    filtered = apply_candidate_filter(df, candidate_filter)
    validate_candidate_table(filtered, feature_cols)

    all_pred = []
    summaries = []

    for fold_i, (test_movie, train_raw, test_raw) in enumerate(split_lomo(filtered)):
        rng = np.random.default_rng(seed + fold_i)

        # Compute training stats before degradation; used for realistic noise scale.
        train_stats = train_raw[feature_cols].agg(["mean", "std"]).T

        train = degrade_features(
            train_raw,
            feature_cols,
            degradation,
            rng=rng,
            reference_stats=train_stats,
        )
        test = degrade_features(
            test_raw,
            feature_cols,
            degradation,
            rng=rng,
            reference_stats=train_stats,
        )

        ranker = make_experiment_ranker(model_name, random_state=seed)

        X_train = prepare_model_input(train, feature_cols)
        y_train = train["is_manual_mother"].astype(int)

        fit_experiment_ranker(
            ranker,
            X_train,
            y_train,
            train,
            feature_cols,
        )

        scored = test.copy()
        X_test = prepare_model_input(test, feature_cols)
        scored["model_score"] = score_experiment_ranker(
            ranker,
            X_test,
            test,
            feature_cols,
        )

        scored = add_event_ranks(scored, score_col="model_score")
        scored["model"] = model_name
        scored["feature_set"] = feature_set_name
        scored["candidate_filter"] = candidate_filter
        scored["degradation"] = degradation
        scored["test_movie"] = test_movie

        all_pred.append(scored)
        summaries.append(
            summarize_predictions(
                scored,
                model=model_name,
                feature_set=feature_set_name,
                candidate_filter=candidate_filter,
                degradation=degradation,
                test_movie=test_movie,
            )
        )

    pred = pd.concat(all_pred, ignore_index=True)
    summary = pd.DataFrame(summaries)

    overall = summarize_predictions(
        pred,
        model=model_name,
        feature_set=feature_set_name,
        candidate_filter=candidate_filter,
        degradation=degradation,
        test_movie="ALL",
    )
    summary = pd.concat([summary, pd.DataFrame([overall])], ignore_index=True)

    return pred, summary


def run(args: argparse.Namespace) -> None:
    """Execute configured degradation experiments across models and write outputs."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.candidates)

    all_predictions = []
    all_summaries = []

    for model in args.models:
        for degradation in args.degradations:
            run_name = f"{model}__{args.feature_set}__{args.candidate_filter}__{degradation}"
            run_out = out / run_name
            run_out.mkdir(parents=True, exist_ok=True)

            print(f"\n=== {run_name} ===")
            pred, summary = train_and_score_lomo(
                df,
                model_name=model,
                feature_set_name=args.feature_set,
                candidate_filter=args.candidate_filter,
                degradation=degradation,
                seed=args.seed,
            )

            pred_path = run_out / "lomo_predictions.csv"
            summary_path = run_out / "lomo_summary.csv"
            pred.to_csv(pred_path, index=False)
            summary.to_csv(summary_path, index=False)

            print(summary[summary["test_movie"] == "ALL"].to_string(index=False))
            print(f"Wrote: {pred_path}")
            print(f"Wrote: {summary_path}")

            all_predictions.append(pred)
            all_summaries.append(summary)

    combined_pred = pd.concat(all_predictions, ignore_index=True)
    combined_summary = pd.concat(all_summaries, ignore_index=True)

    combined_pred.to_csv(out / "input_degradation_predictions.csv", index=False)
    combined_summary.to_csv(out / "input_degradation_summary.csv", index=False)

    metadata = {
        "candidates": str(args.candidates),
        "models": list(args.models),
        "feature_set": args.feature_set,
        "candidate_filter": args.candidate_filter,
        "degradations": list(args.degradations),
        "seed": args.seed,
    }
    with (out / "input_degradation_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nWrote combined outputs under: {out}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the input-degradation experiment runner."""
    parser = argparse.ArgumentParser(
        description="Evaluate mother-assignment model robustness to degraded feature inputs."
    )
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["logreg_classifier", "pairwise_logreg", "linear_svm"],
    )
    parser.add_argument("--feature-set", default=DEFAULT_PIPELINE_FEATURE_SET)
    parser.add_argument("--candidate-filter", default="none")
    parser.add_argument(
        "--degradations",
        nargs="+",
        default=[
            "none",
            "feature_dropout_10",
            "feature_dropout_25",
            "feature_dropout_40",
            "feature_noise_05",
            "feature_noise_10",
            "feature_noise_25",
            "drop_motion",
            "drop_image_neck",
            "drop_deformation",
        ],
        choices=sorted(DEGRADATION_PRESETS),
    )
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for input-degradation experiments."""
    run(parse_args())


if __name__ == "__main__":
    main()
