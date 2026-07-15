"""Evaluate feature sets with EE teacher and pseudo-label ExtraTrees (LOMO)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

from mother_assignment.experiments.label_free_ranking.rankers import build_label_free_ranker
from mother_assignment.models.data import events_with_manual_present
from mother_assignment.models.evaluate import event_top1_accuracy, score_and_rank
from mother_assignment.models.feature_normalization import (
    event_balanced_weights,
    make_feature_preprocessor,
    prepare_xy,
)
from mother_assignment.validation.track_metrics import add_event_margins

from .margins import add_event_margins_label_free, ee_teacher_top1_accuracy, standalone_top1_accuracy


class _PseudoExtraTreesRanker:
    def __init__(self, *, seed: int, feature_allowlist: list[str]):
        self.feature_allowlist = feature_allowlist
        self.preprocessor = None
        self.feature_cols: list[str] = []
        self.classifier = ExtraTreesClassifier(
            n_estimators=1000,
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=int(seed),
            n_jobs=-1,
        )

    def score(self, df: pd.DataFrame) -> np.ndarray:
        x, _ = prepare_xy(df, feature_allowlist=self.feature_allowlist)
        x_norm = self.preprocessor.transform(x)
        return self.classifier.predict_proba(x_norm)[:, 1].astype(float)


def _score_equal_energy(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    ranker = build_label_free_ranker("untrained_equal_energy")
    pred = score_and_rank(df, ranker, feature_cols)
    pred["model"] = "untrained_equal_energy"
    return pred


def _fold_margin_threshold(train_events: pd.DataFrame, quantile: float) -> float:
    margins = train_events["margin_top1_top2"].dropna()
    if margins.empty:
        return float("nan")
    return float(margins.quantile(quantile))


def _pseudo_selection(train_events: pd.DataFrame, *, threshold_value: float) -> tuple[pd.DataFrame, dict]:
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


def _apply_pseudo_labels(train_df: pd.DataFrame, selected_events: pd.DataFrame) -> pd.DataFrame:
    if selected_events.empty:
        return train_df.iloc[0:0].copy()
    keys = {
        (str(r.movie), int(r.event_id)): int(r.top1_candidate_cell_id)
        for r in selected_events.itertuples()
    }
    out = train_df.copy()
    out["is_manual_mother"] = 0
    out["event_has_manual"] = 0
    keep_mask = [(str(m), int(e)) in keys for m, e in zip(out["movie"], out["event_id"])]
    out = out.loc[keep_mask].copy()
    out["event_has_manual"] = 1
    out["is_manual_mother"] = [
        int(cid) == int(keys[(str(m), int(e))])
        for m, e, cid in zip(out["movie"], out["event_id"], out["candidate_cell_id"])
    ]
    return out


def _extra_trees_sample_weights(df: pd.DataFrame, event_weights: dict) -> np.ndarray:
    base = event_balanced_weights(df)
    mult = np.ones(len(df), dtype=float)
    for i, row in df.reset_index(drop=True).iterrows():
        key = (str(row["movie"]), int(row["event_id"]))
        mult[i] = float(event_weights[key]) if key in event_weights else 0.0
    return base * mult


def _score_with_extra_trees(val_df: pd.DataFrame, ranker: _PseudoExtraTreesRanker) -> pd.DataFrame:
    out = val_df.copy()
    out["model_score"] = ranker.score(out)
    out = out.sort_values(["movie", "event_id", "model_score"], ascending=[True, True, False])
    out["pred_rank"] = out.groupby(["movie", "event_id"]).cumcount() + 1
    return out


def ee_margin_metrics(df: pd.DataFrame, features: Sequence[str], quantile: float) -> dict[str, float]:
    ranker = build_label_free_ranker("untrained_equal_energy")
    pred = score_and_rank(df, ranker, list(features))
    labelled = pred[pd.to_numeric(pred["event_has_manual"], errors="coerce").fillna(0).astype(int) == 1]
    ev = add_event_margins(labelled)
    n = len(ev)
    if n == 0:
        return {
            "ee_top1_all": float("nan"),
            "ee_gated_top1": float("nan"),
            "ee_coverage": float("nan"),
        }
    thr = float(ev["margin_top1_top2"].quantile(quantile))
    sel = ev[ev["margin_top1_top2"] >= thr]
    return {
        "ee_top1_all": float(ev["top1_correct"].mean()),
        "ee_gated_top1": float(sel["top1_correct"].mean()) if len(sel) else float("nan"),
        "ee_coverage": float(len(sel) / n),
    }


def lomo_pseudo_et(
    df: pd.DataFrame,
    features: Sequence[str],
    *,
    margin_quantile: float,
    movies: Sequence[str] | None = None,
    seed: int = 7,
) -> dict[str, float]:
    allowlist = [f for f in features if f in df.columns]
    movie_list = sorted(movies) if movies is not None else sorted(df["movie"].astype(str).unique())
    preds: list[pd.DataFrame] = []
    coverages: list[float] = []

    for test_movie in movie_list:
        train_df = df[df["movie"].astype(str) != test_movie]
        test_eval = events_with_manual_present(df[df["movie"].astype(str) == test_movie])
        if test_eval.empty:
            continue
        teacher_train = _score_equal_energy(train_df, allowlist)
        train_events = add_event_margins_label_free(teacher_train)
        thr = _fold_margin_threshold(train_events, margin_quantile)
        selected, soft_weights = _pseudo_selection(train_events, threshold_value=thr)
        coverages.append(float(len(selected) / len(train_events)) if len(train_events) else float("nan"))
        if selected.empty:
            continue
        pseudo_train = _apply_pseudo_labels(train_df, selected)
        ranker = _PseudoExtraTreesRanker(seed=seed, feature_allowlist=allowlist)
        preprocessor, used = make_feature_preprocessor(pseudo_train, feature_allowlist=allowlist)
        x_train, y_train = prepare_xy(pseudo_train, feature_allowlist=allowlist)
        preprocessor.fit(x_train)
        ranker.preprocessor, ranker.feature_cols = preprocessor, used
        ranker.classifier.fit(
            preprocessor.transform(x_train),
            y_train,
            sample_weight=_extra_trees_sample_weights(pseudo_train, {k: 1.0 for k in soft_weights}),
        )
        preds.append(_score_with_extra_trees(test_eval, ranker))

    return {
        "pseudo_et_lomo_top1": event_top1_accuracy(pd.concat(preds, ignore_index=True)) if preds else float("nan"),
        "pseudo_train_coverage_mean": float(np.mean(coverages)) if coverages else float("nan"),
    }


def evaluate_feature_set(
    name: str,
    features: Sequence[str],
    *,
    labelled_df: pd.DataFrame,
    pseudo_df: pd.DataFrame,
    reference_set: Sequence[str] | None = None,
) -> dict[str, object]:
    from .selection import jaccard

    feats = [f for f in features if f in labelled_df.columns]
    ee_all = ee_margin_metrics(labelled_df, feats, quantile=1.0)
    ee_q50 = ee_margin_metrics(labelled_df, feats, quantile=0.50)
    lomo_q50 = lomo_pseudo_et(pseudo_df, feats, margin_quantile=0.50)
    lomo_q75 = lomo_pseudo_et(pseudo_df, feats, margin_quantile=0.75)
    standalone = [standalone_top1_accuracy(labelled_df, f)[0] for f in feats]
    ref = reference_set or []
    return {
        "name": name,
        "n_features": len(feats),
        "features": "|".join(feats),
        "jaccard_vs_ee6": jaccard(feats, ref) if ref else float("nan"),
        "ee_top1_all": ee_all["ee_top1_all"],
        "ee_gated_top1_q50": ee_q50["ee_gated_top1"],
        "ee_coverage_q50": ee_q50["ee_coverage"],
        "pseudo_et_lomo_top1_q50": lomo_q50["pseudo_et_lomo_top1"],
        "pseudo_train_coverage_q50": lomo_q50["pseudo_train_coverage_mean"],
        "pseudo_et_lomo_top1_q75": lomo_q75["pseudo_et_lomo_top1"],
        "pseudo_train_coverage_q75": lomo_q75["pseudo_train_coverage_mean"],
        "ee_median_margin_label_free": float("nan"),  # filled by caller if needed
        "standalone_top1_mean": float(np.mean(standalone)) if standalone else float("nan"),
        "standalone_top1_min": float(np.min(standalone)) if standalone else float("nan"),
    }


def evaluate_on_movies(
    name: str,
    features: Sequence[str],
    *,
    labelled_df: pd.DataFrame,
    pseudo_df: pd.DataFrame,
    eval_movies: Sequence[str],
    include_pseudo_et: bool = True,
) -> dict[str, object]:
    labelled_sub = labelled_df[labelled_df["movie"].astype(str).isin(eval_movies)].copy()
    pseudo_sub = pseudo_df[pseudo_df["movie"].astype(str).isin(eval_movies)].copy()
    feats = [f for f in features if f in labelled_sub.columns]
    ee_all = ee_margin_metrics(labelled_sub, feats, quantile=1.0)
    ee_q50 = ee_margin_metrics(labelled_sub, feats, quantile=0.50)
    row: dict[str, object] = {
        "name": name,
        "n_features": len(feats),
        "features": "|".join(feats),
        "ee_top1_all": ee_all["ee_top1_all"],
        "ee_gated_top1_q50": ee_q50["ee_gated_top1"],
        "ee_coverage_q50": ee_q50["ee_coverage"],
        "pseudo_et_lomo_top1_q50": float("nan"),
        "pseudo_train_coverage_q50": float("nan"),
        "pseudo_et_lomo_top1_q75": float("nan"),
        "pseudo_train_coverage_q75": float("nan"),
        "eval_movies": ",".join(sorted(eval_movies)),
        "n_eval_movies": len(eval_movies),
    }
    if include_pseudo_et:
        lomo_q50 = lomo_pseudo_et(pseudo_sub, feats, margin_quantile=0.50, movies=eval_movies)
        lomo_q75 = lomo_pseudo_et(pseudo_sub, feats, margin_quantile=0.75, movies=eval_movies)
        row["pseudo_et_lomo_top1_q50"] = lomo_q50["pseudo_et_lomo_top1"]
        row["pseudo_train_coverage_q50"] = lomo_q50["pseudo_train_coverage_mean"]
        row["pseudo_et_lomo_top1_q75"] = lomo_q75["pseudo_et_lomo_top1"]
        row["pseudo_train_coverage_q75"] = lomo_q75["pseudo_train_coverage_mean"]
    return row
