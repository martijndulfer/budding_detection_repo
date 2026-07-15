"""
Step 8: Validate existing Step 6 mother-assignment outputs.

This step never adapts or retrains any model. It only reads already-produced
pipeline outputs and compares them with manual labels when available.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from tifffile import imread

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .lineages.mother_assignment.features.label_candidates_from_centroid_anchors import (
    CENTROID_ANCHOR_LABEL_DEFAULTS,
    build_event_labels_from_centroid_anchors,
)
from .propagated_roi_anchors import anchor_annotation_status_map
from .mother_centroid_validation import (
    is_mother_centroid_annotations_path,
    is_spatial_mother_anchor_path,
)
from .lineages.mother_assignment.models.data import (
    MOTHER_RANKER_EXCLUDED_ANNOTATION_STATUSES,
    candidate_recall_from_centroid_match_details,
)
from .lineages.mother_assignment.validation.track_metrics import compute_step8_track_metrics
from .lineages.mother_assignment.validation.margin_calibration import write_margin_calibration_artifacts

logger = logging.getLogger(__name__)

_RANKER_ACCURACY_EXCLUDED_STATUSES = MOTHER_RANKER_EXCLUDED_ANNOTATION_STATUSES


def _first_existing(df: pd.DataFrame, names: list[str]) -> str | None:
    """Return the first column in ``names`` that exists in ``df``."""
    for name in names:
        if name in df.columns:
            return name
    return None


_MERGE_KEY_COLUMNS = frozenset({"movie", "event_id"})

# Columns that may appear in multiple Step-6 tables; coalesce after safe merge.
_COALESCE_INT_COLUMNS: dict[str, tuple[str, ...]] = {
    "n_mother_candidates": (
        "n_mother_candidates",  # recomputed from candidate feature table (preferred)
        "n_mother_candidates_from_predictions",
        "n_mother_candidates_from_features",
    ),
}

_COALESCE_FLOAT_COLUMNS: dict[str, tuple[str, ...]] = {
    "t_birth": (
        "t_birth",
        "t_birth_from_predictions",
        "t_birth_from_features",
    ),
}


def _rename_merge_collisions(
    df: pd.DataFrame,
    *,
    other_columns: set[str],
    suffix: str,
    merge_keys: frozenset[str] = _MERGE_KEY_COLUMNS,
) -> pd.DataFrame:
    """Rename non-key columns in ``df`` that would collide with ``other_columns``."""
    overlap = (set(df.columns) & other_columns) - merge_keys
    if not overlap:
        return df
    rename_map = {col: f"{col}{suffix}" for col in sorted(overlap)}
    return df.rename(columns=rename_map)


def _coalesce_numeric_series(
    df: pd.DataFrame,
    *,
    target: str,
    sources: tuple[str, ...],
    default: float | int = 0,
    as_int: bool = False,
) -> pd.Series:
    """Return the first non-null numeric value across ``sources``, else ``default``."""
    series: pd.Series | None = None
    for source in sources:
        if source not in df.columns:
            continue
        candidate = pd.to_numeric(df[source], errors="coerce")
        if series is None:
            series = candidate
        else:
            series = series.combine_first(candidate)
    if series is None:
        series = pd.Series(default, index=df.index, dtype="float64")
    else:
        series = series.fillna(default)
    if as_int:
        return series.astype(int)
    return series.astype(float)


def _finalize_coalesced_columns(eval_df: pd.DataFrame) -> pd.DataFrame:
    """Materialize canonical columns after collision-safe merges."""
    out = eval_df.copy()
    for target, sources in _COALESCE_INT_COLUMNS.items():
        out[target] = _coalesce_numeric_series(
            out,
            target=target,
            sources=sources,
            default=0,
            as_int=True,
        )
    for target, sources in _COALESCE_FLOAT_COLUMNS.items():
        out[target] = _coalesce_numeric_series(
            out,
            target=target,
            sources=sources,
            default=np.nan,
            as_int=False,
        )
    return out


def _log_candidate_count_mismatches(eval_df: pd.DataFrame) -> None:
    """Warn when prediction-side and feature-side candidate counts disagree."""
    if (
        "n_mother_candidates_from_predictions" not in eval_df.columns
        or "n_mother_candidates" not in eval_df.columns
    ):
        return
    pred = pd.to_numeric(eval_df["n_mother_candidates_from_predictions"], errors="coerce")
    feat = pd.to_numeric(eval_df["n_mother_candidates"], errors="coerce")
    mismatch = pred.notna() & feat.notna() & (pred.astype(int) != feat.astype(int))
    n_mismatch = int(mismatch.sum())
    if n_mismatch:
        logger.warning(
            "Step 8: n_mother_candidates mismatch in %d/%d events "
            "(feature-table count kept; see n_mother_candidates_from_predictions)",
            n_mismatch,
            len(eval_df),
        )


def _merge_predictions_with_event_stats(
    pred: pd.DataFrame,
    event_stats: pd.DataFrame,
) -> pd.DataFrame:
    """Join predictions with per-event candidate stats without column-name collisions."""
    pred_safe = _rename_merge_collisions(
        pred,
        other_columns=set(event_stats.columns),
        suffix="_from_predictions",
    )
    stats_safe = _rename_merge_collisions(
        event_stats,
        other_columns=set(pred_safe.columns),
        suffix="_from_features",
    )
    merged = pred_safe.merge(stats_safe, on=["movie", "event_id"], how="left")
    merged = _finalize_coalesced_columns(merged)
    _log_candidate_count_mismatches(merged)
    return merged


def _safe_accuracy(df: pd.DataFrame) -> float:
    """Mean of ``is_correct`` with NaN-safe fallback when unavailable."""
    if df.empty or "is_correct" not in df.columns:
        return float("nan")
    v = pd.to_numeric(df["is_correct"], errors="coerce")
    return float(v.mean()) if v.notna().any() else float("nan")


def _mother_assignment_precision(eval_df: pd.DataFrame) -> tuple[float, int, int]:
    """Precision of pipeline mother assignments against manual ground truth.

    Numerator: events where the pipeline assigned a mother and that assignment is
    correct (``is_correct == 1``). Denominator: all events where the pipeline
    assigned a mother. Pipeline assignments without a manual label count toward the
    denominator but not the numerator.
    """
    if eval_df.empty or "predicted_mother_cell_id" not in eval_df.columns:
        return float("nan"), 0, 0
    predicted = pd.to_numeric(eval_df["predicted_mother_cell_id"], errors="coerce")
    assigned = predicted.notna()
    n_assigned = int(assigned.sum())
    if n_assigned == 0:
        return float("nan"), 0, 0
    correct = pd.to_numeric(eval_df.loc[assigned, "is_correct"], errors="coerce")
    n_correct = int(correct.eq(1).sum())
    return float(n_correct / n_assigned), n_correct, n_assigned


def _ranker_evaluable_mask(eval_df: pd.DataFrame) -> pd.Series:
    """
    Return rows that should contribute to mother-ranker accuracy denominators.

    When ``annotation_status`` is available, exclude non-budding/ambiguous
    review states from the denominator.
    """
    has_mother = eval_df["manual_mother_cell_id"].notna()
    if "annotation_status" not in eval_df.columns:
        return has_mother
    st = eval_df["annotation_status"]
    excluded = st.notna() & st.astype(str).isin(_RANKER_ACCURACY_EXCLUDED_STATUSES)
    return has_mother & ~excluded


def _candidate_recall_ratio(numerator: int, denominator: int) -> float:
    return float(numerator) / float(denominator) if denominator else float("nan")


def _build_candidate_recall_metrics(
    *,
    n_ranker_evaluable: int,
    n_ranker_evaluable_in_shortlist: int,
    n_labeled: int,
    n_comparable: int,
    n_impossible: int,
    anchor_recall: dict[str, float],
) -> dict[str, Any]:
    """Structured candidate-recall metrics for Step-8 JSON and logs."""
    metrics: dict[str, Any] = {
        "ranker_evaluable_shortlist": {
            "description": (
                "Among ranker-evaluable annotated events with a manual mother cell id, "
                "the fraction where that cell appears in the Step-6 candidate shortlist "
                "(geometric check against candidate_cell_id rows)."
            ),
            "numerator": int(n_ranker_evaluable_in_shortlist),
            "denominator": int(n_ranker_evaluable),
            "recall": _candidate_recall_ratio(n_ranker_evaluable_in_shortlist, n_ranker_evaluable),
        },
        "all_labeled_shortlist": {
            "description": (
                "Among all annotated events with a manual mother cell id (including "
                "out-of-scope review states), the fraction where the manual mother "
                "appears in the candidate shortlist."
            ),
            "numerator": int(n_comparable),
            "denominator": int(n_labeled),
            "recall": _candidate_recall_ratio(n_comparable, n_labeled),
        },
    }
    if anchor_recall:
        evaluable = int(anchor_recall.get("n_anchor_bud_matched_evaluable", 0))
        n_shortlist = anchor_recall.get("n_anchor_mother_in_shortlist")
        n_shortlist_int = int(n_shortlist) if n_shortlist is not None and np.isfinite(n_shortlist) else None
        n_accepted = int(anchor_recall.get("n_anchor_mother_labels_accepted", 0))
        n_missing = int(anchor_recall.get("n_anchor_mother_missing_from_candidates", 0))
        metrics["anchor_bud_matched_shortlist"] = {
            "description": (
                "Among in-scope annotated anchors whose bud matched a pipeline event, "
                "the fraction where the ROI-derived mother cell is present in the "
                "initial candidate shortlist."
            ),
            "numerator": n_shortlist_int,
            "denominator": evaluable,
            "recall": float(anchor_recall.get("candidate_recall_anchor_shortlist", np.nan)),
        }
        metrics["anchor_bud_matched_label_assigned"] = {
            "description": (
                "Among in-scope annotated anchors whose bud matched a pipeline event, "
                "the fraction where a mother label was successfully assigned from the "
                "shortlist (accepted / (accepted + mother_missing_from_candidates))."
            ),
            "numerator": n_accepted,
            "denominator": evaluable,
            "recall": float(anchor_recall.get("candidate_recall_anchor_matched", np.nan)),
            "n_mother_missing_from_candidates": n_missing,
            "n_unmatched_anchors": int(anchor_recall.get("n_anchor_unmatched_buds", 0)),
        }
    metrics["n_impossible_events_manual_missing_from_candidates"] = int(n_impossible)
    return metrics


def _log_step8_candidate_recall(metrics: dict[str, Any]) -> None:
    """Emit a human-readable candidate-recall block to the Step-8 log."""
    re = metrics.get("ranker_evaluable_shortlist") or {}
    logger.info(
        "Step 8 candidate recall [ranker_evaluable_shortlist]: %.3f (%s/%s) — %s",
        re.get("recall", float("nan")),
        re.get("numerator", "?"),
        re.get("denominator", "?"),
        re.get("description", ""),
    )
    all_labeled = metrics.get("all_labeled_shortlist") or {}
    logger.info(
        "Step 8 candidate recall [all_labeled_shortlist]: %.3f (%s/%s)",
        all_labeled.get("recall", float("nan")),
        all_labeled.get("numerator", "?"),
        all_labeled.get("denominator", "?"),
    )
    anchor_short = metrics.get("anchor_bud_matched_shortlist")
    if anchor_short:
        logger.info(
            "Step 8 candidate recall [anchor_bud_matched_shortlist]: %.3f (%s/%s) — %s",
            anchor_short.get("recall", float("nan")),
            anchor_short.get("numerator", "?"),
            anchor_short.get("denominator", "?"),
            anchor_short.get("description", ""),
        )
    anchor_assigned = metrics.get("anchor_bud_matched_label_assigned")
    if anchor_assigned:
        logger.info(
            "Step 8 candidate recall [anchor_bud_matched_label_assigned]: %.3f (%s/%s) — %s",
            anchor_assigned.get("recall", float("nan")),
            anchor_assigned.get("numerator", "?"),
            anchor_assigned.get("denominator", "?"),
            anchor_assigned.get("description", ""),
        )


def _status_accuracy_breakdown(eval_df: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Per annotation_status counts and accuracy (only rows with defined is_correct)."""
    if eval_df.empty or "annotation_status" not in eval_df.columns:
        return {}
    work = eval_df
    if "manual_annotation_present" in work.columns:
        work = work.loc[work["manual_annotation_present"]].copy()
        if work.empty:
            return {}
    rows: dict[str, dict[str, float | int]] = {}
    for status, g in work.groupby(work["annotation_status"].astype(str), dropna=False):
        label = "<na>" if status is None or (isinstance(status, float) and pd.isna(status)) else str(status)
        ic = pd.to_numeric(g["is_correct"], errors="coerce") if "is_correct" in g.columns else pd.Series(dtype=float)
        defined = ic.notna()
        n_scored = int(defined.sum())
        rows[label] = {
            "n_events": int(len(g)),
            "n_with_manual_mother_id": int(g["manual_mother_cell_id"].notna().sum()),
            "n_comparable": int(g["manual_in_candidate_set"].fillna(False).astype(bool).sum())
            if "manual_in_candidate_set" in g.columns
            else 0,
            "n_scored_for_accuracy": n_scored,
            "accuracy": float(ic[defined].mean()) if n_scored else float("nan"),
        }
    return rows


def _json_sanitize(value: Any) -> Any:
    """Convert NaN/Inf/NA to JSON-safe values (None for non-finite scalars)."""
    if isinstance(value, dict):
        return {str(k): _json_sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_sanitize(v) for v in value]
    if isinstance(value, tuple):
        return [_json_sanitize(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        v = float(value)
        return v if np.isfinite(v) else None
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if value is pd.NA:
        return None
    return value


def _load_manual_scores(manual_scores_csv: str | Path) -> pd.DataFrame:
    """Load and normalize manual mother-review table to canonical Step-8 columns."""
    manual_path = Path(manual_scores_csv)
    if not manual_path.exists():
        raise FileNotFoundError(f"Manual scores CSV not found: {manual_path}")

    df = pd.read_csv(manual_path).copy()
    event_col = _first_existing(df, ["event_id"])
    mother_col = _first_existing(
        df,
        [
            "manual_mother_cell_id",
            "mother_cell_id",
            "parent_cell_id",
            "manual_parent_cell_id",
            "cell_id",
        ],
    )
    conf_col = _first_existing(df, ["manual_confidence_bin", "confidence_bin"])
    in_cand_col = _first_existing(df, ["manual_in_candidate_list", "manual_in_candidate_set"])
    ts_col = _first_existing(df, ["timestamp"])
    movie_col = _first_existing(df, ["movie", "movie_name", "input_name"])

    if event_col is None:
        raise ValueError(f"{manual_path} missing required column: event_id")
    has_annotation_meta = "annotation_status" in df.columns or in_cand_col is not None
    if mother_col is None and not has_annotation_meta:
        raise ValueError(
            f"{manual_path} missing manual mother column. "
            "Expected one of: manual_mother_cell_id, mother_cell_id, "
            "parent_cell_id, manual_parent_cell_id, cell_id."
        )

    rename_map: dict[str, str] = {event_col: "event_id"}
    if movie_col is not None:
        rename_map[movie_col] = "movie"
    if mother_col is not None:
        rename_map[mother_col] = "manual_mother_cell_id"
    if in_cand_col is not None:
        rename_map[in_cand_col] = "manual_in_candidate_set"

    out = df.rename(columns=rename_map).copy()

    keep_cols = ["event_id"]
    if "movie" in out.columns:
        keep_cols.insert(0, "movie")
    if "manual_mother_cell_id" in out.columns:
        keep_cols.append("manual_mother_cell_id")
    if "annotation_status" in out.columns:
        keep_cols.append("annotation_status")
    if "manual_in_candidate_set" in out.columns:
        keep_cols.append("manual_in_candidate_set")
    if conf_col is not None:
        out = out.rename(columns={conf_col: "manual_confidence_bin"})
        keep_cols.append("manual_confidence_bin")
    # Preserve reviewer candidate count without clashing with pipeline n_mother_candidates.
    if "n_candidates" in out.columns:
        out = out.rename(columns={"n_candidates": "manual_annotation_n_candidates"})
        keep_cols.append("manual_annotation_n_candidates")
    if ts_col is not None:
        out = out.rename(columns={ts_col: "annotation_timestamp"})
        keep_cols.append("annotation_timestamp")

    out = out[[c for c in keep_cols if c in out.columns]].copy()
    out["event_id"] = pd.to_numeric(out["event_id"], errors="coerce").astype("Int64")
    out = out.dropna(subset=["event_id"]).copy()
    out["event_id"] = out["event_id"].astype(int)
    if "movie" in out.columns:
        out["movie"] = out["movie"].astype(str)

    if "manual_mother_cell_id" in out.columns:
        out["manual_mother_cell_id"] = pd.to_numeric(
            out["manual_mother_cell_id"], errors="coerce"
        ).astype("Int64")

    if "manual_in_candidate_set" in out.columns:
        out["manual_in_candidate_set"] = out["manual_in_candidate_set"].fillna(False).astype(bool)

    if "annotation_timestamp" in out.columns:
        # Latest annotation wins when the CSV contains review history.
        ts = pd.to_datetime(out["annotation_timestamp"], errors="coerce")
        out = out.assign(_tsord=ts).sort_values("_tsord", ascending=True, na_position="first")
        out = out.drop(columns=["_tsord"], errors="ignore")

    dedupe_keys = ["movie", "event_id"] if "movie" in out.columns else ["event_id"]
    out = out.drop_duplicates(subset=dedupe_keys, keep="last").reset_index(drop=True)
    return out


def _load_pipeline_predictions(
    predictions_csv: str | Path,
    input_name: str,
) -> pd.DataFrame:
    """Load Step-6 winner predictions and standardize join/scoring columns."""
    pred_path = Path(predictions_csv)
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing pipeline mother predictions: {pred_path}")

    pred = pd.read_csv(pred_path).copy()
    event_col = _first_existing(pred, ["event_id"])
    predicted_col = _first_existing(pred, ["predicted_mother_cell_id", "parent_cell_id"])
    movie_col = _first_existing(pred, ["movie"])

    if event_col is None:
        raise ValueError(f"{pred_path} missing event_id column")
    if predicted_col is None:
        raise ValueError(
            f"{pred_path} missing predicted mother column. "
            "Expected one of: predicted_mother_cell_id, parent_cell_id."
        )

    out = pred.rename(
        columns={
            event_col: "event_id",
            predicted_col: "predicted_mother_cell_id",
        }
    ).copy()
    out["event_id"] = pd.to_numeric(out["event_id"], errors="coerce").astype("Int64")
    out["predicted_mother_cell_id"] = pd.to_numeric(
        out["predicted_mother_cell_id"], errors="coerce"
    ).astype("Int64")
    out = out.dropna(subset=["event_id", "predicted_mother_cell_id"]).copy()
    out["event_id"] = out["event_id"].astype(int)
    out["predicted_mother_cell_id"] = out["predicted_mother_cell_id"].astype(int)

    if movie_col is None:
        out["movie"] = str(input_name)
    else:
        out["movie"] = out[movie_col].astype(str).replace({"": str(input_name)})

    # Keep useful prediction metadata, but canonical keys used for joins/scoring only.
    keep_cols = [
        c
        for c in [
            "movie",
            "event_id",
            "predicted_mother_cell_id",
            "model_score",
            "pred_rank",
            "n_mother_candidates",
            "candidate_generation_rank",
            "top1_minus_top2_margin",
            "confidence_bin",
        ]
        if c in out.columns
    ]
    return (
        out[keep_cols]
        .drop_duplicates(subset=["movie", "event_id"], keep="first")
        .reset_index(drop=True)
    )


def _load_event_candidate_stats(
    features_csv: str | Path,
    input_name: str,
) -> pd.DataFrame:
    """Load per-event candidate counts (and optional t_birth) from feature table."""
    feat_path = Path(features_csv)
    if not feat_path.exists():
        raise FileNotFoundError(f"Missing mother candidate feature table: {feat_path}")

    feat = pd.read_csv(feat_path).copy()
    event_col = _first_existing(feat, ["event_id"])
    cand_col = _first_existing(feat, ["candidate_cell_id"])
    movie_col = _first_existing(feat, ["movie"])
    t_birth_col = _first_existing(feat, ["t_birth", "frame_birth", "birth_frame"])

    if event_col is None or cand_col is None:
        raise ValueError(f"{feat_path} must contain event_id and candidate_cell_id")

    feat = feat.rename(columns={event_col: "event_id", cand_col: "candidate_cell_id"}).copy()
    feat["event_id"] = pd.to_numeric(feat["event_id"], errors="coerce").astype("Int64")
    feat["candidate_cell_id"] = pd.to_numeric(feat["candidate_cell_id"], errors="coerce").astype("Int64")
    feat = feat.dropna(subset=["event_id", "candidate_cell_id"]).copy()
    feat["event_id"] = feat["event_id"].astype(int)
    feat["candidate_cell_id"] = feat["candidate_cell_id"].astype(int)
    feat["movie"] = feat[movie_col].astype(str) if movie_col is not None else str(input_name)

    grouped = (
        feat.groupby(["movie", "event_id"], as_index=False)["candidate_cell_id"]
        .nunique()
        .rename(columns={"candidate_cell_id": "n_mother_candidates"})
    )

    if t_birth_col is not None:
        t_map = (
            feat.groupby(["movie", "event_id"], as_index=False)[t_birth_col]
            .min()
            .rename(columns={t_birth_col: "t_birth"})
        )
        grouped = grouped.merge(t_map, on=["movie", "event_id"], how="left")
    else:
        grouped["t_birth"] = np.nan

    return grouped


def _load_candidate_presence(
    features_csv: str | Path,
    input_name: str,
) -> pd.DataFrame:
    """Load unique ``(movie, event_id, candidate_cell_id)`` rows for membership checks."""
    feat_path = Path(features_csv)
    feat = pd.read_csv(feat_path).copy()
    event_col = _first_existing(feat, ["event_id"])
    cand_col = _first_existing(feat, ["candidate_cell_id"])
    movie_col = _first_existing(feat, ["movie"])

    if event_col is None or cand_col is None:
        raise ValueError(f"{feat_path} must contain event_id and candidate_cell_id")

    feat = feat.rename(columns={event_col: "event_id", cand_col: "candidate_cell_id"}).copy()
    feat["event_id"] = pd.to_numeric(feat["event_id"], errors="coerce").astype("Int64")
    feat["candidate_cell_id"] = pd.to_numeric(feat["candidate_cell_id"], errors="coerce").astype("Int64")
    feat = feat.dropna(subset=["event_id", "candidate_cell_id"]).copy()
    feat["event_id"] = feat["event_id"].astype(int)
    feat["candidate_cell_id"] = feat["candidate_cell_id"].astype(int)
    feat["movie"] = feat[movie_col].astype(str) if movie_col is not None else str(input_name)

    return feat[["movie", "event_id", "candidate_cell_id"]].drop_duplicates().reset_index(drop=True)


def _frame_failure_histogram(eval_df: pd.DataFrame) -> pd.DataFrame:
    """Bin failures over birth-frame intervals and compute per-bin failure rates."""
    if eval_df.empty or "t_birth" not in eval_df.columns:
        return pd.DataFrame(
            columns=["frame_bin", "start_frame", "end_frame", "n_events", "n_failures", "failure_rate"]
        )

    work = eval_df.copy()
    work["t_birth"] = pd.to_numeric(work["t_birth"], errors="coerce")
    work["is_failure"] = pd.to_numeric(work["is_correct"], errors="coerce").eq(0).astype(int)
    work = work.loc[work["t_birth"].notna()].copy()
    if work.empty:
        return pd.DataFrame(
            columns=["frame_bin", "start_frame", "end_frame", "n_events", "n_failures", "failure_rate"]
        )

    tmin = int(work["t_birth"].min())
    tmax = int(work["t_birth"].max())
    if tmax <= tmin:
        bins = np.array([tmin, tmax + 1], dtype=float)
    else:
        n_bins = int(min(10, max(2, tmax - tmin + 1)))
        bins = np.linspace(tmin, tmax + 1, n_bins + 1)

    work["frame_bin"] = pd.cut(work["t_birth"], bins=bins, include_lowest=True, right=False)
    hist = (
        work.groupby("frame_bin", as_index=False)
        .agg(
            n_events=("event_id", "count"),
            n_failures=("is_failure", "sum"),
        )
        .copy()
    )
    if hist.empty:
        return pd.DataFrame(
            columns=["frame_bin", "start_frame", "end_frame", "n_events", "n_failures", "failure_rate"]
        )

    hist["failure_rate"] = hist["n_failures"] / hist["n_events"].replace(0, np.nan)
    hist["start_frame"] = hist["frame_bin"].apply(lambda x: int(x.left))
    hist["end_frame"] = hist["frame_bin"].apply(lambda x: int(x.right - 1))
    hist["frame_bin"] = hist["frame_bin"].astype(str)
    return hist[
        ["frame_bin", "start_frame", "end_frame", "n_events", "n_failures", "failure_rate"]
    ].sort_values("start_frame")


def _candidate_density_failure_histogram(eval_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize failure rate grouped by number of generated mother candidates."""
    if eval_df.empty or "n_mother_candidates" not in eval_df.columns:
        return pd.DataFrame(columns=["n_mother_candidates", "n_events", "n_failures", "failure_rate"])

    work = eval_df.copy()
    work["n_mother_candidates"] = pd.to_numeric(work["n_mother_candidates"], errors="coerce")
    work["is_failure"] = pd.to_numeric(work["is_correct"], errors="coerce").eq(0).astype(int)
    work = work.loc[work["n_mother_candidates"].notna()].copy()
    if work.empty:
        return pd.DataFrame(columns=["n_mother_candidates", "n_events", "n_failures", "failure_rate"])

    work["n_mother_candidates"] = work["n_mother_candidates"].astype(int)
    hist = (
        work.groupby("n_mother_candidates", as_index=False)
        .agg(
            n_events=("event_id", "count"),
            n_failures=("is_failure", "sum"),
        )
        .sort_values("n_mother_candidates")
        .reset_index(drop=True)
    )
    hist["failure_rate"] = hist["n_failures"] / hist["n_events"].replace(0, np.nan)
    return hist


def _load_cell_track_points(cell_regions_csv: str | Path) -> pd.DataFrame:
    """Load cell-region rows as standardized centroid tracks."""
    path = Path(cell_regions_csv)
    if not path.exists():
        raise FileNotFoundError(f"Cell regions CSV not found: {path}")

    df = pd.read_csv(path).copy()
    frame_col = _first_existing(df, ["frame", "t", "Frame"])
    cell_col = _first_existing(df, ["cell_id", "Cell", "label", "id"])
    x_col = _first_existing(df, ["x", "X", "centroid_x", "center_x", "cx"])
    y_col = _first_existing(df, ["y", "Y", "centroid_y", "center_y", "cy"])

    missing = [
        name
        for name, col in [
            ("frame", frame_col),
            ("cell_id", cell_col),
            ("x", x_col),
            ("y", y_col),
        ]
        if col is None
    ]
    if missing:
        raise ValueError(
            f"{path} missing required columns for track visualization: {', '.join(missing)}"
        )

    out = df[[frame_col, cell_col, x_col, y_col]].copy()
    out.columns = ["frame", "cell_id", "x", "y"]
    out["frame"] = pd.to_numeric(out["frame"], errors="coerce").astype("Int64")
    out["cell_id"] = pd.to_numeric(out["cell_id"], errors="coerce").astype("Int64")
    out["x"] = pd.to_numeric(out["x"], errors="coerce")
    out["y"] = pd.to_numeric(out["y"], errors="coerce")
    out = out.dropna(subset=["frame", "cell_id", "x", "y"]).copy()
    out["frame"] = out["frame"].astype(int)
    out["cell_id"] = out["cell_id"].astype(int)
    return out.sort_values(["cell_id", "frame"]).reset_index(drop=True)


def _load_bud_event_points(bud_regions_csv: str | Path) -> pd.DataFrame:
    """Load bud-event centroids as standardized rows for event overlays."""
    path = Path(bud_regions_csv)
    if not path.exists():
        raise FileNotFoundError(f"Bud regions CSV not found: {path}")

    df = pd.read_csv(path).copy()
    event_col = _first_existing(df, ["event_id", "Event", "event"])
    frame_col = _first_existing(df, ["frame", "min_frame", "t", "birth_frame"])
    x_col = _first_existing(df, ["x", "X", "centroid_x", "center_x", "cx"])
    y_col = _first_existing(df, ["y", "Y", "centroid_y", "center_y", "cy"])

    missing = [
        name
        for name, col in [
            ("event_id", event_col),
            ("frame", frame_col),
            ("x", x_col),
            ("y", y_col),
        ]
        if col is None
    ]
    if missing:
        raise ValueError(f"{path} missing required columns for bud tracks: {', '.join(missing)}")

    out = df[[event_col, frame_col, x_col, y_col]].copy()
    out.columns = ["event_id", "frame", "x", "y"]
    out["event_id"] = pd.to_numeric(out["event_id"], errors="coerce").astype("Int64")
    out["frame"] = pd.to_numeric(out["frame"], errors="coerce").astype("Int64")
    out["x"] = pd.to_numeric(out["x"], errors="coerce")
    out["y"] = pd.to_numeric(out["y"], errors="coerce")
    out = out.dropna(subset=["event_id", "frame", "x", "y"]).copy()
    out["event_id"] = out["event_id"].astype(int)
    out["frame"] = out["frame"].astype(int)
    return out.sort_values(["event_id", "frame"]).reset_index(drop=True)


def _event_role_style(
    *,
    candidate_id: int,
    manual_id: int | None,
    predicted_id: int | None,
) -> tuple[str, float, str]:
    """Return color/linewidth/role for one candidate in event-level track panel."""
    is_manual = manual_id is not None and candidate_id == manual_id
    is_pred = predicted_id is not None and candidate_id == predicted_id
    if is_manual and is_pred:
        return "gold", 2.8, "manual_and_predicted"
    if is_manual:
        return "red", 2.4, "manual_true_mother"
    if is_pred:
        return "lime", 2.2, "predicted_winner"
    return "deepskyblue", 1.1, "other_candidate"


def _render_manual_candidate_track_links(
    *,
    eval_df: pd.DataFrame,
    candidate_presence: pd.DataFrame,
    cell_regions_csv: str | Path | None,
    bud_regions_csv: str | Path | None,
    output_dir: Path,
) -> dict[str, Any]:
    """
    Render per-event visuals linking manual annotations to candidate track sets.

    Each panel includes:
    - spatial track view (candidate centroids + bud trajectory),
    - timeline view (candidate frame support),
    with manual and predicted candidates highlighted.
    """
    visuals_dir = output_dir / "manual_candidate_track_links"
    visuals_dir.mkdir(parents=True, exist_ok=True)
    index_csv = output_dir / "manual_candidate_track_links.csv"

    if cell_regions_csv is None or bud_regions_csv is None:
        pd.DataFrame(
            columns=[
                "movie",
                "event_id",
                "manual_mother_cell_id",
                "predicted_mother_cell_id",
                "n_candidates",
                "panel_png",
                "render_status",
            ]
        ).to_csv(index_csv, index=False)
        return {
            "visuals_dir": str(visuals_dir),
            "index_csv": str(index_csv),
            "n_panels": 0,
            "n_rows_considered": 0,
            "n_rows_rendered": 0,
            "status": "skipped_missing_paths",
        }

    try:
        cell_tracks = _load_cell_track_points(cell_regions_csv)
        bud_points = _load_bud_event_points(bud_regions_csv)
    except Exception as exc:
        logger.warning("Step 8: could not build manual-candidate track visuals: %s", exc)
        pd.DataFrame(
            [
                {
                    "movie": None,
                    "event_id": None,
                    "manual_mother_cell_id": None,
                    "predicted_mother_cell_id": None,
                    "n_candidates": 0,
                    "panel_png": None,
                    "render_status": f"error: {exc}",
                }
            ]
        ).to_csv(index_csv, index=False)
        return {
            "visuals_dir": str(visuals_dir),
            "index_csv": str(index_csv),
            "n_panels": 0,
            "n_rows_considered": 0,
            "n_rows_rendered": 0,
            "status": "error",
        }

    if eval_df.empty:
        pd.DataFrame(
            columns=[
                "movie",
                "event_id",
                "manual_mother_cell_id",
                "predicted_mother_cell_id",
                "n_candidates",
                "panel_png",
                "render_status",
            ]
        ).to_csv(index_csv, index=False)
        return {
            "visuals_dir": str(visuals_dir),
            "index_csv": str(index_csv),
            "n_panels": 0,
            "n_rows_considered": 0,
            "n_rows_rendered": 0,
            "status": "empty_eval",
        }

    rows: list[dict[str, Any]] = []
    rendered = 0
    work = eval_df.copy()
    work = work.sort_values(["movie", "event_id"]).drop_duplicates(
        subset=["movie", "event_id"],
        keep="first",
    )

    for _, row in work.iterrows():
        movie = str(row.get("movie", "movie"))
        event_id = int(row["event_id"])
        manual_raw = row.get("manual_mother_cell_id")
        pred_raw = row.get("predicted_mother_cell_id")
        manual_id = int(manual_raw) if pd.notna(manual_raw) else None
        predicted_id = int(pred_raw) if pd.notna(pred_raw) else None

        event_candidates = (
            candidate_presence.loc[
                (candidate_presence["movie"].astype(str) == movie)
                & (candidate_presence["event_id"] == event_id),
                "candidate_cell_id",
            ]
            .dropna()
            .astype(int)
            .tolist()
        )
        candidate_ids = sorted(
            {
                *event_candidates,
                *([] if manual_id is None else [manual_id]),
                *([] if predicted_id is None else [predicted_id]),
            }
        )
        if not candidate_ids:
            rows.append(
                {
                    "movie": movie,
                    "event_id": event_id,
                    "manual_mother_cell_id": manual_id,
                    "predicted_mother_cell_id": predicted_id,
                    "n_candidates": 0,
                    "panel_png": None,
                    "render_status": "no_candidates",
                }
            )
            continue

        bud_event = bud_points.loc[bud_points["event_id"] == event_id].copy()
        t_birth = pd.to_numeric(pd.Series([row.get("t_birth")]), errors="coerce").iloc[0]
        if not np.isfinite(t_birth) and not bud_event.empty:
            t_birth = float(bud_event["frame"].min())
        if not np.isfinite(t_birth):
            t_birth = float(cell_tracks["frame"].median()) if not cell_tracks.empty else 0.0
        t_birth_i = int(round(float(t_birth)))
        frame_lo = t_birth_i - 8
        frame_hi = t_birth_i + 12

        fig, (ax_xy, ax_tl) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        any_drawn = False

        for cid in candidate_ids:
            track = cell_tracks.loc[
                (cell_tracks["cell_id"] == cid)
                & (cell_tracks["frame"] >= frame_lo)
                & (cell_tracks["frame"] <= frame_hi)
            ].copy()
            color, lw, role = _event_role_style(
                candidate_id=cid,
                manual_id=manual_id,
                predicted_id=predicted_id,
            )
            if track.empty:
                continue
            any_drawn = True
            ax_xy.plot(
                track["x"].to_numpy(),
                track["y"].to_numpy(),
                color=color,
                linewidth=lw,
                alpha=0.95,
            )
            ax_xy.scatter(
                track["x"].to_numpy(),
                track["y"].to_numpy(),
                color=color,
                s=12 if role.startswith("other") else 18,
                alpha=0.85,
            )
            last = track.iloc[-1]
            ax_xy.text(float(last["x"]), float(last["y"]), str(cid), color=color, fontsize=8)

            frames = track["frame"].to_numpy()
            ys = np.full_like(frames, fill_value=cid, dtype=float)
            ax_tl.scatter(
                frames,
                ys,
                color=color,
                s=20 if role.startswith("other") else 28,
                alpha=0.90,
            )

        if not bud_event.empty:
            bud_view = bud_event.loc[
                (bud_event["frame"] >= frame_lo) & (bud_event["frame"] <= frame_hi)
            ].copy()
            if not bud_view.empty:
                any_drawn = True
                ax_xy.plot(
                    bud_view["x"].to_numpy(),
                    bud_view["y"].to_numpy(),
                    color="magenta",
                    linestyle="--",
                    linewidth=2.0,
                    alpha=0.9,
                )
                ax_xy.scatter(
                    bud_view["x"].to_numpy(),
                    bud_view["y"].to_numpy(),
                    color="magenta",
                    s=16,
                    alpha=0.9,
                )

        ax_xy.set_title("Spatial candidate tracks + bud event")
        ax_xy.set_xlabel("x")
        ax_xy.set_ylabel("y")
        ax_xy.grid(alpha=0.25)
        ax_xy.set_aspect("equal")
        ax_xy.invert_yaxis()

        ax_tl.axvline(t_birth_i, color="orange", linestyle="--", linewidth=1.2)
        ax_tl.set_title("Candidate-track timeline")
        ax_tl.set_xlabel("frame")
        ax_tl.set_ylabel("candidate_cell_id")
        ax_tl.grid(alpha=0.25)

        annotation_status = row.get("annotation_status", None)
        fig.suptitle(
            f"{movie} event={event_id} manual={manual_id} predicted={predicted_id} status={annotation_status}",
            fontsize=10,
        )

        panel_path = visuals_dir / f"{movie}_event_{event_id:04d}.png"
        if any_drawn:
            fig.savefig(panel_path, dpi=170, bbox_inches="tight")
            rendered += 1
            render_status = "ok"
        else:
            render_status = "no_track_points_in_window"
        plt.close(fig)

        rows.append(
            {
                "movie": movie,
                "event_id": event_id,
                "manual_mother_cell_id": manual_id,
                "predicted_mother_cell_id": predicted_id,
                "n_candidates": len(candidate_ids),
                "panel_png": str(panel_path) if render_status == "ok" else None,
                "render_status": render_status,
            }
        )

    pd.DataFrame(rows).to_csv(index_csv, index=False)
    return {
        "visuals_dir": str(visuals_dir),
        "index_csv": str(index_csv),
        "n_panels": int(rendered),
        "n_rows_considered": int(len(work)),
        "n_rows_rendered": int(rendered),
        "status": "ok",
    }


def _frame_to_index(frame: int, n_frames: int) -> int | None:
    """Map 1-based/0-based frame labels to a valid array index."""
    if 0 <= int(frame) < int(n_frames):
        return int(frame)
    if 0 <= int(frame) - 1 < int(n_frames):
        return int(frame) - 1
    return None


def _crop_slices(
    *,
    h: int,
    w: int,
    points_xy: list[tuple[float, float]],
    pad: int = 28,
) -> tuple[slice, slice]:
    """Build tight crop from x/y points with padding."""
    if not points_xy:
        return slice(0, h), slice(0, w)
    xs = [float(x) for x, _ in points_xy if np.isfinite(float(x))]
    ys = [float(y) for _, y in points_xy if np.isfinite(float(y))]
    if not xs or not ys:
        return slice(0, h), slice(0, w)
    x0 = max(0, int(np.floor(min(xs))) - pad)
    x1 = min(w, int(np.ceil(max(xs))) + pad + 1)
    y0 = max(0, int(np.floor(min(ys))) - pad)
    y1 = min(h, int(np.ceil(max(ys))) + pad + 1)
    return slice(y0, y1), slice(x0, x1)


def _render_centroid_anchor_match_overlays(
    *,
    centroid_details: pd.DataFrame,
    cell_regions_csv: str | Path | None,
    input_movie_tif: str | Path | None,
    output_dir: Path,
) -> dict[str, Any]:
    """Render image-crop overlays for matched anchor pairs.

    Overlay contains:
    - bud point (magenta),
    - manual mother ROI rectangle (yellow),
    - matched segmented mother cell bbox and centroid track (lime/cyan).
    """
    overlays_dir = output_dir / "manual_mother_anchor_pair_overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    index_csv = output_dir / "manual_mother_anchor_pair_overlays.csv"

    if centroid_details.empty or cell_regions_csv is None or input_movie_tif is None:
        pd.DataFrame(
            columns=[
                "movie",
                "event_id",
                "anchor_index",
                "manual_mother_cell_id",
                "lookup_frame_t_birth",
                "overlay_png",
                "render_status",
            ]
        ).to_csv(index_csv, index=False)
        return {
            "overlays_dir": str(overlays_dir),
            "index_csv": str(index_csv),
            "n_overlays": 0,
            "status": "skipped_missing_inputs",
        }

    movie_path = Path(input_movie_tif)
    if not movie_path.exists():
        pd.DataFrame(
            [{"overlay_png": None, "render_status": f"missing_movie_tif: {movie_path}"}]
        ).to_csv(index_csv, index=False)
        return {
            "overlays_dir": str(overlays_dir),
            "index_csv": str(index_csv),
            "n_overlays": 0,
            "status": "missing_movie_tif",
        }

    try:
        stack = np.asarray(imread(str(movie_path)))
    except Exception as exc:
        pd.DataFrame([{"overlay_png": None, "render_status": f"movie_read_error: {exc}"}]).to_csv(
            index_csv,
            index=False,
        )
        return {
            "overlays_dir": str(overlays_dir),
            "index_csv": str(index_csv),
            "n_overlays": 0,
            "status": "movie_read_error",
        }

    if stack.ndim == 2:
        stack = stack[np.newaxis, ...]
    elif stack.ndim >= 4:
        # Conservative collapse for time-first movies with channel dimensions.
        stack = stack[..., 0]
    if stack.ndim != 3:
        pd.DataFrame([{"overlay_png": None, "render_status": f"unexpected_movie_shape: {stack.shape}"}]).to_csv(
            index_csv,
            index=False,
        )
        return {
            "overlays_dir": str(overlays_dir),
            "index_csv": str(index_csv),
            "n_overlays": 0,
            "status": "unexpected_movie_shape",
        }

    h, w = int(stack.shape[1]), int(stack.shape[2])
    cell_regions = pd.read_csv(cell_regions_csv).copy()
    if "frame" not in cell_regions.columns or "cell_id" not in cell_regions.columns:
        pd.DataFrame([{"overlay_png": None, "render_status": "missing_cell_regions_cols"}]).to_csv(
            index_csv,
            index=False,
        )
        return {
            "overlays_dir": str(overlays_dir),
            "index_csv": str(index_csv),
            "n_overlays": 0,
            "status": "missing_cell_regions_cols",
        }

    for col in ("frame", "cell_id", "x", "y", "x0", "x1", "y0", "y1"):
        if col in cell_regions.columns:
            cell_regions[col] = pd.to_numeric(cell_regions[col], errors="coerce")
    if "x" not in cell_regions.columns or "y" not in cell_regions.columns:
        if {"x0", "x1", "y0", "y1"}.issubset(cell_regions.columns):
            cell_regions["x"] = (cell_regions["x0"] + cell_regions["x1"]) / 2.0
            cell_regions["y"] = (cell_regions["y0"] + cell_regions["y1"]) / 2.0
    rows_out: list[dict[str, Any]] = []
    rendered = 0

    anchored = centroid_details.loc[
        centroid_details.get("annotation_status", pd.Series(dtype=str)).astype(str) == "mother_anchored"
    ].copy()

    for _, row in anchored.iterrows():
        try:
            movie = str(row.get("movie", "movie"))
            event_id = int(float(row.get("pipeline_event_id")))
            anchor_index = int(float(row.get("anchor_index")))
            mother_id = int(float(row.get("manual_mother_cell_id")))
            t_birth = int(float(row.get("lookup_frame_t_birth")))
            bud_x = float(row.get("manual_bud_x"))
            bud_y = float(row.get("manual_bud_y"))
            roi_x = float(row.get("manual_mother_roi_x"))
            roi_y = float(row.get("manual_mother_roi_y"))
            roi_w = float(row.get("manual_mother_roi_w"))
            roi_h = float(row.get("manual_mother_roi_h"))
        except Exception:
            rows_out.append({"overlay_png": None, "render_status": "row_parse_failed"})
            continue

        idx = _frame_to_index(t_birth, stack.shape[0])
        if idx is None:
            rows_out.append(
                {
                    "movie": movie,
                    "event_id": event_id,
                    "anchor_index": anchor_index,
                    "manual_mother_cell_id": mother_id,
                    "lookup_frame_t_birth": t_birth,
                    "overlay_png": None,
                    "render_status": "frame_out_of_range",
                }
            )
            continue

        img = stack[idx]
        track = cell_regions.loc[
            (cell_regions["cell_id"].astype("Int64") == int(mother_id))
            & (cell_regions["frame"].astype("Int64") >= int(t_birth) - 6)
            & (cell_regions["frame"].astype("Int64") <= int(t_birth) + 6)
        ].copy()
        birth_row = track.loc[track["frame"].astype("Int64") == int(t_birth)].copy()
        if birth_row.empty and not track.empty:
            birth_row = track.iloc[[0]].copy()

        points = [(bud_x, bud_y), (roi_x, roi_y), (roi_x + roi_w, roi_y + roi_h)]
        if not track.empty:
            points.extend([(float(x), float(y)) for x, y in zip(track["x"], track["y"])])
        ys, xs = _crop_slices(h=h, w=w, points_xy=points, pad=30)
        crop = img[ys, xs]
        p1, p99 = np.percentile(crop, [1, 99]) if crop.size else (0.0, 1.0)
        denom = max(1e-9, p99 - p1)
        norm = np.clip((crop - p1) / denom, 0.0, 1.0)

        fig, ax = plt.subplots(1, 1, figsize=(5.5, 5.5), constrained_layout=True)
        ax.imshow(norm, cmap="gray")
        ax.scatter([bud_x - xs.start], [bud_y - ys.start], c="magenta", s=36, label="bud")
        rect = plt.Rectangle(
            (roi_x - xs.start, roi_y - ys.start),
            roi_w,
            roi_h,
            fill=False,
            edgecolor="yellow",
            linewidth=2.0,
            label="manual mother ROI",
        )
        ax.add_patch(rect)

        if not track.empty:
            ax.plot(
                track["x"].to_numpy() - xs.start,
                track["y"].to_numpy() - ys.start,
                color="cyan",
                linewidth=1.8,
                alpha=0.9,
                label=f"matched track cell_id={mother_id}",
            )
            ax.scatter(
                track["x"].to_numpy() - xs.start,
                track["y"].to_numpy() - ys.start,
                color="cyan",
                s=14,
                alpha=0.9,
            )
        if not birth_row.empty and {"x0", "x1", "y0", "y1"}.issubset(birth_row.columns):
            br = birth_row.iloc[0]
            if np.isfinite(br.get("x0", np.nan)):
                cell_rect = plt.Rectangle(
                    (float(br["x0"]) - xs.start, float(br["y0"]) - ys.start),
                    max(1.0, float(br["x1"]) - float(br["x0"])),
                    max(1.0, float(br["y1"]) - float(br["y0"])),
                    fill=False,
                    edgecolor="lime",
                    linewidth=2.0,
                    label="matched segmented cell",
                )
                ax.add_patch(cell_rect)

        ax.set_title(f"{movie} event={event_id} frame={t_birth} cell_id={mother_id}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="lower right", fontsize=7, framealpha=0.45)
        out_png = overlays_dir / f"{movie}_event_{event_id:04d}_anchor_{anchor_index:04d}.png"
        fig.savefig(out_png, dpi=170, bbox_inches="tight")
        plt.close(fig)
        rendered += 1
        rows_out.append(
            {
                "movie": movie,
                "event_id": event_id,
                "anchor_index": anchor_index,
                "manual_mother_cell_id": mother_id,
                "lookup_frame_t_birth": t_birth,
                "overlay_png": str(out_png),
                "render_status": "ok",
            }
        )

    pd.DataFrame(rows_out).to_csv(index_csv, index=False)
    return {
        "overlays_dir": str(overlays_dir),
        "index_csv": str(index_csv),
        "n_overlays": int(rendered),
        "status": "ok",
    }


def run_step8_mother_ranker_validation(
    *,
    input_name: str,
    mother_assignment_predictions_csv: str | Path,
    mother_candidate_features_csv: str | Path,
    output_dir: str | Path,
    manual_scores_csv: str | Path,
    pipeline_bud_events_csv: str | Path | None = None,
    cell_regions_csv: str | Path | None = None,
    bud_regions_csv: str | Path | None = None,
    bud_masks_npz: str | Path | None = None,
    cell_masks_npz: str | Path | None = None,
    bud_match_max_dist: float = 10.0,
    bud_match_max_dt: float = 10.0,
    input_movie_tif: str | Path | None = None,
    local_scored_candidates_csv: str | Path | None = None,
    frame_interval_min: float = 5.0,
) -> dict[str, Any]:
    """
    Validate already-produced mother assignments against manual labels.

    This is a *read-only* validation step: it never adapts or retrains models.
    It exists to separate two distinct failure modes:

    - **candidate-generation failure**: the manual mother is not present in the
      candidate feature table for the event (cannot be ranked correctly)
    - **ranker failure**: the manual mother is present among candidates but the
      assigned winner differs

    Inputs
    ------
    mother_assignment_predictions_csv:
        Per-event predictions from Step 6 (must contain ``event_id`` and either
        ``predicted_mother_cell_id`` or ``parent_cell_id``).
    mother_candidate_features_csv:
        Candidate feature table from Step 6 (must contain ``event_id`` and
        ``candidate_cell_id``; may also include ``t_birth``).
    manual_scores_csv:
        Manual label table containing ``event_id`` and a manual mother cell id
        column (several common column names are supported).

    Outputs (written under output_dir)
    ---------------------------------
    - ``step8_mother_ranker_validation_summary.json`` / ``.csv``: headline metrics
    - ``validation_predictions_scored.csv``: joined table (predictions + manual + candidate stats)
    - ``failure_histogram_by_frame_bin.csv``: failure rate vs ``t_birth`` bin
    - ``failure_histogram_by_mother_candidate_count.csv``: failure rate vs candidate count
    - ``annotation_status_metrics.csv`` (when ``annotation_status`` is present): counts and accuracy by status
    - ``margin_calibration.csv`` / ``margin_calibration.png``: accuracy and coverage vs margin threshold
    - ``per_confidence_bin_accuracy.csv`` / ``per_confidence_bin_accuracy.png``: accuracy by confidence bin
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manual_path = Path(manual_scores_csv)
    pred = _load_pipeline_predictions(mother_assignment_predictions_csv, input_name)
    event_stats = _load_event_candidate_stats(mother_candidate_features_csv, input_name)
    candidate_presence = _load_candidate_presence(mother_candidate_features_csv, input_name)

    manual_df: pd.DataFrame | None = None
    centroid_details: pd.DataFrame | None = None
    mother_label_source = "none"
    centroid_details_csv: Path | None = None
    if manual_path.exists():
        if is_spatial_mother_anchor_path(manual_path):
            if pipeline_bud_events_csv is None or cell_regions_csv is None:
                raise ValueError(
                    "Spatial mother anchor CSV requires pipeline_bud_events_csv "
                    "and cell_regions_csv for label derivation"
                )
            if bud_regions_csv is None or cell_regions_csv is None:
                raise ValueError(
                    "Spatial mother anchor CSV requires bud_regions_csv and cell_regions_csv"
                )
            if bud_masks_npz is None or cell_masks_npz is None:
                raise ValueError(
                    "Spatial mother anchor CSV requires bud_masks_npz and cell_masks_npz"
                )
            label_params = dict(CENTROID_ANCHOR_LABEL_DEFAULTS)
            label_params["bud_match_radius_px"] = float(bud_match_max_dist)
            label_params["temporal_tolerance_frames"] = int(bud_match_max_dt)
            manual_df, centroid_details, _ = build_event_labels_from_centroid_anchors(
                anchors_csv=manual_path,
                candidates_csv=mother_candidate_features_csv,
                bud_regions_csv=bud_regions_csv,
                bud_masks_npz=bud_masks_npz,
                cell_regions_csv=cell_regions_csv,
                cell_masks_npz=cell_masks_npz,
                movie=str(input_name),
                label_params=label_params,
            )
            centroid_details_csv = output_dir / "mother_centroid_derivation_details.csv"
            centroid_details.to_csv(centroid_details_csv, index=False)
            mother_label_source = (
                "bud_mother_rois_propagated_long"
                if manual_path.name == "bud_mother_rois_propagated_long.csv"
                else "mother_centroid_annotations"
            )
            logger.info(
                "Step 8: derived %d mother labels from centroid annotations at %s",
                len(manual_df),
                manual_path,
            )
        else:
            manual_df = _load_manual_scores(manual_path)
            mother_label_source = "manual_scores_csv"
            logger.info("Step 8: loaded manual scores from %s", manual_path)
    else:
        logger.warning(
            "Step 8: manual scores not found at %s; label-dependent metrics will be null",
            manual_path,
        )

    eval_df = _merge_predictions_with_event_stats(pred, event_stats)

    manual_event_ids: set[tuple[str, int]] = set()
    if manual_df is not None and not manual_df.empty:
        if "movie" not in manual_df.columns:
            manual_df = manual_df.copy()
            manual_df["movie"] = str(input_name)
        else:
            manual_df = manual_df.copy()
            manual_df["movie"] = (
                manual_df["movie"]
                .fillna(str(input_name))
                .replace({"": str(input_name), "unknown": str(input_name), "<na>": str(input_name)})
                .astype(str)
            )
        if is_spatial_mother_anchor_path(manual_path):
            status_by_anchor = anchor_annotation_status_map(manual_path, movie=str(input_name))
            if status_by_anchor and "anchor_index" in manual_df.columns:
                mapped = manual_df["anchor_index"].map(status_by_anchor)
                if "annotation_status" in manual_df.columns:
                    manual_df["annotation_status"] = mapped.combine_first(manual_df["annotation_status"])
                else:
                    manual_df["annotation_status"] = mapped
        manual_event_ids = set(
            zip(
                manual_df["movie"].astype(str).tolist(),
                manual_df["event_id"].astype(int).tolist(),
            )
        )
        eval_df = eval_df.merge(
            manual_df,
            on=["movie", "event_id"],
            how="left",
            suffixes=("", "_manual"),
        )
        # If merge duplicated manual_in_candidate_set, prefer explicit reviewer column.
        if "manual_in_candidate_set_manual" in eval_df.columns:
            eval_df["manual_in_candidate_set"] = eval_df["manual_in_candidate_set_manual"].combine_first(
                eval_df.get("manual_in_candidate_set")
            )
            eval_df = eval_df.drop(columns=["manual_in_candidate_set_manual"], errors="ignore")
    else:
        eval_df["manual_mother_cell_id"] = np.nan

    eval_df["manual_annotation_present"] = [
        (str(m), int(e)) in manual_event_ids
        for m, e in zip(eval_df["movie"], eval_df["event_id"])
    ]

    computed_presence = None
    labels_for_presence = eval_df[["movie", "event_id", "manual_mother_cell_id"]].copy()
    labels_for_presence["manual_mother_cell_id"] = pd.to_numeric(
        labels_for_presence["manual_mother_cell_id"], errors="coerce"
    ).astype("Int64")
    labels_for_presence = labels_for_presence.dropna(subset=["manual_mother_cell_id"]).copy()
    if not labels_for_presence.empty:
        labels_for_presence["manual_mother_cell_id"] = labels_for_presence["manual_mother_cell_id"].astype(int)
        manual_present = labels_for_presence.merge(
            candidate_presence.rename(columns={"candidate_cell_id": "manual_mother_cell_id"}),
            on=["movie", "event_id", "manual_mother_cell_id"],
            how="inner",
        )[["movie", "event_id"]].drop_duplicates()
        manual_present["manual_in_candidate_set"] = True
        computed_presence = manual_present

    if computed_presence is not None:
        eval_df = eval_df.merge(computed_presence, on=["movie", "event_id"], how="left", suffixes=("", "_geom"))
        if "manual_in_candidate_set_geom" in eval_df.columns:
            geom = eval_df["manual_in_candidate_set_geom"].fillna(False).astype(bool)
            if "manual_in_candidate_set" in eval_df.columns:
                csv_marker = eval_df["manual_in_candidate_set"].fillna(False).astype(bool)
                eval_df["manual_in_candidate_set"] = csv_marker | geom
            else:
                eval_df["manual_in_candidate_set"] = geom
            eval_df = eval_df.drop(columns=["manual_in_candidate_set_geom"], errors="ignore")
        else:
            eval_df["manual_in_candidate_set"] = eval_df["manual_in_candidate_set"].fillna(False).astype(bool)
    else:
        if "manual_in_candidate_set" not in eval_df.columns:
            eval_df["manual_in_candidate_set"] = False
        eval_df["manual_in_candidate_set"] = eval_df["manual_in_candidate_set"].fillna(False).astype(bool)

    pred_id = pd.to_numeric(eval_df["predicted_mother_cell_id"], errors="coerce")
    manual_id = pd.to_numeric(eval_df["manual_mother_cell_id"], errors="coerce")
    has_manual = manual_id.notna()
    is_correct = pd.Series(np.nan, index=eval_df.index, dtype="float64")
    is_correct.loc[has_manual] = (
        pred_id.loc[has_manual].round().astype("int64").to_numpy()
        == manual_id.loc[has_manual].round().astype("int64").to_numpy()
    ).astype(int)
    eval_df["is_correct"] = is_correct

    labeled = eval_df.loc[eval_df["manual_mother_cell_id"].notna()].copy()
    comparable = labeled.loc[labeled["manual_in_candidate_set"]].copy()

    ranker_evaluable = eval_df.loc[_ranker_evaluable_mask(eval_df)].copy()
    ranker_evaluable_comp = ranker_evaluable.loc[ranker_evaluable["manual_in_candidate_set"]].copy()

    anchor_recall: dict[str, float] = {}
    if centroid_details is not None and not centroid_details.empty:
        anchor_recall = candidate_recall_from_centroid_match_details(centroid_details)

    n_ranker_evaluable = int(len(ranker_evaluable))
    n_ranker_evaluable_in_shortlist = int(len(ranker_evaluable_comp))
    n_labeled = int(len(labeled))
    n_comparable = int(len(comparable))
    n_impossible = int(n_labeled - n_comparable)

    candidate_recall_metrics = _build_candidate_recall_metrics(
        n_ranker_evaluable=n_ranker_evaluable,
        n_ranker_evaluable_in_shortlist=n_ranker_evaluable_in_shortlist,
        n_labeled=n_labeled,
        n_comparable=n_comparable,
        n_impossible=n_impossible,
        anchor_recall=anchor_recall,
    )

    precision, n_correct_assignments, n_pipeline_mother_assignments = _mother_assignment_precision(
        eval_df
    )

    one_all = labeled.loc[labeled["n_mother_candidates"] == 1].copy()
    multi_all = labeled.loc[labeled["n_mother_candidates"] > 1].copy()
    one_comp = comparable.loc[comparable["n_mother_candidates"] == 1].copy()
    multi_comp = comparable.loc[comparable["n_mother_candidates"] > 1].copy()

    re_one_all = ranker_evaluable.loc[ranker_evaluable["n_mother_candidates"] == 1].copy()
    re_multi_all = ranker_evaluable.loc[ranker_evaluable["n_mother_candidates"] > 1].copy()
    re_one_comp = ranker_evaluable_comp.loc[ranker_evaluable_comp["n_mother_candidates"] == 1].copy()
    re_multi_comp = ranker_evaluable_comp.loc[ranker_evaluable_comp["n_mother_candidates"] > 1].copy()

    hist_primary = ranker_evaluable if "annotation_status" in eval_df.columns else labeled

    frame_failure_hist = _frame_failure_histogram(hist_primary)
    candidate_failure_hist = _candidate_density_failure_histogram(hist_primary)

    annotation_status_counts: dict[str, int] = {}
    if "annotation_status" in eval_df.columns and eval_df["manual_annotation_present"].any():
        ann = eval_df.loc[eval_df["manual_annotation_present"], "annotation_status"]
        vc = ann.astype(str).value_counts(dropna=False)
        annotation_status_counts = {str(k): int(v) for k, v in vc.items()}

    summary: dict[str, Any] = {
        "input_name": str(input_name),
        "manual_scores_csv": str(manual_path),
        "manual_scores_found": bool(manual_path.exists()),
        "mother_label_source": mother_label_source,
        "mother_centroid_derivation_details_csv": (
            str(centroid_details_csv) if centroid_details_csv is not None else None
        ),
        "n_events": int(len(eval_df)),
        "n_manual_annotation_rows_merged": int(eval_df["manual_annotation_present"].sum()),
        "annotation_status_counts": annotation_status_counts,
        "uses_annotation_status": bool(annotation_status_counts),
        "n_labeled_events_all": n_labeled,
        "n_comparable_events": n_comparable,
        "n_impossible_events_manual_missing_from_candidates": n_impossible,
        "candidate_recall_metrics": candidate_recall_metrics,
        "candidate_recall": candidate_recall_metrics["ranker_evaluable_shortlist"]["recall"],
        "candidate_recall_ranker_evaluable": candidate_recall_metrics["ranker_evaluable_shortlist"]["recall"],
        "candidate_recall_all_labeled": candidate_recall_metrics["all_labeled_shortlist"]["recall"],
        "candidate_recall_anchor_shortlist": (
            candidate_recall_metrics.get("anchor_bud_matched_shortlist", {}).get("recall")
        ),
        "candidate_recall_anchor_matched": (
            candidate_recall_metrics.get("anchor_bud_matched_label_assigned", {}).get("recall")
        ),
        "n_ranker_evaluable_events_in_shortlist": n_ranker_evaluable_in_shortlist,
        "validation_accuracy": _safe_accuracy(labeled),
        "validation_comparable_accuracy": _safe_accuracy(comparable),
        "accuracy_all_annotated_events": _safe_accuracy(labeled),
        "accuracy_ranker_evaluable_events": _safe_accuracy(ranker_evaluable),
        "accuracy_ranker_evaluable_comparable_events": _safe_accuracy(ranker_evaluable_comp),
        "mother_assignment_precision": precision,
        "n_correct_mother_assignments": int(n_correct_assignments),
        "n_pipeline_mother_assignments": int(n_pipeline_mother_assignments),
        "n_ranker_evaluable_events": n_ranker_evaluable,
        "n_ranker_evaluable_comparable_events": n_ranker_evaluable_in_shortlist,
        "validation_accuracy_ranker_evaluable": _safe_accuracy(ranker_evaluable),
        "validation_comparable_accuracy_ranker_evaluable": _safe_accuracy(ranker_evaluable_comp),
        "accuracy_breakdown_by_annotation_status": _status_accuracy_breakdown(eval_df),
        "n_single_candidate_events_all_labeled": int(len(one_all)),
        "n_multi_candidate_events_all_labeled": int(len(multi_all)),
        "accuracy_single_candidate_events_all_labeled": _safe_accuracy(one_all),
        "accuracy_multi_candidate_events_all_labeled": _safe_accuracy(multi_all),
        "n_single_candidate_events_comparable": int(len(one_comp)),
        "n_multi_candidate_events_comparable": int(len(multi_comp)),
        "accuracy_single_candidate_events_comparable": _safe_accuracy(one_comp),
        "accuracy_multi_candidate_events_comparable": _safe_accuracy(multi_comp),
        "n_single_candidate_ranker_evaluable": int(len(re_one_all)),
        "n_multi_candidate_ranker_evaluable": int(len(re_multi_all)),
        "accuracy_single_candidate_ranker_evaluable": _safe_accuracy(re_one_all),
        "accuracy_multi_candidate_ranker_evaluable": _safe_accuracy(re_multi_all),
        "n_single_candidate_ranker_evaluable_comparable": int(len(re_one_comp)),
        "n_multi_candidate_ranker_evaluable_comparable": int(len(re_multi_comp)),
        "accuracy_single_candidate_ranker_evaluable_comparable": _safe_accuracy(re_one_comp),
        "accuracy_multi_candidate_ranker_evaluable_comparable": _safe_accuracy(re_multi_comp),
        "accuracy_by_movie_all_labeled": {
            str(input_name): _safe_accuracy(labeled)
        },
        "accuracy_by_movie_comparable": {
            str(input_name): _safe_accuracy(comparable)
        },
        "accuracy_by_movie_ranker_evaluable": {
            str(input_name): _safe_accuracy(ranker_evaluable)
        },
        "max_failure_frame_bin": (
            frame_failure_hist.sort_values("n_failures", ascending=False).iloc[0]["frame_bin"]
            if not frame_failure_hist.empty
            else None
        ),
        "max_failure_candidate_count_bin": (
            int(candidate_failure_hist.sort_values("n_failures", ascending=False).iloc[0]["n_mother_candidates"])
            if not candidate_failure_hist.empty
            else None
        ),
    }
    if centroid_details is not None:
        overlay_payload = _render_centroid_anchor_match_overlays(
            centroid_details=centroid_details,
            cell_regions_csv=cell_regions_csv,
            input_movie_tif=input_movie_tif,
            output_dir=output_dir,
        )
        summary["manual_mother_anchor_overlay_dir"] = overlay_payload["overlays_dir"]
        summary["manual_mother_anchor_overlay_index_csv"] = overlay_payload["index_csv"]
        summary["manual_mother_anchor_overlay_n"] = int(overlay_payload["n_overlays"])
        summary["manual_mother_anchor_overlay_status"] = str(overlay_payload["status"])

    manual_track_link = _render_manual_candidate_track_links(
        eval_df=eval_df,
        candidate_presence=candidate_presence,
        cell_regions_csv=cell_regions_csv,
        bud_regions_csv=bud_regions_csv,
        output_dir=output_dir,
    )
    summary["manual_candidate_track_link_visuals_dir"] = manual_track_link["visuals_dir"]
    summary["manual_candidate_track_link_index_csv"] = manual_track_link["index_csv"]
    summary["manual_candidate_track_link_n_panels"] = int(manual_track_link["n_panels"])
    summary["manual_candidate_track_link_status"] = str(manual_track_link["status"])

    track_metrics_result = None
    scored_path = Path(local_scored_candidates_csv) if local_scored_candidates_csv else None
    scored_df: pd.DataFrame | None = None
    if scored_path is not None and scored_path.exists():
        scored_df = pd.read_csv(scored_path)
        track_metrics_result = compute_step8_track_metrics(
            scored_df,
            cell_regions_csv=cell_regions_csv,
            movie=str(input_name),
            frame_interval_min=frame_interval_min,
        )
    if track_metrics_result is not None:
        summary["track_confidence"] = track_metrics_result.summary
        summary["adaptive_confidence_thresholds"] = track_metrics_result.summary.get(
            "adaptive_confidence_thresholds"
        )
        per_track_csv = output_dir / "per_mother_track_metrics.csv"
        events_csv = output_dir / "event_margin_confidence.csv"
        margin_cal_csv = output_dir / "margin_calibration.csv"
        track_conf_json = output_dir / "track_confidence_summary.json"
        if not track_metrics_result.per_track.empty:
            track_metrics_result.per_track.to_csv(per_track_csv, index=False)
        if not track_metrics_result.events.empty:
            track_metrics_result.events.to_csv(events_csv, index=False)
        if not track_metrics_result.margin_calibration.empty:
            track_metrics_result.margin_calibration.to_csv(margin_cal_csv, index=False)
        with track_conf_json.open("w", encoding="utf-8") as f:
            json.dump(_json_sanitize(track_metrics_result.summary), f, indent=2, allow_nan=False)
        summary["per_mother_track_metrics_csv"] = str(per_track_csv)
        summary["event_margin_confidence_csv"] = str(events_csv)
        summary["margin_calibration_csv"] = str(margin_cal_csv)
        summary["track_confidence_summary_json"] = str(track_conf_json)

    margin_artifacts = write_margin_calibration_artifacts(
        output_dir,
        candidate_pred=scored_df,
        eval_df=eval_df,
        meta={"input_name": str(input_name)},
        title_prefix=f"{input_name} mother ranker",
        write_plots=True,
    )
    if margin_artifacts:
        summary["margin_calibration_artifacts"] = margin_artifacts
        summary["margin_calibration_csv"] = margin_artifacts.get(
            "margin_calibration_csv",
            summary.get("margin_calibration_csv"),
        )
        summary["per_confidence_bin_accuracy_csv"] = margin_artifacts.get(
            "per_confidence_bin_accuracy_csv"
        )
        summary["margin_calibration_png"] = margin_artifacts.get("margin_calibration_png")
        summary["per_confidence_bin_accuracy_png"] = margin_artifacts.get(
            "per_confidence_bin_accuracy_png"
        )
        per_bin_path = margin_artifacts.get("per_confidence_bin_accuracy_csv")
        if per_bin_path and Path(per_bin_path).is_file():
            per_bin_df = pd.read_csv(per_bin_path)
            summary["per_confidence_bin_accuracy"] = per_bin_df.to_dict(orient="records")
            if not per_bin_df.empty and per_bin_df["confidence_bin"].astype(str).eq("very_high").any():
                row = per_bin_df.loc[
                    per_bin_df["confidence_bin"].astype(str) == "very_high"
                ].iloc[0]
                summary["accuracy_very_high_confidence_bin"] = float(row.get("top1_accuracy", np.nan))

    summary_json = output_dir / "step8_mother_ranker_validation_summary.json"
    summary_csv = output_dir / "step8_mother_ranker_validation_summary.csv"
    eval_csv = output_dir / "validation_predictions_scored.csv"
    frame_hist_csv = output_dir / "failure_histogram_by_frame_bin.csv"
    cand_hist_csv = output_dir / "failure_histogram_by_mother_candidate_count.csv"

    summary_json_payload = _json_sanitize(summary)
    _log_step8_candidate_recall(candidate_recall_metrics)
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary_json_payload, f, indent=2, allow_nan=False)
    pd.DataFrame([summary]).to_csv(summary_csv, index=False)
    eval_df.to_csv(eval_csv, index=False)
    frame_failure_hist.to_csv(frame_hist_csv, index=False)
    candidate_failure_hist.to_csv(cand_hist_csv, index=False)

    annotation_metrics_csv = output_dir / "annotation_status_metrics.csv"
    br = summary.get("accuracy_breakdown_by_annotation_status") or {}
    out: dict[str, Any] = {
        "summary": summary_json_payload,
        "summary_json": str(summary_json),
        "summary_csv": str(summary_csv),
        "validation_predictions_scored_csv": str(eval_csv),
        "failure_histogram_by_frame_bin_csv": str(frame_hist_csv),
        "failure_histogram_by_mother_candidate_count_csv": str(cand_hist_csv),
        "manual_mother_anchor_overlay_dir": str(summary.get("manual_mother_anchor_overlay_dir", "")),
        "manual_mother_anchor_overlay_index_csv": str(
            summary.get("manual_mother_anchor_overlay_index_csv", "")
        ),
        "manual_candidate_track_link_visuals_dir": str(manual_track_link["visuals_dir"]),
        "manual_candidate_track_link_index_csv": str(manual_track_link["index_csv"]),
    }
    if track_metrics_result is not None:
        out["per_mother_track_metrics_csv"] = summary.get("per_mother_track_metrics_csv", "")
        out["event_margin_confidence_csv"] = summary.get("event_margin_confidence_csv", "")
        out["margin_calibration_csv"] = summary.get("margin_calibration_csv", "")
        out["track_confidence_summary_json"] = summary.get("track_confidence_summary_json", "")
    if summary.get("per_confidence_bin_accuracy_csv"):
        out["per_confidence_bin_accuracy_csv"] = summary["per_confidence_bin_accuracy_csv"]
    if summary.get("margin_calibration_png"):
        out["margin_calibration_png"] = summary["margin_calibration_png"]
    if summary.get("per_confidence_bin_accuracy_png"):
        out["per_confidence_bin_accuracy_png"] = summary["per_confidence_bin_accuracy_png"]
    if br:
        pd.DataFrame(
            [{"annotation_status": k, **v} for k, v in br.items()]
        ).sort_values("annotation_status").to_csv(annotation_metrics_csv, index=False)
        out["annotation_status_metrics_csv"] = str(annotation_metrics_csv)

    logger.info("Step 8 validation summary written: %s", summary_json)
    return out

