"""
Cell-track metrics and ranker confidence for mother-assignment validation.

Label-free track classes use adaptive margin thresholds so probability-based
rankers (ExtraTrees) and decision-function rankers (pairwise logreg) share the
same reporting interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CELL_ID_ALIASES = ("candidate_cell_id", "cell_id", "track_id", "particle", "trackpy_id")
FRAME_ALIASES = ("frame", "t", "frame_index")
MANUAL_FLAG_ALIASES = ("is_manual_mother", "is_hidden_manual_mother")
EVENT_LABEL_ALIASES = ("event_has_manual", "event_has_hidden_manual")


def _first_col(columns: set[str] | pd.Index, aliases: tuple[str, ...]) -> str | None:
    colset = set(columns)
    for name in aliases:
        if name in colset:
            return name
    return None


def _labelled_mask(df: pd.DataFrame) -> pd.Series:
    if "event_has_manual" in df.columns:
        return pd.to_numeric(df["event_has_manual"], errors="coerce").fillna(0).astype(int) == 1
    if "event_has_hidden_manual" in df.columns:
        return pd.to_numeric(df["event_has_hidden_manual"], errors="coerce").fillna(0).astype(int) == 1
    return pd.Series(True, index=df.index)


def _manual_col(df: pd.DataFrame) -> str:
    found = _first_col(df.columns, MANUAL_FLAG_ALIASES)
    if found is None:
        raise ValueError(f"scored candidates missing manual flag column; tried {MANUAL_FLAG_ALIASES}")
    return found


def add_event_margins(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per labelled event with top-1 margin and correctness."""
    if scored.empty:
        return pd.DataFrame()
    manual_flag = _manual_col(scored)
    rows: list[dict[str, object]] = []
    labelled = scored.loc[_labelled_mask(scored)].copy()
    for (movie, event_id), grp in labelled.groupby(["movie", "event_id"], sort=False):
        ranked = grp.sort_values("pred_rank")
        if ranked.empty:
            continue
        top1 = ranked.iloc[0]
        score2 = float(ranked.iloc[1]["model_score"]) if len(ranked) > 1 else float("nan")
        manual = ranked.loc[pd.to_numeric(ranked[manual_flag], errors="coerce").fillna(0) >= 1]
        manual_id = int(manual.iloc[0]["candidate_cell_id"]) if not manual.empty else -1
        rows.append(
            {
                "movie": str(movie),
                "event_id": int(event_id),
                "top1_candidate_cell_id": int(top1["candidate_cell_id"]),
                "top1_score": float(top1["model_score"]),
                "top2_score": score2,
                "margin_top1_top2": float(top1["model_score"]) - score2 if np.isfinite(score2) else float("nan"),
                "top1_correct": int(top1[manual_flag] == 1),
                "manual_mother_cell_id": manual_id if manual_id >= 0 else np.nan,
                "n_candidates": int(len(grp)),
            }
        )
    return pd.DataFrame(rows)


def add_event_margins_all_events(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per event with top-1 margin (label-free, for production inference)."""
    if scored.empty or "pred_rank" not in scored.columns:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    for (movie, event_id), grp in scored.groupby(["movie", "event_id"], sort=False):
        ranked = grp.sort_values("pred_rank")
        if ranked.empty:
            continue
        top1 = ranked.iloc[0]
        score2 = float(ranked.iloc[1]["model_score"]) if len(ranked) > 1 else float("nan")
        margin = (
            float(top1["model_score"]) - score2 if np.isfinite(score2) else float("nan")
        )
        row: dict[str, object] = {
            "movie": str(movie),
            "event_id": int(event_id),
            "predicted_mother_cell_id": int(top1["candidate_cell_id"]),
            "top1_score": float(top1["model_score"]),
            "top2_score": score2,
            "top1_minus_top2_margin": margin,
            "n_candidates": int(len(grp)),
        }
        if "t_birth" in top1.index and pd.notna(top1["t_birth"]):
            row["t_birth"] = int(top1["t_birth"])
        rows.append(row)
    events = pd.DataFrame(rows)
    if events.empty:
        return events
    events["confidence_bin"] = pd.cut(
        events["top1_minus_top2_margin"].astype(float),
        bins=[-np.inf, 0.5, 1.5, 2.5, np.inf],
        labels=["low", "medium", "high", "very_high"],
    )
    return events


def adaptive_confidence_thresholds(events: pd.DataFrame) -> dict[str, float]:
    """Choose label-free margin thresholds matched to the model score scale."""
    margins = events["margin_top1_top2"].dropna()
    if margins.empty:
        return {
            "high_margin_threshold": 2.0,
            "low_margin_threshold": 1.5,
            "min_high_margin_fraction": 0.75,
            "event_auto_margin": 2.0,
        }
    if float(margins.median()) < 1.0:
        return {
            "high_margin_threshold": float(margins.quantile(0.75)),
            "low_margin_threshold": float(margins.quantile(0.25)),
            "min_high_margin_fraction": 0.75,
            "event_auto_margin": float(margins.quantile(0.75)),
        }
    return {
        "high_margin_threshold": 2.0,
        "low_margin_threshold": 1.5,
        "min_high_margin_fraction": 0.75,
        "event_auto_margin": 2.0,
    }


def margin_calibration_from_events(events: pd.DataFrame) -> pd.DataFrame:
    """Accuracy/coverage vs top1-top2 margin using adaptive threshold grid."""
    if events.empty:
        return pd.DataFrame()
    adaptive = adaptive_confidence_thresholds(events)
    hi = adaptive["event_auto_margin"]
    thresholds = np.linspace(0.0, hi, 21)
    n_total = len(events)
    rows = []
    for thr in thresholds:
        selected = events[events["margin_top1_top2"] >= float(thr)]
        rows.append(
            {
                "margin_threshold": float(thr),
                "n_auto_assigned": int(len(selected)),
                "coverage": float(len(selected) / n_total) if n_total else np.nan,
                "manual_review_fraction": float(1.0 - len(selected) / n_total) if n_total else np.nan,
                "top1_accuracy": float(selected["top1_correct"].mean()) if len(selected) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def load_cell_regions(path: str | Path, *, movie: str | None = None) -> pd.DataFrame:
    """Load segmentation regions from a CSV file or eval_* directory tree."""
    path = Path(path)
    parts: list[pd.DataFrame] = []
    if path.is_dir():
        eval_dirs = sorted(path.glob("eval_mov*"))
        if movie is not None:
            eval_dirs = [d for d in eval_dirs if d.name == f"eval_{movie}" or d.name.replace("eval_", "") == movie]
        for eval_dir in eval_dirs:
            regions_path = eval_dir / "segmentation" / "regions.csv"
            if not regions_path.exists():
                continue
            sub = pd.read_csv(regions_path)
            sub["movie"] = eval_dir.name.replace("eval_", "")
            parts.append(sub)
        if not parts and (path / "segmentation" / "regions.csv").exists():
            sub = pd.read_csv(path / "segmentation" / "regions.csv")
            sub["movie"] = str(movie or path.name.replace("eval_", ""))
            parts.append(sub)
        if not parts:
            raise FileNotFoundError(f"No segmentation/regions.csv under {path}")
    else:
        sub = pd.read_csv(path)
        if movie is not None:
            sub["movie"] = str(movie)
        elif "movie" not in sub.columns:
            sub["movie"] = path.parent.parent.name.replace("eval_", "")
        parts.append(sub)

    df = pd.concat(parts, ignore_index=True)
    id_col = _first_col(df.columns, CELL_ID_ALIASES)
    f_col = _first_col(df.columns, FRAME_ALIASES)
    if id_col is None or f_col is None:
        raise ValueError("cell_regions: could not infer cell ID or frame column")

    out = df.copy()
    out["movie"] = out["movie"].astype(str)
    out["candidate_cell_id"] = pd.to_numeric(out[id_col], errors="coerce").astype(int)
    out["frame"] = pd.to_numeric(out[f_col], errors="coerce").astype(int)
    return out


def compute_track_span_summary(
    regions: pd.DataFrame,
    *,
    frame_interval_min: float = 5.0,
) -> pd.DataFrame:
    """Per-track span statistics from cell segmentation regions."""
    movie_last = regions.groupby("movie")["frame"].max()
    per = (
        regions.groupby(["movie", "candidate_cell_id"], as_index=False)
        .agg(
            first_frame=("frame", "min"),
            last_frame=("frame", "max"),
            n_detected_frames=("frame", "count"),
        )
    )
    per["movie_end_frame"] = per["movie"].map(movie_last)
    per["track_span_frames"] = per["last_frame"] - per["first_frame"] + 1
    per["max_possible_span_frames"] = per["movie_end_frame"] - per["first_frame"] + 1
    per["track_pct_of_max"] = 100.0 * per["track_span_frames"] / per["max_possible_span_frames"].clip(lower=1)
    per["track_elapsed_h"] = per["track_span_frames"] * frame_interval_min / 60.0
    per["track_coverage_within_span"] = per["n_detected_frames"] / per["track_span_frames"].clip(lower=1)
    return per


def _classify_track_error_type(row: pd.Series) -> str:
    n_pred = int(row.get("n_predicted_top1_assignments", 0) or 0)
    n_manual = int(row.get("n_manual_mother_events", 0) or 0)
    pred_acc = float(row.get("predicted_track_accuracy", float("nan")))
    manual_rec = float(row.get("manual_track_recall", float("nan")))

    if n_pred < 3 and n_manual < 3:
        return "rare_or_insufficient_data"
    if n_pred >= 4 and np.isfinite(pred_acc) and pred_acc <= 0.50:
        return "false_attractor"
    if n_manual >= 4 and np.isfinite(manual_rec) and manual_rec <= 0.50:
        return "under_recovered_true_mother"
    if n_pred >= 4 and np.isfinite(pred_acc) and pred_acc >= 0.80:
        return "reliable_repeated_mother"
    return "mixed_or_ambiguous"


def build_per_track_assignment_reliability(
    events: pd.DataFrame,
    track_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Per-track predicted accuracy, manual recall, and error classification."""
    if events.empty:
        return pd.DataFrame()

    pred_side = (
        events.groupby(["movie", "top1_candidate_cell_id"], as_index=False)
        .agg(
            n_predicted_top1_assignments=("event_id", "count"),
            n_correct_top1_assignments=("top1_correct", "sum"),
        )
        .rename(columns={"top1_candidate_cell_id": "candidate_cell_id"})
    )
    manual_events = events.dropna(subset=["manual_mother_cell_id"]).copy()
    manual_side = pd.DataFrame(columns=["movie", "candidate_cell_id", "n_manual_mother_events", "n_manual_recovered_top1"])
    if not manual_events.empty:
        manual_events["manual_mother_cell_id"] = manual_events["manual_mother_cell_id"].astype(int)
        manual_side = (
            manual_events.groupby(["movie", "manual_mother_cell_id"], as_index=False)
            .agg(
                n_manual_mother_events=("event_id", "count"),
                n_manual_recovered_top1=("top1_correct", "sum"),
            )
            .rename(columns={"manual_mother_cell_id": "candidate_cell_id"})
        )

    keys = pd.concat(
        [
            pred_side[["movie", "candidate_cell_id"]],
            manual_side[["movie", "candidate_cell_id"]] if not manual_side.empty else pred_side.iloc[0:0][["movie", "candidate_cell_id"]],
            track_summary[["movie", "candidate_cell_id"]],
        ],
        ignore_index=True,
    ).drop_duplicates()

    out = keys.merge(pred_side, on=["movie", "candidate_cell_id"], how="left")
    out = out.merge(manual_side, on=["movie", "candidate_cell_id"], how="left")
    out = out.merge(track_summary, on=["movie", "candidate_cell_id"], how="left")

    for col in (
        "n_predicted_top1_assignments",
        "n_correct_top1_assignments",
        "n_manual_mother_events",
        "n_manual_recovered_top1",
    ):
        out[col] = out[col].fillna(0).astype(int)

    out["predicted_track_accuracy"] = np.where(
        out["n_predicted_top1_assignments"] > 0,
        out["n_correct_top1_assignments"] / out["n_predicted_top1_assignments"],
        np.nan,
    )
    out["manual_track_recall"] = np.where(
        out["n_manual_mother_events"] > 0,
        out["n_manual_recovered_top1"] / out["n_manual_mother_events"],
        np.nan,
    )
    out["net_overassignment"] = out["n_predicted_top1_assignments"] - out["n_manual_mother_events"]
    out["track_error_type"] = out.apply(_classify_track_error_type, axis=1)
    return out.sort_values(
        ["movie", "n_predicted_top1_assignments", "n_manual_mother_events"],
        ascending=[True, False, False],
    ).reset_index(drop=True)


def _classify_label_free_track(
    row: pd.Series,
    *,
    min_repeated: int,
    high_margin: float,
    low_margin: float,
    min_high_margin_fraction: float,
) -> str:
    n_pred = int(row.get("n_predicted_top1_assignments", 0) or 0)
    med_margin = float(row.get("median_margin_top1", float("nan")))
    frac_hi = float(row.get("fraction_high_margin_events", float("nan")))

    if n_pred < 3:
        return "rare_or_insufficient_data"
    if (
        n_pred >= min_repeated
        and np.isfinite(med_margin)
        and med_margin >= high_margin
        and np.isfinite(frac_hi)
        and frac_hi >= min_high_margin_fraction
    ):
        return "high_confidence_repeated_mother"
    if n_pred >= min_repeated and np.isfinite(med_margin) and med_margin <= low_margin:
        return "false_attractor"
    return "mixed_or_ambiguous"


def compute_track_prediction_stats(
    events: pd.DataFrame,
    *,
    high_margin: float,
) -> pd.DataFrame:
    """Per-track ranker margin statistics from top-1 events."""
    work = events.copy()
    work["high_margin_event"] = (work["margin_top1_top2"] >= float(high_margin)).astype(int)
    return (
        work.groupby(["movie", "top1_candidate_cell_id"], as_index=False)
        .agg(
            n_predicted_top1_assignments=("event_id", "count"),
            median_margin_top1=("margin_top1_top2", "median"),
            mean_margin_top1=("margin_top1_top2", "mean"),
            std_margin_top1=("margin_top1_top2", "std"),
            median_top1_score=("top1_score", "median"),
            mean_top1_score=("top1_score", "mean"),
            fraction_high_margin_events=("high_margin_event", "mean"),
            min_margin_top1=("margin_top1_top2", "min"),
            max_margin_top1=("margin_top1_top2", "max"),
        )
        .rename(columns={"top1_candidate_cell_id": "candidate_cell_id"})
    )


def _mother_age_features_at_top1(
    scored: pd.DataFrame,
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Mean mother-age features for cells when assigned as top-1."""
    top1 = scored.loc[scored["pred_rank"] == 1].copy()
    if top1.empty:
        return pd.DataFrame(columns=["movie", "candidate_cell_id"])
    cols = [c for c in ("mother_age_norm", "mother_age_track_confidence") if c in top1.columns]
    if not cols:
        return pd.DataFrame(columns=["movie", "candidate_cell_id"])
    agg = {c: (c, "mean") for c in cols}
    return (
        top1.groupby(["movie", "candidate_cell_id"], as_index=False)
        .agg(**agg)
    )


@dataclass
class TrackMetricsResult:
    events: pd.DataFrame
    per_track: pd.DataFrame
    margin_calibration: pd.DataFrame
    summary: dict[str, Any]


def compute_step8_track_metrics(
    scored_candidates: pd.DataFrame,
    *,
    cell_regions_csv: str | Path | None,
    movie: str | None = None,
    frame_interval_min: float = 5.0,
    min_repeated_assignments: int = 4,
) -> TrackMetricsResult | None:
    """
    Build per-mother track metrics and confidence summaries from scored candidates.

    Returns ``None`` when scored candidates are empty or lack ranking columns.
    """
    required = {"movie", "event_id", "candidate_cell_id", "pred_rank", "model_score"}
    if scored_candidates.empty or not required.issubset(scored_candidates.columns):
        return None

    scored = scored_candidates.copy()
    scored["movie"] = scored["movie"].astype(str)
    scored["event_id"] = pd.to_numeric(scored["event_id"], errors="coerce").astype(int)
    scored["candidate_cell_id"] = pd.to_numeric(scored["candidate_cell_id"], errors="coerce").astype(int)
    scored["pred_rank"] = pd.to_numeric(scored["pred_rank"], errors="coerce").astype(int)

    events = add_event_margins(scored)
    if events.empty:
        return TrackMetricsResult(
            events=events,
            per_track=pd.DataFrame(),
            margin_calibration=pd.DataFrame(),
            summary={"n_labelled_events": 0},
        )

    adaptive = adaptive_confidence_thresholds(events)
    pred_stats = compute_track_prediction_stats(
        events,
        high_margin=adaptive["high_margin_threshold"],
    )

    track_summary = pd.DataFrame(columns=["movie", "candidate_cell_id"])
    if cell_regions_csv is not None and Path(cell_regions_csv).exists():
        regions = load_cell_regions(cell_regions_csv, movie=movie)
        track_summary = compute_track_span_summary(regions, frame_interval_min=frame_interval_min)

    per_track = build_per_track_assignment_reliability(events, track_summary)
    if not per_track.empty and not pred_stats.empty:
        per_track = per_track.merge(
            pred_stats.drop(columns=["n_predicted_top1_assignments"], errors="ignore"),
            on=["movie", "candidate_cell_id"],
            how="left",
            suffixes=("", "_margin"),
        )

    age_feats = _mother_age_features_at_top1(scored, events)
    if not per_track.empty and not age_feats.empty:
        per_track = per_track.merge(age_feats, on=["movie", "candidate_cell_id"], how="left")

    if not per_track.empty:
        per_track["track_class"] = per_track.apply(
            lambda r: _classify_label_free_track(
                r,
                min_repeated=min_repeated_assignments,
                high_margin=adaptive["high_margin_threshold"],
                low_margin=adaptive["low_margin_threshold"],
                min_high_margin_fraction=adaptive["min_high_margin_fraction"],
            ),
            axis=1,
        )

    margin_cal = margin_calibration_from_events(events)

    class_counts = (
        per_track["track_class"].value_counts().to_dict() if "track_class" in per_track.columns else {}
    )
    error_counts = (
        per_track["track_error_type"].value_counts().to_dict()
        if "track_error_type" in per_track.columns
        else {}
    )

    summary: dict[str, Any] = {
        "n_labelled_events": int(len(events)),
        "median_margin_top1_top2": float(events["margin_top1_top2"].median()),
        "adaptive_confidence_thresholds": adaptive,
        "n_tracks_with_top1_assignments": int(
            per_track.loc[per_track["n_predicted_top1_assignments"] > 0].shape[0]
        )
        if not per_track.empty
        else 0,
        "track_class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "track_error_type_counts": {str(k): int(v) for k, v in error_counts.items()},
        "n_false_attractor_tracks": int(error_counts.get("false_attractor", 0)),
        "n_reliable_repeated_mother_tracks": int(error_counts.get("reliable_repeated_mother", 0)),
        "mean_predicted_track_accuracy": (
            float(per_track.loc[per_track["n_predicted_top1_assignments"] >= min_repeated_assignments, "predicted_track_accuracy"].mean())
            if not per_track.empty
            else None
        ),
        "mean_track_span_frames": (
            float(per_track["track_span_frames"].median()) if "track_span_frames" in per_track.columns else None
        ),
        "mean_mother_age_norm_at_top1": (
            float(per_track["mother_age_norm"].median()) if "mother_age_norm" in per_track.columns else None
        ),
        "mean_mother_age_track_confidence_at_top1": (
            float(per_track["mother_age_track_confidence"].median())
            if "mother_age_track_confidence" in per_track.columns
            else None
        ),
    }

    return TrackMetricsResult(
        events=events,
        per_track=per_track,
        margin_calibration=margin_cal,
        summary=summary,
    )
