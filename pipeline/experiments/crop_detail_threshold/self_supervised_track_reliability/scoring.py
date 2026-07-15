"""Self-supervised track reliability and biological-interest selection (no manual labels in fit)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.experiments.crop_detail_threshold.research_inference.budfinder_plots import (
    build_mother_label_free_features,
    compute_track_health_score,
    extract_gt_mother_bud_frames,
    extract_pred_mother_bud_frames,
    per_mother_frame_match_stats,
)
from pipeline.lineages.mother_assignment.validation.track_metrics import _classify_label_free_track


@dataclass
class TrackReliabilityConfig:
    """Label-free thresholds — not tuned on manual labels."""

    high_margin: float = 0.35
    low_margin: float = 0.10
    min_high_margin_fraction: float = 0.5
    min_repeated_assignments: int = 4
    min_margin_analysis: float = 0.15
    cv_stable_threshold: float = 0.35
    min_buds_frequent: int = 3
    modest_coverage_frac: float = 0.65
    bio_interest_quantile: float = 0.60
    min_track_duration_h: float = 4.0
    min_relative_lifespan: float = 0.35
    rate_reliability_half_h: float = 4.0
    frame_interval_min: float = 5.0
    frame_tolerance: int = 1


def _norm_percentile(series: pd.Series, q: float = 0.9) -> pd.Series:
    cap = float(series.quantile(q)) if series.notna().any() else 1.0
    cap = max(cap, 1e-6)
    return (series.fillna(0) / cap).clip(0, 1)


def budding_rate_reliability(dur_h: pd.Series, *, half_saturation_h: float) -> pd.Series:
    """Downweight budding rate for short tracks where buds/h is noisy."""
    dur = dur_h.fillna(0).astype(float).clip(lower=0)
    return 1.0 - np.exp(-dur / max(half_saturation_h, 1e-6))


def compute_bio_interest_score(df: pd.DataFrame, *, cfg: TrackReliabilityConfig) -> pd.Series:
    """
    Label-free score for biologically interesting mothers:

    long-lived relative to movie maximum, stable budding rhythm, frequent budding.
    Budding rate is discounted on short tracks where buds/h is unreliable.
    """
    if "relative_track_lifespan" in df.columns:
        length_score = _norm_percentile(df["relative_track_lifespan"].astype(float))
    else:
        dur = df["track_duration_h"].astype(float) if "track_duration_h" in df.columns else pd.Series(0, index=df.index)
        length_score = _norm_percentile(dur)

    cv = df["pred_halflife_cv"].copy() if "pred_halflife_cv" in df.columns else pd.Series(np.nan, index=df.index)
    cv = cv.fillna(0.25)
    stability_score = (1 - (cv / 1.0).clip(0, 1.5)).clip(0, 1)

    reliable_dur = (
        df["reliable_track_duration_h"].astype(float)
        if "reliable_track_duration_h" in df.columns
        else df.get("track_duration_h", pd.Series(0.0, index=df.index)).astype(float)
    )
    if "pred_buds_per_hour_reliable" in df.columns:
        freq_raw = df["pred_buds_per_hour_reliable"].astype(float)
    elif "pred_buds_per_hour" in df.columns:
        freq_raw = df["pred_buds_per_hour"].astype(float)
    else:
        freq_raw = df["n_pred_events"].astype(float) / reliable_dur.replace(0, np.nan)
    rate_weight = budding_rate_reliability(reliable_dur, half_saturation_h=cfg.rate_reliability_half_h)
    freq_score = _norm_percentile(freq_raw.fillna(0)) * rate_weight

    n_buds = df["n_pred_events"].astype(float)
    frequent_gate = (n_buds >= cfg.min_buds_frequent).astype(float)

    raw = 0.40 * length_score + 0.25 * stability_score + 0.35 * freq_score
    return raw * (0.35 + 0.65 * frequent_gate)


def attach_normalized_bio_components(df: pd.DataFrame, *, cfg: TrackReliabilityConfig) -> pd.DataFrame:
    """Expose 0–1 normalized components used in bio-interest scoring."""
    out = df.copy()
    rel = (
        out["relative_track_lifespan"].astype(float)
        if "relative_track_lifespan" in out.columns
        else out.get("track_duration_h", pd.Series(0.0, index=out.index)).astype(float)
    )
    out["norm_length_score"] = _norm_percentile(rel)

    cv = out["pred_halflife_cv"].copy() if "pred_halflife_cv" in out.columns else pd.Series(np.nan, index=out.index)
    cv = cv.fillna(0.25)
    out["norm_stability_score"] = (1 - (cv / 1.0).clip(0, 1.5)).clip(0, 1)

    reliable_dur = (
        out["reliable_track_duration_h"].astype(float)
        if "reliable_track_duration_h" in out.columns
        else out.get("track_duration_h", pd.Series(0.0, index=out.index)).astype(float)
    )
    rate_weight = budding_rate_reliability(reliable_dur, half_saturation_h=cfg.rate_reliability_half_h)
    out["norm_budding_rate_reliability"] = rate_weight

    if "pred_buds_per_hour_reliable" in out.columns:
        freq_raw = out["pred_buds_per_hour_reliable"].astype(float)
    elif "pred_buds_per_hour" in out.columns:
        freq_raw = out["pred_buds_per_hour"].astype(float)
    else:
        freq_raw = out["n_pred_events"].astype(float) / reliable_dur.replace(0, np.nan)
    out["norm_freq_score_raw"] = _norm_percentile(freq_raw.fillna(0))
    out["norm_freq_score"] = out["norm_freq_score_raw"] * rate_weight

    if "relative_budding_span" in out.columns:
        out["norm_budding_span"] = out["relative_budding_span"].astype(float).clip(0, 1)
    elif "pred_budding_span_h" in out.columns and "movie_max_track_duration_h" in out.columns:
        out["norm_budding_span"] = (
            out["pred_budding_span_h"].astype(float) / out["movie_max_track_duration_h"].replace(0, np.nan)
        ).clip(0, 1)

    return out


def compute_track_quality_score(df: pd.DataFrame) -> pd.Series:
    """
    Label-free accuracy proxy from normalized margin / stability components.

    Deliberately excludes length and budding-rate norms — those optimize biology,
    not per-track F1 (long or high-rate tracks are often less accurate).
    """
    mm = df["min_margin"].fillna(0).clip(0, 1)
    med = df["median_margin"].fillna(0).clip(0, 1)
    frac = df.get("frac_confidence_not_below_Q50", pd.Series(0.0, index=df.index)).fillna(0)
    if "norm_stability_score" in df.columns:
        stab = df["norm_stability_score"].fillna(0.75)
    else:
        cv = df.get("pred_halflife_cv", pd.Series(np.nan, index=df.index)).fillna(0.4)
        stab = (1 - (cv / 1.0).clip(0, 1.5)).clip(0, 1)
    bud_pen = (1 - (df["n_pred_events"].astype(float) - 1).clip(0, 6) / 6)
    return 0.40 * mm + 0.25 * med + 0.15 * frac + 0.15 * stab + 0.05 * bud_pen


def classify_label_free_reliability_tier(row: pd.Series, *, cfg: TrackReliabilityConfig) -> str:
    """Map margin statistics to label-free reliability classes."""
    n_pred = int(row.get("n_pred_events", 0) or 0)
    min_m = float(row.get("min_margin", float("nan")))
    frac_hi = float(row.get("frac_confidence_not_below_Q50", row.get("fraction_high_margin_events", float("nan"))))

    pseudo_row = {
        "n_predicted_top1_assignments": n_pred,
        "median_margin_top1": float(row.get("median_margin", float("nan"))),
        "fraction_high_margin_events": frac_hi,
    }
    base = _classify_label_free_track(
        pd.Series(pseudo_row),
        min_repeated=cfg.min_repeated_assignments,
        high_margin=cfg.high_margin,
        low_margin=cfg.low_margin,
        min_high_margin_fraction=cfg.min_high_margin_fraction,
    )
    if base == "rare_or_insufficient_data" and n_pred >= 2 and math.isfinite(min_m) and min_m >= cfg.high_margin:
        return "moderate_confidence"
    return base


def assign_analysis_flags(df: pd.DataFrame, *, cfg: TrackReliabilityConfig) -> pd.DataFrame:
    """Add label-free tiers and analysis inclusion flags."""
    out = df.copy()
    out = attach_normalized_bio_components(out, cfg=cfg)
    out["track_quality_score"] = compute_track_quality_score(out)
    out["health_score"] = compute_track_health_score(out)
    out["bio_interest_score"] = compute_bio_interest_score(out, cfg=cfg)
    reliable_dur = out.get("reliable_track_duration_h", out.get("track_duration_h", pd.Series(0, index=out.index)))
    out["budding_rate_reliability"] = budding_rate_reliability(
        reliable_dur.astype(float), half_saturation_h=cfg.rate_reliability_half_h
    )

    out["reliability_tier"] = out.apply(lambda r: classify_label_free_reliability_tier(r, cfg=cfg), axis=1)
    out["is_stable_budding"] = out["pred_halflife_cv"].fillna(np.inf) <= cfg.cv_stable_threshold
    out["is_frequent_budding"] = out["n_pred_events"].astype(int) >= cfg.min_buds_frequent

    bio_thr = float(out["bio_interest_score"].quantile(cfg.bio_interest_quantile))
    quality_thr_global = float(out["track_quality_score"].quantile(1 - cfg.modest_coverage_frac))
    health_thr_global = float(out["health_score"].quantile(1 - cfg.modest_coverage_frac))

    out["passes_reliability_gate"] = (
        (out["min_margin"].fillna(0) >= cfg.min_margin_analysis)
        & (~out["reliability_tier"].isin(("false_attractor",)))
    )
    out["passes_quality_gate"] = out["passes_reliability_gate"] & (
        out["track_quality_score"] >= quality_thr_global
    )
    out["passes_modest_reliability"] = out["passes_reliability_gate"] & (
        out["health_score"] >= health_thr_global
    )
    out["passes_bio_interest"] = (
        (out["bio_interest_score"] >= bio_thr)
        & out["is_frequent_budding"]
        & (out["is_stable_budding"] | out["n_pred_intervals"].fillna(0).astype(int) < 2)
    )

    quality_pool = out.loc[out["passes_quality_gate"]]
    if len(quality_pool) >= 3:
        bio_thr_quality = float(quality_pool["bio_interest_score"].quantile(cfg.bio_interest_quantile))
    else:
        bio_thr_quality = bio_thr

    out["include_in_analysis"] = (
        out["passes_quality_gate"]
        & (out["bio_interest_score"] >= bio_thr_quality)
        & out["is_frequent_budding"]
        & (out["is_stable_budding"] | out["n_pred_intervals"].fillna(0).astype(int) < 2)
        & (out["relative_track_lifespan"].fillna(0) >= cfg.min_relative_lifespan)
        & (reliable_dur.fillna(0) >= cfg.min_track_duration_h)
    )

    out["selection_tier"] = "excluded"
    out.loc[out["passes_quality_gate"] & ~out["passes_bio_interest"], "selection_tier"] = "high_quality"
    out.loc[~out["passes_quality_gate"] & out["passes_bio_interest"], "selection_tier"] = "bio_interesting_only"
    out.loc[
        out["passes_quality_gate"] & out["passes_bio_interest"] & ~out["include_in_analysis"],
        "selection_tier",
    ] = "bio_quality_partial"
    out.loc[out["include_in_analysis"], "selection_tier"] = "analysis_ready"
    return out


def _cohort_summary(sub: pd.DataFrame, name: str) -> dict[str, Any]:
    if sub.empty:
        return {"cohort": name, "n_tracks": 0}
    cv = sub["pred_halflife_cv"].dropna()
    return {
        "cohort": name,
        "n_tracks": int(len(sub)),
        "median_track_duration_h": float(sub["track_duration_h"].median()) if "track_duration_h" in sub else float("nan"),
        "median_relative_lifespan": float(sub["relative_track_lifespan"].median())
        if "relative_track_lifespan" in sub
        else float("nan"),
        "median_n_pred_buds": float(sub["n_pred_events"].median()),
        "median_buds_per_hour": float(sub["pred_buds_per_hour_reliable"].median())
        if "pred_buds_per_hour_reliable" in sub
        else float(sub["pred_buds_per_hour"].median())
        if "pred_buds_per_hour" in sub
        else float("nan"),
        "frac_stable_budding": float((cv <= 0.35).mean()) if len(cv) else float("nan"),
        "frac_frequent_budding": float(sub["is_frequent_budding"].mean()) if "is_frequent_budding" in sub else float("nan"),
        "median_min_margin": float(sub["min_margin"].median()),
        "median_bio_interest": float(sub["bio_interest_score"].median()) if "bio_interest_score" in sub else float("nan"),
        "median_track_quality": float(sub["track_quality_score"].median())
        if "track_quality_score" in sub
        else float("nan"),
    }


def _discrimination_vs_good(labelled: pd.DataFrame) -> dict[str, float]:
    """Validation-only: AUC separating high-F1 (>=0.9) tracks."""
    good = (labelled["track_f1"].astype(float) >= 0.9).astype(int)
    if good.nunique() < 2:
        return {}
    scores = {
        "track_quality_score": labelled.get("track_quality_score"),
        "health_score": labelled.get("health_score"),
        "bio_interest_score": labelled.get("bio_interest_score"),
        "norm_length_score": labelled.get("norm_length_score"),
        "norm_freq_score": labelled.get("norm_freq_score"),
        "min_margin": labelled.get("min_margin"),
    }
    out: dict[str, float] = {}
    for name, series in scores.items():
        if series is None:
            continue
        mask = series.notna()
        if mask.sum() < 10 or good.loc[mask].nunique() < 2:
            continue
        ranks = series.loc[mask].rank(pct=True)
        pos = ranks.loc[good.loc[mask].astype(bool) == 1]
        neg = ranks.loc[good.loc[mask].astype(bool) == 0]
        out[name] = float((pos.mean() - neg.mean()) + 0.5)
    return out


def validation_overlay(
    tracks: pd.DataFrame,
    gt: pd.DataFrame,
    pred_buds: pd.DataFrame,
    *,
    cfg: TrackReliabilityConfig,
) -> pd.DataFrame:
    """Attach manual-validation metrics (never used for selection)."""
    val = per_mother_frame_match_stats(gt, pred_buds, max_dt=cfg.frame_tolerance)
    val_cols = [
        "movie",
        "mother_cell_id",
        "n_gt",
        "track_recall",
        "track_precision",
        "track_f1",
        "n_unmatched_gt",
        "n_unmatched_pred",
    ]
    val = val[[c for c in val_cols if c in val.columns]].rename(columns={"mother_cell_id": "mother_cell_id"})
    merged = tracks.merge(val, on=["movie", "mother_cell_id"], how="left")
    merged["has_manual_gt"] = merged["n_gt"].fillna(0).astype(int) > 0
    return merged


def summarize_experiment(
    tracks: pd.DataFrame,
    *,
    cfg: TrackReliabilityConfig,
    model_name: str,
) -> dict[str, Any]:
    """Summary statistics for all cohorts + validation on manual-labelled subset."""
    cohorts = {
        "all_predicted_mothers": tracks,
        "high_quality": tracks.loc[tracks["passes_quality_gate"]],
        "modest_reliability": tracks.loc[tracks["passes_modest_reliability"]],
        "bio_interesting": tracks.loc[tracks["passes_bio_interest"]],
        "analysis_ready": tracks.loc[tracks["include_in_analysis"]],
    }
    summary: dict[str, Any] = {
        "model": model_name,
        "config": cfg.__dict__,
        "label_free_cohorts": {k: _cohort_summary(v, k) for k, v in cohorts.items()},
        "reliability_tier_counts": tracks["reliability_tier"].value_counts().to_dict(),
        "selection_tier_counts": tracks["selection_tier"].value_counts().to_dict(),
    }

    labelled = tracks.loc[tracks["n_gt"].fillna(0).astype(int) > 0] if "n_gt" in tracks.columns else pd.DataFrame()
    if not labelled.empty and "track_f1" in labelled.columns:
        val_cohorts = {
            "all_labelled": labelled,
            "high_quality_labelled": labelled.loc[labelled["passes_quality_gate"]],
            "bio_interesting_labelled": labelled.loc[labelled["passes_bio_interest"]],
            "bio_interesting_only_labelled": labelled.loc[
                labelled["passes_bio_interest"] & ~labelled["passes_quality_gate"]
            ],
            "analysis_ready_labelled": labelled.loc[labelled["include_in_analysis"]],
            "excluded_labelled": labelled.loc[~labelled["include_in_analysis"]],
        }
        summary["validation_only"] = {}
        summary["discrimination_auc_proxy"] = _discrimination_vs_good(labelled)
        for k, v in val_cohorts.items():
            if v.empty:
                continue
            summary["validation_only"][k] = {
                **_cohort_summary(v, k),
                "mean_track_recall": float(v["track_recall"].mean()),
                "mean_track_precision": float(v["track_precision"].mean()),
                "mean_track_f1": float(v["track_f1"].mean()),
                "frac_perfect_rp": float(
                    ((v["track_recall"] >= 1 - 1e-9) & (v["track_precision"] >= 1 - 1e-9)).mean()
                ),
            }
    return summary
