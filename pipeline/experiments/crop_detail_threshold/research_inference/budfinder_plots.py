"""BudFinder-style validation plots: mother-cell budding rasters, F1 bars, lifespan scatter."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

GT_COLOR = "#2166AC"
PRED_COLOR = "#E67E22"


@dataclass(frozen=True)
class MotherKey:
    movie: str
    cell_id: int

    def label(self) -> str:
        return f"{self.movie} cell {self.cell_id}"


@dataclass
class FrameMatchStats:
    n_exact: int = 0
    n_late: int = 0
    n_early: int = 0
    n_unmatched_gt: int = 0
    n_unmatched_pred: int = 0
    n_gt: int = 0
    n_pred: int = 0

    @property
    def precision(self) -> float:
        tp = self.n_exact + self.n_late + self.n_early
        denom = tp + self.n_unmatched_pred
        return tp / denom if denom else float("nan")

    @property
    def recall(self) -> float:
        tp = self.n_exact + self.n_late + self.n_early
        denom = tp + self.n_unmatched_gt
        return tp / denom if denom else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        if not (math.isfinite(p) and math.isfinite(r)) or p + r <= 0:
            return 0.0
        return 2 * p * r / (p + r)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_gt": self.n_gt,
            "n_pred": self.n_pred,
            "n_exact": self.n_exact,
            "n_late": self.n_late,
            "n_early": self.n_early,
            "n_unmatched_gt": self.n_unmatched_gt,
            "n_unmatched_pred": self.n_unmatched_pred,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "pct_exact": 100.0 * self.n_exact / max(self.n_gt, 1),
            "pct_late": 100.0 * self.n_late / max(self.n_gt, 1),
            "pct_early": 100.0 * self.n_early / max(self.n_gt, 1),
            "pct_unmatched_gt": 100.0 * self.n_unmatched_gt / max(self.n_gt, 1),
        }


def extract_gt_mother_bud_frames(labelled_csv: Path) -> pd.DataFrame:
    """Ground-truth budding frames per manual mother cell."""
    df = pd.read_csv(labelled_csv, low_memory=False)
    manual = df.loc[df["is_manual_mother"].astype(int) == 1].copy()
    if manual.empty:
        manual = df.loc[df["event_has_manual"].astype(int) == 1].copy()
    manual = manual.dropna(subset=["manual_mother_cell_id", "t_birth"])
    out = (
        manual.groupby(["movie", "manual_mother_cell_id", "event_id"], as_index=False)["t_birth"]
        .first()
        .rename(columns={"manual_mother_cell_id": "mother_cell_id"})
    )
    out["mother_cell_id"] = out["mother_cell_id"].astype(int)
    out["t_birth"] = out["t_birth"].astype(int)
    return out


def extract_pred_mother_bud_frames(
    event_summary: pd.DataFrame,
    *,
    tier: str = "all",
) -> pd.DataFrame:
    """Predicted budding frames per assigned mother cell."""
    df = event_summary.copy()
    if tier != "all":
        col = f"assigned_{tier}"
        if col not in df.columns:
            return pd.DataFrame(columns=["movie", "mother_cell_id", "event_id", "t_birth"])
        df = df.loc[df[col].astype(int) == 1]
    df = df.dropna(subset=["predicted_mother_cell_id", "t_birth"])
    out = df[["movie", "predicted_mother_cell_id", "event_id", "t_birth"]].copy()
    out = out.rename(columns={"predicted_mother_cell_id": "mother_cell_id"})
    out["mother_cell_id"] = out["mother_cell_id"].astype(int)
    out["t_birth"] = out["t_birth"].astype(int)
    return out.drop_duplicates(subset=["movie", "mother_cell_id", "event_id"])


def hungarian_match_frames(
    gt_frames: Sequence[int],
    pred_frames: Sequence[int],
    *,
    max_dt: int = 1,
) -> tuple[FrameMatchStats, list[dict[str, Any]]]:
    """One-to-one frame matching via Hungarian algorithm (temporal cost only)."""
    gt = sorted(int(f) for f in gt_frames)
    pred = sorted(int(f) for f in pred_frames)
    stats = FrameMatchStats(n_gt=len(gt), n_pred=len(pred))
    matches: list[dict[str, Any]] = []

    if not gt and not pred:
        return stats, matches
    if not gt:
        stats.n_unmatched_pred = len(pred)
        return stats, matches
    if not pred:
        stats.n_unmatched_gt = len(gt)
        return stats, matches

    big = 1e6
    cost = np.full((len(gt), len(pred)), big, dtype=float)
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            dt = int(p - g)
            if abs(dt) <= max_dt:
                cost[i, j] = abs(dt)

    row_ind, col_ind = linear_sum_assignment(cost)
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    for i, j in zip(row_ind, col_ind):
        if cost[i, j] >= big:
            continue
        g, p = gt[i], pred[j]
        dt = int(p - g)
        matched_gt.add(i)
        matched_pred.add(j)
        if dt == 0:
            stats.n_exact += 1
            category = "exact"
        elif dt > 0:
            stats.n_late += 1
            category = "late"
        else:
            stats.n_early += 1
            category = "early"
        matches.append({"gt_frame": g, "pred_frame": p, "dt": dt, "category": category})

    stats.n_unmatched_gt = len(gt) - len(matched_gt)
    stats.n_unmatched_pred = len(pred) - len(matched_pred)
    return stats, matches


def aggregate_match_stats(
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    *,
    max_dt: int = 1,
) -> tuple[FrameMatchStats, pd.DataFrame]:
    """Pool Hungarian matches across all mother cells."""
    total = FrameMatchStats()
    rows: list[dict[str, Any]] = []
    mothers = set(
        zip(gt["movie"].astype(str), gt["mother_cell_id"].astype(int))
    ) | set(
        zip(pred["movie"].astype(str), pred["mother_cell_id"].astype(int))
    )
    for movie, mother_id in sorted(mothers):
        g_frames = gt.loc[
            (gt["movie"].astype(str) == movie) & (gt["mother_cell_id"] == mother_id), "t_birth"
        ].tolist()
        p_frames = pred.loc[
            (pred["movie"].astype(str) == movie) & (pred["mother_cell_id"] == mother_id), "t_birth"
        ].tolist()
        stats, matches = hungarian_match_frames(g_frames, p_frames, max_dt=max_dt)
        total.n_gt += stats.n_gt
        total.n_pred += stats.n_pred
        total.n_exact += stats.n_exact
        total.n_late += stats.n_late
        total.n_early += stats.n_early
        total.n_unmatched_gt += stats.n_unmatched_gt
        total.n_unmatched_pred += stats.n_unmatched_pred
        for m in matches:
            rows.append({"movie": movie, "mother_cell_id": mother_id, **m})
    return total, pd.DataFrame(rows)


def naive_baseline_pred_frames(
    gt: pd.DataFrame,
    all_events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Naive baseline: assign every budding event to the modal manual mother per movie.

    Uses all detected events (``all_events``) but reassigns mother to the movie-wide
    mode of ground-truth mothers.
    """
    if gt.empty or all_events.empty:
        return pd.DataFrame(columns=["movie", "mother_cell_id", "event_id", "t_birth"])
    mode_by_movie = (
        gt.groupby("movie")["mother_cell_id"]
        .agg(lambda s: int(s.mode().iloc[0]))
        .to_dict()
    )
    rows: list[dict[str, Any]] = []
    for _, row in all_events.iterrows():
        movie = str(row["movie"])
        if movie not in mode_by_movie:
            continue
        rows.append(
            {
                "movie": movie,
                "mother_cell_id": mode_by_movie[movie],
                "event_id": int(row["event_id"]),
                "t_birth": int(row["t_birth"]),
            }
        )
    return pd.DataFrame(rows)


def select_representative_mothers(
    gt: pd.DataFrame,
    *,
    min_cells: int = 15,
    min_buds: int = 2,
) -> list[MotherKey]:
    """Pick mothers with the most ground-truth buds (same set used across model panels)."""
    counts = (
        gt.groupby(["movie", "mother_cell_id"], as_index=False)
        .size()
        .rename(columns={"size": "n_gt_buds"})
    )
    eligible = counts.loc[counts["n_gt_buds"] >= min_buds].sort_values(
        ["n_gt_buds", "movie", "mother_cell_id"],
        ascending=[False, True, True],
    )
    top = eligible.head(max(min_cells, 1))
    return [
        MotherKey(str(r.movie), int(r.mother_cell_id))
        for r in top.itertuples()
    ]


def lifespan_table(gt: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Replicative lifespan proxy: number of budding events per mother cell."""
    g = gt.groupby(["movie", "mother_cell_id"], as_index=False).size().rename(columns={"size": "gt_lifespan"})
    p = pred.groupby(["movie", "mother_cell_id"], as_index=False).size().rename(columns={"size": "pred_lifespan"})
    merged = g.merge(p, on=["movie", "mother_cell_id"], how="inner")
    merged["mother_label"] = merged.apply(
        lambda r: f"{r['movie']} cell {int(r['mother_cell_id'])}", axis=1
    )
    return merged


def mother_mean_budding_halflife(
    buds: pd.DataFrame,
    *,
    frame_interval_min: float = 5.0,
    min_buds: int = 2,
) -> pd.DataFrame:
    """
    Mean inter-budding interval per mother (hours).

    Used as a budding halflife proxy: average time between successive buds on the same track.
    """
    rows: list[dict[str, Any]] = []
    for (movie, mother_id), g in buds.groupby(["movie", "mother_cell_id"], sort=False):
        frames = sorted(int(f) for f in g["t_birth"].dropna().unique())
        if len(frames) < min_buds:
            continue
        intervals_h = [
            (frames[i + 1] - frames[i]) * frame_interval_min / 60.0 for i in range(len(frames) - 1)
        ]
        rows.append(
            {
                "movie": str(movie),
                "mother_cell_id": int(mother_id),
                "n_buds": len(frames),
                "n_intervals": len(intervals_h),
                "mean_budding_halflife_h": float(np.mean(intervals_h)),
                "median_budding_halflife_h": float(np.median(intervals_h)),
            }
        )
    return pd.DataFrame(rows)


def halflife_comparison_table(
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    *,
    frame_interval_min: float = 5.0,
) -> pd.DataFrame:
    """Per-mother mean budding halflife: ground truth vs predictions."""
    g = mother_mean_budding_halflife(gt, frame_interval_min=frame_interval_min)
    p = mother_mean_budding_halflife(pred, frame_interval_min=frame_interval_min)
    if g.empty or p.empty:
        return pd.DataFrame()
    merged = g.merge(
        p,
        on=["movie", "mother_cell_id"],
        how="inner",
        suffixes=("_gt", "_pred"),
    )
    merged["halflife_error_h"] = merged["mean_budding_halflife_h_pred"] - merged["mean_budding_halflife_h_gt"]
    merged["mother_label"] = merged.apply(
        lambda r: f"{r['movie']} cell {int(r['mother_cell_id'])}", axis=1
    )
    return merged


def summarize_halflife_comparison(df: pd.DataFrame) -> dict[str, Any]:
    """Pool per-mother halflife means into summary statistics."""
    if df.empty:
        return {"n_mothers": 0}
    gt = df["mean_budding_halflife_h_gt"]
    pred = df["mean_budding_halflife_h_pred"]
    err = df["halflife_error_h"]
    pearson_r = float(np.corrcoef(gt, pred)[0, 1]) if len(df) > 1 else float("nan")
    return {
        "n_mothers": int(len(df)),
        "mean_halflife_h_gt": float(gt.mean()),
        "mean_halflife_h_pred": float(pred.mean()),
        "median_halflife_h_gt": float(gt.median()),
        "median_halflife_h_pred": float(pred.median()),
        "mean_error_h": float(err.mean()),
        "mae_h": float(err.abs().mean()),
        "pearson_r": pearson_r,
    }


def per_mother_frame_match_stats(
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    *,
    max_dt: int = 1,
) -> pd.DataFrame:
    """Per-mother budding frame match statistics (Hungarian)."""
    rows: list[dict[str, Any]] = []
    mothers = set(
        zip(gt["movie"].astype(str), gt["mother_cell_id"].astype(int))
    ) | set(
        zip(pred["movie"].astype(str), pred["mother_cell_id"].astype(int))
    )
    for movie, mother_id in sorted(mothers):
        g_frames = gt.loc[
            (gt["movie"].astype(str) == movie) & (gt["mother_cell_id"] == mother_id), "t_birth"
        ].tolist()
        p_frames = pred.loc[
            (pred["movie"].astype(str) == movie) & (pred["mother_cell_id"] == mother_id), "t_birth"
        ].tolist()
        stats, _ = hungarian_match_frames(g_frames, p_frames, max_dt=max_dt)
        rows.append(
            {
                "movie": movie,
                "mother_cell_id": int(mother_id),
                **stats.to_dict(),
                "track_recall": stats.recall,
                "track_precision": stats.precision,
                "track_f1": stats.f1,
            }
        )
    return pd.DataFrame(rows)


def mother_interval_table(
    buds: pd.DataFrame,
    *,
    frame_interval_min: float = 5.0,
    bud_event_spans: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per consecutive budding interval within a mother track."""
    from pipeline.experiments.crop_detail_threshold.research_inference.metrics import (
        INTER_BUD_COL_BIRTH_TO_BIRTH_H,
        INTER_BUD_COL_END_TO_BEGIN_H,
        compute_inter_budding_intervals,
    )

    work = buds.copy()
    if "predicted_mother_cell_id" not in work.columns:
        work["predicted_mother_cell_id"] = work["mother_cell_id"]
    intervals = compute_inter_budding_intervals(
        work,
        frame_interval_min=frame_interval_min,
        confidence_tier="all",
        bud_event_spans=bud_event_spans,
    )
    if intervals.empty:
        return intervals
    out = intervals.rename(
        columns={
            INTER_BUD_COL_BIRTH_TO_BIRTH_H: "delta_t_h",
            "inter_budding_interval_birth_to_birth_frames": "delta_t_frames",
            INTER_BUD_COL_END_TO_BEGIN_H: "delta_t_end_to_begin_h",
            "inter_budding_interval_end_to_begin_frames": "delta_t_end_to_begin_frames",
        }
    )
    return out


def mother_halflife_stability_metrics(
    buds: pd.DataFrame,
    *,
    frame_interval_min: float = 5.0,
    bud_event_spans: pd.DataFrame | None = None,
    interval_col: str = "delta_t_h",
) -> pd.DataFrame:
    """
    Per-mother budding halflife stability from consecutive inter-bud intervals.

    Stability requires >=3 buds (>=2 intervals) so coefficient of variation is defined.
    """
    intervals = mother_interval_table(
        buds, frame_interval_min=frame_interval_min, bud_event_spans=bud_event_spans
    )
    if intervals.empty:
        return pd.DataFrame()
    col = interval_col
    if col not in intervals.columns:
        if "delta_t_end_to_begin_h" in intervals.columns and intervals["delta_t_end_to_begin_h"].notna().any():
            col = "delta_t_end_to_begin_h"
        else:
            col = "delta_t_h"
    rows: list[dict[str, Any]] = []
    for (movie, mother_id), g in buds.groupby(["movie", "mother_cell_id"], sort=False):
        frames = sorted(int(f) for f in g["t_birth"].dropna().unique())
        n_buds = len(frames)
        if n_buds < 2:
            continue
        iv = intervals.loc[
            (intervals["movie"].astype(str) == str(movie))
            & (intervals["mother_cell_id"].astype(int) == int(mother_id))
        ]
        intervals_h = pd.to_numeric(iv[col], errors="coerce").dropna().tolist()
        if not intervals_h:
            continue
        n_int = len(intervals_h)
        mean_h = float(np.mean(intervals_h))
        if n_int >= 2:
            std_h = float(np.std(intervals_h, ddof=1))
            cv = float(std_h / mean_h) if mean_h > 0 else float("nan")
            iqr_h = float(np.percentile(intervals_h, 75) - np.percentile(intervals_h, 25))
        else:
            std_h = float("nan")
            cv = float("nan")
            iqr_h = float("nan")
        rows.append(
            {
                "movie": str(movie),
                "mother_cell_id": int(mother_id),
                "interval_definition": col,
                "n_buds": n_buds,
                "n_intervals": n_int,
                "mean_interval_h": mean_h,
                "std_interval_h": std_h,
                "cv_interval_h": cv,
                "iqr_interval_h": iqr_h,
            }
        )
    return pd.DataFrame(rows)


def _classify_halflife_stability_fixed(cv: float, n_intervals: int, *, cv_threshold: float) -> str:
    if n_intervals < 2 or not math.isfinite(cv):
        return "not_assessable"
    return "stable" if cv <= cv_threshold else "unstable"


def _classify_halflife_stability_median(cv: float, n_intervals: int, *, median_cv: float | None) -> str:
    if n_intervals < 2 or not math.isfinite(cv) or median_cv is None:
        return "not_assessable"
    return "stable" if cv <= median_cv else "unstable"


def halflife_stability_track_table(
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    *,
    frame_interval_min: float = 5.0,
    frame_tolerance: int = 1,
    cv_threshold: float = 0.35,
) -> pd.DataFrame:
    """Merge halflife comparison, GT stability, and per-mother frame-match errors."""
    halflife = halflife_comparison_table(gt, pred, frame_interval_min=frame_interval_min)
    if halflife.empty:
        return pd.DataFrame()

    gt_stab = mother_halflife_stability_metrics(gt, frame_interval_min=frame_interval_min)
    gt_stab = gt_stab.rename(
        columns={
            "std_interval_h": "std_interval_h_gt",
            "cv_interval_h": "cv_interval_h_gt",
            "iqr_interval_h": "iqr_interval_h_gt",
        }
    )
    match_stats = per_mother_frame_match_stats(gt, pred, max_dt=frame_tolerance)

    merged = halflife.merge(
        gt_stab[
            ["movie", "mother_cell_id", "std_interval_h_gt", "cv_interval_h_gt", "iqr_interval_h_gt"]
        ],
        on=["movie", "mother_cell_id"],
        how="left",
    )
    merged = merged.merge(match_stats, on=["movie", "mother_cell_id"], how="left")
    merged["abs_halflife_error_h"] = merged["halflife_error_h"].abs()

    assessable = merged.loc[merged["n_intervals_gt"] >= 2, "cv_interval_h_gt"].dropna()
    median_cv = float(assessable.median()) if len(assessable) else None

    merged["stability_class_fixed"] = merged.apply(
        lambda r: _classify_halflife_stability_fixed(
            float(r["cv_interval_h_gt"]) if pd.notna(r.get("cv_interval_h_gt")) else float("nan"),
            int(r["n_intervals_gt"]),
            cv_threshold=cv_threshold,
        ),
        axis=1,
    )
    merged["stability_class_median"] = merged.apply(
        lambda r: _classify_halflife_stability_median(
            float(r["cv_interval_h_gt"]) if pd.notna(r.get("cv_interval_h_gt")) else float("nan"),
            int(r["n_intervals_gt"]),
            median_cv=median_cv,
        ),
        axis=1,
    )
    merged["has_frame_errors"] = (
        (merged["n_unmatched_gt"].fillna(0).astype(int) > 0)
        | (merged["n_unmatched_pred"].fillna(0).astype(int) > 0)
        | (merged["n_late"].fillna(0).astype(int) > 0)
        | (merged["n_early"].fillna(0).astype(int) > 0)
    )
    return merged


def analyze_halflife_stability(
    tracks: pd.DataFrame,
    *,
    cv_threshold: float = 0.35,
) -> dict[str, Any]:
    """Significance tests: overall halflife bias and error enrichment on unstable tracks."""
    from scipy import stats

    out: dict[str, Any] = {"cv_threshold": cv_threshold}

    if tracks.empty:
        return {"n_tracks": 0}

    err = tracks["halflife_error_h"].dropna()
    out["n_tracks"] = int(len(tracks))
    out["n_assessable_stability"] = int((tracks["n_intervals_gt"] >= 2).sum())
    out["n_not_assessable"] = int((tracks["n_intervals_gt"] < 2).sum())

    assessable = tracks.loc[tracks["n_intervals_gt"] >= 2].copy()
    if not assessable.empty and assessable["cv_interval_h_gt"].notna().any():
        cv = assessable["cv_interval_h_gt"].dropna()
        out["gt_cv_summary"] = {
            "median": float(cv.median()),
            "mean": float(cv.mean()),
            "p25": float(cv.quantile(0.25)),
            "p75": float(cv.quantile(0.75)),
            "frac_below_threshold": float((cv <= cv_threshold).mean()),
        }

    if len(err) >= 5:
        try:
            wstat, wp = stats.wilcoxon(
                tracks["mean_budding_halflife_h_pred"],
                tracks["mean_budding_halflife_h_gt"],
                alternative="two-sided",
            )
            out["wilcoxon_halflife_paired"] = {
                "statistic": float(wstat),
                "p_value": float(wp),
                "interpretation": "significant_deviation" if wp < 0.05 else "no_significant_deviation",
            }
        except ValueError as exc:
            out["wilcoxon_halflife_paired"] = {"error": str(exc)}

    if len(assessable) >= 5:
        sub = assessable.dropna(subset=["cv_interval_h_gt", "abs_halflife_error_h"])
        if len(sub) >= 5:
            rho, sp = stats.spearmanr(sub["cv_interval_h_gt"], sub["abs_halflife_error_h"])
            out["spearman_cv_vs_abs_halflife_error"] = {
                "rho": float(rho),
                "p_value": float(sp),
            }

    for label, col in (
        ("fixed_cv", "stability_class_fixed"),
        ("median_split", "stability_class_median"),
    ):
        stable = tracks.loc[tracks[col] == "stable"]
        unstable = tracks.loc[tracks[col] == "unstable"]
        group: dict[str, Any] = {
            "n_stable": int(len(stable)),
            "n_unstable": int(len(unstable)),
        }
        if len(stable) >= 3 and len(unstable) >= 3:
            u_stat, up = stats.mannwhitneyu(
                stable["abs_halflife_error_h"],
                unstable["abs_halflife_error_h"],
                alternative="two-sided",
            )
            group["mannwhitney_abs_halflife_error"] = {
                "statistic": float(u_stat),
                "p_value": float(up),
                "mean_abs_error_stable_h": float(stable["abs_halflife_error_h"].mean()),
                "mean_abs_error_unstable_h": float(unstable["abs_halflife_error_h"].mean()),
                "errors_enriched_in_unstable": bool(up < 0.05 and unstable["abs_halflife_error_h"].mean() > stable["abs_halflife_error_h"].mean()),
            }
            u2, up2 = stats.mannwhitneyu(
                stable["has_frame_errors"].astype(int),
                unstable["has_frame_errors"].astype(int),
                alternative="two-sided",
            )
            group["mannwhitney_frame_error_rate"] = {
                "statistic": float(u2),
                "p_value": float(up2),
                "frac_with_frame_errors_stable": float(stable["has_frame_errors"].mean()),
                "frac_with_frame_errors_unstable": float(unstable["has_frame_errors"].mean()),
            }
        out[f"stable_vs_unstable_{label}"] = group

    return out


def plot_halflife_stability_analysis(
    tracks: pd.DataFrame,
    *,
    model_name: str,
    out_dir: Path,
    cv_threshold: float = 0.35,
) -> None:
    """Plots linking GT halflife stability to prediction errors."""
    if tracks.empty:
        return

    assessable = tracks.loc[tracks["n_intervals_gt"] >= 2].copy()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not assessable.empty and assessable["cv_interval_h_gt"].notna().any():
        fig, ax = plt.subplots(figsize=(5, 3.5))
        cv = assessable["cv_interval_h_gt"].dropna()
        ax.hist(cv, bins=min(20, max(5, len(cv) // 3)), color=GT_COLOR, alpha=0.85, edgecolor="white")
        ax.axvline(cv_threshold, color="#CC3333", linestyle="--", label=f"CV={cv_threshold}")
        ax.axvline(cv.median(), color="#555555", linestyle=":", label=f"median={cv.median():.2f}")
        ax.set_xlabel("GT interval CV (std/mean)")
        ax.set_ylabel("Mother tracks")
        ax.set_title(f"{model_name}: GT budding halflife stability")
        ax.legend(fontsize=8)
        _save(fig, out_dir / f"halflife_gt_cv_histogram_{_safe_name(model_name)}.png")

        sub = assessable.dropna(subset=["cv_interval_h_gt", "abs_halflife_error_h"])
        if len(sub) >= 3:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.scatter(sub["cv_interval_h_gt"], sub["abs_halflife_error_h"], alpha=0.6, s=30, color=PRED_COLOR)
            ax.set_xlabel("GT halflife CV (higher = less stable)")
            ax.set_ylabel("|Mean halflife error| (h)")
            ax.set_title(f"{model_name}: halflife error vs track instability")
            _save(fig, out_dir / f"halflife_error_vs_cv_{_safe_name(model_name)}.png")

    for label, col, stable_val, unstable_val in (
        ("median_split", "stability_class_median", "stable", "unstable"),
        ("fixed_cv", "stability_class_fixed", "stable", "unstable"),
    ):
        stable = tracks.loc[tracks[col] == stable_val]
        unstable = tracks.loc[tracks[col] == unstable_val]
        if len(stable) < 2 or len(unstable) < 2:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
        data = [stable["abs_halflife_error_h"], unstable["abs_halflife_error_h"]]
        axes[0].boxplot(data, tick_labels=["stable", "unstable"], patch_artist=True)
        axes[0].set_ylabel("|Mean halflife error| (h)")
        axes[0].set_title(f"Halflife error ({label})")
        frame_rates = [stable["has_frame_errors"].astype(float), unstable["has_frame_errors"].astype(float)]
        axes[1].boxplot(frame_rates, tick_labels=["stable", "unstable"], patch_artist=True)
        axes[1].set_ylabel("Fraction of tracks with frame errors")
        axes[1].set_title(f"Frame-level errors ({label})")
        fig.suptitle(f"{model_name}: stable vs unstable GT tracks (n={len(stable)}/{len(unstable)})", y=1.02)
        _save(fig, out_dir / f"halflife_errors_by_stability_{label}_{_safe_name(model_name)}.png")


def _safe_name(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_")


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_mother_bud_rasters(
    *,
    gt: pd.DataFrame,
    pred_by_model: dict[str, pd.DataFrame],
    mothers: Sequence[MotherKey],
    out: Path,
    frame_interval_min: float = 5.0,
) -> None:
    """Raster panels: blue=GT, orange=predicted budding frames (same mothers in all panels)."""
    if not mothers or not pred_by_model:
        return

    n_models = len(pred_by_model)
    fig, axes = plt.subplots(
        n_models,
        1,
        figsize=(12, max(4, 0.35 * len(mothers) * n_models)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    y_labels = [m.label() for m in mothers]
    y_pos = np.arange(len(mothers))

    for ax_row, (model_name, pred) in zip(axes[:, 0], pred_by_model.items()):
        for yi, mother in enumerate(mothers):
            gt_frames = gt.loc[
                (gt["movie"].astype(str) == mother.movie)
                & (gt["mother_cell_id"] == mother.cell_id),
                "t_birth",
            ].to_numpy()
            pred_frames = pred.loc[
                (pred["movie"].astype(str) == mother.movie)
                & (pred["mother_cell_id"] == mother.cell_id),
                "t_birth",
            ].to_numpy()
            if len(gt_frames):
                ax_row.vlines(
                    gt_frames,
                    yi - 0.35,
                    yi + 0.35,
                    colors=GT_COLOR,
                    linewidth=2.0,
                    alpha=0.9,
                )
            if len(pred_frames):
                ax_row.vlines(
                    pred_frames,
                    yi - 0.25,
                    yi + 0.25,
                    colors=PRED_COLOR,
                    linewidth=2.0,
                    alpha=0.85,
                )

        ax_row.set_yticks(y_pos)
        ax_row.set_yticklabels(y_labels if ax_row is axes[0, 0] else [])
        ax_row.set_ylabel(model_name)
        ax_row.grid(axis="x", alpha=0.2, linestyle=":")
        ax_row.set_xlim(left=0)

    hours_scale = frame_interval_min / 60.0
    axes[-1, 0].set_xlabel(f"Time (frames; ×{hours_scale:.2f} h/frame → hours on secondary axis optional)")
    fig.suptitle(
        "Mother-cell budding events — ground truth (blue) vs predicted (orange)",
        y=1.01,
        fontsize=12,
    )
    from matplotlib.lines import Line2D

    legend_elems = [
        Line2D([0], [0], color=GT_COLOR, linewidth=2, label="Ground truth"),
        Line2D([0], [0], color=PRED_COLOR, linewidth=2, label="Predicted"),
    ]
    fig.legend(handles=legend_elems, loc="upper right", bbox_to_anchor=(0.99, 0.99))
    _save(fig, out)


def plot_f1_bars(
    *,
    model_stats: dict[str, FrameMatchStats],
    naive_stats: FrameMatchStats,
    out: Path,
    frame_tolerance: int = 1,
) -> None:
    """Bar plot: F1 (1-frame tolerance) per model vs naive baseline (paper-style panels)."""
    n_models = len(model_stats)
    if n_models == 0:
        return

    if n_models == 1:
        fig, axes = plt.subplots(1, 1, figsize=(4, 4))
        axes = [axes]
    else:
        fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 4), squeeze=False)
        axes = list(axes[0])

    for ax, (model_name, stats) in zip(axes, model_stats.items()):
        vals = [stats.f1, naive_stats.f1]
        labels = ["trained model", "naive baseline"]
        colors = [PRED_COLOR, "#888888"]
        x = np.arange(2)
        ax.bar(x, vals, color=colors, width=0.55, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("F1 score")
        ax.set_title(model_name)
        for i, v in enumerate(vals):
            if math.isfinite(v):
                ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)

    fig.suptitle(
        f"Budding-event F1 (Hungarian match, ±{frame_tolerance} frame tolerance)",
        y=1.02,
    )
    _save(fig, out)


def plot_lifespan_scatter(
    *,
    lifespan_by_model: dict[str, pd.DataFrame],
    out: Path,
) -> None:
    """Scatter predicted vs ground-truth budding lifespan (events per mother)."""
    n = len(lifespan_by_model)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), squeeze=False)
    for ax, (model_name, df) in zip(axes[0], lifespan_by_model.items()):
        if df.empty:
            ax.set_title(f"{model_name}\n(no overlap)")
            continue
        ax.scatter(df["gt_lifespan"], df["pred_lifespan"], alpha=0.55, s=28, color=PRED_COLOR)
        lim = max(df["gt_lifespan"].max(), df["pred_lifespan"].max(), 1) + 1
        ax.plot([0, lim], [0, lim], "--", color="#CC3333", linewidth=1.2, label="1:1")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel("Ground-truth lifespan (bud events)")
        ax.set_ylabel("Predicted lifespan")
        ax.set_title(f"{model_name}\n(n={len(df)})")
        ax.legend(loc="upper left", fontsize=8)
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle("Replicative lifespan: predicted vs ground truth", y=1.02)
    _save(fig, out)


def plot_halflife_scatter(
    *,
    halflife_by_model: dict[str, pd.DataFrame],
    out: Path,
) -> None:
    """Scatter predicted vs ground-truth mean budding halflife (hours) per mother."""
    n = len(halflife_by_model)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), squeeze=False)
    for ax, (model_name, df) in zip(axes[0], halflife_by_model.items()):
        if df.empty:
            ax.set_title(f"{model_name}\n(no overlap)")
            continue
        ax.scatter(
            df["mean_budding_halflife_h_gt"],
            df["mean_budding_halflife_h_pred"],
            alpha=0.55,
            s=28,
            color=PRED_COLOR,
        )
        vals = pd.concat(
            [df["mean_budding_halflife_h_gt"], df["mean_budding_halflife_h_pred"]]
        )
        lo = max(0.0, float(vals.min()) - 0.05)
        hi = float(vals.max()) + 0.05
        ax.plot([lo, hi], [lo, hi], "--", color="#CC3333", linewidth=1.2, label="1:1")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("GT mean budding halflife (h)")
        ax.set_ylabel("Predicted mean budding halflife (h)")
        stats = summarize_halflife_comparison(df)
        ax.set_title(
            f"{model_name}\n(n={stats['n_mothers']}, r={stats['pearson_r']:.2f})"
        )
        ax.legend(loc="upper left", fontsize=8)
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle("Mean budding halflife per mother: predicted vs ground truth", y=1.02)
    _save(fig, out)


def plot_halflife_mean_bars(
    *,
    halflife_by_model: dict[str, pd.DataFrame],
    out: Path,
) -> None:
    """Bar plot of pooled mean budding halflife (GT vs each model's predictions)."""
    if not halflife_by_model:
        return
    gt_mean = float(
        next(iter(halflife_by_model.values()))["mean_budding_halflife_h_gt"].mean()
    )
    names = ["ground truth"] + list(halflife_by_model.keys())
    vals = [gt_mean] + [
        float(df["mean_budding_halflife_h_pred"].mean()) if not df.empty else float("nan")
        for df in halflife_by_model.values()
    ]
    colors = [GT_COLOR] + [PRED_COLOR] * len(halflife_by_model)
    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(names)), 4))
    x = np.arange(len(names))
    ax.bar(x, vals, color=colors, width=0.6, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Mean budding halflife (h)")
    ax.set_title("Pooled mean budding halflife across mothers (GT vs predictions)")
    for i, v in enumerate(vals):
        if math.isfinite(v):
            ax.text(i, v + 0.02, f"{v:.2f} h", ha="center", fontsize=9)
    _save(fig, out)


def write_budfinder_plots(
    *,
    out_dir: Path,
    labelled_csv: Path,
    event_summary_by_model: dict[str, pd.DataFrame],
    all_events: pd.DataFrame | None = None,
    min_cells: int = 15,
    frame_tolerance: int = 1,
    frame_interval_min: float = 5.0,
    tier: str = "all",
) -> dict[str, Any]:
    """
    Write BudFinder-style figures under ``out_dir/budfinder_validation/``.

    ``event_summary_by_model`` maps model label → event summary DataFrame.
    """
    out_dir = Path(out_dir) / "budfinder_validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    gt = extract_gt_mother_bud_frames(Path(labelled_csv))
    pred_by_model = {
        name: extract_pred_mother_bud_frames(df, tier=tier)
        for name, df in event_summary_by_model.items()
    }

    mothers = select_representative_mothers(gt, min_cells=min_cells)
    if not mothers:
        mothers = select_representative_mothers(gt, min_cells=1, min_buds=1)

    plot_mother_bud_rasters(
        gt=gt,
        pred_by_model=pred_by_model,
        mothers=mothers,
        out=out_dir / "mother_bud_rasters_by_model.png",
    )

    model_stats: dict[str, FrameMatchStats] = {}
    match_tables: dict[str, pd.DataFrame] = {}
    lifespan_by_model: dict[str, pd.DataFrame] = {}
    halflife_by_model: dict[str, pd.DataFrame] = {}
    halflife_stability_by_model: dict[str, pd.DataFrame] = {}
    halflife_stability_analysis: dict[str, dict[str, Any]] = {}

    for name, pred in pred_by_model.items():
        stats, table = aggregate_match_stats(gt, pred, max_dt=frame_tolerance)
        model_stats[name] = stats
        match_tables[name] = table
        lifespan_by_model[name] = lifespan_table(gt, pred)
        halflife_by_model[name] = halflife_comparison_table(
            gt, pred, frame_interval_min=frame_interval_min
        )
        stab_tracks = halflife_stability_track_table(
            gt,
            pred,
            frame_interval_min=frame_interval_min,
            frame_tolerance=frame_tolerance,
        )
        halflife_stability_by_model[name] = stab_tracks
        halflife_stability_analysis[name] = analyze_halflife_stability(stab_tracks)
        plot_halflife_stability_analysis(
            stab_tracks,
            model_name=name,
            out_dir=out_dir,
        )

    ref_events = all_events
    if ref_events is None and event_summary_by_model:
        ref_events = next(iter(event_summary_by_model.values()))
    naive_pred = naive_baseline_pred_frames(gt, ref_events if ref_events is not None else pd.DataFrame())
    naive_stats, naive_table = aggregate_match_stats(gt, naive_pred, max_dt=frame_tolerance)

    plot_f1_bars(
        model_stats=model_stats,
        naive_stats=naive_stats,
        out=out_dir / "f1_bars_by_model.png",
        frame_tolerance=frame_tolerance,
    )
    plot_lifespan_scatter(
        lifespan_by_model=lifespan_by_model,
        out=out_dir / "lifespan_scatter_by_model.png",
    )
    plot_halflife_scatter(
        halflife_by_model=halflife_by_model,
        out=out_dir / "halflife_scatter_by_model.png",
    )
    plot_halflife_mean_bars(
        halflife_by_model=halflife_by_model,
        out=out_dir / "halflife_mean_bars_by_model.png",
    )

    halflife_summary = {
        name: summarize_halflife_comparison(df) for name, df in halflife_by_model.items()
    }

    gt_stability = mother_halflife_stability_metrics(gt, frame_interval_min=frame_interval_min)
    gt_stability_summary: dict[str, Any] = {"n_tracks_with_intervals": int(len(gt_stability))}
    assessable_gt = gt_stability.loc[gt_stability["n_intervals"] >= 2]
    if not assessable_gt.empty:
        cv = assessable_gt["cv_interval_h"].dropna()
        gt_stability_summary.update(
            {
                "n_assessable": int(len(assessable_gt)),
                "median_cv": float(cv.median()) if len(cv) else float("nan"),
                "mean_cv": float(cv.mean()) if len(cv) else float("nan"),
                "frac_stable_cv035": float((cv <= 0.35).mean()) if len(cv) else float("nan"),
            }
        )

    summary = {
        "n_gt_events": int(len(gt)),
        "n_representative_mothers": len(mothers),
        "representative_mothers": [m.label() for m in mothers],
        "frame_tolerance": frame_tolerance,
        "frame_interval_min": frame_interval_min,
        "tier": tier,
        "models": {k: v.to_dict() for k, v in model_stats.items()},
        "naive_baseline": naive_stats.to_dict(),
        "lifespan_n_by_model": {k: int(len(v)) for k, v in lifespan_by_model.items()},
        "halflife_by_model": halflife_summary,
        "gt_halflife_stability": gt_stability_summary,
        "halflife_stability_analysis": halflife_stability_analysis,
    }
    (out_dir / "budfinder_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    for name, table in match_tables.items():
        safe = name.replace("/", "_").replace(" ", "_")
        table.to_csv(out_dir / f"frame_matches_{safe}.csv", index=False)
    naive_table.to_csv(out_dir / "frame_matches_naive_baseline.csv", index=False)

    # Save per-mother GT bud list for raster reproducibility
    gt.to_csv(out_dir / "gt_mother_bud_frames.csv", index=False)
    for name, pred in pred_by_model.items():
        safe = name.replace("/", "_").replace(" ", "_")
        pred.to_csv(out_dir / f"pred_mother_bud_frames_{safe}.csv", index=False)
        if name in halflife_by_model and not halflife_by_model[name].empty:
            halflife_by_model[name].to_csv(out_dir / f"halflife_per_mother_{safe}.csv", index=False)
        if name in halflife_stability_by_model and not halflife_stability_by_model[name].empty:
            halflife_stability_by_model[name].to_csv(
                out_dir / f"halflife_stability_tracks_{safe}.csv", index=False
            )

    gt_halflife = mother_mean_budding_halflife(gt, frame_interval_min=frame_interval_min)
    if not gt_halflife.empty:
        gt_halflife.to_csv(out_dir / "halflife_per_mother_gt.csv", index=False)
    if not gt_stability.empty:
        gt_stability.to_csv(out_dir / "halflife_stability_gt.csv", index=False)
    gt_intervals = mother_interval_table(gt, frame_interval_min=frame_interval_min)
    if not gt_intervals.empty:
        gt_intervals.to_csv(out_dir / "gt_mother_bud_intervals.csv", index=False)

    return summary


def load_event_summary_from_inference_root(root: Path) -> pd.DataFrame:
    path = Path(root) / "mother_assignment" / "mother_assignment_event_summary.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing event summary: {path}")
    return pd.read_csv(path, low_memory=False)


def score_lomo_bundle_event_summary(
    *,
    candidates_csv: Path,
    phase2_root: Path,
    model_name: str,
    movies: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Score LOMO holdout bundles per movie and return a research-style event summary."""
    from pipeline.experiments.crop_detail_threshold.research_inference.metrics import build_event_summary
    from pipeline.experiments.crop_detail_threshold.run_bundle_inference import load_bundle_ranker
    from pipeline.experiments.crop_detail_threshold.train_standard_model_bundles import score_with_ranker
    from pipeline.lineages.mother_assignment.models.data import load_candidate_table

    candidates = load_candidate_table(candidates_csv)
    manual_cols = (
        "is_manual_mother",
        "is_hidden_manual_mother",
        "event_has_manual",
        "event_has_hidden_manual",
        "manual_mother_cell_id",
        "manual_in_initial_candidates",
        "candidate_was_force_included_manual",
    )
    candidates = candidates.drop(columns=[c for c in manual_cols if c in candidates.columns])

    if movies is None:
        movies = sorted(candidates["movie"].astype(str).unique())

    ranked_parts: list[pd.DataFrame] = []
    bundle_base = Path(phase2_root) / "bundles" / model_name
    for movie in movies:
        bundle_dir = bundle_base / f"lomo_holdout_{movie}"
        if not bundle_dir.is_dir():
            raise FileNotFoundError(f"Missing LOMO bundle: {bundle_dir}")
        sub = candidates.loc[candidates["movie"].astype(str) == str(movie)].copy()
        if sub.empty:
            continue
        if "is_manual_mother" not in sub.columns:
            sub["is_manual_mother"] = 0
        ranker, feature_cols, manifest = load_bundle_ranker(bundle_dir)
        mtype = str(manifest.get("model_type", "extra_trees"))
        ranked_parts.append(score_with_ranker(sub, ranker, feature_cols, model_type=mtype))

    if not ranked_parts:
        return pd.DataFrame()

    ranked = pd.concat(ranked_parts, ignore_index=True)
    return build_event_summary(ranked, margin_thresholds={}, active_tiers=[])


def _add_track_duration_context(features: pd.DataFrame, *, frame_interval_min: float) -> pd.DataFrame:
    """Relative cell lifespan (vs movie max) and duration-aware budding rates."""
    out = features.copy()
    min_h = frame_interval_min / 60.0
    span_h = out.get("pred_budding_span_h", pd.Series(0.0, index=out.index)).fillna(0).astype(float)
    cell_dur = out.get("track_duration_h", pd.Series(0.0, index=out.index)).fillna(0).astype(float)

    if "track_duration_h" in out.columns and out["track_duration_h"].notna().any():
        movie_max = out.groupby("movie")["track_duration_h"].transform("max").astype(float)
    else:
        movie_max = out.groupby("movie")["pred_budding_span_h"].transform("max").astype(float)

    out["movie_max_track_duration_h"] = movie_max
    denom = movie_max.replace(0, np.nan)
    out["relative_track_lifespan"] = (cell_dur / denom).clip(0, 1)
    # Span can exceed segmentation track when assignments outlive broken cell tracks.
    out["reliable_track_duration_h"] = np.maximum.reduce(
        [cell_dur.to_numpy(), span_h.to_numpy(), np.full(len(out), min_h)]
    )
    out["relative_budding_span"] = (span_h / denom).clip(0, 1)
    if "n_pred_events" in out.columns:
        out["pred_buds_per_hour_reliable"] = out["n_pred_events"] / out["reliable_track_duration_h"].replace(0, np.nan)
    return out


def build_mother_label_free_features(
    event_summary: pd.DataFrame,
    *,
    cell_level_metrics: pd.DataFrame | None = None,
    frame_interval_min: float = 5.0,
) -> pd.DataFrame:
    """Aggregate label-free model/track features per predicted mother cell."""
    ev = event_summary.dropna(subset=["predicted_mother_cell_id"]).copy()
    if ev.empty:
        return pd.DataFrame()

    pred_buds = extract_pred_mother_bud_frames(ev)
    halflife = mother_mean_budding_halflife(pred_buds, frame_interval_min=frame_interval_min)
    halflife = halflife.rename(
        columns={
            "n_buds": "n_pred_buds_halflife",
            "n_intervals": "n_pred_intervals",
            "mean_budding_halflife_h": "pred_mean_halflife_h",
            "median_budding_halflife_h": "pred_median_halflife_h",
        }
    )
    stab = mother_halflife_stability_metrics(pred_buds, frame_interval_min=frame_interval_min)
    stab = stab.rename(
        columns={
            "cv_interval_h": "pred_halflife_cv",
            "std_interval_h": "pred_halflife_std_h",
        }
    )[["movie", "mother_cell_id", "pred_halflife_cv", "pred_halflife_std_h"]]

    agg_rows: list[dict[str, Any]] = []
    for (movie, mother_id), g in ev.groupby(["movie", "predicted_mother_cell_id"], sort=False):
        margins = g["margin"].dropna() if "margin" in g.columns else pd.Series(dtype=float)
        mq = g["margin_quantile"].dropna() if "margin_quantile" in g.columns else pd.Series(dtype=float)
        nc = g["n_candidates"].dropna() if "n_candidates" in g.columns else pd.Series(dtype=float)
        rec: dict[str, Any] = {
            "movie": str(movie),
            "mother_cell_id": int(mother_id),
            "n_pred_events": int(len(g)),
            "mean_margin": float(margins.mean()) if len(margins) else float("nan"),
            "min_margin": float(margins.min()) if len(margins) else float("nan"),
            "median_margin": float(margins.median()) if len(margins) else float("nan"),
            "mean_margin_quantile": float(mq.mean()) if len(mq) else float("nan"),
            "mean_n_candidates": float(nc.mean()) if len(nc) else float("nan"),
        }
        tb = g["t_birth"].dropna().astype(int) if "t_birth" in g.columns else pd.Series(dtype=int)
        if len(tb) >= 1:
            span_frames = int(tb.max() - tb.min() + 1)
            rec["pred_budding_span_frames"] = span_frames
            rec["pred_budding_span_h"] = float(span_frames * frame_interval_min / 60.0)
        else:
            rec["pred_budding_span_frames"] = 0
            rec["pred_budding_span_h"] = 0.0
        for tier in ("Q50", "Q75", "Q90"):
            col = f"assigned_{tier}"
            if col in g.columns:
                rec[f"frac_assigned_{tier}"] = float(g[col].astype(int).mean())
            else:
                rec[f"frac_assigned_{tier}"] = float("nan")
        if "confidence_tier" in g.columns:
            rec["frac_confidence_not_below_Q50"] = float(
                (g["confidence_tier"].astype(str) != "below_Q50").mean()
            )
        agg_rows.append(rec)

    features = pd.DataFrame(agg_rows)
    features = features.merge(
        halflife,
        left_on=["movie", "mother_cell_id"],
        right_on=["movie", "mother_cell_id"],
        how="left",
    )
    features = features.merge(stab, on=["movie", "mother_cell_id"], how="left")

    if cell_level_metrics is not None and not cell_level_metrics.empty:
        clm = cell_level_metrics.rename(columns={"cell_id": "mother_cell_id"})
        keep = [
            c
            for c in (
                "movie",
                "mother_cell_id",
                "track_duration_h",
                "track_duration_frames",
                "n_budding_events_as_mother_all",
                "mean_inter_budding_interval_h_all",
            )
            if c in clm.columns
        ]
        features = features.merge(clm[keep], on=["movie", "mother_cell_id"], how="left")
        if "track_duration_h" in features.columns and "n_pred_events" in features.columns:
            dur = features["track_duration_h"].replace(0, np.nan)
            features["pred_buds_per_hour"] = features["n_pred_events"] / dur
        if "n_budding_events_as_mother_all" in features.columns and "track_duration_h" in features.columns:
            dur = features["track_duration_h"].replace(0, np.nan)
            features["model_buds_per_hour"] = features["n_budding_events_as_mother_all"] / dur

    features = _add_track_duration_context(features, frame_interval_min=frame_interval_min)

    features["mother_label"] = features.apply(
        lambda r: f"{r['movie']} cell {int(r['mother_cell_id'])}", axis=1
    )
    return features


def analyze_track_quality_predictability(
    mother_features: pd.DataFrame,
    mother_outcomes: pd.DataFrame,
    *,
    feature_cols: Sequence[str] | None = None,
) -> dict[str, Any]:
    """
    Test whether label-free features separate mothers with perfect recall/precision.

    Outcomes (``mother_outcomes``) require manual GT for evaluation; features do not.
    """
    from scipy import stats
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    merged = mother_outcomes.merge(mother_features, on=["movie", "mother_cell_id"], how="inner")
    merged = merged.loc[merged["n_gt"] > 0].copy()
    if merged.empty:
        return {"n_mothers": 0}

    if feature_cols is None:
        feature_cols = [
            c
            for c in merged.columns
            if c
            in (
                "n_pred_events",
                "mean_margin",
                "min_margin",
                "median_margin",
                "mean_margin_quantile",
                "mean_n_candidates",
                "frac_assigned_Q50",
                "frac_assigned_Q75",
                "frac_assigned_Q90",
                "frac_confidence_not_below_Q50",
                "pred_mean_halflife_h",
                "pred_median_halflife_h",
                "pred_halflife_cv",
                "pred_halflife_std_h",
                "track_duration_h",
                "track_duration_frames",
                "pred_buds_per_hour",
                "model_buds_per_hour",
                "mean_inter_budding_interval_h_all",
            )
        ]

    usable = [c for c in feature_cols if c in merged.columns]
    X = merged[usable].astype(float)
    X = X.fillna(X.median(numeric_only=True))
    valid_mask = X.notna().all(axis=1)
    merged = merged.loc[valid_mask].reset_index(drop=True)
    X = X.loc[valid_mask].reset_index(drop=True)

    merged["is_r1"] = merged["track_recall"] >= 1.0 - 1e-9
    merged["is_p1"] = merged["track_precision"] >= 1.0 - 1e-9
    merged["is_perfect"] = merged["is_r1"] & merged["is_p1"]

    out: dict[str, Any] = {
        "n_mothers": int(len(merged)),
        "n_r1": int(merged["is_r1"].sum()),
        "n_p1": int(merged["is_p1"].sum()),
        "n_perfect": int(merged["is_perfect"].sum()),
        "features_used": usable,
        "univariate_tests": {},
        "cv_auc": {},
    }

    for target, col in (
        ("recall_eq_1", "is_r1"),
        ("precision_eq_1", "is_p1"),
        ("perfect_rp", "is_perfect"),
    ):
        y = merged[col].astype(int)
        if y.nunique() < 2:
            out["cv_auc"][target] = {"error": "single_class"}
            continue

        group_tests: dict[str, Any] = {}
        pos = merged.loc[y == 1]
        neg = merged.loc[y == 0]
        for feat in usable:
            a = pos[feat].dropna()
            b = neg[feat].dropna()
            if len(a) < 3 or len(b) < 3:
                continue
            u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
            group_tests[feat] = {
                "median_pos": float(a.median()),
                "median_neg": float(b.median()),
                "mannwhitney_p": float(p_val),
                "significant_p05": bool(p_val < 0.05),
            }
        out["univariate_tests"][target] = group_tests

        n_pos, n_neg = int(y.sum()), int((~y.astype(bool)).sum())
        n_splits = min(5, n_pos, n_neg)
        if n_splits < 2:
            out["cv_auc"][target] = {"error": "too_few_per_class_for_cv"}
            continue
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]
        )
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=7)
        try:
            proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
            auc = float(roc_auc_score(y, proba))
            out["cv_auc"][target] = {
                "auc": auc,
                "n_splits": n_splits,
                "interpretation": "predictable" if auc >= 0.7 else "weak" if auc >= 0.6 else "not_predictable",
            }
            pipe.fit(X, y)
            coefs = dict(zip(usable, pipe.named_steps["clf"].coef_[0].tolist()))
            out.setdefault("logistic_coefficients", {})[target] = coefs
        except ValueError as exc:
            out["cv_auc"][target] = {"error": str(exc)}

    sig_features: dict[str, list[str]] = {}
    for target, tests in out.get("univariate_tests", {}).items():
        sig_features[target] = [
            f for f, t in tests.items() if t.get("significant_p05")
        ]
    out["significant_features_p05"] = sig_features
    return out


def compute_track_health_score(df: pd.DataFrame) -> pd.Series:
    """
    Label-free composite score: higher = healthier budding detection profile.

    Weights margin (confidence), rhythmic stability (low CV), modest bud count,
    and reasonable track length.
    """
    mm = df["min_margin"].fillna(0).clip(0, 1)
    cv = df["pred_halflife_cv"].copy()
    cv = cv.fillna(cv.median() if cv.notna().any() else 0.4).clip(0, 1.5)
    stability = (1 - cv / 1.5).clip(0, 1)
    bud_penalty = (1 - (df["n_pred_events"].astype(float) - 1).clip(0, 6) / 6)
    dur = df["track_duration_h"].astype(float)
    dur_cap = dur.quantile(0.9) if dur.notna().any() else 1.0
    dur_cap = max(float(dur_cap), 1.0)
    length_ok = (1 - (dur.fillna(dur_cap) / dur_cap).clip(0, 1))
    return 0.40 * mm + 0.30 * stability + 0.20 * bud_penalty + 0.10 * length_ok


def _strategy_metrics(sub: pd.DataFrame) -> dict[str, float]:
    cv = sub["pred_halflife_cv"].dropna()
    stable_frac = float((cv <= 0.35).mean()) if len(cv) else float("nan")
    return {
        "coverage": float(len(sub)),
        "mean_track_recall": float(sub["track_recall"].mean()),
        "mean_track_precision": float(sub["track_precision"].mean()),
        "mean_track_f1": float(sub["track_f1"].mean()),
        "frac_perfect": float(((sub["track_recall"] >= 1 - 1e-9) & (sub["track_precision"] >= 1 - 1e-9)).mean()),
        "frac_stable_budding": stable_frac,
        "median_min_margin": float(sub["min_margin"].median()),
    }


def plot_track_quality_dashboard(
    tracks: pd.DataFrame,
    *,
    model_name: str,
    out: Path,
    modest_coverage_target: float = 0.65,
) -> dict[str, Any]:
    """
    Visualize coverage / per-track accuracy / budding stability tradeoffs.

    Highlights a **modest coverage** operating point (~65% of mothers kept) that
    improves mean per-track accuracy and budding stability vs using all tracks.
    """
    df = tracks.loc[tracks["n_gt"] > 0].copy()
    if df.empty:
        return {}

    df["health_score"] = compute_track_health_score(df)
    df["stability_index"] = 1 - df["pred_halflife_cv"].fillna(df["pred_halflife_cv"].median()).clip(0, 1.5) / 1.5
    df["is_perfect"] = (df["track_recall"] >= 1 - 1e-9) & (df["track_precision"] >= 1 - 1e-9)
    df["is_stable"] = df["pred_halflife_cv"].fillna(np.inf) <= 0.35

    n_total = len(df)
    thresholds = np.linspace(df["health_score"].min(), df["health_score"].max(), 80)
    sweep_rows: list[dict[str, Any]] = []
    for thr in thresholds:
        sub = df.loc[df["health_score"] >= thr]
        if sub.empty:
            continue
        m = _strategy_metrics(sub)
        m["health_threshold"] = float(thr)
        m["coverage_frac"] = len(sub) / n_total
        sweep_rows.append(m)
    sweep = pd.DataFrame(sweep_rows)

    modest_idx = (sweep["coverage_frac"] - modest_coverage_target).abs().idxmin()
    modest_thr = float(sweep.loc[modest_idx, "health_threshold"])
    modest = df.loc[df["health_score"] >= modest_thr]
    high_thr = float(df["health_score"].quantile(1 - 0.35))
    high_conf = df.loc[df["health_score"] >= high_thr]
    all_m = _strategy_metrics(df)
    modest_m = _strategy_metrics(modest)
    high_m = _strategy_metrics(high_conf)

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.28)

    # (A) Stability vs per-track F1 — label-free x, GT accuracy y (evaluation only)
    ax1 = fig.add_subplot(gs[0, 0])
    sc = ax1.scatter(
        df["stability_index"],
        df["track_f1"],
        c=df["min_margin"],
        cmap="YlOrRd",
        s=42,
        alpha=0.75,
        edgecolors="white",
        linewidths=0.4,
    )
    ax1.scatter(
        modest["stability_index"],
        modest["track_f1"],
        facecolors="none",
        edgecolors="#2166AC",
        s=80,
        linewidths=1.5,
        label=f"Modest coverage (~{len(modest)/n_total:.0%})",
    )
    plt.colorbar(sc, ax=ax1, label="min margin")
    ax1.set_xlabel("Budding stability index (1 − normalized CV)")
    ax1.set_ylabel("Per-track F1 (eval vs GT)")
    ax1.set_title("Stability vs accuracy")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.set_xlim(-0.05, 1.05)
    ax1.set_ylim(-0.05, 1.05)

    # (B) Operating curve: coverage vs accuracy & stability
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(sweep["coverage_frac"], sweep["mean_track_f1"], color=PRED_COLOR, lw=2, label="Mean track F1")
    ax2.plot(sweep["coverage_frac"], sweep["mean_track_recall"], color=GT_COLOR, lw=1.5, ls="--", label="Mean recall")
    ax2.plot(sweep["coverage_frac"], sweep["mean_track_precision"], color="#555555", lw=1.5, ls=":", label="Mean precision")
    ax2.axvline(modest_coverage_target, color="#888888", ls=":", lw=1)
    ax2.scatter(
        [modest_m["coverage"] / n_total],
        [modest_m["mean_track_f1"]],
        s=120,
        c="#2166AC",
        zorder=5,
        label=f"Modest (~{modest_m['coverage']/n_total:.0%} cov.)",
    )
    ax2.set_xlabel("Coverage (fraction of mothers retained)")
    ax2.set_ylabel("Per-track accuracy")
    ax2.set_title("Coverage–accuracy tradeoff")
    ax2.legend(loc="lower left", fontsize=7)
    ax2.set_xlim(0, 1.05)
    ax2.set_ylim(0, 1.05)

    ax2b = ax2.twinx()
    ax2b.plot(
        sweep["coverage_frac"],
        sweep["frac_stable_budding"],
        color="#2CA02C",
        lw=1.5,
        alpha=0.8,
        label="Frac. stable budding",
    )
    ax2b.set_ylabel("Stable budding fraction (CV≤0.35)", color="#2CA02C", fontsize=9)
    ax2b.tick_params(axis="y", labelcolor="#2CA02C")
    ax2b.set_ylim(0, 1.05)

    # (C) Strategy comparison
    ax3 = fig.add_subplot(gs[1, 0])
    strategies = ["All mothers", f"Modest\n(~{len(modest)/n_total:.0%})", f"High conf.\n(~{len(high_conf)/n_total:.0%})"]
    metrics_pack = [all_m, modest_m, high_m]
    x = np.arange(len(strategies))
    w = 0.2
    ax3.bar(x - 1.5 * w, [m["mean_track_f1"] for m in metrics_pack], width=w, label="Track F1", color=PRED_COLOR)
    ax3.bar(x - 0.5 * w, [m["mean_track_recall"] for m in metrics_pack], width=w, label="Recall", color=GT_COLOR)
    ax3.bar(x + 0.5 * w, [m["mean_track_precision"] for m in metrics_pack], width=w, label="Precision", color="#888888")
    ax3.bar(x + 1.5 * w, [m["frac_stable_budding"] for m in metrics_pack], width=w, label="Stable budding", color="#2CA02C")
    ax3.set_xticks(x)
    ax3.set_xticklabels(strategies)
    ax3.set_ylim(0, 1.08)
    ax3.set_ylabel("Score / fraction")
    ax3.set_title("Strategies: coverage vs accuracy vs stability")
    ax3.legend(loc="upper right", fontsize=7, ncol=2)

    # (D) Label-free feature space — min margin vs n_pred
    ax4 = fig.add_subplot(gs[1, 1])
    colors = np.where(df["is_perfect"], "#2166AC", np.where(df["track_f1"] >= 0.75, PRED_COLOR, "#CCCCCC"))
    ax4.scatter(df["min_margin"], df["n_pred_events"], c=colors, s=45, alpha=0.8, edgecolors="white", linewidths=0.3)
    rect_x = [0.15, 1.0]
    rect_y = [0.5, 3.5]
    ax4.add_patch(
        plt.Rectangle(
            (rect_x[0], rect_y[0]),
            rect_x[1] - rect_x[0],
            rect_y[1] - rect_y[0],
            fill=False,
            edgecolor="#2166AC",
            linestyle="--",
            linewidth=2,
            label="Healthy zone",
        )
    )
    ax4.set_xlabel("Min assignment margin (label-free)")
    ax4.set_ylabel("Predicted buds on track")
    ax4.set_title("Label-free risk map")
    from matplotlib.lines import Line2D

    legend_elems = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2166AC", markersize=8, label="Perfect (r1,p1)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PRED_COLOR, markersize=8, label="F1 ≥ 0.75"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#CCCCCC", markersize=8, label="Other"),
    ]
    ax4.legend(handles=legend_elems, loc="upper right", fontsize=7)
    ax4.set_xlim(-0.02, 1.02)

    fig.suptitle(
        f"{model_name}: modest coverage · per-track accuracy · stable budding",
        fontsize=13,
        y=1.01,
    )
    safe = _safe_name(model_name)
    out_path = Path(out)
    if out_path.suffix != ".png":
        out_path = out_path / f"track_quality_dashboard_{safe}.png"
    _save(fig, out_path)

    # Combined multi-model summary if called externally — return metrics for JSON
    summary = {
        "modest_coverage_target": modest_coverage_target,
        "modest_health_threshold": modest_thr,
        "strategies": {
            "all_mothers": {k: v for k, v in all_m.items() if k != "coverage"},
            "modest_coverage": {
                **{k: v for k, v in modest_m.items() if k != "coverage"},
                "coverage_frac": len(modest) / n_total,
            },
            "high_confidence": {
                **{k: v for k, v in high_m.items() if k != "coverage"},
                "coverage_frac": len(high_conf) / n_total,
            },
        },
    }
    return summary


def plot_track_quality_summary_all_models(
    *,
    tracks_by_model: dict[str, pd.DataFrame],
    out: Path,
    modest_coverage_target: float = 0.65,
) -> None:
    """Single figure comparing modest-coverage strategy across models."""
    names = list(tracks_by_model.keys())
    if not names:
        return
    fig, axes = plt.subplots(1, 3, figsize=(4 * len(names), 4))
    if len(names) == 1:
        axes = [axes]

    for ax, name in zip(axes, names):
        df = tracks_by_model[name].loc[tracks_by_model[name]["n_gt"] > 0].copy()
        df["health_score"] = compute_track_health_score(df)
        n = len(df)
        thr = float(df["health_score"].quantile(1 - modest_coverage_target))
        modest = df.loc[df["health_score"] >= thr]
        bars = {
            "F1": [df["track_f1"].mean(), modest["track_f1"].mean()],
            "Stable": [
                (df["pred_halflife_cv"].dropna() <= 0.35).mean() if df["pred_halflife_cv"].notna().any() else 0,
                (modest["pred_halflife_cv"].dropna() <= 0.35).mean()
                if modest["pred_halflife_cv"].notna().any()
                else 0,
            ],
            "Perfect": [
                ((df["track_recall"] >= 1) & (df["track_precision"] >= 1)).mean(),
                ((modest["track_recall"] >= 1) & (modest["track_precision"] >= 1)).mean(),
            ],
        }
        x = np.arange(2)
        w = 0.25
        for i, (metric, vals) in enumerate(bars.items()):
            ax.bar(x + (i - 1) * w, vals, width=w, label=metric)
        ax.set_xticks(x)
        ax.set_xticklabels([f"All\n(n={n})", f"Modest\n(n={len(modest)})"])
        ax.set_ylim(0, 1.08)
        ax.set_title(name, fontsize=9)
        ax.set_ylabel("Mean / fraction")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(
        f"Modest coverage (~{modest_coverage_target:.0%}): accuracy & stability gain",
        y=1.02,
    )
    _save(fig, out)


def write_track_quality_prediction_report(
    *,
    out_dir: Path,
    labelled_csv: Path,
    event_summary_by_model: dict[str, pd.DataFrame],
    cell_level_by_model: dict[str, pd.DataFrame] | None = None,
    frame_interval_min: float = 5.0,
    frame_tolerance: int = 1,
) -> dict[str, Any]:
    """Run track-quality predictability analysis for each model."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gt = extract_gt_mother_bud_frames(Path(labelled_csv))
    report: dict[str, Any] = {}
    out_json = out_dir / "track_quality_prediction.json"
    if out_json.is_file():
        report = json.loads(out_json.read_text(encoding="utf-8"))

    for name, ev in event_summary_by_model.items():
        pred = extract_pred_mother_bud_frames(ev)
        outcomes = per_mother_frame_match_stats(gt, pred, max_dt=frame_tolerance)
        clm = (cell_level_by_model or {}).get(name)
        features = build_mother_label_free_features(
            ev, cell_level_metrics=clm, frame_interval_min=frame_interval_min
        )
        analysis = analyze_track_quality_predictability(features, outcomes)
        merged = outcomes.merge(features, on=["movie", "mother_cell_id"], how="inner")
        merged = merged.loc[merged["n_gt"] > 0]
        safe = _safe_name(name)
        merged.to_csv(out_dir / f"track_quality_features_{safe}.csv", index=False)
        dash = plot_track_quality_dashboard(
            merged,
            model_name=name,
            out=out_dir / f"track_quality_dashboard_{safe}.png",
        )
        analysis["dashboard"] = dash
        report[name] = analysis

    tracks_by_model = {}
    for name in event_summary_by_model:
        safe = _safe_name(name)
        p = out_dir / f"track_quality_features_{safe}.csv"
        if p.is_file():
            tracks_by_model[name] = pd.read_csv(p)
    if tracks_by_model:
        plot_track_quality_summary_all_models(
            tracks_by_model=tracks_by_model,
            out=out_dir / "track_quality_strategy_comparison.png",
        )

    (out_dir / "track_quality_prediction.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report
