"""Error distribution analysis vs budding track cohorts (validation only)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from pipeline.experiments.crop_detail_threshold.model_diagnostics import (
    evaluate_bundle_predictions,
    format_markdown_table,
)
from pipeline.experiments.crop_detail_threshold.research_inference.validation import (
    apply_manual_labels_for_validation,
)


def _prev_interval_h(
    events: pd.DataFrame,
    *,
    movie: str,
    mother_id: int,
    t_birth: float,
    frame_interval_min: float,
) -> float:
    sub = events[
        (events["movie"] == movie) & (events["predicted_mother_cell_id"] == mother_id)
    ].dropna(subset=["t_birth"]).sort_values("t_birth")
    frames = sub["t_birth"].astype(int).tolist()
    if not np.isfinite(t_birth) or int(t_birth) not in frames:
        return float("nan")
    idx = frames.index(int(t_birth))
    if idx == 0:
        return float("nan")
    dt = int(t_birth) - frames[idx - 1]
    return float(dt * frame_interval_min / 60.0)


def _fisher_or_p(table: pd.DataFrame) -> tuple[float, float]:
    if table.shape != (2, 2):
        return float("nan"), float("nan")
    odds, p = stats.fisher_exact(table.to_numpy())
    return float(odds), float(p)


def analyze_error_distribution(
    ranked: pd.DataFrame,
    *,
    labelled_csv: Any,
    cell_tracks: pd.DataFrame,
    events: pd.DataFrame,
    frequent_track_keys: set[tuple[str, int]],
    longest_track_keys: set[tuple[str, int]],
    frequent_intervals: pd.DataFrame,
    frame_interval_min: float,
) -> dict[str, Any]:
    """Build error-distribution tables and significance tests when labels are available."""
    labelled = apply_manual_labels_for_validation(ranked, labelled_csv)
    if labelled["event_has_manual"].sum() == 0:
        return {"available": False}

    diag = evaluate_bundle_predictions(labelled)
    ev = diag.events_with_margins.copy()
    ev = ev.merge(
        events[
            [
                "movie",
                "event_id",
                "confidence_tier",
                "margin",
                "predicted_mother_cell_id",
                "t_birth",
            ]
        ],
        on=["movie", "event_id"],
        how="left",
    )
    ev["is_error"] = ev["top1_correct"] == 0
    ev = ev.merge(
        cell_tracks.rename(columns={"cell_id": "predicted_mother_cell_id"}),
        on=["movie", "predicted_mother_cell_id"],
        how="left",
        suffixes=("", "_trk"),
    )
    ev["on_frequent_budding_track"] = ev.apply(
        lambda r: (str(r["movie"]), int(r["predicted_mother_cell_id"])) in frequent_track_keys
        if pd.notna(r["predicted_mother_cell_id"])
        else False,
        axis=1,
    )
    ev["on_longest_budding_track"] = ev.apply(
        lambda r: (str(r["movie"]), int(r["predicted_mother_cell_id"])) in longest_track_keys
        if pd.notna(r["predicted_mother_cell_id"])
        else False,
        axis=1,
    )
    ev["mother_bud_bucket"] = pd.cut(
        ev["n_budding_events_as_mother_all"].fillna(0),
        bins=[-0.1, 0, 1, 2, 3, 100],
        labels=["0 buds", "1 bud", "2 buds", "3 buds", "4+ buds"],
    )

    n_errors = int(ev["is_error"].sum())
    n_events = int(len(ev))

    by_tier = (
        ev.groupby("confidence_tier", as_index=False)
        .agg(n_events=("event_id", "count"), n_errors=("is_error", "sum"), error_rate=("is_error", "mean"))
        .sort_values("error_rate", ascending=False)
    )
    chi_tier, p_tier, _, _ = stats.chi2_contingency(pd.crosstab(ev["confidence_tier"], ev["is_error"]))

    by_movie = (
        ev.groupby("movie", as_index=False)
        .agg(n_events=("event_id", "count"), n_errors=("is_error", "sum"), error_rate=("is_error", "mean"))
        .assign(error_rate_enrichment=lambda d: d["error_rate"] / ev["is_error"].mean())
    )
    chi_movie, p_movie, _, _ = stats.chi2_contingency(pd.crosstab(ev["movie"], ev["is_error"]))

    by_mother_buds = (
        ev.groupby("mother_bud_bucket", observed=False)
        .agg(n_events=("event_id", "count"), n_errors=("is_error", "sum"), error_rate=("is_error", "mean"))
        .reset_index()
    )
    chi_buds, p_buds, _, _ = stats.chi2_contingency(pd.crosstab(ev["mother_bud_bucket"], ev["is_error"]))

    cohort_rows = []
    for label, col in [
        ("frequent_budding_4plus", "on_frequent_budding_track"),
        ("longest_budding_top15", "on_longest_budding_track"),
    ]:
        sub = ev[ev[col]]
        rest = ev[~ev[col]]
        table = pd.crosstab(ev[col], ev["is_error"])
        odds, p_fisher = _fisher_or_p(table)
        cohort_rows.append(
            {
                "cohort": label,
                "n_events": int(len(sub)),
                "n_errors": int(sub["is_error"].sum()),
                "error_rate": float(sub["is_error"].mean()) if len(sub) else np.nan,
                "rest_n_events": int(len(rest)),
                "rest_n_errors": int(rest["is_error"].sum()),
                "rest_error_rate": float(rest["is_error"].mean()) if len(rest) else np.nan,
                "fisher_odds_ratio": odds,
                "fisher_p": p_fisher,
            }
        )
    by_cohort = pd.DataFrame(cohort_rows)

    margin_correct = ev.loc[~ev["is_error"], "margin"].dropna()
    margin_error = ev.loc[ev["is_error"], "margin"].dropna()
    _, p_margin = stats.mannwhitneyu(margin_correct, margin_error, alternative="two-sided")

    below_q50_table = pd.crosstab(ev["confidence_tier"] == "below_Q50", ev["is_error"])
    odds_below, p_below = _fisher_or_p(below_q50_table)

    true_mother = labelled[labelled["is_manual_mother"] == 1][
        ["movie", "event_id", "candidate_cell_id"]
    ].rename(columns={"candidate_cell_id": "true_mother_cell_id"})
    err = ev[ev["is_error"]].merge(true_mother, on=["movie", "event_id"], how="left")
    tr = diag.per_track_reliability.copy()
    cid_col = "candidate_cell_id" if "candidate_cell_id" in tr.columns else tr.columns[1]
    ur_cells = set(
        zip(
            tr.loc[tr["track_error_type"] == "under_recovered_true_mother", "movie"],
            tr.loc[tr["track_error_type"] == "under_recovered_true_mother", cid_col],
        )
    )
    err["true_mother_under_recovered"] = err.apply(
        lambda r: (str(r["movie"]), int(r["true_mother_cell_id"])) in ur_cells
        if pd.notna(r["true_mother_cell_id"])
        else False,
        axis=1,
    )

    mechanism = pd.DataFrame(
        [
            {
                "metric": "n_errors",
                "value": n_errors,
            },
            {
                "metric": "error_rate",
                "value": float(ev["is_error"].mean()),
            },
            {
                "metric": "errors_below_Q50",
                "value": int((err["confidence_tier"] == "below_Q50").sum()),
            },
            {
                "metric": "errors_predicted_mother_1_bud",
                "value": int((err["n_budding_events_as_mother_all"] == 1).sum()),
            },
            {
                "metric": "errors_on_frequent_budding_track",
                "value": int(err["on_frequent_budding_track"].sum()),
            },
            {
                "metric": "errors_on_longest_budding_track",
                "value": int(err["on_longest_budding_track"].sum()),
            },
            {
                "metric": "errors_true_mother_under_recovered",
                "value": int(err["true_mother_under_recovered"].sum()),
            },
            {
                "metric": "chi2_confidence_tier_p",
                "value": float(p_tier),
            },
            {
                "metric": "chi2_mother_bud_count_p",
                "value": float(p_buds),
            },
            {
                "metric": "chi2_movie_p",
                "value": float(p_movie),
            },
            {
                "metric": "mannwhitney_margin_p",
                "value": float(p_margin),
            },
            {
                "metric": "fisher_below_Q50_odds_ratio",
                "value": odds_below,
            },
            {
                "metric": "fisher_below_Q50_p",
                "value": p_below,
            },
        ]
    )

    multi = ev[ev["n_budding_events_as_mother_all"] >= 2].copy()
    multi["prev_interval_h"] = multi.apply(
        lambda r: _prev_interval_h(
            events,
            movie=str(r["movie"]),
            mother_id=int(r["predicted_mother_cell_id"]),
            t_birth=float(r["t_birth"]),
            frame_interval_min=frame_interval_min,
        ),
        axis=1,
    )
    err_prev = multi.loc[multi["is_error"], "prev_interval_h"].dropna()
    ok_prev = multi.loc[~multi["is_error"], "prev_interval_h"].dropna()
    pool = (
        frequent_intervals["inter_budding_interval_h"].dropna()
        if not frequent_intervals.empty and "inter_budding_interval_h" in frequent_intervals.columns
        else pd.Series(dtype=float)
    )
    interval_rows = []
    if len(err_prev):
        interval_rows.append(
            {
                "group": "error_events_multi_bud_mother",
                "n_intervals": int(len(err_prev)),
                "mean_interval_h": float(err_prev.mean()),
                "median_interval_h": float(err_prev.median()),
            }
        )
    if len(ok_prev):
        interval_rows.append(
            {
                "group": "correct_events_multi_bud_mother",
                "n_intervals": int(len(ok_prev)),
                "mean_interval_h": float(ok_prev.mean()),
                "median_interval_h": float(ok_prev.median()),
            }
        )
    if len(pool):
        interval_rows.append(
            {
                "group": "frequent_budding_track_pool",
                "n_intervals": int(len(pool)),
                "mean_interval_h": float(pool.mean()),
                "median_interval_h": float(pool.median()),
            }
        )
    interval_compare = pd.DataFrame(interval_rows)
    p_err_vs_ok = (
        float(stats.mannwhitneyu(err_prev, ok_prev, alternative="two-sided").pvalue)
        if len(err_prev) >= 3 and len(ok_prev) >= 3
        else float("nan")
    )
    p_err_vs_pool = (
        float(stats.mannwhitneyu(err_prev, pool, alternative="two-sided").pvalue)
        if len(err_prev) >= 3 and len(pool) >= 3
        else float("nan")
    )

    ur_tracks = tr[tr["track_error_type"] == "under_recovered_true_mother"].copy()
    if not ur_tracks.empty:
        ur_tracks = ur_tracks.rename(columns={cid_col: "cell_id"})
        ur_tracks = ur_tracks.merge(cell_tracks, on=["movie", "cell_id"], how="left")

    return {
        "available": True,
        "n_events": n_events,
        "n_errors": n_errors,
        "event_error_analysis": ev,
        "by_tier": by_tier,
        "by_movie": by_movie,
        "by_mother_buds": by_mother_buds,
        "by_cohort": by_cohort,
        "mechanism_summary": mechanism,
        "interval_comparison": interval_compare,
        "under_recovered_tracks": ur_tracks,
        "significance": {
            "chi2_confidence_tier_p": float(p_tier),
            "chi2_mother_bud_count_p": float(p_buds),
            "chi2_movie_p": float(p_movie),
            "mannwhitney_margin_p": float(p_margin),
            "fisher_frequent_budding_p": float(by_cohort.loc[by_cohort["cohort"] == "frequent_budding_4plus", "fisher_p"].iloc[0])
            if not by_cohort.empty
            else float("nan"),
            "fisher_longest_budding_p": float(
                by_cohort.loc[by_cohort["cohort"] == "longest_budding_top15", "fisher_p"].iloc[0]
            )
            if not by_cohort.empty
            else float("nan"),
            "fisher_below_Q50_p": float(p_below),
            "mannwhitney_prev_interval_error_vs_correct_p": p_err_vs_ok,
            "mannwhitney_prev_interval_error_vs_frequent_pool_p": p_err_vs_pool,
        },
    }


def format_error_analysis_report(error_result: dict[str, Any]) -> str:
    if not error_result.get("available"):
        return "_Error analysis requires labelled validation CSV._"

    lines = [
        f"- Labelled events: {error_result['n_events']}",
        f"- Top-1 errors: {error_result['n_errors']} ({100 * error_result['n_errors'] / max(error_result['n_events'], 1):.1f}%)",
        "",
        "### Errors by confidence tier",
        format_markdown_table(error_result["by_tier"], max_rows=10),
        "",
        "### Errors by predicted-mother bud count",
        format_markdown_table(error_result["by_mother_buds"], max_rows=10),
        "",
        "### Errors on budding track cohorts",
        format_markdown_table(error_result["by_cohort"], max_rows=10),
        "",
        "### Error mechanism summary",
        format_markdown_table(error_result["mechanism_summary"], max_rows=20),
        "",
        "### Inter-bud interval at errors vs correct (multi-bud mothers)",
        format_markdown_table(error_result["interval_comparison"], max_rows=10),
    ]
    sig = error_result.get("significance", {})
    if sig:
        lines.extend(
            [
                "",
                "### Significance tests",
                f"- Confidence tier vs error (chi²): p={sig.get('chi2_confidence_tier_p', float('nan')):.4g}",
                f"- Mother bud count vs error (chi²): p={sig.get('chi2_mother_bud_count_p', float('nan')):.4g}",
                f"- Margin correct vs error (Mann-Whitney): p={sig.get('mannwhitney_margin_p', float('nan')):.4g}",
                f"- Frequent budding track vs rest (Fisher): p={sig.get('fisher_frequent_budding_p', float('nan')):.4g}",
                f"- Longest budding track vs rest (Fisher): p={sig.get('fisher_longest_budding_p', float('nan')):.4g}",
                f"- Prev interval error vs correct (Mann-Whitney): p={sig.get('mannwhitney_prev_interval_error_vs_correct_p', float('nan')):.4g}",
            ]
        )
    return "\n".join(lines)
