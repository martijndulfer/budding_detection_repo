"""Feature-set selection strategies (label-free and label-guided baselines)."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from mother_assignment.models.feature_sets import EE_TEACHER_CURATED_6, FEATURE_FAMILIES

from .margins import ee_teacher_median_margin, ee_teacher_top1_accuracy


def feature_family_map() -> dict[str, str]:
    out: dict[str, str] = {}
    for family, cols in FEATURE_FAMILIES.items():
        for col in cols:
            out[col] = family
    return out


def jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return float("nan")
    return float(len(sa & sb) / len(sa | sb))


def margin_top_k_diverse(
    summary: pd.DataFrame,
    *,
    k: int = 6,
    max_per_family: int = 2,
    margin_col: str = "median_relative_margin",
) -> list[str]:
    fam_map = feature_family_map()
    work = summary.copy()
    work[margin_col] = pd.to_numeric(work[margin_col], errors="coerce")
    work = work.sort_values(margin_col, ascending=False)
    selected: list[str] = []
    family_counts: dict[str, int] = {}
    for row in work.itertuples():
        feat = str(row.feature)
        family = fam_map.get(feat, "other")
        if family_counts.get(family, 0) >= max_per_family:
            continue
        selected.append(feat)
        family_counts[family] = family_counts.get(family, 0) + 1
        if len(selected) >= k:
            break
    return selected


def greedy_ee_teacher_labelled(
    df: pd.DataFrame,
    candidates: Sequence[str],
    *,
    target_k: int = 6,
) -> tuple[list[str], pd.DataFrame]:
    """Greedy EE selection using manual labels (leaky baseline)."""
    selected: list[str] = []
    remaining = [c for c in candidates if c in df.columns]
    log_rows: list[dict[str, object]] = []
    for step in range(1, target_k + 1):
        best_feat, best_score, prev_score = None, -1.0, ee_teacher_top1_accuracy(df, selected)
        for feat in remaining:
            score = ee_teacher_top1_accuracy(df, selected + [feat])
            if score > best_score:
                best_score, best_feat = score, feat
        if best_feat is None:
            break
        selected.append(best_feat)
        remaining.remove(best_feat)
        log_rows.append(
            {
                "step": step,
                "added_feature": best_feat,
                "ee_top1_accuracy": best_score,
                "marginal_gain": best_score - prev_score if step > 1 else best_score,
                "n_features": len(selected),
            }
        )
    return selected, pd.DataFrame(log_rows)


def greedy_ee_teacher_label_free(
    df: pd.DataFrame,
    candidates: Sequence[str],
    *,
    target_k: int = 6,
) -> tuple[list[str], pd.DataFrame]:
    """Greedy EE selection maximizing median within-event EE margin (no labels)."""
    selected: list[str] = []
    remaining = [c for c in candidates if c in df.columns]
    log_rows: list[dict[str, object]] = []
    for step in range(1, target_k + 1):
        best_feat, best_score, prev_score = None, -1.0, ee_teacher_median_margin(df, selected)
        for feat in remaining:
            score = ee_teacher_median_margin(df, selected + [feat])
            if score > best_score:
                best_score, best_feat = score, feat
        if best_feat is None:
            break
        selected.append(best_feat)
        remaining.remove(best_feat)
        log_rows.append(
            {
                "step": step,
                "added_feature": best_feat,
                "ee_median_margin": best_score,
                "marginal_gain": best_score - prev_score if step > 1 else best_score,
                "n_features": len(selected),
            }
        )
    return selected, pd.DataFrame(log_rows)


def selection_search_pool(
    summary: pd.DataFrame,
    *,
    k: int = 24,
    margin_col: str = "frac_events_strict_margin",
) -> list[str]:
    """Top-k features by label-free decisiveness for subset search."""
    work = summary.copy()
    work[margin_col] = pd.to_numeric(work[margin_col], errors="coerce")
    work["median_raw_margin_strict"] = pd.to_numeric(work["median_raw_margin_strict"], errors="coerce")
    work = work.sort_values([margin_col, "median_raw_margin_strict"], ascending=[False, False])
    return [str(f) for f in work["feature"].head(k)]


def family_winner_pool_label_free(
    summary: pd.DataFrame,
    *,
    margin_col: str = "frac_events_strict_margin",
) -> list[str]:
    """One feature per family by label-free margin (non-leaky pool)."""
    fam_map = feature_family_map()
    work = summary.copy()
    work[margin_col] = pd.to_numeric(work[margin_col], errors="coerce")
    winners: list[str] = []
    for family in sorted(set(fam_map.values())):
        feats = [f for f, fam in fam_map.items() if fam == family and f in set(work["feature"])]
        sub = work[work["feature"].isin(feats)].sort_values(margin_col, ascending=False)
        if not sub.empty:
            winners.append(str(sub.iloc[0]["feature"]))
    return winners


def family_winner_pool(
    summary: pd.DataFrame,
    *,
    accuracy_col: str = "standalone_top1_accuracy",
) -> list[str]:
    """One best feature per family by labelled accuracy (leaky family-winner step)."""
    fam_map = feature_family_map()
    work = summary.copy()
    work[accuracy_col] = pd.to_numeric(work[accuracy_col], errors="coerce")
    winners: list[str] = []
    for family in sorted(set(fam_map.values())):
        feats = [f for f, fam in fam_map.items() if fam == family and f in set(work["feature"])]
        sub = work[work["feature"].isin(feats)].sort_values(accuracy_col, ascending=False)
        if not sub.empty:
            winners.append(str(sub.iloc[0]["feature"]))
    return winners


def build_feature_sets(
    summary: pd.DataFrame,
    pool: Sequence[str],
    *,
    labelled_df: pd.DataFrame,
    label_free_df: pd.DataFrame,
) -> dict[str, list[str]]:
    margin_top6_rel = margin_top_k_diverse(summary, k=6, margin_col="frac_events_strict_margin")
    margin6_raw = margin_top_k_diverse(summary, k=6, margin_col="median_raw_margin_strict")
    greedy_labelled, _ = greedy_ee_teacher_labelled(labelled_df, pool, target_k=6)
    greedy_label_free, _ = greedy_ee_teacher_label_free(label_free_df, pool, target_k=6)
    family_pool = family_winner_pool(summary)
    greedy_family_labelled, _ = greedy_ee_teacher_labelled(labelled_df, family_pool, target_k=6)
    greedy_family_label_free, _ = greedy_ee_teacher_label_free(label_free_df, family_pool, target_k=6)

    return {
        "ee_teacher_curated6": list(EE_TEACHER_CURATED_6),
        "margin_top6_relative": margin_top6_rel,
        "margin_top6_raw": margin6_raw,
        "greedy_ee_labelled_all": greedy_labelled,
        "greedy_ee_label_free_all": greedy_label_free,
        "greedy_ee_labelled_family_pool": greedy_family_labelled,
        "greedy_ee_label_free_family_pool": greedy_family_label_free,
    }
