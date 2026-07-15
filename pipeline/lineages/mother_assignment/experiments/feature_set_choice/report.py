"""Generate markdown discussion summary from experiment outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _pct(x: float) -> str:
    if pd.isna(x):
        return "n/a"
    return f"{100.0 * float(x):.1f}%"


def _corr_line(corr_df: pd.DataFrame, x: str, y: str) -> str:
    row = corr_df[(corr_df["metric_x"] == x) & (corr_df["metric_y"] == y)]
    if row.empty:
        return f"- No correlation computed for `{x}` vs `{y}`."
    r = row.iloc[0]["spearman_r"]
    p = row.iloc[0]["spearman_p"]
    n = int(row.iloc[0]["n_features"])
    if pd.isna(r):
        return (
            f"- **{x}** vs **{y}**: not defined (degenerate or constant label-free proxy; n = {n})"
        )
    return (
        f"- **{x}** vs **{y}**: Spearman ρ = {float(r):+.3f} "
        f"(p = {float(p):.3g}, n = {n} features)"
    )


def write_summary(
    out_dir: Path,
    *,
    per_feature: pd.DataFrame,
    correlations: pd.DataFrame,
    feature_sets: pd.DataFrame,
    movie_selection: pd.DataFrame,
    movie_holdout: pd.DataFrame,
    movie_freq: pd.DataFrame,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "SUMMARY.md"

    curated = feature_sets[feature_sets["name"] == "ee_teacher_curated6"].iloc[0]
    margin_rel = feature_sets[feature_sets["name"] == "margin_top6_relative"]
    greedy_lf = feature_sets[feature_sets["name"] == "greedy_ee_label_free_all"]
    greedy_lab = feature_sets[feature_sets["name"] == "greedy_ee_labelled_all"]

    lines = [
        "# Feature-set choice without manual labels",
        "",
        "This report compares **label-free** feature selection proxies against the",
        "current `ee_teacher_curated6` set (chosen with manual-label validation).",
        "Manual labels appear only in **validation columns** — never in label-free selectors.",
        "",
        "## 1. Do large per-feature top-1/top-2 margins predict accuracy?",
        "",
        "Per feature, we rank candidates within each event and measure whether the",
        "top-1 value strictly beats the runner-up (label-free decisiveness). We then",
        "ask whether high label-free decisiveness correlates with manual top-1 accuracy",
        "on labelled events.",
        "",
        _corr_line(correlations, "frac_events_strict_margin", "standalone_top1_accuracy"),
        _corr_line(correlations, "median_raw_margin_strict", "standalone_top1_accuracy"),
        _corr_line(correlations, "frac_events_strict_margin", "frac_gt_favoured"),
        _corr_line(correlations, "median_relative_margin", "standalone_top1_accuracy"),
        "",
        "**Note:** on the `fair_adult_disk_pm1` shortlist, raw single-feature top-1/top-2",
        "margins are often tied (0% strict-margin events), so per-feature margin rank is",
        "degenerate. The actionable comparison is composed EE / ET performance (§2).",
        "",
        "Top features by label-free decisiveness (validation accuracy in parentheses):",
        "",
    ]

    top_margin = per_feature.sort_values("frac_events_strict_margin", ascending=False).head(8)
    for row in top_margin.itertuples():
        lines.append(
            f"- `{row.feature}`: strict-margin events = {_pct(row.frac_events_strict_margin)}, "
            f"standalone top-1 = {_pct(row.standalone_top1_accuracy)}"
        )

    lines.extend(
        [
            "",
            "Current ee6 members for comparison:",
            "",
        ]
    )
    ee6 = per_feature[per_feature["feature"].isin(curated["features"].split("|"))]
    for row in ee6.sort_values("feature").itertuples():
        lines.append(
            f"- `{row.feature}`: strict-margin events = {_pct(row.frac_events_strict_margin)}, "
            f"standalone top-1 = {_pct(row.standalone_top1_accuracy)}"
        )

    lines.extend(
        [
            "",
            "## 2. Does margin-based selection translate to EE and pseudo ET?",
            "",
            "| Feature set | Selection rule | EE top-1 | EE Q50 gated | ET LOMO Q50 | ET LOMO Q75 | Jaccard vs ee6 |",
            "|-------------|----------------|----------|--------------|-------------|-------------|----------------|",
        ]
    )
    for row in feature_sets.sort_values("ee_top1_all", ascending=False).itertuples():
        lines.append(
            f"| `{row.name}` | label-free / curated | {_pct(row.ee_top1_all)} | "
            f"{_pct(row.ee_gated_top1_q50)} | {_pct(row.pseudo_et_lomo_top1_q50)} | "
            f"{_pct(row.pseudo_et_lomo_top1_q75)} | {row.jaccard_vs_ee6:.2f} |"
        )

    lines.extend(
        [
            "",
            f"**Curated ee6 reference:** EE top-1 = {_pct(curated.ee_top1_all)}, "
            f"ET Q50 = {_pct(curated.pseudo_et_lomo_top1_q50)}, "
            f"ET Q75 = {_pct(curated.pseudo_et_lomo_top1_q75)}.",
            "",
        ]
    )

    if not margin_rel.empty:
        mr = margin_rel.iloc[0]
        lines.append(
            f"- Margin-top6 (relative): EE = {_pct(mr.ee_top1_all)}, "
            f"ET Q50 = {_pct(mr.pseudo_et_lomo_top1_q50)} — "
            + (
                "similar to ee6."
                if abs(float(mr.ee_top1_all) - float(curated.ee_top1_all)) < 0.03
                else "worse than ee6; per-feature margin rank does not recover the curated pack."
            )
        )
    if not greedy_lf.empty:
        gl = greedy_lf.iloc[0]
        lines.append(
            f"- Greedy EE (label-free): EE = {_pct(gl.ee_top1_all)}, "
            f"ET Q50 = {_pct(gl.pseudo_et_lomo_top1_q50)}, "
            f"Jaccard vs ee6 = {gl.jaccard_vs_ee6:.2f}."
        )
    if not greedy_lab.empty:
        gll = greedy_lab.iloc[0]
        lines.append(
            f"- Greedy EE (label-guided, leaky): EE = {_pct(gll.ee_top1_all)}, "
            f"ET Q50 = {_pct(gll.pseudo_et_lomo_top1_q50)} — upper bound if labels were used for selection."
        )

    lines.extend(
        [
            "",
            "## 3. Can ee6 be recovered from two movies?",
            "",
            "For each pair of movies we re-run greedy EE selection on **only those two movies**,",
            "then evaluate on the remaining four (LOMO on holdout movies for ET).",
            "",
        ]
    )

    if not movie_selection.empty:
        lf = movie_selection[movie_selection["method"] == "greedy_ee_label_free"]
        lines.append(
            f"- Label-free 2-movie selection: mean Jaccard vs ee6 = "
            f"{lf['jaccard_vs_ee6'].mean():.2f} "
            f"(min {lf['jaccard_vs_ee6'].min():.2f}, max {lf['jaccard_vs_ee6'].max():.2f})."
        )
        lines.append(
            f"- Mean overlap count: {lf['n_overlap_ee6'].mean():.1f} / 6 features."
        )

    if not movie_holdout.empty:
        hold_lf = movie_holdout[movie_holdout["method"] == "greedy_ee_label_free"]
        hold_ref = movie_holdout[movie_holdout["method"] == "ee_teacher_curated6_reference"]
        if not hold_lf.empty and not hold_ref.empty:
            lines.append(
                f"- Holdout EE top-1: 2-movie selected = {_pct(hold_lf['ee_top1_all'].mean())} "
                f"vs ee6 reference = {_pct(hold_ref['ee_top1_all'].mean())}."
            )
            lines.append(
                f"- Holdout ET Q50: 2-movie selected = {_pct(hold_lf['pseudo_et_lomo_top1_q50'].mean())} "
                f"vs ee6 reference = {_pct(hold_ref['pseudo_et_lomo_top1_q50'].mean())}."
            )
            lines.append(
                f"- Holdout ET Q75: 2-movie selected = {_pct(hold_lf['pseudo_et_lomo_top1_q75'].mean())} "
                f"vs ee6 reference = {_pct(hold_ref['pseudo_et_lomo_top1_q75'].mean())}."
            )

    if not movie_freq.empty:
        lines.extend(["", "Most frequent label-free 2-movie picks:", ""])
        total_pairs = int(movie_selection[movie_selection["method"] == "greedy_ee_label_free"].shape[0]) or 15
        for row in movie_freq.head(8).itertuples():
            ee6_tag = " (in ee6)" if row.in_ee6 else ""
            lines.append(
                f"- `{row.feature}`: selected in {row.times_selected_label_free}/"
                f"{total_pairs} pairs{ee6_tag}"
            )

    lines.extend(
        [
            "",
            "## 4. Discussion points for the thesis",
            "",
            "1. **Leakage:** the production `ee_teacher_curated6` was tuned with manual labels",
            "   (family winners + greedy EE top-1). Label-free margin rank is a principled",
            "   alternative but does not fully reproduce ee6 performance.",
            "2. **Margin ≠ accuracy:** high within-event decisiveness of a single feature does not",
            "   guarantee it helps the joint equal-energy ranker or pseudo-label student.",
            "3. **Movie generalization:** if 2-movie label-free selection overlaps ee6 and matches",
            "   holdout EE/ET, the feature set is likely stable across movies; low overlap suggests",
            "   movie-specific tuning.",
            "4. **Recommendation:** report ee6 as a manually validated compact set; use this module",
            "   to show label-free proxies are directionally useful but insufficient alone.",
            "",
            "## Output files",
            "",
            "- `per_feature_margin_vs_accuracy.csv`",
            "- `margin_accuracy_correlations.csv`",
            "- `feature_set_comparison.csv`",
            "- `movie_subset_selection.csv`",
            "- `movie_subset_holdout_eval.csv`",
            "- `movie_subset_feature_frequency.csv`",
        ]
    )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
