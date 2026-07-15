#!/usr/bin/env python3
"""Data-driven stable-v3 pruning analysis from LOMO experiment outputs.

Builds nested feature sets (default sizes 5, 10, 15, 20) from coefficient stability
and feature validity, plus optional LOMO validation on a labelled candidate table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from mother_assignment.models.feature_sets import FEATURE_SETS, get_feature_set

DEFAULT_BASELINE = "bio_core_8"
DEFAULT_FULL = "stable_features_v3"
DEFAULT_MODEL = "pairwise_logreg"
DEFAULT_PRUNE_SIZES: tuple[int, ...] = (5, 10, 15, 20)

REDUNDANCY_GROUPS: tuple[tuple[str, ...], ...] = (
    ("early_bud_overlap_mean", "early_bud_overlap_max", "early_bud_overlap_positive_fraction"),
    ("lifetime_bud_overlap_mean", "lifetime_bud_overlap_max", "lifetime_bud_overlap_positive_fraction"),
    (
        "birth_boundary_distance_norm",
        "early_boundary_distance_mean_norm",
        "early_boundary_distance_min_norm",
    ),
    ("line_of_sight_blocked_fraction", "line_of_sight_clear_fraction"),
    ("neck_corridor_ease_mean", "neck_corridor_ease_max"),
    ("mother_age_norm", "candidate_too_young_penalty"),
    ("candidate_area_birth_norm", "candidate_area_plausibility"),
)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _event_top1_table(predictions: pd.DataFrame) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame()
    labelled = predictions[predictions["event_has_manual"] == 1].copy()
    top1 = labelled.loc[labelled["pred_rank"] == 1].copy()
    if top1.empty:
        return pd.DataFrame()
    cols = [
        "movie",
        "event_id",
        "test_movie",
        "t_birth",
        "manual_mother_cell_id",
        "candidate_cell_id",
        "model_score",
        "is_manual_mother",
    ]
    present = [c for c in cols if c in top1.columns]
    out = top1[present].rename(
        columns={
            "candidate_cell_id": "predicted_cell_id",
            "is_manual_mother": "top1_correct",
        }
    )
    out["top1_correct"] = pd.to_numeric(out["top1_correct"], errors="coerce").fillna(0).astype(int)
    return out.drop_duplicates(subset=["movie", "event_id"], keep="first")


def build_error_recovery_table(
    *,
    run_root: Path,
    baseline_feature_set: str,
    full_feature_set: str,
    model: str,
) -> pd.DataFrame:
    base_pred = _read_csv(run_root / baseline_feature_set / model / "lomo_predictions.csv")
    full_pred = _read_csv(run_root / full_feature_set / model / "lomo_predictions.csv")
    base = _event_top1_table(base_pred)
    full = _event_top1_table(full_pred)
    if base.empty or full.empty:
        raise FileNotFoundError(
            f"Missing predictions under {run_root} for "
            f"{baseline_feature_set}/{model} or {full_feature_set}/{model}"
        )

    merged = base.merge(full, on=["movie", "event_id"], how="inner", suffixes=("_baseline", "_full"))
    merged["baseline_top1"] = merged["top1_correct_baseline"].astype(int)
    merged["full_top1"] = merged["top1_correct_full"].astype(int)

    def outcome(row: pd.Series) -> str:
        b, f = int(row["baseline_top1"]), int(row["full_top1"])
        if b and f:
            return "both_correct"
        if (not b) and f:
            return "recovered_by_full"
        if b and (not f):
            return "regressed_by_full"
        return "both_wrong"

    merged["outcome"] = merged.apply(outcome, axis=1)
    merged["same_prediction"] = (
        merged["predicted_cell_id_baseline"] == merged["predicted_cell_id_full"]
    ).astype(int)
    return merged.sort_values(["outcome", "movie", "event_id"]).reset_index(drop=True)


def _validity_mode_table(validity_dir: Path, mode: str) -> pd.DataFrame:
    path = validity_dir / f"feature_validity_{mode}.csv"
    df = _read_csv(path)
    if df.empty:
        all_modes = _read_csv(validity_dir / "feature_validity_all_modes.csv")
        if all_modes.empty or "competitor_mode" not in all_modes.columns:
            return df
        df = all_modes[all_modes["competitor_mode"] == mode].copy()
    keep = [
        "feature",
        "expected_direction",
        "manual_favoured_fraction",
        "mean_evidence_diff_manual_minus_competitor",
        "wilcoxon_p",
        "n_events",
    ]
    present = [c for c in keep if c in df.columns]
    out = df[present].copy()
    out = out.rename(
        columns={
            "manual_favoured_fraction": f"{mode}_manual_favoured_fraction",
            "mean_evidence_diff_manual_minus_competitor": f"{mode}_mean_evidence_diff",
            "wilcoxon_p": f"{mode}_wilcoxon_p",
        }
    )
    return out


def build_feature_scoring_table(
    *,
    run_root: Path,
    full_feature_set: str,
    model: str,
    baseline_feature_set: str = DEFAULT_BASELINE,
    sign_consistency_min: float = 0.83,
    validity_fraction_min: float = 0.55,
) -> pd.DataFrame:
    model_dir = run_root / full_feature_set / model
    validity_dir = run_root / full_feature_set / "feature_validity"
    coef_summary = _read_csv(model_dir / "coefficient_summary.csv")
    if coef_summary.empty:
        raise FileNotFoundError(f"Missing coefficient summary: {model_dir / 'coefficient_summary.csv'}")

    top_contact = _validity_mode_table(validity_dir, "top_contact_other")
    max_feature = _validity_mode_table(validity_dir, "max_feature")

    scoring = coef_summary.copy()
    if not top_contact.empty:
        scoring = scoring.merge(top_contact, on="feature", how="left")
    if not max_feature.empty:
        scoring = scoring.merge(max_feature, on="feature", how="left", suffixes=("", "_max"))

    scoring["abs_mean_coef"] = pd.to_numeric(scoring["mean"], errors="coerce").abs()
    scoring["sign_consistency"] = pd.to_numeric(scoring["sign_consistency"], errors="coerce")
    scoring["in_baseline"] = scoring["feature"].isin(set(get_feature_set(baseline_feature_set)))
    scoring["in_bio_robust_20"] = scoring["feature"].isin(set(FEATURE_SETS.get("bio_robust_20", [])))

    direction = scoring.get("expected_direction", pd.Series(index=scoring.index, dtype=object)).astype(str)
    mean_coef = pd.to_numeric(scoring["mean"], errors="coerce")
    sign_ok = (
        ((direction == "higher") & (mean_coef > 0))
        | ((direction == "lower") & (mean_coef < 0))
        | ((~direction.isin(["higher", "lower"])) & mean_coef.notna())
    )
    scoring["sign_matches_direction"] = sign_ok

    tc_frac = pd.to_numeric(scoring.get("top_contact_other_manual_favoured_fraction"), errors="coerce")
    mf_frac = pd.to_numeric(scoring.get("max_feature_manual_favoured_fraction"), errors="coerce")
    abs_coef_q3 = float(scoring["abs_mean_coef"].quantile(0.75)) if scoring["abs_mean_coef"].notna().any() else 0.0

    scoring["coef_stable"] = scoring["sign_consistency"] >= sign_consistency_min
    scoring["validity_strong"] = tc_frac >= validity_fraction_min
    scoring["coef_large"] = scoring["abs_mean_coef"] >= abs_coef_q3
    scoring["max_feature_only_signal"] = (tc_frac.fillna(0.0) < 0.45) & (mf_frac.fillna(0.0) >= 0.55)
    scoring["keep_candidate"] = (
        scoring["coef_stable"]
        & scoring["sign_matches_direction"]
        & (scoring["validity_strong"] | scoring["coef_large"])
        & ~scoring["max_feature_only_signal"]
    )
    scoring["prune_score"] = (
        scoring["abs_mean_coef"].fillna(0.0) * scoring["sign_consistency"].fillna(0.0)
        + 0.25 * tc_frac.fillna(0.0)
    )
    return scoring.sort_values("prune_score", ascending=False).reset_index(drop=True)


def _apply_redundancy_groups(scoring: pd.DataFrame, features: Sequence[str]) -> list[str]:
    score_lookup = scoring.set_index("feature")["prune_score"].to_dict()
    selected = list(features)
    for group in REDUNDANCY_GROUPS:
        group_present = [f for f in group if f in selected]
        if len(group_present) <= 1:
            continue
        keep = max(group_present, key=lambda f: score_lookup.get(f, float("-inf")))
        for f in group_present:
            if f != keep and f in selected:
                selected.remove(f)
    return selected


def build_ranked_pruned_feature_list(
    scoring: pd.DataFrame,
    *,
    max_size: int,
) -> list[str]:
    """Return a deduplicated ranked feature list up to ``max_size`` entries."""
    candidates = scoring.loc[scoring["keep_candidate"], "feature"].tolist()
    if len(candidates) < max_size:
        relaxed = scoring.loc[
            scoring["coef_stable"] & scoring["sign_matches_direction"],
            "feature",
        ].tolist()
        candidates = relaxed if len(relaxed) >= max_size else scoring["feature"].tolist()

    deduped = _apply_redundancy_groups(scoring, candidates)
    score_lookup = scoring.set_index("feature")["prune_score"].to_dict()
    deduped.sort(key=lambda f: score_lookup.get(f, float("-inf")), reverse=True)
    return deduped[:max_size]


def build_nested_pruned_sets(
    scoring: pd.DataFrame,
    *,
    sizes: Sequence[int],
) -> dict[int, list[str]]:
    """Nested prefixes of the ranked prune list (stable_pruned_5 ⊂ ... ⊂ stable_pruned_20)."""
    if not sizes:
        return {}
    max_size = max(sizes)
    ranked = build_ranked_pruned_feature_list(scoring, max_size=max_size)
    return {size: ranked[:size] for size in sorted(set(sizes))}


def feature_set_name(size: int) -> str:
    return f"stable_pruned_{size}"


def summarize_error_recovery(recovery: pd.DataFrame) -> dict[str, Any]:
    counts = recovery["outcome"].value_counts().to_dict()
    n = len(recovery)
    baseline_top1 = float(recovery["baseline_top1"].mean()) if n else float("nan")
    full_top1 = float(recovery["full_top1"].mean()) if n else float("nan")
    return {
        "n_events": n,
        "baseline_top1_rate": baseline_top1,
        "full_top1_rate": full_top1,
        "top1_delta_full_minus_baseline": full_top1 - baseline_top1,
        "outcome_counts": counts,
        "recovered_by_full": int(counts.get("recovered_by_full", 0)),
        "regressed_by_full": int(counts.get("regressed_by_full", 0)),
        "both_wrong": int(counts.get("both_wrong", 0)),
    }


def run_lomo_validation(
    *,
    candidates_csv: Path,
    feature_sets: Mapping[str, Sequence[str]],
    model: str,
    out_dir: Path,
    seed: int = 7,
) -> pd.DataFrame:
    """Train/evaluate LOMO for each named feature set; return ALL-movie summary rows."""
    from mother_assignment.models.evaluate import evaluate_lomo
    from mother_assignment.models.data import apply_candidate_filter, load_candidate_table, validate_candidate_table

    out_dir.mkdir(parents=True, exist_ok=True)
    original = load_candidate_table(candidates_csv)
    filtered = apply_candidate_filter(original, "none")

    rows: list[dict[str, Any]] = []
    for name, cols in feature_sets.items():
        feature_cols = get_feature_set(name, filtered.columns) if name in FEATURE_SETS else list(cols)
        if not feature_cols:
            feature_cols = [c for c in cols if c in filtered.columns]
        validate_candidate_table(filtered, feature_cols)
        _, summary, _ = evaluate_lomo(
            filtered,
            feature_cols,
            model_name=model,
            feature_set=name,
            candidate_filter="none",
            seed=seed,
        )
        all_row = summary[summary["test_movie"] == "ALL"].copy()
        if all_row.empty:
            continue
        row = all_row.iloc[0].to_dict()
        row["n_features"] = len(feature_cols)
        row["features"] = ", ".join(feature_cols)
        rows.append(row)
        model_out = out_dir / name / model
        model_out.mkdir(parents=True, exist_ok=True)
        summary.to_csv(model_out / "lomo_summary.csv", index=False)

    return pd.DataFrame(rows)


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_empty_"
    view = df.copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "n/a")
    headers = list(view.columns)
    rows = [[str(view.iloc[i][c]) for c in headers] for i in range(len(view))]
    sep = ["---"] * len(headers)
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def write_markdown_summary(
    *,
    out_path: Path,
    recovery_summary: Mapping[str, Any],
    scoring: pd.DataFrame,
    pruned_sets: Mapping[int, Sequence[str]],
    lomo_curve: pd.DataFrame | None,
    baseline_feature_set: str,
    full_feature_set: str,
    model: str,
) -> None:
    lines = [
        "# Stable v3 data-driven pruning analysis",
        "",
        f"Baseline: `{baseline_feature_set}` | Full: `{full_feature_set}` | Model: `{model}`",
        "",
        "## Error recovery (event-level Top-1)",
        "",
        f"- Events: {recovery_summary['n_events']}",
        f"- Baseline Top-1: {recovery_summary['baseline_top1_rate']:.1%}",
        f"- Full Top-1: {recovery_summary['full_top1_rate']:.1%}",
        f"- Delta: {recovery_summary['top1_delta_full_minus_baseline']:+.1%}",
        f"- Recovered by full: **{recovery_summary['recovered_by_full']}**",
        f"- Regressed: {recovery_summary['regressed_by_full']}",
        f"- Both wrong: {recovery_summary['both_wrong']}",
        "",
        "## Nested data-driven feature sets",
        "",
        "Each set is a prefix of the same ranked prune list (5 ⊂ 10 ⊂ 15 ⊂ 20).",
        "",
    ]
    for size in sorted(pruned_sets):
        name = feature_set_name(size)
        feats = pruned_sets[size]
        lines.extend([f"### `{name}` ({len(feats)} features)", "", "```python", f"{name.upper()} = ["])
        for feat in feats:
            lines.append(f'    "{feat}",')
        lines.extend(["]", "```", ""])

    if lomo_curve is not None and not lomo_curve.empty:
        lines.extend(["## LOMO size curve (ALL movies)", ""])
        show_cols = [
            c
            for c in [
                "feature_set",
                "n_features",
                "top1_accuracy",
                "top2_accuracy",
                "top3_accuracy",
                "candidate_recall",
            ]
            if c in lomo_curve.columns
        ]
        ordered = lomo_curve.sort_values("n_features")
        lines.append(_df_to_markdown(ordered[show_cols]))

    lines.extend(["", "## Top scored features (keep_candidate=1)", ""])
    show = scoring.loc[scoring["keep_candidate"]].head(30)
    if show.empty:
        lines.append("_No features passed keep_candidate filters._")
    else:
        cols = [
            "feature",
            "mean",
            "sign_consistency",
            "top_contact_other_manual_favoured_fraction",
            "prune_score",
            "in_baseline",
        ]
        present = [c for c in cols if c in show.columns]
        lines.append(_df_to_markdown(show[present]))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def register_pruned_sets_in_memory(pruned_sets: Mapping[int, Sequence[str]]) -> None:
    """Register generated sets in FEATURE_SETS for downstream LOMO calls in-process."""
    for size, feats in pruned_sets.items():
        FEATURE_SETS[feature_set_name(size)] = list(feats)


def run_analysis(
    *,
    run_root: Path,
    out_dir: Path,
    baseline_feature_set: str = DEFAULT_BASELINE,
    full_feature_set: str = DEFAULT_FULL,
    model: str = DEFAULT_MODEL,
    prune_sizes: Sequence[int] = DEFAULT_PRUNE_SIZES,
    candidates_csv: Path | None = None,
    run_lomo: bool = False,
    seed: int = 7,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    recovery = build_error_recovery_table(
        run_root=run_root,
        baseline_feature_set=baseline_feature_set,
        full_feature_set=full_feature_set,
        model=model,
    )
    recovery.to_csv(out_dir / "error_recovery_events.csv", index=False)

    scoring = build_feature_scoring_table(
        run_root=run_root,
        full_feature_set=full_feature_set,
        model=model,
        baseline_feature_set=baseline_feature_set,
    )
    scoring.to_csv(out_dir / "feature_scoring.csv", index=False)

    pruned_sets = build_nested_pruned_sets(scoring, sizes=prune_sizes)
    register_pruned_sets_in_memory(pruned_sets)

    sets_payload = {
        "source_run_root": str(run_root),
        "baseline_feature_set": baseline_feature_set,
        "full_feature_set": full_feature_set,
        "model": model,
        "prune_sizes": list(prune_sizes),
        "n_keep_candidates": int(scoring["keep_candidate"].sum()),
        "feature_sets": {feature_set_name(k): list(v) for k, v in pruned_sets.items()},
    }
    (out_dir / "stable_pruned_sets.json").write_text(json.dumps(sets_payload, indent=2), encoding="utf-8")
    for size, feats in pruned_sets.items():
        name = feature_set_name(size)
        payload = {**sets_payload, "feature_set_name": name, "target_size": size, "features": list(feats)}
        (out_dir / f"{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    recovery_summary = summarize_error_recovery(recovery)
    (out_dir / "error_recovery_summary.json").write_text(json.dumps(recovery_summary, indent=2), encoding="utf-8")

    lomo_curve = None
    if run_lomo and candidates_csv is not None:
        lomo_sets = {feature_set_name(s): pruned_sets[s] for s in sorted(pruned_sets)}
        lomo_curve = run_lomo_validation(
            candidates_csv=candidates_csv,
            feature_sets=lomo_sets,
            model=model,
            out_dir=out_dir / "lomo_validation",
            seed=seed,
        )
        if not lomo_curve.empty:
            lomo_curve.to_csv(out_dir / "lomo_size_curve.csv", index=False)

    write_markdown_summary(
        out_path=out_dir / "STABLE_PRUNED_ANALYSIS.md",
        recovery_summary=recovery_summary,
        scoring=scoring,
        pruned_sets=pruned_sets,
        lomo_curve=lomo_curve,
        baseline_feature_set=baseline_feature_set,
        full_feature_set=full_feature_set,
        model=model,
    )

    return {
        "recovery": recovery,
        "scoring": scoring,
        "pruned_sets": pruned_sets,
        "recovery_summary": recovery_summary,
        "lomo_curve": lomo_curve,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline-feature-set", default=DEFAULT_BASELINE)
    parser.add_argument("--full-feature-set", default=DEFAULT_FULL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prune-size", type=int, action="append", dest="prune_sizes")
    parser.add_argument("--candidates", type=Path, default=None, help="Labelled candidate CSV for LOMO validation")
    parser.add_argument("--run-lomo", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prune_sizes = tuple(args.prune_sizes) if args.prune_sizes else DEFAULT_PRUNE_SIZES
    result = run_analysis(
        run_root=args.run_root,
        out_dir=args.out,
        baseline_feature_set=args.baseline_feature_set,
        full_feature_set=args.full_feature_set,
        model=args.model,
        prune_sizes=prune_sizes,
        candidates_csv=args.candidates,
        run_lomo=bool(args.run_lomo and args.candidates is not None),
        seed=args.seed,
    )
    summary = result["recovery_summary"]
    print(f"Wrote analysis to: {args.out}")
    print(
        f"Recovery: baseline={summary['baseline_top1_rate']:.1%} "
        f"full={summary['full_top1_rate']:.1%} "
        f"recovered={summary['recovered_by_full']} events"
    )
    for size in sorted(result["pruned_sets"]):
        name = feature_set_name(size)
        print(f"{name}: {', '.join(result['pruned_sets'][size])}")
    if result["lomo_curve"] is not None and not result["lomo_curve"].empty:
        print("\nLOMO size curve (Top-1):")
        for _, row in result["lomo_curve"].sort_values("n_features").iterrows():
            print(
                f"  {row['feature_set']} ({int(row['n_features'])}): "
                f"top1={float(row['top1_accuracy']):.1%} top2={float(row['top2_accuracy']):.1%}"
            )


if __name__ == "__main__":
    main()
