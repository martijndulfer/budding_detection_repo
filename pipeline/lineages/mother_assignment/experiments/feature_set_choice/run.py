"""Orchestrate label-free feature-set choice experiments."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from scipy import stats

from mother_assignment.models.feature_sets import EE_TEACHER_CURATED_6

from .data import load_eval_tables
from .evaluate import evaluate_feature_set
from .margins import (
    candidate_feature_pool,
    per_feature_margin_summary,
    register_deriv_normalization,
)
from .movie_subsets import run_movie_subset_experiment
from .report import write_summary
from .selection import build_feature_sets, selection_search_pool


def _spearman_table(df: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for x, y in pairs:
        sub = df[[x, y]].dropna()
        if len(sub) < 3 or sub[x].nunique() < 2 or sub[y].nunique() < 2:
            rows.append(
                {
                    "metric_x": x,
                    "metric_y": y,
                    "spearman_r": float("nan"),
                    "spearman_p": float("nan"),
                    "n_features": len(sub),
                }
            )
            continue
        r, p = stats.spearmanr(sub[x], sub[y])
        rows.append(
            {
                "metric_x": x,
                "metric_y": y,
                "spearman_r": float(r),
                "spearman_p": float(p),
                "n_features": len(sub),
            }
        )
    return pd.DataFrame(rows)


def run_experiment(
    *,
    out_dir: Path,
    skip_movie_subsets: bool = False,
    n_select_movies: int = 2,
    include_et_holdout: bool = False,
    skip_feature_set_eval: bool = False,
) -> Path:
    register_deriv_normalization()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    labelled_df, pseudo_df = load_eval_tables()
    pool = candidate_feature_pool(pseudo_df.columns, sample_df=pseudo_df)

    per_feature_path = out_dir / "per_feature_margin_vs_accuracy.csv"
    if per_feature_path.is_file() and skip_feature_set_eval and skip_movie_subsets:
        per_feature = pd.read_csv(per_feature_path)
        print(f"Loaded cached per-feature table ({len(per_feature)} rows)", flush=True)
    else:
        print(f"Computing per-feature margins for {len(pool)} features ...", flush=True)
        per_feature = per_feature_margin_summary(pseudo_df, pool)
        per_feature.to_csv(per_feature_path, index=False)


    corr_pairs = [
        ("frac_events_strict_margin", "standalone_top1_accuracy"),
        ("median_raw_margin_strict", "standalone_top1_accuracy"),
        ("frac_events_strict_margin", "frac_gt_favoured"),
        ("median_relative_margin", "standalone_top1_accuracy"),
    ]
    correlations_path = out_dir / "margin_accuracy_correlations.csv"
    if correlations_path.is_file() and skip_feature_set_eval:
        correlations = pd.read_csv(correlations_path)
    else:
        correlations = _spearman_table(per_feature, corr_pairs)
        correlations.to_csv(correlations_path, index=False)

    feature_sets_path = out_dir / "feature_set_comparison.csv"
    if skip_feature_set_eval and feature_sets_path.is_file():
        feature_sets = pd.read_csv(feature_sets_path)
    else:
        feature_set_map = build_feature_sets(
            per_feature,
            pool,
            labelled_df=labelled_df,
            label_free_df=pseudo_df,
        )
        (out_dir / "feature_sets.json").write_text(json.dumps(feature_set_map, indent=2), encoding="utf-8")

        fs_rows: list[dict[str, object]] = []
        for name, feats in feature_set_map.items():
            print(f"Evaluating feature set: {name} ...", flush=True)
            row = evaluate_feature_set(
                name,
                feats,
                labelled_df=labelled_df,
                pseudo_df=pseudo_df,
                reference_set=EE_TEACHER_CURATED_6,
            )
            fs_rows.append(row)
            print(
                f"  EE={row['ee_top1_all']:.1%}  ET Q50={row['pseudo_et_lomo_top1_q50']:.1%}  "
                f"ET Q75={row['pseudo_et_lomo_top1_q75']:.1%}",
                flush=True,
            )
        feature_sets = pd.DataFrame(fs_rows).sort_values("ee_top1_all", ascending=False)
        feature_sets.to_csv(feature_sets_path, index=False)

    print(f"Loaded {len(labelled_df)} labelled rows, {len(pseudo_df)} pseudo rows", flush=True)

    movie_selection = pd.DataFrame()
    movie_holdout = pd.DataFrame()
    movie_freq = pd.DataFrame()
    if not skip_movie_subsets:
        print(f"\nRunning {n_select_movies}-movie subset experiment ...", flush=True)
        movie_selection, movie_holdout, movie_freq = run_movie_subset_experiment(
            labelled_df=labelled_df,
            pseudo_df=pseudo_df,
            pool=pool,
            n_select_movies=n_select_movies,
            include_pseudo_et_holdout=include_et_holdout,
            selection_pool=selection_search_pool(per_feature),
        )
        movie_selection.to_csv(out_dir / "movie_subset_selection.csv", index=False)
        movie_holdout.to_csv(out_dir / "movie_subset_holdout_eval.csv", index=False)
        movie_freq.to_csv(out_dir / "movie_subset_feature_frequency.csv", index=False)

    summary_path = write_summary(
        out_dir,
        per_feature=per_feature,
        correlations=correlations,
        feature_sets=feature_sets,
        movie_selection=movie_selection,
        movie_holdout=movie_holdout,
        movie_freq=movie_freq,
    )

    elapsed = time.perf_counter() - t0
    print(f"\nDone in {elapsed:.0f}s. Summary: {summary_path}")
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Label-free feature-set choice experiments (margin proxies vs ee6)."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("figures/mother_assignment_feature_families/generated/feature_set_choice"),
    )
    parser.add_argument("--skip-movie-subsets", action="store_true")
    parser.add_argument("--skip-feature-set-eval", action="store_true")
    parser.add_argument("--include-et-holdout", action="store_true")
    parser.add_argument("--n-select-movies", type=int, default=2)
    args = parser.parse_args()
    run_experiment(
        out_dir=args.out_dir,
        skip_movie_subsets=args.skip_movie_subsets,
        n_select_movies=args.n_select_movies,
        include_et_holdout=args.include_et_holdout,
        skip_feature_set_eval=args.skip_feature_set_eval,
    )


if __name__ == "__main__":
    main()
