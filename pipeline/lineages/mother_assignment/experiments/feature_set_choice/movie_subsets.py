"""Two-movie subset feature selection and holdout evaluation."""

from __future__ import annotations

import itertools
from typing import Sequence

import pandas as pd

from mother_assignment.models.feature_sets import EE_TEACHER_CURATED_6

from .evaluate import evaluate_on_movies
from .selection import (
    family_winner_pool,
    greedy_ee_teacher_label_free,
    greedy_ee_teacher_labelled,
    jaccard,
)


def run_movie_subset_experiment(
    *,
    labelled_df: pd.DataFrame,
    pseudo_df: pd.DataFrame,
    pool: Sequence[str],
    n_select_movies: int = 2,
    include_pseudo_et_holdout: bool = False,
    selection_pool: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """For each movie subset of size n_select_movies, select features and evaluate on holdout."""
    movies = sorted(labelled_df["movie"].astype(str).unique())
    search_pool = list(selection_pool) if selection_pool is not None else list(pool)
    selection_rows: list[dict[str, object]] = []
    holdout_rows: list[dict[str, object]] = []
    feature_freq: dict[str, int] = {}

    n_pairs = len(list(itertools.combinations(movies, n_select_movies)))
    for i, subset in enumerate(itertools.combinations(movies, n_select_movies), start=1):
        subset_list = list(subset)
        holdout = [m for m in movies if m not in subset_list]
        print(f"  pair {i}/{n_pairs}: {subset_list} -> holdout {holdout}", flush=True)

        labelled_sel = labelled_df[labelled_df["movie"].astype(str).isin(subset_list)].copy()
        pseudo_sel = pseudo_df[pseudo_df["movie"].astype(str).isin(subset_list)].copy()

        greedy_lf, _ = greedy_ee_teacher_label_free(pseudo_sel, search_pool, target_k=6)
        greedy_lab, _ = greedy_ee_teacher_labelled(labelled_sel, search_pool, target_k=6)

        for method, feats in (
            ("greedy_ee_label_free", greedy_lf),
            ("greedy_ee_labelled", greedy_lab),
        ):
            selection_rows.append(
                {
                    "selection_movies": ",".join(subset_list),
                    "n_selection_movies": len(subset_list),
                    "holdout_movies": ",".join(holdout),
                    "method": method,
                    "features": "|".join(feats),
                    "jaccard_vs_ee6": jaccard(feats, EE_TEACHER_CURATED_6),
                    "n_overlap_ee6": len(set(feats) & set(EE_TEACHER_CURATED_6)),
                }
            )
            if method == "greedy_ee_label_free":
                for f in feats:
                    feature_freq[f] = feature_freq.get(f, 0) + 1

            holdout_rows.append(
                evaluate_on_movies(
                    f"{method}_{'+'.join(subset_list)}",
                    feats,
                    labelled_df=labelled_df,
                    pseudo_df=pseudo_df,
                    eval_movies=holdout,
                    include_pseudo_et=include_pseudo_et_holdout,
                )
                | {
                    "selection_movies": ",".join(subset_list),
                    "method": method,
                    "jaccard_vs_ee6": jaccard(feats, EE_TEACHER_CURATED_6),
                }
            )

        holdout_rows.append(
            evaluate_on_movies(
                f"ee_teacher_curated6_holdout_ref_{'+'.join(subset_list)}",
                EE_TEACHER_CURATED_6,
                labelled_df=labelled_df,
                pseudo_df=pseudo_df,
                eval_movies=holdout,
                include_pseudo_et=include_pseudo_et_holdout,
            )
            | {
                "selection_movies": ",".join(subset_list),
                "method": "ee_teacher_curated6_reference",
                "jaccard_vs_ee6": 1.0,
            }
        )

    freq_df = pd.DataFrame(
        [
            {
                "feature": feat,
                "times_selected_label_free": count,
                "frac_of_subsets": count / max(len(list(itertools.combinations(movies, n_select_movies))), 1),
                "in_ee6": int(feat in EE_TEACHER_CURATED_6),
            }
            for feat, count in sorted(feature_freq.items(), key=lambda x: (-x[1], x[0]))
        ]
    )
    return pd.DataFrame(selection_rows), pd.DataFrame(holdout_rows), freq_df
