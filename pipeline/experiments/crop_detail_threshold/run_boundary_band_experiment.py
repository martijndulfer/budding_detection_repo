#!/usr/bin/env python3
"""
Boundary-band candidate generation experiment for crop-detail approaches.

For each crop-detail approach (baseline + four threshold modes):
  1. Rebuild labelled thesis_final_13 candidates with boundary-band shortlisting
  2. Score with a frozen pretrained pairwise_logreg bundle (no retraining)
  3. Run LOMO pairwise_logreg with inner C tuning on the same candidates

Compares against optional nearest-neighbour baseline metrics when requested.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from pipeline.experiments.crop_detail_threshold.build_labelled_candidates import (
    build_labelled_candidates_for_run,
    movie_entry_from_eval_dir,
    relabel_unlabelled_candidates_for_run,
)
from pipeline.experiments.crop_detail_threshold.run_lineage_infer import list_inference_runs
from pipeline.experiments.crop_detail_threshold.run_lomo import (
    DEFAULT_MODEL,
    DEFAULT_MOVIES,
    _movie_config_path,
    _prepare_crop_eval_symlinks,
)
from pipeline.lineages.mother_assignment.models.data import (
    apply_candidate_filter,
    candidate_recall_from_batch_summary,
    candidate_recall_stats,
)
from pipeline.lineages.mother_assignment.models.evaluate import (
    evaluate_lomo,
    summarize_ranked_predictions,
)
from pipeline.lineages.mother_assignment.models.feature_sets import get_feature_set
from pipeline.experiments.crop_detail_threshold.train_standard_model_bundles import score_with_ranker
from pipeline.lineages.mother_assignment.models.feature_policy import (
    resolve_trained_feature_policy,
    uses_normalized_pairwise_training,
)
from mother_assignment.models.feature_normalization import resolve_normalized_allowlist
from pipeline.lineages.mother_assignment.pickle_compat import load_model_bundle
from pipeline.paths import expand_path

logger = logging.getLogger(__name__)

DEFAULT_FEATURE_SET = "thesis_final_13"
DEFAULT_NORMALIZED_FEATURE_SET = "thesis_final_13_normalized"
DEFAULT_BUNDLE = (
    "/scratch/$USER/runtime_data/yeast/crop_detail_threshold/"
    "thesis13_baseline_bundle_29511457/pairwise_logreg/model_bundle.joblib"
)

DEFAULT_BOUNDARY_BAND_OVERRIDES: dict[str, Any] = {
    "mode": "boundary_band",
    "mother_candidate_band_scale_from_bud_equivalent_radius": True,
    "mother_candidate_band_width_radii": 1.0,
    "max_candidates": 8,
}


def _candidate_shortlist_stats(labelled: pd.DataFrame, features_dir: Path) -> dict[str, float]:
    """Summarize shortlist size and honest anchor-based candidate recall."""
    batch_summary_path = features_dir / "centroid_anchor_labelling" / "batch_summary.json"
    anchor_recall: dict[str, float] = {}
    if batch_summary_path.is_file():
        batch_summary = json.loads(batch_summary_path.read_text(encoding="utf-8"))
        anchor_recall = candidate_recall_from_batch_summary(batch_summary)

    anchor_counts = None
    if anchor_recall:
        anchor_counts = {
            "n_mother_labels_accepted": int(anchor_recall.get("n_anchor_mother_labels_accepted", 0)),
            "n_mother_missing_from_candidates": int(
                anchor_recall.get("n_anchor_mother_missing_from_candidates", 0)
            ),
            "n_bud_matches": int(anchor_recall.get("n_anchor_bud_matched_evaluable", 0)),
            "n_unmatched_anchors": int(anchor_recall.get("n_anchor_unmatched_buds", 0)),
            "n_anchor_mother_in_shortlist": int(anchor_recall.get("n_anchor_mother_in_shortlist", 0)),
        }

    recall = candidate_recall_stats(labelled, labelled, anchor_counts=anchor_counts)
    work = labelled.copy()
    labelled_events_df = work.loc[pd.to_numeric(work["event_has_manual"], errors="coerce").fillna(0) == 1]
    n_events = int(labelled_events_df.groupby(["movie", "event_id"]).ngroups)
    if n_events == 0:
        return {
            "n_labelled_events": 0.0,
            "n_ranker_evaluable_events": recall.get("n_ranker_evaluable_events", 0.0),
            "initial_candidate_recall": float("nan"),
            "candidate_recall_anchor_shortlist": anchor_recall.get("candidate_recall_anchor_shortlist", float("nan")),
            "candidate_recall_anchor_matched": anchor_recall.get("candidate_recall_anchor_matched", float("nan")),
            "n_anchor_bud_matched_evaluable": anchor_recall.get("n_anchor_bud_matched_evaluable", float("nan")),
            "n_anchor_mother_in_shortlist": anchor_recall.get("n_anchor_mother_in_shortlist", float("nan")),
            "mean_candidates_per_event": float("nan"),
            "median_candidates_per_event": float("nan"),
        }

    per_event = labelled_events_df.groupby(["movie", "event_id"]).agg(
        n_candidates=("candidate_cell_id", "count"),
    )
    primary_recall = anchor_recall.get("candidate_recall_anchor_shortlist", recall.get("candidate_recall"))
    return {
        "n_labelled_events": float(n_events),
        "n_ranker_evaluable_events": float(recall.get("n_ranker_evaluable_events", 0.0)),
        "initial_candidate_recall": float(primary_recall) if primary_recall is not None else float("nan"),
        "candidate_recall_anchor_shortlist": float(
            anchor_recall.get("candidate_recall_anchor_shortlist", float("nan"))
        ),
        "candidate_recall_anchor_matched": float(
            anchor_recall.get("candidate_recall_anchor_matched", float("nan"))
        ),
        "n_anchor_bud_matched_evaluable": float(
            anchor_recall.get("n_anchor_bud_matched_evaluable", float("nan"))
        ),
        "n_anchor_mother_in_shortlist": float(
            anchor_recall.get("n_anchor_mother_in_shortlist", float("nan"))
        ),
        "mean_candidates_per_event": float(per_event["n_candidates"].mean()),
        "median_candidates_per_event": float(per_event["n_candidates"].median()),
    }


def evaluate_frozen_bundle(
    labelled: pd.DataFrame,
    *,
    bundle_path: Path,
    feature_set: str,
    candidate_filter: str = "none",
) -> dict[str, Any]:
    """Score labelled candidates with a pretrained model bundle."""
    bundle = load_model_bundle(str(bundle_path))
    ranker = bundle["ranker"]
    feature_cols = list(bundle["feature_columns"])
    bundle_filter = str(bundle.get("candidate_filter", candidate_filter))
    model_name = str(bundle.get("model_name", bundle.get("model", DEFAULT_MODEL)))
    filtered = apply_candidate_filter(labelled, bundle_filter)
    pred = score_with_ranker(
        filtered,
        ranker,
        feature_cols,
        model_type=model_name,
    )
    summary = summarize_ranked_predictions(
        pred,
        model_name=str(bundle.get("model_name", DEFAULT_MODEL)),
        feature_set=str(bundle.get("feature_set", feature_set)),
        candidate_filter=bundle_filter,
        test_movie="ALL",
    )
    fold_rows = []
    for movie in sorted(pred["movie"].astype(str).unique()):
        movie_pred = pred[pred["movie"].astype(str) == movie]
        fold_rows.append(
            summarize_ranked_predictions(
                movie_pred,
                model_name=str(bundle.get("model_name", DEFAULT_MODEL)),
                feature_set=str(bundle.get("feature_set", feature_set)),
                candidate_filter=bundle_filter,
                test_movie=movie,
            )
        )
    return {
        "bundle_path": str(bundle_path.resolve()),
        "bundle_macro_top1": float(summary["top1_accuracy"]),
        "bundle_macro_top2": float(summary["top2_accuracy"]),
        "bundle_macro_top3": float(summary["top3_accuracy"]),
        "bundle_fold_top1": {row["test_movie"]: float(row["top1_accuracy"]) for row in fold_rows},
        "predictions": pred,
        "summary": summary,
        "fold_summary": pd.DataFrame(fold_rows),
    }


def run_approach(
    *,
    approach: str,
    crop_run_root: Path,
    production_experiment_dir: Path,
    movies: list[str],
    movie_config_paths: dict[str, Path],
    out_dir: Path,
    candidate_generation_overrides: dict[str, Any],
    bundle_path: Path,
    feature_set: str,
    normalized_feature_set: str,
    model_name: str,
    seed: int,
    max_iter: int,
    tune_c: bool,
    inference_only: bool = False,
    rescore_from_existing: Path | None = None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if rescore_from_existing is not None:
        existing = Path(rescore_from_existing) / approach / "features"
        unlabelled_path = existing / "candidates_unlabelled.csv"
        if not unlabelled_path.is_file():
            raise FileNotFoundError(f"Missing unlabelled candidates for rescore: {unlabelled_path}")
        _prepare_crop_eval_symlinks(
            approach=approach,
            crop_run_root=crop_run_root,
            production_experiment_dir=production_experiment_dir,
            movies=movies,
            movie_config_paths=movie_config_paths,
        )
        logger.info("[%s] Re-labelling existing unlabelled candidates", approach)
        labelled = relabel_unlabelled_candidates_for_run(
            run_name=approach,
            crop_run_root=crop_run_root,
            movies=movies,
            movie_config_paths=movie_config_paths,
            unlabelled_csv=unlabelled_path,
            out_dir=out_dir / "features",
        )
    else:
        _prepare_crop_eval_symlinks(
            approach=approach,
            crop_run_root=crop_run_root,
            production_experiment_dir=production_experiment_dir,
            movies=movies,
            movie_config_paths=movie_config_paths,
        )

        logger.info("[%s] Building boundary-band labelled candidates", approach)
        labelled = build_labelled_candidates_for_run(
            run_name=approach,
            crop_run_root=crop_run_root,
            movies=movies,
            movie_config_paths=movie_config_paths,
            out_dir=out_dir / "features",
            candidate_generation_overrides=candidate_generation_overrides,
        )
    labelled_path = out_dir / "features" / "candidates_labelled.csv"
    labelled.to_csv(labelled_path, index=False)

    shortlist_stats = _candidate_shortlist_stats(labelled, out_dir / "features")

    logger.info("[%s] Evaluating frozen bundle", approach)
    bundle_eval = evaluate_frozen_bundle(
        labelled,
        bundle_path=bundle_path,
        feature_set=feature_set,
    )
    bundle_pred_path = out_dir / "bundle_predictions.csv"
    bundle_eval["predictions"].to_csv(bundle_pred_path, index=False)
    bundle_eval["fold_summary"].to_csv(out_dir / "bundle_fold_summary.csv", index=False)

    lomo_macro_top1 = float("nan")
    fold_top1: dict[str, float] = {}
    if not inference_only:
        filtered = apply_candidate_filter(labelled, "none")
        _, normalized_policy = resolve_trained_feature_policy(
            feature_set,
            normalized_feature_set=normalized_feature_set,
        )
        use_normalized_pairwise = uses_normalized_pairwise_training(feature_set, model_name)
        stored_feature_set = normalized_policy if use_normalized_pairwise else feature_set
        logger.info("[%s] Running LOMO %s", approach, stored_feature_set)
        if use_normalized_pairwise:
            from pipeline.experiments.crop_detail_threshold.normalized_pairwise_ranker import (
                evaluate_normalized_pairwise_lomo,
            )

            assert normalized_policy is not None
            pred_all, lomo_summary, coef_all = evaluate_normalized_pairwise_lomo(
                filtered,
                normalized_feature_set=normalized_policy,
                seed=seed,
                max_iter=max_iter,
                tune_c=tune_c,
            )
            feature_cols = list(
                resolve_normalized_allowlist(normalized_policy, filtered)
                or get_feature_set(feature_set, filtered.columns)
            )
        else:
            feature_cols = get_feature_set(feature_set, filtered.columns)
            pred_all, lomo_summary, coef_all = evaluate_lomo(
                filtered,
                feature_cols,
                model_name=model_name,
                feature_set=stored_feature_set,
                candidate_filter="none",
                seed=seed,
                max_iter=max_iter,
                tune_c=tune_c,
            )
        pred_all.to_csv(out_dir / "lomo_predictions.csv", index=False)
        lomo_summary.to_csv(out_dir / "lomo_summary.csv", index=False)
        coef_all.to_csv(out_dir / "lomo_coefficients.csv", index=False)

        overall = lomo_summary.loc[lomo_summary["test_movie"] == "ALL"]
        lomo_macro_top1 = float(overall["top1_accuracy"].iloc[0]) if not overall.empty else float("nan")
        fold = lomo_summary.loc[lomo_summary["test_movie"] != "ALL"].copy()
        fold_top1 = fold.set_index("test_movie")["top1_accuracy"].to_dict() if not fold.empty else {}

    row: dict[str, Any] = {
        "approach": approach,
        "feature_set": feature_set,
        "model_name": model_name,
        "candidate_generation": dict(candidate_generation_overrides),
        **shortlist_stats,
        "bundle_macro_top1": bundle_eval["bundle_macro_top1"],
        "bundle_macro_top2": bundle_eval["bundle_macro_top2"],
        "bundle_macro_top3": bundle_eval["bundle_macro_top3"],
        "lomo_macro_top1": lomo_macro_top1,
        "bundle_fold_top1_by_movie": bundle_eval["bundle_fold_top1"],
        "lomo_fold_top1_by_movie": fold_top1,
        "bundle_path": bundle_eval["bundle_path"],
        "labelled_candidates_path": str(labelled_path.resolve()),
        "bundle_predictions_path": str(bundle_pred_path.resolve()),
    }
    (out_dir / "result.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    logger.info(
        "[%s] recall_anchor=%.3f recall_anchor_matched=%.3f mean_cands=%.2f bundle_top1=%.3f%s",
        approach,
        shortlist_stats.get("candidate_recall_anchor_shortlist", float("nan")),
        shortlist_stats.get("candidate_recall_anchor_matched", float("nan")),
        shortlist_stats["mean_candidates_per_event"],
        bundle_eval["bundle_macro_top1"],
        f" lomo_top1={lomo_macro_top1:.3f}" if not inference_only else "",
    )
    return row


def run_all(
    *,
    crop_run_root: Path,
    production_experiment_dir: Path,
    config_dir: Path,
    delta_pattern: str,
    movies: list[str],
    approaches: list[str] | None,
    out_root: Path,
    bundle_path: Path,
    candidate_generation_overrides: dict[str, Any],
    feature_set: str,
    normalized_feature_set: str,
    model_name: str,
    seed: int,
    max_iter: int,
    tune_c: bool,
    inference_only: bool = False,
    rescore_from_existing: Path | None = None,
) -> list[dict[str, Any]]:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    movie_config_paths = {
        movie: _movie_config_path(config_dir, delta_pattern, movie) for movie in movies
    }
    approach_list = approaches or list_inference_runs(include_baseline=True)

    meta = {
        "experiment": "crop_detail_boundary_band",
        "inference_only": inference_only,
        "rescore_from_existing": str(rescore_from_existing) if rescore_from_existing else None,
        "feature_set": feature_set,
        "normalized_feature_set": normalized_feature_set,
        "model_name": model_name,
        "bundle_path": str(bundle_path),
        "candidate_generation": candidate_generation_overrides,
        "seed": seed,
        "tune_c": tune_c,
        "movies": movies,
        "approaches": approach_list,
        "crop_run_root": str(crop_run_root),
        "production_experiment_dir": str(production_experiment_dir),
    }
    (out_root / "experiment_config.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")

    rows: list[dict[str, Any]] = []
    for approach in approach_list:
        run_dir = crop_run_root / approach
        if not run_dir.is_dir():
            logger.warning("Skipping missing approach dir: %s", run_dir)
            continue
        rows.append(
            run_approach(
                approach=approach,
                crop_run_root=crop_run_root,
                production_experiment_dir=production_experiment_dir,
                movies=movies,
                movie_config_paths=movie_config_paths,
                out_dir=out_root / approach,
                candidate_generation_overrides=candidate_generation_overrides,
                bundle_path=bundle_path,
                feature_set=feature_set,
                normalized_feature_set=normalized_feature_set,
                model_name=model_name,
                seed=seed,
                max_iter=max_iter,
                tune_c=tune_c,
                inference_only=inference_only,
                rescore_from_existing=rescore_from_existing,
            )
        )

    flat = []
    for r in rows:
        base = {
            "approach": r["approach"],
            "n_labelled_events": r["n_labelled_events"],
            "n_ranker_evaluable_events": r.get("n_ranker_evaluable_events"),
            "candidate_recall": r.get("candidate_recall_anchor_shortlist", r["initial_candidate_recall"]),
            "initial_candidate_recall": r["initial_candidate_recall"],
            "candidate_recall_anchor_shortlist": r.get("candidate_recall_anchor_shortlist"),
            "candidate_recall_anchor_matched": r.get("candidate_recall_anchor_matched"),
            "mean_candidates_per_event": r["mean_candidates_per_event"],
            "median_candidates_per_event": r["median_candidates_per_event"],
            "bundle_macro_top1": r["bundle_macro_top1"],
            "bundle_macro_top2": r["bundle_macro_top2"],
            "bundle_macro_top3": r["bundle_macro_top3"],
            "lomo_macro_top1": r["lomo_macro_top1"],
        }
        for movie, acc in r.get("bundle_fold_top1_by_movie", {}).items():
            base[f"bundle_fold_{movie}"] = acc
        for movie, acc in r.get("lomo_fold_top1_by_movie", {}).items():
            base[f"lomo_fold_{movie}"] = acc
        flat.append(base)

    comparison = pd.DataFrame(flat)
    sort_col = "bundle_macro_top1" if inference_only else "lomo_macro_top1"
    comparison = comparison.sort_values(sort_col, ascending=False)
    comparison.to_csv(out_root / "comparison.csv", index=False)
    (out_root / "comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    logger.info("Wrote %s", out_root / "comparison.csv")
    return rows


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Boundary-band candidate generation on crop-detail approaches",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--crop-run-root", type=str, required=True)
    parser.add_argument(
        "--production-experiment-dir",
        type=str,
        default="/scratch/$USER/runtime_data/yeast/experiments/delta_1_27206857",
    )
    parser.add_argument("--bundle-path", type=str, default=DEFAULT_BUNDLE)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--delta-pattern", type=str, default="delta_1")
    parser.add_argument("--movies", nargs="+", default=DEFAULT_MOVIES)
    parser.add_argument("--approaches", nargs="+", default=None)
    parser.add_argument("--feature-set", type=str, default=DEFAULT_FEATURE_SET)
    parser.add_argument(
        "--normalized-feature-set",
        type=str,
        default=DEFAULT_NORMALIZED_FEATURE_SET,
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--band-width-radii", type=float, default=1.0)
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-iter", type=int, default=100_000)
    parser.add_argument("--no-tune-c", action="store_true")
    parser.add_argument(
        "--inference-only",
        action="store_true",
        help="Score with frozen bundle only; skip LOMO retraining",
    )
    parser.add_argument(
        "--rescore-from",
        type=str,
        default=None,
        help="Reuse candidates_unlabelled.csv from a prior run; re-label anchors and re-score bundle only",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )

    overrides = dict(DEFAULT_BOUNDARY_BAND_OVERRIDES)
    overrides["mother_candidate_band_width_radii"] = float(args.band_width_radii)
    overrides["max_candidates"] = int(args.max_candidates)

    rows = run_all(
        crop_run_root=Path(expand_path(args.crop_run_root)),
        production_experiment_dir=Path(expand_path(args.production_experiment_dir)),
        config_dir=Path(args.config_dir),
        delta_pattern=args.delta_pattern,
        movies=list(args.movies),
        approaches=args.approaches,
        out_root=Path(expand_path(args.out)),
        bundle_path=Path(expand_path(args.bundle_path)),
        candidate_generation_overrides=overrides,
        feature_set=args.feature_set,
        normalized_feature_set=args.normalized_feature_set,
        model_name=args.model,
        seed=args.seed,
        max_iter=args.max_iter,
        tune_c=not args.no_tune_c,
        inference_only=bool(args.inference_only or args.rescore_from),
        rescore_from_existing=Path(expand_path(args.rescore_from)) if args.rescore_from else None,
    )
    for row in rows:
        msg = (
            f"{row['approach']}: recall={row['initial_candidate_recall']:.3f} "
            f"mean_cands={row['mean_candidates_per_event']:.2f} "
            f"bundle={row['bundle_macro_top1']:.3f}"
        )
        if not args.inference_only:
            msg += f" lomo={row['lomo_macro_top1']:.3f}"
        print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
