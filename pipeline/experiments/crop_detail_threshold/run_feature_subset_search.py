#!/usr/bin/env python3
"""
Targeted feature-subset search (LOMO) per crop-detail bud pipeline approach.

Uses labelled candidate tables from each approach (baseline + four crop-detail modes),
searches compact subsets with beam search + family-balanced constraints, and writes a
cross-approach comparison table.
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

from pipeline.experiments.crop_detail_threshold.run_lineage_infer import list_inference_runs
from pipeline.experiments.crop_detail_threshold.run_lomo import (
    DEFAULT_MOVIES,
    _build_labelled_for_approach,
    _movie_config_path,
)
from pipeline.paths import expand_path

logger = logging.getLogger(__name__)

DEFAULT_SEARCH_MODE = "beam,exhaustive_compact,thesis_neighbor"
DEFAULT_REFERENCE = "thesis_final_13"
DEFAULT_BASELINE = "bio_core_8"


def resolve_candidates_path(
    *,
    approach: str,
    candidates_root: Path | None,
    crop_run_root: Path | None,
    production_experiment_dir: Path,
    config_dir: Path,
    delta_pattern: str,
    movies: list[str],
    out_dir: Path,
    rebuild: bool,
) -> Path:
    """Return labelled candidates CSV for one approach."""
    if candidates_root is not None:
        path = candidates_root / approach / "features" / "candidates_labelled.csv"
        if path.is_file() and not rebuild:
            return path

    if crop_run_root is None:
        raise FileNotFoundError(
            f"Missing candidates for {approach}: {candidates_root}/{approach}/features/..."
        )

    movie_config_paths = {
        movie: _movie_config_path(config_dir, delta_pattern, movie) for movie in movies
    }
    features_dir = out_dir / approach / "features"
    _build_labelled_for_approach(
        approach=approach,
        crop_run_root=crop_run_root,
        production_experiment_dir=production_experiment_dir,
        movies=movies,
        movie_config_paths=movie_config_paths,
        out_dir=features_dir,
    )
    path = features_dir / "candidates_labelled.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Failed to build candidates for {approach}")
    return path


def run_search_for_approach(
    *,
    approach: str,
    candidates: Path,
    out_dir: Path,
    run_root: Path | None,
    search_mode: str,
    reference_feature_set: str,
    baseline_feature_set: str,
    max_size: int,
    min_size: int,
    beam_width: int,
    n_random: int,
    bio_constraints: str,
    seed: int,
    comparable_tolerance: float,
    exhaustive_compact_max_combinations: int,
    thesis_neighbor_swaps: int,
) -> dict[str, Any]:
    """Invoke search_optimal_feature_sets for one approach."""
    from mother_assignment.experiments.search_optimal_feature_sets import run_search

    out_dir.mkdir(parents=True, exist_ok=True)
    import argparse as ap

    ns = ap.Namespace(
        candidates=Path(candidates),
        out=out_dir,
        run_root=run_root,
        model="pairwise_logreg",
        candidate_filter="none",
        reference_feature_set=reference_feature_set,
        baseline_feature_set=baseline_feature_set,
        candidate_pool_mode="stable_pruned_20_plus_bio_core",
        candidate_pool_size=30,
        custom_features=None,
        search_mode=search_mode,
        max_size=max_size,
        min_size=min_size,
        beam_width=beam_width,
        n_random=n_random,
        seed=seed,
        top2_weight=0.25,
        size_penalty=0.0015,
        context_penalty=0.001,
        biological_constraints=bio_constraints,
        cache_scores=True,
        allow_risky=False,
        force_exhaustive=False,
        comparable_tolerance=comparable_tolerance,
        exhaustive_max_combinations=200_000,
        exhaustive_compact_max_combinations=exhaustive_compact_max_combinations,
        thesis_neighbor_swaps=thesis_neighbor_swaps,
    )
    meta = run_search(ns)
    meta["approach"] = approach
    meta["candidates"] = str(candidates)
    return meta


def build_comparison_row(approach: str, meta: dict[str, Any], approach_out: Path) -> dict[str, Any]:
    """Flatten search metadata into one comparison row."""
    row: dict[str, Any] = {"approach": approach}
    ref = meta.get("reference") or {}
    row["reference_top1"] = ref.get("top1_accuracy")
    row["reference_n_features"] = ref.get("n_features")
    row["n_evaluated"] = meta.get("n_evaluated")

    for key, label in (("empirical", "empirical"), ("biological", "biological")):
        pick = meta.get(key) or {}
        feats = []
        if pick.get("features_json"):
            feats = json.loads(pick["features_json"])
        elif pick.get("features"):
            feats = list(pick["features"])
        row[f"{label}_n_features"] = pick.get("n_features", len(feats))
        row[f"{label}_top1"] = pick.get("top1_accuracy")
        row[f"{label}_top2"] = pick.get("top2_accuracy")
        row[f"{label}_features"] = "|".join(feats) if feats else ""

    best_path = approach_out / "best_by_size.csv"
    if best_path.is_file():
        by_size = pd.read_csv(best_path)
        size13 = by_size.loc[by_size["n_features"] == 13]
        if not size13.empty:
            best13 = size13.sort_values("top1_accuracy", ascending=False).iloc[0]
            row["best_size13_top1"] = float(best13["top1_accuracy"])
            row["best_size13_features"] = best13.get("features", "")

    audit_path = approach_out / "thesis_audit.json"
    if audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        row["thesis_is_best_at_13"] = (audit.get("thesis_is_best_at_n") or {}).get(13)
        row["thesis_rank_at_13"] = (audit.get("thesis_rank_at_n") or {}).get(13)
        row["reference_top1_fast"] = audit.get("reference_top1")
        best_at = audit.get("best_at_reference_n") or {}
        row["best_at_13_top1_fast"] = best_at.get("top1_accuracy")
        row["best_at_13_delta_vs_thesis"] = best_at.get("delta_vs_reference")
        row["n_comparable_within_tolerance"] = audit.get("n_comparable_within_tolerance")
        row["n_smaller_comparable"] = audit.get("n_smaller_comparable")

    return row


def run_all(
    *,
    approaches: list[str],
    out_root: Path,
    candidates_root: Path | None,
    crop_run_root: Path | None,
    production_experiment_dir: Path,
    run_root: Path | None,
    config_dir: Path,
    delta_pattern: str,
    movies: list[str],
    rebuild_candidates: bool,
    search_mode: str,
    reference_feature_set: str,
    baseline_feature_set: str,
    max_size: int,
    min_size: int,
    beam_width: int,
    n_random: int,
    bio_constraints: str,
    seed: int,
    comparable_tolerance: float,
    exhaustive_compact_max_combinations: int,
    thesis_neighbor_swaps: int,
) -> list[dict[str, Any]]:
    out_root.mkdir(parents=True, exist_ok=True)
    config = {
        "approaches": approaches,
        "search_mode": search_mode,
        "reference_feature_set": reference_feature_set,
        "baseline_feature_set": baseline_feature_set,
        "max_size": max_size,
        "min_size": min_size,
        "beam_width": beam_width,
        "n_random": n_random,
        "biological_constraints": bio_constraints,
        "seed": seed,
        "comparable_tolerance": comparable_tolerance,
        "exhaustive_compact_max_combinations": exhaustive_compact_max_combinations,
        "thesis_neighbor_swaps": thesis_neighbor_swaps,
        "candidates_root": str(candidates_root) if candidates_root else None,
        "crop_run_root": str(crop_run_root) if crop_run_root else None,
    }
    (out_root / "search_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    metas: list[dict[str, Any]] = []
    for approach in approaches:
        logger.info("=== Feature subset search: %s ===", approach)
        candidates = resolve_candidates_path(
            approach=approach,
            candidates_root=candidates_root,
            crop_run_root=crop_run_root,
            production_experiment_dir=production_experiment_dir,
            config_dir=config_dir,
            delta_pattern=delta_pattern,
            movies=movies,
            out_dir=out_root,
            rebuild=rebuild_candidates,
        )
        logger.info("Candidates: %s", candidates)
        approach_out = out_root / approach
        meta = run_search_for_approach(
            approach=approach,
            candidates=candidates,
            out_dir=approach_out,
            run_root=run_root,
            search_mode=search_mode,
            reference_feature_set=reference_feature_set,
            baseline_feature_set=baseline_feature_set,
            max_size=max_size,
            min_size=min_size,
            beam_width=beam_width,
            n_random=n_random,
            bio_constraints=bio_constraints,
            seed=seed,
            comparable_tolerance=comparable_tolerance,
            exhaustive_compact_max_combinations=exhaustive_compact_max_combinations,
            thesis_neighbor_swaps=thesis_neighbor_swaps,
        )
        (approach_out / "approach_search_metadata.json").write_text(
            json.dumps(meta, indent=2, default=str), encoding="utf-8"
        )
        metas.append(meta)

    rows = [build_comparison_row(m["approach"], m, out_root / m["approach"]) for m in metas]
    comparison = pd.DataFrame(rows).sort_values("approach")
    comparison_path = out_root / "crop_detail_feature_search_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    (out_root / "crop_detail_feature_search_comparison.json").write_text(
        json.dumps(rows, indent=2, default=str), encoding="utf-8"
    )
    logger.info("Wrote %s", comparison_path)
    return rows


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Targeted feature-subset search for all crop-detail approaches",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument(
        "--candidates-root",
        type=str,
        default=None,
        help="Root with <approach>/features/candidates_labelled.csv (e.g. lomo_thesis13_* )",
    )
    parser.add_argument("--crop-run-root", type=str, default=None)
    parser.add_argument(
        "--production-experiment-dir",
        type=str,
        default="/scratch/$USER/runtime_data/yeast/experiments/delta_1_27206857",
    )
    parser.add_argument("--run-root", type=str, default=None, help="Optional pruning_analysis run root")
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--delta-pattern", type=str, default="delta_1")
    parser.add_argument("--movies", nargs="+", default=DEFAULT_MOVIES)
    parser.add_argument("--approaches", nargs="+", default=None)
    parser.add_argument("--rebuild-candidates", action="store_true")
    parser.add_argument("--search-mode", type=str, default=DEFAULT_SEARCH_MODE)
    parser.add_argument("--reference-feature-set", type=str, default=DEFAULT_REFERENCE)
    parser.add_argument("--baseline-feature-set", type=str, default=DEFAULT_BASELINE)
    parser.add_argument("--max-size", type=int, default=13)
    parser.add_argument("--min-size", type=int, default=5)
    parser.add_argument("--beam-width", type=int, default=50)
    parser.add_argument("--n-random", type=int, default=0)
    parser.add_argument("--biological-constraints", type=str, default="family_balanced")
    parser.add_argument("--comparable-tolerance", type=float, default=0.005)
    parser.add_argument("--exhaustive-compact-max-combinations", type=int, default=1_200_000)
    parser.add_argument("--thesis-neighbor-swaps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )

    approaches = args.approaches or list_inference_runs(include_baseline=True)
    candidates_root = Path(expand_path(args.candidates_root)) if args.candidates_root else None
    crop_root = Path(expand_path(args.crop_run_root)) if args.crop_run_root else None
    if candidates_root is None and crop_root is None:
        raise SystemExit("Provide --candidates-root and/or --crop-run-root")

    rows = run_all(
        approaches=approaches,
        out_root=Path(expand_path(args.out)),
        candidates_root=candidates_root,
        crop_run_root=crop_root,
        production_experiment_dir=Path(expand_path(args.production_experiment_dir)),
        run_root=Path(expand_path(args.run_root)) if args.run_root else None,
        config_dir=Path(args.config_dir),
        delta_pattern=args.delta_pattern,
        movies=list(args.movies),
        rebuild_candidates=args.rebuild_candidates,
        search_mode=args.search_mode,
        reference_feature_set=args.reference_feature_set,
        baseline_feature_set=args.baseline_feature_set,
        max_size=args.max_size,
        min_size=args.min_size,
        beam_width=args.beam_width,
        n_random=args.n_random,
        bio_constraints=args.biological_constraints,
        seed=args.seed,
        comparable_tolerance=args.comparable_tolerance,
        exhaustive_compact_max_combinations=args.exhaustive_compact_max_combinations,
        thesis_neighbor_swaps=args.thesis_neighbor_swaps,
    )
    for row in rows:
        ref = row.get("reference_top1")
        bio = row.get("biological_top1")
        print(
            f"{row['approach']}: ref={ref:.3f} bio_best={bio:.3f} "
            f"(n={row.get('biological_n_features', '?')})"
            if ref is not None and bio is not None
            else f"{row['approach']}: {row}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
