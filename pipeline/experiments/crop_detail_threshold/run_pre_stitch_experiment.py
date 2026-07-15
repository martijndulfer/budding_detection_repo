#!/usr/bin/env python3
"""
Pre-stitch experiment: apply track-split merges before candidate / feature generation.

Compares baseline (fragmented tracks) vs pre_stitch (merged cell regions → rebuilt
thesis_final_13 candidates → Steps 6-8 mother ranker inference).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pipeline.config import load_pipeline_config
from pipeline.experiments.crop_detail_threshold.run_lineage_infer import (
    _preflight_feature_table,
    run_lineage_infer_for_movie,
)
from pipeline.experiments.crop_detail_threshold.track_stitching.apply_split_merges import (
    DEFAULT_MERGE_CLASSES,
    apply_split_track_merges,
    compute_movie_split_predictions,
    manual_candidate_recall_after_stitch,
    summarize_stitch_impact,
)
from pipeline.experiments.track_repair.setup_isolated_eval import (
    setup_baseline_eval_dir,
    setup_repaired_eval_dir,
)
from pipeline.paths import expand_path

logger = logging.getLogger(__name__)

DEFAULT_MOVIES = ["mov1", "mov2", "mov3", "mov4", "mov5", "mov6"]
DEFAULT_SOURCE = "/scratch/p324228/runtime_data/yeast/crop_detail_threshold/run_29497240/crop_otsu"
DEFAULT_OUT = "/scratch/p324228/runtime_data/yeast/crop_detail_threshold/pre_stitch_experiment"
DEFAULT_PRODUCTION = "/scratch/p324228/runtime_data/yeast/experiments/delta_1_27206857"
DEFAULT_BUNDLE = (
    "/scratch/p324228/runtime_data/yeast/experiments/delta_1_27206857/pairwise_logreg/model_bundle.joblib"
)
DEFAULT_LABELLED = (
    "/scratch/p324228/runtime_data/yeast/crop_detail_threshold/"
    "lomo_stable_v3_29511427/crop_otsu/features/centroid_anchor_labelling"
)


def _movie_config_path(config_dir: Path, delta_pattern: str, movie: str) -> Path:
    path = config_dir / f"pipeline_config_{delta_pattern}_{movie}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Missing movie config: {path}")
    return path


def _input_stem(config) -> str:
    if not config.input_data:
        raise ValueError("input_data missing in movie config")
    return Path(expand_path(config.input_data)).stem.replace(".", "_")


def _load_labelled_candidates(labelled_root: Path | None) -> pd.DataFrame | None:
    if labelled_root is None or not labelled_root.is_dir():
        return None
    parts: list[pd.DataFrame] = []
    for path in sorted(labelled_root.glob("*_candidates_anchor_labelled.csv")):
        parts.append(pd.read_csv(path, low_memory=False))
    if not parts:
        combined = labelled_root / "candidates_labelled.csv"
        if combined.is_file():
            return pd.read_csv(combined, low_memory=False)
        return None
    return pd.concat(parts, ignore_index=True)


def run_pre_stitch_movie(
    *,
    movie: str,
    source_eval_dir: Path,
    out_root: Path,
    config_dir: Path,
    delta_pattern: str,
    merge_classes: tuple[str, ...],
    merge_predictions_csv: Path | None,
    labelled_candidates: pd.DataFrame | None,
    with_inference: bool,
    crop_run_root: Path,
    production_experiment_dir: Path,
    model_bundle_path: Path,
    infer_config_dir: Path,
    force_rerun: bool,
) -> list[dict[str, Any]]:
    """Stitch tracks for one movie; optionally run lineage inference for both conditions."""
    movie_config_path = _movie_config_path(config_dir, delta_pattern, movie)
    config = load_pipeline_config(movie_config_path)
    movie_stem = _input_stem(config)

    regions_path = source_eval_dir / "segmentation" / "regions.csv"
    masks_npz = source_eval_dir / "segmentation" / "cell_detection_masks.npz"
    if not regions_path.is_file():
        raise FileNotFoundError(f"Missing regions for {movie}: {regions_path}")

    baseline_regions = pd.read_csv(regions_path, low_memory=False)

    if merge_predictions_csv is not None and merge_predictions_csv.is_file():
        all_preds = pd.read_csv(merge_predictions_csv, low_memory=False)
        top_preds = all_preds.loc[all_preds["movie"].astype(str) == movie].copy()
    else:
        logger.info("[%s] Computing split predictions from regions", movie)
        _, top_preds = compute_movie_split_predictions(
            baseline_regions,
            movie=movie,
            masks_npz=masks_npz,
        )

    stitched_regions, applied = apply_split_track_merges(
        baseline_regions,
        top_preds,
        merge_classes=merge_classes,
        condition_name="pre_stitch",
    )
    stitch_meta = summarize_stitch_impact(baseline_regions, stitched_regions, applied_links=applied)
    stitch_meta.update(
        manual_candidate_recall_after_stitch(
            movie=movie,
            baseline_regions=baseline_regions,
            stitched_regions=stitched_regions,
            labelled_candidates=labelled_candidates
            if labelled_candidates is not None
            else pd.DataFrame(),
        )
    )
    stitch_meta["merge_class_counts"] = (
        applied["predicted_handoff_class"].value_counts().to_dict() if not applied.empty else {}
    )

    rows: list[dict[str, Any]] = []
    for condition, regions, links in (
        ("baseline", baseline_regions, pd.DataFrame()),
        ("pre_stitch", stitched_regions, applied),
    ):
        dest_eval = out_root / condition / f"eval_{movie_stem}"
        if condition == "baseline":
            setup_info = setup_baseline_eval_dir(
                source_eval_dir=source_eval_dir,
                dest_eval_dir=dest_eval,
                condition_name=condition,
                movie=movie,
            )
        else:
            setup_info = setup_repaired_eval_dir(
                source_eval_dir=source_eval_dir,
                dest_eval_dir=dest_eval,
                repaired_regions=regions,
                repair_links=links.rename(
                    columns={
                        "predecessor_cell_id": "original_track_id",
                        "successor_cell_id": "continuation_track_id",
                    }
                )
                if not links.empty
                else None,
                condition_name=condition,
                movie=movie,
            )
            (dest_eval / "track_stitch").mkdir(parents=True, exist_ok=True)
            applied.to_csv(dest_eval / "track_stitch" / "applied_merges.csv", index=False)
            top_preds.to_csv(dest_eval / "track_stitch" / "top_predictions.csv", index=False)
            lineages_dir = dest_eval / "lineages"
            if lineages_dir.is_symlink() or (lineages_dir.exists() and not lineages_dir.is_dir()):
                lineages_dir.unlink()
            lineages_dir.mkdir(parents=True, exist_ok=True)

        infer_config_path = infer_config_dir / f"{condition}_{movie_stem}.infer.yaml"
        from pipeline.experiments.crop_detail_threshold.run_lineage_infer import _write_infer_config

        _write_infer_config(
            base_config_path=movie_config_path,
            experiment_dir=out_root / condition,
            model_bundle_path=model_bundle_path,
            feature_set="thesis_final_13",
            out_path=infer_config_path,
        )
        logger.info("[%s/%s] Rebuilding candidate features", condition, movie)
        feature_summary = _preflight_feature_table(
            infer_config_path=infer_config_path,
            eval_dir=dest_eval,
            movie_stem=movie_stem,
        )

        infer_summary: dict[str, Any] = {}
        if with_inference:
            logger.info("[%s/%s] Running Steps 6-8", condition, movie)
            infer_summary = run_lineage_infer_for_movie(
                run_name=condition,
                movie=movie,
                movie_config_path=movie_config_path,
                crop_run_root=out_root,
                production_experiment_dir=production_experiment_dir,
                model_bundle_path=model_bundle_path,
                infer_config_dir=infer_config_dir,
                feature_set="thesis_final_13",
                refresh_frozen=False,
                skip_visualization=True,
                force_rerun=force_rerun,
                skip_setup=True,
            )

        row = {
            "movie": movie,
            "movie_stem": movie_stem,
            "condition": condition,
            "eval_dir": setup_info["dest_eval_dir"],
            "n_candidate_rows": feature_summary.get("n_rows"),
            "mother_acc_all": infer_summary.get("mother_acc_all"),
            "mother_validation_accuracy": infer_summary.get("mother_validation_accuracy"),
            "mother_n_labeled": infer_summary.get("mother_n_labeled"),
            "candidate_recall_anchor_shortlist": infer_summary.get("candidate_recall_anchor_shortlist"),
        }
        if condition == "pre_stitch":
            row.update(stitch_meta)
        rows.append(row)

    return rows


def run_experiment(args: argparse.Namespace) -> Path:
    out_root = Path(args.out) / str(args.run_name)
    out_root.mkdir(parents=True, exist_ok=True)
    source_root = Path(args.source_crop_run)
    infer_config_dir = out_root / "infer_configs"
    infer_config_dir.mkdir(parents=True, exist_ok=True)

    merge_classes = tuple(args.merge_classes)
    labelled = _load_labelled_candidates(Path(args.labelled_candidates_root) if args.labelled_candidates_root else None)
    merge_csv = Path(args.merge_predictions_csv) if args.merge_predictions_csv else None

    meta = {
        "source_crop_run": str(source_root.resolve()),
        "merge_classes": list(merge_classes),
        "merge_predictions_csv": str(merge_csv.resolve()) if merge_csv else None,
        "with_inference": bool(args.with_inference),
        "movies": list(args.movies),
    }
    (out_root / "experiment_config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    all_rows: list[dict[str, Any]] = []
    for movie in args.movies:
        config = load_pipeline_config(_movie_config_path(Path(args.config_dir), args.delta_pattern, movie))
        movie_stem = _input_stem(config)
        source_eval = source_root / f"eval_{movie_stem}"
        if not source_eval.is_dir():
            logger.warning("Skipping missing source eval: %s", source_eval)
            continue
        all_rows.extend(
            run_pre_stitch_movie(
                movie=movie,
                source_eval_dir=source_eval,
                out_root=out_root,
                config_dir=Path(args.config_dir),
                delta_pattern=args.delta_pattern,
                merge_classes=merge_classes,
                merge_predictions_csv=merge_csv,
                labelled_candidates=labelled,
                with_inference=bool(args.with_inference),
                crop_run_root=out_root,
                production_experiment_dir=Path(args.production_experiment_dir),
                model_bundle_path=Path(args.model_bundle),
                infer_config_dir=infer_config_dir,
                force_rerun=bool(args.force_rerun),
            )
        )

    summary_df = pd.DataFrame(all_rows)
    summary_path = out_root / "pre_stitch_experiment_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    (out_root / "pre_stitch_experiment_summary.json").write_text(
        json.dumps(all_rows, indent=2, default=str) + "\n", encoding="utf-8"
    )
    logger.info("Wrote %s (%d rows)", summary_path, len(summary_df))
    return summary_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stitch cell tracks before candidate generation; compare to baseline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source-crop-run", type=Path, default=Path(DEFAULT_SOURCE))
    parser.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    parser.add_argument("--run-name", default="crop_otsu_pre_stitch")
    parser.add_argument("--movies", nargs="+", default=list(DEFAULT_MOVIES))
    parser.add_argument("--config-dir", type=Path, default=_REPO_ROOT / "configs")
    parser.add_argument("--delta-pattern", default="delta_1")
    parser.add_argument(
        "--merge-classes",
        nargs="+",
        default=list(DEFAULT_MERGE_CLASSES),
        help="Handoff classes to apply before candidate generation",
    )
    parser.add_argument(
        "--merge-predictions-csv",
        type=Path,
        default=None,
        help="Optional precomputed track_split_top_predictions.csv (recomputed per movie if omitted)",
    )
    parser.add_argument("--labelled-candidates-root", type=Path, default=Path(DEFAULT_LABELLED))
    parser.add_argument(
        "--with-inference",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Steps 6-8 mother ranker inference for baseline and pre_stitch",
    )
    parser.add_argument("--production-experiment-dir", type=Path, default=Path(DEFAULT_PRODUCTION))
    parser.add_argument("--model-bundle", type=Path, default=Path(DEFAULT_BUNDLE))
    parser.add_argument("--force-rerun", action="store_true", default=True)
    parser.add_argument("--no-force-rerun", dest="force_rerun", action="store_false")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )
    run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
