#!/usr/bin/env python3
"""Run TAP bud extraction and budding overlays without segmentation or lineage."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pipeline.config import load_pipeline_config
from pipeline.paths import expand_path
from pipeline.step3_preprocess_features import preprocess_budding_features
from pipeline.step5_annotate_budding_tracks import annotate_budding_cells

logger = logging.getLogger(__name__)


def _input_stem(config_path: Path, config) -> str:
    if not config.input_data:
        raise ValueError(f"input_data missing in {config_path}")
    return Path(expand_path(config.input_data)).stem.replace(".", "_")


def _movie_config_path(config_dir: Path, delta_pattern: str, movie: str, mov_suffix: str) -> Path:
    path = config_dir / f"pipeline_config_{delta_pattern}_{movie}{mov_suffix}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Missing movie config: {path}")
    return path


def run_bud_extraction_overlay_for_movie(
    *,
    movie_config_path: str | Path,
    features_root: str | Path,
    output_eval_dir: str | Path,
    seed: int | None = None,
) -> dict[str, Any]:
    """
    Run step 3 (bud masks + ``budding_regions_overlay.tif``) and step 5
    (TrackPy + ``budding_visualization.tif``) for one movie.

    Requires cached ``features/extracted_features.npz`` under ``features_root``.
    """
    movie_config_path = Path(movie_config_path)
    features_root = Path(features_root)
    output_eval_dir = Path(output_eval_dir)
    output_eval_dir.mkdir(parents=True, exist_ok=True)

    config = load_pipeline_config(movie_config_path)
    if seed is not None:
        config.seed = int(seed)

    input_data = expand_path(config.input_data)
    if input_data is None or not input_data.is_file():
        raise FileNotFoundError(f"input_data not found for {movie_config_path}: {config.input_data}")

    features_npz = features_root / "features" / "extracted_features.npz"
    if not features_npz.is_file():
        raise FileNotFoundError(
            f"Missing cached features for {movie_config_path.name}: {features_npz}"
        )

    budding_dir = output_eval_dir / "budding_regions"
    annotation_dir = output_eval_dir / "annotations"
    budding_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)

    logger.info("[%s] Step 3 bud extraction → %s", movie_config_path.stem, budding_dir)
    preprocess_budding_features(
        input_features=features_npz,
        feature_channel=config.bud_extraction.feature_channel,
        output_path=budding_dir,
        config=config.bud_extraction,
        save_visualizations=True,
        save_preprocess_tiff=True,
        seed=config.seed,
    )

    budding_npy = budding_dir / "budding_regions.npy"
    logger.info("[%s] Step 5 budding tracks + overlay → %s", movie_config_path.stem, annotation_dir)
    budding_df, _visualization = annotate_budding_cells(
        budding_regions=budding_npy,
        input_movie=input_data,
        output_path=annotation_dir,
        config=config.bud_tracking,
        seed=config.seed,
        save_visualizations=True,
    )

    summary = {
        "movie_config": str(movie_config_path.resolve()),
        "features_root": str(features_root.resolve()),
        "output_eval_dir": str(output_eval_dir.resolve()),
        "input_data": str(input_data),
        "features_npz": str(features_npz),
        "budding_regions_npy": str(budding_npy),
        "budding_regions_overlay_tif": str(budding_dir / "budding_regions_overlay.tif"),
        "budding_visualization_tif": str(annotation_dir / "budding_visualization.tif"),
        "regions_csv": str(annotation_dir / "regions.csv"),
        "budding_annotations_csv": str(annotation_dir / "budding_annotations.csv"),
        "detection_masks_npz": str(budding_dir / "budding_regions_detection_masks.npz"),
        "n_budding_events": int(len(budding_df)),
        "bud_extraction": asdict(config.bud_extraction),
        "bud_tracking": asdict(config.bud_tracking),
    }
    summary_path = output_eval_dir / "bud_extraction_overlay_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "[%s] Done: %d events | overlays: %s, %s",
        movie_config_path.stem,
        summary["n_budding_events"],
        budding_dir / "budding_regions_overlay.tif",
        annotation_dir / "budding_visualization.tif",
    )
    return summary


def _run_movie_task(task: dict[str, Any]) -> dict[str, Any]:
    return run_bud_extraction_overlay_for_movie(**task)


def run_all_movies(
    *,
    config_dir: str | Path,
    delta_pattern: str,
    movies: list[str],
    experiment_dir: str | Path,
    out_dir: str | Path | None = None,
    mov_suffix: str = "",
    movie_parallel_workers: int = 1,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Run bud extraction + overlays for multiple movies."""
    config_dir = Path(config_dir)
    experiment_dir = Path(expand_path(experiment_dir))
    out_root = Path(expand_path(out_dir)) if out_dir is not None else experiment_dir
    out_root.mkdir(parents=True, exist_ok=True)

    tasks: list[dict[str, Any]] = []
    for movie in movies:
        movie_config_path = _movie_config_path(config_dir, delta_pattern, movie, mov_suffix)
        config = load_pipeline_config(movie_config_path)
        stem = _input_stem(movie_config_path, config)
        features_root = experiment_dir / f"eval_{stem}"
        output_eval_dir = out_root / f"eval_{stem}"
        tasks.append(
            {
                "movie_config_path": movie_config_path,
                "features_root": features_root,
                "output_eval_dir": output_eval_dir,
                "seed": seed,
            }
        )

    summaries: list[dict[str, Any]] = []
    workers = max(1, min(int(movie_parallel_workers), len(tasks)))
    if workers == 1 or len(tasks) == 1:
        for task in tasks:
            summaries.append(_run_movie_task(task))
    else:
        logger.info("Running %d movies with %d parallel workers", len(tasks), workers)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_movie_task, task) for task in tasks]
            for future in as_completed(futures):
                summaries.append(future.result())
        order = {task["movie_config_path"].stem: idx for idx, task in enumerate(tasks)}
        summaries.sort(key=lambda row: order.get(Path(row["movie_config"]).stem, 10_000))

    manifest = {
        "experiment_dir": str(experiment_dir.resolve()),
        "out_root": str(out_root.resolve()),
        "delta_pattern": delta_pattern,
        "movies": movies,
        "summaries": summaries,
    }
    manifest_path = out_root / "bud_extraction_overlay_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Wrote manifest: %s", manifest_path)
    return summaries


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bud extraction (step 3) + budding overlays (step 5) only",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default="configs",
        help="Directory containing pipeline_config_<delta>_movN.yaml files",
    )
    parser.add_argument("--delta-pattern", type=str, default="delta_1")
    parser.add_argument("--mov-suffix", type=str, default="")
    parser.add_argument(
        "--movies",
        nargs="+",
        default=["mov1", "mov2", "mov3", "mov4", "mov5", "mov6"],
    )
    parser.add_argument(
        "--experiment-dir",
        type=str,
        required=True,
        help="Experiment root with cached eval_mov*/features/extracted_features.npz",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output root (default: same as --experiment-dir, writes eval_mov*/...)",
    )
    parser.add_argument("--movie-parallel-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )
    summaries = run_all_movies(
        config_dir=args.config_dir,
        delta_pattern=args.delta_pattern,
        movies=list(args.movies),
        experiment_dir=args.experiment_dir,
        out_dir=args.out,
        mov_suffix=args.mov_suffix,
        movie_parallel_workers=args.movie_parallel_workers,
        seed=args.seed,
    )
    for row in summaries:
        print(
            f"{Path(row['movie_config']).stem}: "
            f"{row['n_budding_events']} events | "
            f"{row['budding_regions_overlay_tif']} | "
            f"{row['budding_visualization_tif']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
