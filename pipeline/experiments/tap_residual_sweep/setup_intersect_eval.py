"""Scratch eval dirs: TAP v2 tracks + intersected production masks + frozen segmentation."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Any, Sequence

import yaml

from pipeline.config import load_yaml_config
from pipeline.experiments.bud_detection_sweep.apply_winner import resolve_eval_dirs_from_configs
from pipeline.experiments.tap_residual_sweep.apply_trackpy_winner import (
    _load_joint_winner_trial_dir,
    invalidate_lineage_outputs,
)
from pipeline.experiments.tap_residual_sweep.intersect_pipeline_masks import (
    write_intersected_bud_artifacts,
)

logger = logging.getLogger(__name__)

FROZEN_FROM_PRODUCTION = ("segmentation", "validation")


def _copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def setup_intersect_eval_for_movie(
    *,
    movie_name: str,
    production_eval_dir: Path,
    scratch_eval_dir: Path,
    trial_movie_dir: Path,
) -> dict[str, Any]:
    scratch_eval_dir.mkdir(parents=True, exist_ok=True)

    for subdir in FROZEN_FROM_PRODUCTION:
        _copy_tree(production_eval_dir / subdir, scratch_eval_dir / subdir)

    tap_regions = trial_movie_dir / "annotations" / "regions.csv"
    tap_masks = trial_movie_dir / "budding_regions" / "budding_regions_detection_masks.npz"
    prod_regions = production_eval_dir / "annotations" / "regions.csv"
    prod_masks = production_eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"

    intersect_summary = write_intersected_bud_artifacts(
        tap_regions_csv=tap_regions,
        tap_masks_npz=tap_masks,
        prod_regions_csv=prod_regions,
        prod_masks_npz=prod_masks,
        out_annotations_dir=scratch_eval_dir / "annotations",
        out_budding_dir=scratch_eval_dir / "budding_regions",
    )

    removed = invalidate_lineage_outputs(scratch_eval_dir)
    return {
        "movie": movie_name,
        "production_eval_dir": str(production_eval_dir),
        "scratch_eval_dir": str(scratch_eval_dir),
        "trial_movie_dir": str(trial_movie_dir),
        "intersect": intersect_summary,
        "invalidated": removed,
    }


def setup_intersect_experiment(
    *,
    best_winners_json: Path,
    movie_config_paths: Sequence[Path],
    scratch_experiment_dir: Path,
    overlay_config_dir: Path,
) -> dict[str, Any]:
    trial_dir = _load_joint_winner_trial_dir(best_winners_json)
    scratch_experiment_dir.mkdir(parents=True, exist_ok=True)
    overlay_config_dir.mkdir(parents=True, exist_ok=True)

    config_by_movie: dict[str, Path] = {}
    for cfg_path in movie_config_paths:
        cfg = load_yaml_config(cfg_path)
        input_data = cfg.get("input_data")
        if not input_data:
            raise ValueError(f"Missing input_data in {cfg_path}")
        input_stem = Path(str(input_data)).stem.replace(".", "_")
        movie_key = input_stem if input_stem.startswith("mov") else cfg_path.stem.split("_")[-1]
        config_by_movie[movie_key] = cfg_path

    movie_summaries: list[dict[str, Any]] = []
    overlay_paths: list[str] = []

    for movie_name, production_eval_dir in resolve_eval_dirs_from_configs(list(movie_config_paths)):
        cfg_path = config_by_movie[movie_name]
        cfg = load_yaml_config(cfg_path)
        input_stem = Path(str(cfg["input_data"])).stem.replace(".", "_")
        scratch_eval_dir = scratch_experiment_dir / f"eval_{input_stem}"
        trial_movie_dir = trial_dir / movie_name

        movie_summaries.append(
            setup_intersect_eval_for_movie(
                movie_name=movie_name,
                production_eval_dir=production_eval_dir,
                scratch_eval_dir=scratch_eval_dir,
                trial_movie_dir=trial_movie_dir,
            )
        )

        overlay = dict(cfg)
        overlay.pop("extends", None)
        tarrow = dict(overlay.get("tarrow") or {})
        tarrow["experiment_dir"] = str(scratch_experiment_dir)
        overlay["tarrow"] = tarrow
        overlay_dst = overlay_config_dir / f"{cfg_path.stem}.tap_v2_intersect.yaml"
        with overlay_dst.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(overlay, handle, default_flow_style=False, sort_keys=False)
        overlay_paths.append(str(overlay_dst))

    payload = {
        "scratch_experiment_dir": str(scratch_experiment_dir),
        "trial_dir": str(trial_dir),
        "best_winners_json": str(best_winners_json),
        "overlay_configs": overlay_paths,
        "movies": movie_summaries,
    }
    meta_path = scratch_experiment_dir / "tap_v2_intersect_setup.json"
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TAP v2 tracks + intersected production masks on scratch eval dirs",
    )
    parser.add_argument("--best-winners-json", required=True)
    parser.add_argument("--movie-config", action="append", required=True, dest="movie_configs")
    parser.add_argument("--scratch-experiment-dir", required=True)
    parser.add_argument("--overlay-config-dir", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_args(argv)
    payload = setup_intersect_experiment(
        best_winners_json=Path(args.best_winners_json),
        movie_config_paths=[Path(p) for p in args.movie_configs],
        scratch_experiment_dir=Path(args.scratch_experiment_dir),
        overlay_config_dir=Path(args.overlay_config_dir),
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
