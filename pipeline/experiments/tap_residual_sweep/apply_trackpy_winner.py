"""Set up scratch eval dirs with TAP trackpy winner buds + frozen production segmentation."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from pipeline.config import load_yaml_config
from pipeline.experiments.bud_detection_sweep.apply_winner import resolve_eval_dirs_from_configs

logger = logging.getLogger(__name__)

BUD_ARTIFACT_DIRS = ("budding_regions", "annotations")
FROZEN_FROM_PRODUCTION = ("segmentation", "validation")
LINEAGE_OUTPUT_DIRS = ("lineages", "visualizations")


def _load_joint_winner_trial_dir(best_winners_json: Path) -> Path:
    with best_winners_json.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    joint = payload.get("joint_optimum") or payload.get("recall_optimum")
    if not joint or not joint.get("trial_dir"):
        raise ValueError(f"No joint_optimum trial_dir in {best_winners_json}")
    trial_dir = Path(str(joint["trial_dir"]))
    if not trial_dir.is_dir():
        raise FileNotFoundError(f"Joint trackpy winner trial dir missing: {trial_dir}")
    return trial_dir


def invalidate_lineage_outputs(eval_dir: Path) -> list[str]:
    """Remove Step 6-8 caches only; keep budding + segmentation artifacts."""
    removed: list[str] = []
    for name in LINEAGE_OUTPUT_DIRS:
        path = eval_dir / name
        if path.exists():
            shutil.rmtree(path)
            removed.append(name)
    for path in sorted(eval_dir.glob("step8*")):
        if path.is_dir():
            shutil.rmtree(path)
            removed.append(path.name)
    return removed


def _copy_tree(src: Path, dst: Path) -> None:
    if not src.is_dir():
        raise FileNotFoundError(f"Missing source directory: {src}")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def setup_scratch_eval_for_movie(
    *,
    movie_name: str,
    production_eval_dir: Path,
    scratch_eval_dir: Path,
    trial_dir: Path,
) -> dict[str, Any]:
    """Copy frozen segmentation + validation and overlay trackpy-winner budding artifacts."""
    trial_movie_dir = trial_dir / movie_name
    if not trial_movie_dir.is_dir():
        raise FileNotFoundError(f"Missing trial movie dir: {trial_movie_dir}")

    scratch_eval_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}

    for subdir in FROZEN_FROM_PRODUCTION:
        src = production_eval_dir / subdir
        dst = scratch_eval_dir / subdir
        if not src.is_dir():
            raise FileNotFoundError(f"Missing production {subdir}: {src}")
        _copy_tree(src, dst)
        copied[subdir] = "production_frozen"

    for subdir in BUD_ARTIFACT_DIRS:
        src = trial_movie_dir / subdir
        dst = scratch_eval_dir / subdir
        if not src.is_dir():
            raise FileNotFoundError(f"Missing trial {subdir}: {src}")
        _copy_tree(src, dst)
        copied[subdir] = str(trial_dir)

    removed = invalidate_lineage_outputs(scratch_eval_dir)
    summary = {
        "movie": movie_name,
        "production_eval_dir": str(production_eval_dir),
        "scratch_eval_dir": str(scratch_eval_dir),
        "trial_dir": str(trial_dir),
        "copied": copied,
        "invalidated": removed,
    }
    logger.info(
        "Scratch eval %s ready (buds from %s, seg frozen from production)",
        scratch_eval_dir.name,
        trial_dir.name,
    )
    return summary


def setup_scratch_experiment(
    *,
    best_winners_json: Path,
    movie_config_paths: Sequence[Path],
    scratch_experiment_dir: Path,
    overlay_config_dir: Path,
) -> dict[str, Any]:
    """Create an isolated experiment tree and per-movie overlay YAML configs."""
    trial_dir = _load_joint_winner_trial_dir(best_winners_json)
    scratch_experiment_dir.mkdir(parents=True, exist_ok=True)
    overlay_config_dir.mkdir(parents=True, exist_ok=True)

    movie_summaries: list[dict[str, Any]] = []
    overlay_paths: list[str] = []

    config_by_movie: dict[str, Path] = {}
    for cfg_path in movie_config_paths:
        cfg = load_yaml_config(cfg_path)
        input_data = cfg.get("input_data")
        if not input_data:
            raise ValueError(f"Missing input_data in {cfg_path}")
        input_stem = Path(str(input_data)).stem.replace(".", "_")
        movie_key = input_stem if input_stem.startswith("mov") else cfg_path.stem.split("_")[-1]
        config_by_movie[movie_key] = cfg_path

    for movie_name, production_eval_dir in resolve_eval_dirs_from_configs(list(movie_config_paths)):
        cfg_path = config_by_movie.get(movie_name)
        if cfg_path is None:
            raise KeyError(f"No movie config found for movie_name={movie_name}")
        cfg = load_yaml_config(cfg_path)
        input_data = cfg.get("input_data")
        if not input_data:
            raise ValueError(f"Missing input_data in {cfg_path}")
        input_stem = Path(str(input_data)).stem.replace(".", "_")
        scratch_eval_dir = scratch_experiment_dir / f"eval_{input_stem}"

        movie_summaries.append(
            setup_scratch_eval_for_movie(
                movie_name=movie_name,
                production_eval_dir=production_eval_dir,
                scratch_eval_dir=scratch_eval_dir,
                trial_dir=trial_dir,
            )
        )

        overlay = dict(cfg)
        overlay.pop("extends", None)
        tarrow = dict(overlay.get("tarrow") or {})
        tarrow["experiment_dir"] = str(scratch_experiment_dir)
        overlay["tarrow"] = tarrow
        overlay_dst = overlay_config_dir / f"{cfg_path.stem}.tap_v2_joint.yaml"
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
    meta_path = scratch_experiment_dir / "tap_v2_joint_setup.json"
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build scratch eval dirs with TAP trackpy joint winner buds + frozen segmentation",
    )
    parser.add_argument(
        "--best-winners-json",
        required=True,
        help="phase_trackpy_joint/best_winners.json",
    )
    parser.add_argument(
        "--movie-config",
        action="append",
        required=True,
        dest="movie_configs",
        help="Per-movie pipeline YAML (repeatable)",
    )
    parser.add_argument(
        "--scratch-experiment-dir",
        required=True,
        help="Isolated experiment root (eval_mov* written here only)",
    )
    parser.add_argument(
        "--overlay-config-dir",
        required=True,
        help="Directory for overlay YAML configs pointing at scratch experiment",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_args(argv)
    payload = setup_scratch_experiment(
        best_winners_json=Path(args.best_winners_json),
        movie_config_paths=[Path(p) for p in args.movie_configs],
        scratch_experiment_dir=Path(args.scratch_experiment_dir),
        overlay_config_dir=Path(args.overlay_config_dir),
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
