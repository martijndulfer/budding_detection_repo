"""SLURM-oriented input resolution and manifest writing."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from pipeline.paths import expand_path

from .config import ThesisResultsConfig, load_thesis_config, write_resolved_config
from .discovery import discover_condition_inputs, movie_paths_from_config, stage_condition_inputs
from .experiment import git_commit, snapshot_movie_pipeline_configs

logger = logging.getLogger(__name__)


@dataclass
class ThesisExperimentManifest:
    job_id: str
    scratch_root: str
    experiment_root: str
    git_commit: str | None
    suite_config_path: str
    config_resolved_path: str
    movies: List[str]
    crop_details: List[str]
    track_versions: List[str]
    conditions: List[Dict[str, Any]]
    movie_paths: Dict[str, Dict[str, str]]
    symlink_segmentation: bool
    symlink_tap_features: bool
    production_experiment_dir: str | None
    crop_run_root: str | None
    slurm: Dict[str, Any]

    def write(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, default=str) + "\n", encoding="utf-8")


def _default_scratch() -> Path:
    user = os.environ.get("USER", os.environ.get("LOGNAME", ""))
    return Path(f"/scratch/{user}/runtime_data/yeast")


def apply_env_overrides(cfg: ThesisResultsConfig) -> ThesisResultsConfig:
    """Apply common submit-time environment overrides."""
    from dataclasses import replace

    data = cfg.data
    roots = dict(data.crop_detail_roots)
    if os.environ.get("LOMO_ROOT"):
        lomo = str(expand_path(os.environ["LOMO_ROOT"]))
        for key in list(roots.keys()):
            roots[key] = f"{lomo}/{key}" if key != "production_reference" else roots[key]
    if os.environ.get("CROP_RUN_ROOT"):
        data = replace(data, crop_run_root=os.environ["CROP_RUN_ROOT"])
    if os.environ.get("PRODUCTION_EXPERIMENT_DIR"):
        data = replace(data, production_experiment_dir=os.environ["PRODUCTION_EXPERIMENT_DIR"])
    if os.environ.get("MOVIES"):
        movies = os.environ["MOVIES"].split()
        data = replace(data, movies=movies)
    return replace(cfg, data=replace(data, crop_detail_roots=roots))


def resolve_manifest(
    *,
    cfg: ThesisResultsConfig,
    job_id: str,
    scratch_root: Path,
    experiment_root: Path,
    suite_config_path: Path,
    only_crop_detail: Optional[str] = None,
    only_track_version: Optional[str] = None,
    stage_inputs: Optional[str] = None,
    verify_only: bool = False,
) -> ThesisExperimentManifest:
    cfg = apply_env_overrides(cfg)
    crop_details = list(cfg.resolved_crop_roots().keys())
    track_versions = list(cfg.data.track_versions.keys())
    if only_crop_detail:
        crop_details = [only_crop_detail]
    if only_track_version:
        track_versions = [only_track_version]

    staged_dir = experiment_root / "inputs" / "staged"
    stage_mode = stage_inputs or cfg.stage_inputs
    conditions: List[Dict[str, Any]] = []
    force_rebuild_upstream = os.environ.get("REBUILD_UPSTREAM", "0") == "1"

    for crop_detail in crop_details:
        for track_version in track_versions:
            inputs = discover_condition_inputs(
                cfg,
                crop_detail=crop_detail,
                track_version=track_version,
                features_build_dir=experiment_root / "inputs" / "built_features",
                force_rebuild_upstream=force_rebuild_upstream,
                skip_upstream_build=verify_only,
            )
            if inputs is None:
                conditions.append(
                    {
                        "crop_detail": crop_detail,
                        "track_version": track_version,
                        "status": "missing_inputs",
                    }
                )
                continue
            if stage_mode != "none":
                inputs = stage_condition_inputs(inputs, staged_dir, stage_mode)
            conditions.append(
                {
                    "crop_detail": crop_detail,
                    "track_version": track_version,
                    "status": "ready",
                    "candidates_csv": str(inputs.candidates_csv.resolve()),
                    "bud_regions_csv": str(inputs.bud_regions_csv.resolve())
                    if inputs.bud_regions_csv
                    else None,
                    "cell_regions_csv": str(inputs.cell_regions_csv.resolve())
                    if inputs.cell_regions_csv
                    else None,
                    "crop_root": str(inputs.crop_root.resolve()),
                }
            )

    inputs_dir = experiment_root / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = inputs_dir / "config_resolved.yaml"
    write_resolved_config(cfg, resolved_path)
    if suite_config_path.is_file():
        shutil.copy2(suite_config_path, inputs_dir / "config_source.yaml")
    snapshot_movie_pipeline_configs(inputs_dir, movie_paths_from_config(cfg))

    manifest = ThesisExperimentManifest(
        job_id=job_id,
        scratch_root=str(scratch_root.resolve()),
        experiment_root=str(experiment_root.resolve()),
        git_commit=git_commit(),
        suite_config_path=str(suite_config_path.resolve()),
        config_resolved_path=str(resolved_path.resolve()),
        movies=list(cfg.data.movies),
        crop_details=crop_details,
        track_versions=track_versions,
        conditions=conditions,
        movie_paths=movie_paths_from_config(cfg),
        symlink_segmentation=cfg.data.symlink_segmentation,
        symlink_tap_features=cfg.data.symlink_tap_features,
        production_experiment_dir=cfg.data.production_experiment_dir,
        crop_run_root=cfg.data.crop_run_root,
        slurm={
            "job_id": job_id,
            "array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "submit_host": os.environ.get("SLURM_SUBMIT_HOST"),
        },
    )
    manifest.write(inputs_dir / "inputs.json")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Resolve thesis_results SLURM inputs")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, default=None)
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--out-manifest", type=Path, required=True)
    parser.add_argument("--only-crop-detail", default=None)
    parser.add_argument("--only-track-version", default=None)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check existing built_features only; do not rebuild upstream or candidates.",
    )
    args = parser.parse_args(argv)

    job_id = args.job_id or os.environ.get("SLURM_JOB_ID", "local")
    scratch = args.scratch_root or _default_scratch()
    cfg = load_thesis_config(args.config)
    verify_only = args.verify_only or os.environ.get("VERIFY_ONLY", "0") == "1"
    manifest = resolve_manifest(
        cfg=cfg,
        job_id=str(job_id),
        scratch_root=scratch,
        experiment_root=args.experiment_root,
        suite_config_path=args.config,
        only_crop_detail=args.only_crop_detail,
        only_track_version=args.only_track_version,
        verify_only=verify_only,
    )
    manifest.write(args.out_manifest)

    if args.verify:
        print(f"job_id={manifest.job_id}")
        print(f"experiment_root={manifest.experiment_root}")
        print(f"conditions={len(manifest.conditions)}")
        for c in manifest.conditions:
            print(f"  {c['crop_detail']}/{c['track_version']}: {c['status']}")
        ready = sum(1 for c in manifest.conditions if c.get("status") == "ready")
        print(f"ready={ready}/{len(manifest.conditions)}")
        if ready == 0:
            raise SystemExit(
                "No conditions ready — check crop_detail_roots, crop_run_root, and experiment inputs."
            )


if __name__ == "__main__":
    main()
