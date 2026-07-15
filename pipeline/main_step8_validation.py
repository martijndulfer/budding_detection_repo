"""Run only Step 8 validation from existing lineage outputs."""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict
from pathlib import Path

from .config import PipelineConfig, load_pipeline_config, set_random_seeds
from .paths import expand_path
from .pipeline_cascade import STEP_LINEAGE, PipelineCascade
from .step8_validation import (
    execute_step8_validation,
    merge_step8_results,
    plan_step8_validation,
    step8_output_dir,
)
from .step_cache import save_step_run_config, step_cache_is_valid
from .timing import StepTimer
from .phases import phase_timer_label, STEP_VALIDATION

logger = logging.getLogger(__name__)


def _require_existing(paths: list[Path]) -> None:
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        joined = "\n  - ".join([""] + missing)
        raise FileNotFoundError(
            "Step 8 validation requires existing Step 6 lineage outputs. Missing:" + joined
        )


def run_step8_validation_only(
    *,
    input_data: str | Path,
    experiment_dir: str | Path,
    config: PipelineConfig,
    input_data_segmentation: str | Path | None = None,
    force: bool = False,
) -> dict[str, str]:
    """Run Step 8 mother-ranker, budding, and daughter ROI validation."""
    if config.step8 is None:
        raise ValueError(
            "Config has no step8 block. Add a step8: section to YAML (see configs/README.md)."
        )

    input_data = expand_path(input_data)
    experiment_dir = expand_path(experiment_dir)
    input_data_segmentation = expand_path(input_data_segmentation or input_data)
    set_random_seeds(config.seed)

    input_name = Path(input_data).stem.replace(".", "_")
    input_subdir = Path(experiment_dir) / f"eval_{input_name}"
    lineage_dir = input_subdir / "lineages"
    step8_dir = step8_output_dir(input_subdir)

    _require_existing(
        [
            lineage_dir / "bud_parent_assignments.csv",
            lineage_dir / "mother_assignment_predictions.csv",
            lineage_dir / "mother_candidate_features.csv",
        ]
    )

    cascade = PipelineCascade()
    if force:
        cascade.note_step_ran(STEP_LINEAGE)

    step8_cfg_path = step8_dir / "run_config.yaml"
    step8_run_cfg = {
        "step": STEP_VALIDATION,
        "step8": asdict(config.step8),
        "lineage_csv": str(lineage_dir / "bud_parent_assignments.csv"),
        "force": bool(force),
    }
    step8_cached = step_cache_is_valid(
        outputs=[
            step8_dir / "step8_mother_ranker_validation_summary.json",
            step8_dir / "step8_budding_annotation_validation_summary.json",
            step8_dir / "step8_daughter_roi_validation_summary.json",
        ],
        config_path=step8_cfg_path,
        current_payload=step8_run_cfg,
    )

    plan = plan_step8_validation(
        eval_dir=input_subdir,
        step8_cfg=config.step8,
        cascade=cascade,
    )

    results: dict[str, str] = {
        "experiment_dir": str(experiment_dir),
        "input_subdir": str(input_subdir),
        "step8_dir": str(step8_dir),
    }

    timer = StepTimer()
    if plan.fully_skipped and step8_cached and not force:
        timer.skip(phase_timer_label(STEP_VALIDATION), log=logger)
        step8_out = dict(plan.cached)
    else:
        with timer.step(phase_timer_label(STEP_VALIDATION), log=logger):
            step8_out = execute_step8_validation(
                plan,
                input_name=input_name,
                lineage_dir=lineage_dir,
                step8_cfg=config.step8,
                input_movie=input_data_segmentation,
            )
            step8_dir.mkdir(parents=True, exist_ok=True)
            save_step_run_config(step8_cfg_path, step8_run_cfg)

    merge_step8_results(results, step8_out)
    timer.log_summary(log=logger, title=f"Step 8 timing summary ({input_name})")
    return results


def main() -> dict[str, str]:
    parser = argparse.ArgumentParser(
        description="Run only Step 8 validation from existing lineage outputs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument(
        "--experiment-dir",
        type=str,
        default=None,
        help="Existing experiment directory override. Defaults to tarrow.experiment_dir from config.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run all Step 8 sub-validations even when cached outputs exist.",
    )
    args = parser.parse_args()

    config = load_pipeline_config(args.config)
    if not config.input_data:
        raise ValueError("input_data must be set in config")

    if args.experiment_dir is not None:
        experiment_dir = Path(expand_path(args.experiment_dir))
    else:
        if not config.tarrow.experiment_dir:
            raise ValueError(
                "Provide --experiment-dir or set tarrow.experiment_dir in config for Step 8 runs."
            )
        experiment_dir = Path(expand_path(config.tarrow.experiment_dir))

    return run_step8_validation_only(
        input_data=config.input_data,
        experiment_dir=experiment_dir,
        config=config,
        input_data_segmentation=config.input_data_segmentation,
        force=bool(args.force),
    )


if __name__ == "__main__":
    main()
