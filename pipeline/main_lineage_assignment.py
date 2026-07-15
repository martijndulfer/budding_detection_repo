"""
Run only lineage/mother-assignment stages (steps 6-8) from precomputed movie outputs.
"""

import argparse
import logging
from dataclasses import asdict
from pathlib import Path

from .apply_cell_track_stitch import run_cell_track_stitch_phase
from .config import PipelineConfig, load_pipeline_config, set_random_seeds
from .paths import expand_path
from .pipeline_cascade import (
    PipelineCascade,
    STEP_LINEAGE,
    STEP_VALIDATION,
    STEP_VISUALIZATION,
)
from .step6_track_lineages import track_lineages, validate_step6_output_ids
from .step7_visualize_lineages import visualize_lineages
from .step8_validation import (
    execute_step8_validation,
    merge_step8_results,
    plan_step8_validation,
    step8_output_dir,
)
from .step_cache import save_step_run_config, step_cache_is_valid
from .timing import StepTimer
from .phases import phase_timer_label

logger = logging.getLogger(__name__)


def _require_existing(paths: list[Path]) -> None:
    """Raise FileNotFoundError when any prerequisite Step 1-5 artifact is missing."""
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        joined = "\n  - ".join([""] + missing)
        raise FileNotFoundError(
            "Lineage-only run requires existing outputs from steps 1-5. Missing files:" + joined
        )


def run_lineage_assignment_pipeline(
    *,
    input_data: str | Path,
    experiment_dir: str | Path,
    config: PipelineConfig,
    input_data_segmentation: str | Path | None = None,
    cascade: PipelineCascade | None = None,
    skip_visualization: bool = False,
) -> dict[str, str]:
    """Run steps 6-8 using previously generated step 1-5 artifacts."""
    input_data = expand_path(input_data)
    experiment_dir = expand_path(experiment_dir)
    input_data_segmentation = expand_path(input_data_segmentation)
    set_random_seeds(config.seed)

    if input_data_segmentation is None:
        input_data_segmentation = input_data

    input_name = Path(input_data).stem.replace(".", "_")
    input_subdir = Path(experiment_dir) / f"eval_{input_name}"
    annotation_dir = input_subdir / "annotations"
    budding_dir = input_subdir / "budding_regions"
    segmentation_dir = input_subdir / "segmentation"
    lineage_dir = input_subdir / "lineages"
    visualization_dir = input_subdir / "visualizations"
    step8_dir = step8_output_dir(input_subdir)

    bud_regions_csv = annotation_dir / "regions.csv"
    bud_masks_npz = budding_dir / "budding_regions_detection_masks.npz"
    cell_regions_csv = segmentation_dir / "regions.csv"
    cell_masks_npz = segmentation_dir / "cell_detection_masks.npz"
    _require_existing([bud_regions_csv, bud_masks_npz, cell_regions_csv, cell_masks_npz])

    cascade = cascade or PipelineCascade()
    timer = StepTimer()

    movie_id = config.track_stitch.movie_id or input_name
    run_cell_track_stitch_phase(
        segmentation_dir=segmentation_dir,
        movie_id=movie_id,
        cfg=config.track_stitch,
        cascade=cascade,
        timer=timer,
        upstream_ran=False,
    )

    results: dict[str, str] = {
        "experiment_dir": str(experiment_dir),
        "input_subdir": str(input_subdir),
        "lineage_dir": str(lineage_dir),
        "visualization_dir": str(visualization_dir),
        "step8_dir": str(step8_dir),
    }

    lineage_csv = lineage_dir / "bud_parent_assignments.csv"
    step6_cfg_path = lineage_dir / "run_config.yaml"
    step6_run_cfg = {
        "step": STEP_LINEAGE,
        "lineage": asdict(config.lineage),
        "pipeline_mode": str(config.mode),
        "input_data_segmentation": str(input_data_segmentation),
        "bud_regions_csv": str(bud_regions_csv),
        "bud_masks_npz": str(bud_masks_npz),
        "cell_regions_csv": str(cell_regions_csv),
        "cell_masks_npz": str(cell_masks_npz),
        "track_stitch": asdict(config.track_stitch),
        "seed": config.seed,
    }
    step6_cached = step_cache_is_valid(
        outputs=[lineage_csv],
        config_path=step6_cfg_path,
        current_payload=step6_run_cfg,
    )
    if step6_cached:
        ids_ok, ids_reason = validate_step6_output_ids(
            lineage_dir=lineage_dir,
            bud_regions_csv=bud_regions_csv,
            cell_regions_csv=cell_regions_csv,
        )
        if not ids_ok:
            logger.warning(
                "Step 6 cache invalidated by ID consistency check (%s); rerunning lineage assignment.",
                ids_reason,
            )
            step6_cached = False
    if not cascade.should_skip(STEP_LINEAGE, step6_cached):
        with timer.step(phase_timer_label(STEP_LINEAGE), log=logger):
            track_lineages(
                bud_regions_csv=bud_regions_csv,
                bud_masks_npz=bud_masks_npz,
                cell_regions_csv=cell_regions_csv,
                cell_masks_npz=cell_masks_npz,
                input_movie=input_data_segmentation,
                output_path=lineage_dir,
                config=config.lineage,
                seed=config.seed,
                pipeline_mode=config.mode,
            )
        save_step_run_config(step6_cfg_path, step6_run_cfg)
        cascade.note_step_ran(STEP_LINEAGE)
    else:
        timer.skip(phase_timer_label(STEP_LINEAGE), log=logger)
    results["bud_parent_assignments"] = str(lineage_csv)

    lineage_overlay_tif = visualization_dir / "lineage_overlay.tif"
    lineage_event_timeline_tif = visualization_dir / "lineage_event_timeline_overlay.tif"
    lineage_event_timeline_md_tif = (
        visualization_dir / "lineage_event_timeline_mother_daughter_overlay.tif"
    )
    segmentation_overlay_tif = visualization_dir / "segmentation_overlay.tif"
    step7_cfg_path = visualization_dir / "run_config.yaml"
    step7_run_cfg = {
        "step": STEP_VISUALIZATION,
        "lineage": asdict(config.lineage),
        "input_data_segmentation": str(input_data_segmentation),
        "bud_regions_csv": str(bud_regions_csv),
        "bud_masks_npz": str(bud_masks_npz),
        "cell_regions_csv": str(cell_regions_csv),
        "cell_masks_npz": str(cell_masks_npz),
        "lineage_csv": str(lineage_csv),
        "seed": config.seed,
    }
    step7_ready = step_cache_is_valid(
        outputs=[
            lineage_overlay_tif,
            lineage_event_timeline_tif,
            lineage_event_timeline_md_tif,
            segmentation_overlay_tif,
        ],
        config_path=step7_cfg_path,
        current_payload=step7_run_cfg,
    )
    if skip_visualization:
        timer.skip(phase_timer_label(STEP_VISUALIZATION), log=logger)
    elif not cascade.should_skip(STEP_VISUALIZATION, step7_ready):
        visualization_dir.mkdir(parents=True, exist_ok=True)
        with timer.step(phase_timer_label(STEP_VISUALIZATION), log=logger):
            visualize_lineages(
                input_movie=input_data_segmentation,
                bud_regions_csv=bud_regions_csv,
                bud_masks_npz=bud_masks_npz,
                cell_regions_csv=cell_regions_csv,
                cell_masks_npz=cell_masks_npz,
                bud_parent_csv=lineage_csv,
                output_path=visualization_dir,
                config=config.lineage,
                seed=config.seed,
                save_segmentation_overlay=True,
                lineage_dir=lineage_dir,
                mother_model_id=config.lineage.mother_model_type,
                mother_feature_set=config.lineage.feature_set,
            )
        save_step_run_config(step7_cfg_path, step7_run_cfg)
        cascade.note_step_ran(STEP_VISUALIZATION)
    else:
        timer.skip(phase_timer_label(STEP_VISUALIZATION), log=logger)

    results["lineage_overlay"] = str(lineage_overlay_tif)
    results["lineage_event_timeline_overlay"] = str(lineage_event_timeline_tif)
    results["lineage_event_timeline_mother_daughter_overlay"] = str(lineage_event_timeline_md_tif)
    results["segmentation_overlay"] = str(segmentation_overlay_tif)

    if config.step8 is not None:
        step8_cfg_path = step8_output_dir(input_subdir) / "run_config.yaml"
        step8_run_cfg = {
            "step": STEP_VALIDATION,
            "step8": asdict(config.step8),
            "lineage_csv": str(lineage_csv),
            "annotation_regions_csv": str(bud_regions_csv),
            "cell_regions_csv": str(cell_regions_csv),
        }
        step8_cached = step_cache_is_valid(
            outputs=[
                step8_output_dir(input_subdir) / "step8_mother_ranker_validation_summary.json",
                step8_output_dir(input_subdir) / "step8_budding_annotation_validation_summary.json",
            ],
            config_path=step8_cfg_path,
            current_payload=step8_run_cfg,
        )
        if not step8_cached:
            # Invalidate only downstream Step 8 when cached outputs/config mismatch.
            cascade.note_step_ran(STEP_VISUALIZATION)
        step8_plan = plan_step8_validation(
            eval_dir=input_subdir,
            step8_cfg=config.step8,
            cascade=cascade,
        )
        if step8_plan.fully_skipped:
            timer.skip(phase_timer_label(STEP_VALIDATION), log=logger)
            step8_out = step8_plan.cached
        else:
            with timer.step(phase_timer_label(STEP_VALIDATION), log=logger):
                step8_out = execute_step8_validation(
                    step8_plan,
                    input_name=input_name,
                    lineage_dir=lineage_dir,
                    step8_cfg=config.step8,
                    input_movie=input_data_segmentation,
                )
                save_step_run_config(step8_cfg_path, step8_run_cfg)
            cascade.note_step_ran(STEP_VALIDATION)
        merge_step8_results(results, step8_out)

    timer.log_summary(log=logger, title=f"Lineage timing summary ({input_name})")
    return results


def main() -> dict[str, str]:
    """CLI entrypoint for running only pipeline steps 6-8 from YAML config."""
    parser = argparse.ArgumentParser(
        description="Lineage/mother assignment pipeline (steps 6-8 only)",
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
        "--skip-visualization",
        action="store_true",
        help="Skip Step 7 lineage overlay TIFF generation (saves scratch space).",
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
                "Provide --experiment-dir or set tarrow.experiment_dir in config for lineage-only runs."
            )
        experiment_dir = Path(expand_path(config.tarrow.experiment_dir))

    return run_lineage_assignment_pipeline(
        input_data=config.input_data,
        experiment_dir=experiment_dir,
        config=config,
        input_data_segmentation=config.input_data_segmentation,
        skip_visualization=bool(args.skip_visualization),
    )


if __name__ == "__main__":
    main()
