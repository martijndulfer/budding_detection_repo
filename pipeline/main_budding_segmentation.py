"""Run only budding-detection + segmentation stages (steps 1-5).

This entrypoint is intentionally split from lineage/mother assignment so movie-level
preprocessing can be done independently before downstream lineage annotation.
"""

import argparse
import json
import logging
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .apply_cell_track_stitch import run_cell_track_stitch_phase
from .config import PipelineConfig, load_pipeline_config, set_random_seeds
from .config_snapshot import write_resolved_pipeline_config
from .paths import expand_path, generate_output_dir
from .pipeline_cascade import (
    PipelineCascade,
    STEP_ANNOTATION,
    STEP_BUDDING,
    STEP_FEATURES,
    STEP_SEGMENTATION,
    STEP_TARROW,
)
from .step1_train_tarrow import load_trained_model, train_tarrow_model
from .step0_preprocess_segmentation_movie import run_segmentation_preprocess_phase
from .step2_extract_features import extract_tarrow_features
from .step3_preprocess_features import preprocess_budding_features
from .step4_segment_cells import segment_cells_cellpose
from .step5_annotate_budding_tracks import annotate_budding_cells, budding_annotation_outputs_stale
from .crop_detail_approaches import resolve_post_track_detail_config
from .step_cache import save_step_run_config, step_cache_is_valid
from .tap_residual_post_track_detail import apply_post_track_detail_to_movie_dir
from .timing import StepTimer
from .phases import phase_timer_label

logger = logging.getLogger(__name__)


def _maybe_copy_source_config(
    *,
    source_config_path: str | Path | None,
    experiment_dir: Path,
    results: dict[str, str],
) -> None:
    """Copy the user-provided config into the experiment directory for provenance."""
    if source_config_path is None:
        return
    src = expand_path(source_config_path)
    if src is not None and src.is_file():
        dest = experiment_dir / src.name
        shutil.copy2(src, dest)
        results["config_source"] = str(dest)


def _resolve_tarrow_model(
    *,
    config: PipelineConfig,
    train_tarrow: bool,
    input_data: Path,
    experiment_dir: Path,
    tarrow_experiment_dir: Path | None,
    timer: StepTimer,
    results: dict[str, str],
):
    """Train or load the TArrow model and update ``results`` with model path."""
    if train_tarrow:
        config.tarrow.split_train = config.tarrow.split_train or [(0.1, 1.0)]
        config.tarrow.split_val = config.tarrow.split_val or [(0.0, 0.1)]
        tarrow_train_dir = experiment_dir / "tarrow"
        with timer.step(phase_timer_label(STEP_TARROW, "train"), log=logger):
            model = train_tarrow_model(
                config=config.tarrow,
                input_train=[str(input_data)],
                output_dir=str(tarrow_train_dir),
            )
        results["tarrow_model"] = str(tarrow_train_dir / "model_state.pt")
        return model

    if tarrow_experiment_dir is None:
        raise ValueError("tarrow.experiment_dir is required when tarrow.train=false")
    with timer.step(phase_timer_label(STEP_TARROW, "load"), log=logger):
        model = load_trained_model(tarrow_experiment_dir, device=config.tarrow.gpu or "cpu")
    results["tarrow_model"] = str(Path(tarrow_experiment_dir) / "model_state.pt")
    return model


def _run_feature_extraction(
    *,
    model,
    input_data: Path,
    features_dir: Path,
    config: PipelineConfig,
    cascade: PipelineCascade,
    timer: StepTimer,
    tarrow_model_path: str,
) -> Path:
    """Run step 2 feature extraction when needed and return the feature NPZ path."""
    features_npz = features_dir / "extracted_features.npz"
    feature_cache_cfg = features_dir / "run_config.yaml"
    feature_run_cfg = {
        "step": STEP_FEATURES,
        "input_data": str(input_data),
        "tarrow_model_path": tarrow_model_path,
        "seed": config.seed,
        "tarrow": asdict(config.tarrow),
    }
    features_cached = step_cache_is_valid(
        outputs=[features_npz],
        config_path=feature_cache_cfg,
        current_payload=feature_run_cfg,
    )
    if not cascade.should_skip(STEP_FEATURES, features_cached):
        with timer.step(phase_timer_label(STEP_FEATURES), log=logger):
            extract_tarrow_features(
                model=model,
                input_path=input_data,
                output_path=features_dir,
                batch_size=config.tarrow.batch_size,
                device=config.tarrow.gpu or "cpu",
                seed=config.seed,
            )
        save_step_run_config(feature_cache_cfg, feature_run_cfg)
        cascade.note_step_ran(STEP_FEATURES)
    else:
        timer.skip(phase_timer_label(STEP_FEATURES), log=logger)
    return features_npz


def _resolve_segmentation_input_movie(
    *,
    config: PipelineConfig,
    input_data: Path,
    experiment_dir: Path,
    input_data_segmentation: Path | None,
    cascade: PipelineCascade,
    timer: StepTimer,
    results: dict[str, str],
) -> Path:
    """Return the movie path used for Cellpose (phase 3)."""
    preprocess_cfg = config.segmentation_preprocess
    if preprocess_cfg.enabled:
        source = Path(expand_path(preprocess_cfg.source or input_data))
        edge2_path = run_segmentation_preprocess_phase(
            config=preprocess_cfg,
            source_path=source,
            experiment_dir=experiment_dir,
            cascade=cascade,
            timer=timer,
        )
        results["segmentation_preprocess_source"] = str(source)
        results["input_data_segmentation"] = str(edge2_path)
        config.input_data_segmentation = str(edge2_path)
        if config.lineage.mother_image_enable:
            config.lineage.mother_image_movie = str(edge2_path)
        return edge2_path

    resolved = input_data_segmentation or input_data
    results["input_data_segmentation"] = str(resolved)
    return Path(resolved)


def _run_cell_segmentation_phase(
    *,
    config: PipelineConfig,
    input_data_segmentation: Path,
    cellpose_model_path: Path | None,
    features_npz: Path,
    budding_dir: Path,
    segmentation_dir: Path,
    cascade: PipelineCascade,
    timer: StepTimer,
) -> tuple[Path, Path, Path, bool]:
    """Run ROI prepass (if enabled) and Cellpose segmentation, returning key paths."""
    budding_npy = budding_dir / "budding_regions.npy"
    roi_prep_cfg_path = budding_dir / "run_config.yaml"
    roi_prep_run_cfg = {
        "step": STEP_BUDDING,
        "bud_extraction": asdict(config.bud_extraction),
        "features_npz": str(features_npz),
        "seed": config.seed,
    }
    budding_ready = step_cache_is_valid(
        outputs=[budding_npy],
        config_path=roi_prep_cfg_path,
        current_payload=roi_prep_run_cfg,
    )

    if getattr(config.cellpose, "bud_roi_resegment", False) or getattr(
        config.cellpose, "mother_roi_resegment", False
    ):
        budding_dir.mkdir(parents=True, exist_ok=True)
        if not cascade.should_skip(STEP_SEGMENTATION, budding_ready):
            with timer.step(phase_timer_label(STEP_SEGMENTATION, "budding ROI prep"), log=logger):
                logger.info("Budding ROI prep (required before Cellpose bud/mother ROI pass)")
                preprocess_budding_features(
                    input_features=features_npz,
                    feature_channel=config.bud_extraction.feature_channel,
                    output_path=budding_dir,
                    config=config.bud_extraction,
                    seed=config.seed,
                )
                save_step_run_config(roi_prep_cfg_path, roi_prep_run_cfg)
            budding_ready = budding_npy.exists()
            # ROI prep writes ``budding_regions.npy`` (step 4 artifact). Marking this as
            # STEP_BUDDING avoids incorrectly invalidating step 3 when segmentation
            # outputs are already cached (e.g., frozen-anchor refresh workflows).
            cascade.note_step_ran(STEP_BUDDING)
        else:
            timer.skip(phase_timer_label(STEP_SEGMENTATION, "budding ROI prep"), log=logger)

    detections_csv = segmentation_dir / "detections.csv"
    masks_npy = segmentation_dir / "masks.npy"
    instance_seg_tif = segmentation_dir / "instance_segmentation.tif"
    cell_regions_csv = segmentation_dir / "regions.csv"
    cell_masks_npz = segmentation_dir / "cell_detection_masks.npz"
    segmentation_cfg_path = segmentation_dir / "run_config.yaml"
    segmentation_run_cfg = {
        "step": STEP_SEGMENTATION,
        "input_data_segmentation": str(input_data_segmentation),
        "cellpose_model_path": str(cellpose_model_path) if cellpose_model_path else None,
        "seed": config.seed,
        "cellpose": asdict(config.cellpose),
        "cell_tracking": asdict(config.cell_tracking),
        "budding_regions_path": str(budding_npy),
    }
    segmentation_ready = step_cache_is_valid(
        outputs=[detections_csv, masks_npy, instance_seg_tif, cell_regions_csv, cell_masks_npz],
        config_path=segmentation_cfg_path,
        current_payload=segmentation_run_cfg,
    )
    segmentation_ran = False
    if not cascade.should_skip(STEP_SEGMENTATION, segmentation_ready):
        budding_for_cellpose: np.ndarray | None = None
        if (
            getattr(config.cellpose, "bud_roi_resegment", False)
            or getattr(config.cellpose, "mother_roi_resegment", False)
        ) and budding_npy.exists():
            budding_for_cellpose = np.load(budding_npy)
        with timer.step(phase_timer_label(STEP_SEGMENTATION), log=logger):
            segment_cells_cellpose(
                input_images=input_data_segmentation,
                model_path=cellpose_model_path,
                output_path=segmentation_dir,
                model_type=config.cellpose.model_type,
                use_gpu=config.cellpose.use_gpu,
                diameter=config.cellpose.diameter,
                channel_index=config.cellpose.channel_index,
                segment_min_size=config.cellpose.segment_min_size,
                keep_max_size=config.cellpose.keep_max_size,
                cellprob_threshold=config.cellpose.cellprob_threshold,
                flow_threshold=config.cellpose.flow_threshold,
                save_masks=True,
                save_dataframe=True,
                seed=config.seed,
                frame_parallel_workers=config.cellpose.frame_parallel_workers,
                cell_tracking=config.cell_tracking,
                budding_regions=budding_for_cellpose,
                bud_roi_resegment=config.cellpose.bud_roi_resegment,
                bud_roi_dilation=config.cellpose.bud_roi_dilation,
                bud_roi_padding=config.cellpose.bud_roi_padding,
                bud_roi_diameter=config.cellpose.bud_roi_diameter,
                bud_roi_min_size=config.cellpose.bud_roi_min_size,
                bud_roi_max_new_area=config.cellpose.bud_roi_max_new_area,
                bud_roi_require_centroid_in_bud=config.cellpose.bud_roi_require_centroid_in_bud,
                mother_roi_resegment=config.cellpose.mother_roi_resegment,
                mother_roi_padding=config.cellpose.mother_roi_padding,
                mother_roi_bud_dilation=config.cellpose.mother_roi_bud_dilation,
                mother_roi_diameter=config.cellpose.mother_roi_diameter,
                mother_roi_min_size=config.cellpose.mother_roi_min_size,
                mother_roi_min_area=config.cellpose.mother_roi_min_area,
                mother_roi_max_area=config.cellpose.mother_roi_max_area,
                mother_roi_min_halo_overlap=config.cellpose.mother_roi_min_halo_overlap,
                mother_roi_max_existing_overlap=config.cellpose.mother_roi_max_existing_overlap,
            )
        save_step_run_config(segmentation_cfg_path, segmentation_run_cfg)
        cascade.note_step_ran(STEP_SEGMENTATION)
        segmentation_ran = True
    else:
        timer.skip(phase_timer_label(STEP_SEGMENTATION), log=logger)

    return budding_npy, instance_seg_tif, cell_regions_csv, segmentation_ran


def _run_budding_preprocess_phase(
    *,
    config: PipelineConfig,
    features_npz: Path,
    budding_dir: Path,
    cascade: PipelineCascade,
    timer: StepTimer,
) -> bool:
    """Run step 4 bud-region preprocessing; returns whether preprocessing reran."""
    budding_npy = budding_dir / "budding_regions.npy"
    step4_cfg_path = budding_dir / "run_config.yaml"
    step4_run_cfg = {
        "step": STEP_BUDDING,
        "bud_extraction": asdict(config.bud_extraction),
        "features_npz": str(features_npz),
        "seed": config.seed,
    }
    preprocess_ran = False
    step4_cached = step_cache_is_valid(
        outputs=[budding_npy],
        config_path=step4_cfg_path,
        current_payload=step4_run_cfg,
    )
    if not cascade.should_skip(STEP_BUDDING, step4_cached):
        budding_dir.mkdir(parents=True, exist_ok=True)
        with timer.step(phase_timer_label(STEP_BUDDING), log=logger):
            preprocess_budding_features(
                input_features=features_npz,
                feature_channel=config.bud_extraction.feature_channel,
                output_path=budding_dir,
                config=config.bud_extraction,
                seed=config.seed,
            )
            save_step_run_config(step4_cfg_path, step4_run_cfg)
            preprocess_ran = True
        cascade.note_step_ran(STEP_BUDDING)
    else:
        timer.skip(phase_timer_label(STEP_BUDDING), log=logger)
    return preprocess_ran


def _run_annotation_phase(
    *,
    config: PipelineConfig,
    input_data: Path,
    budding_npy: Path,
    budding_dir: Path,
    annotation_dir: Path,
    cascade: PipelineCascade,
    timer: StepTimer,
    preprocess_ran: bool,
) -> tuple[pd.DataFrame, bool]:
    """Run step 5 annotation with stale-output detection and cascade semantics."""
    bud_masks_npz = budding_dir / "budding_regions_detection_masks.npz"
    budding_annotations_csv = annotation_dir / "budding_annotations.csv"
    annotation_cfg_path = annotation_dir / "run_config.yaml"
    annotation_run_cfg = {
        "step": STEP_ANNOTATION,
        "bud_tracking": asdict(config.bud_tracking),
        "input_data": str(input_data),
        "budding_regions_path": str(budding_npy),
        "seed": config.seed,
    }
    annotation_stale, annotation_stale_reason = budding_annotation_outputs_stale(
        budding_npy,
        annotation_dir,
        bud_masks_npz,
    )
    annotation_ready = step_cache_is_valid(
        outputs=[budding_annotations_csv, annotation_dir / "regions.csv", bud_masks_npz],
        config_path=annotation_cfg_path,
        current_payload=annotation_run_cfg,
    ) and not annotation_stale
    can_skip_annotation = annotation_ready and not preprocess_ran

    if cascade.should_skip(STEP_ANNOTATION, can_skip_annotation):
        timer.skip(phase_timer_label(STEP_ANNOTATION), log=logger)
        return pd.read_csv(budding_annotations_csv), False

    if budding_annotations_csv.exists() and (annotation_stale or preprocess_ran):
        reason = annotation_stale_reason if annotation_stale else "preprocessing reran"
        logger.info("Re-annotating budding cells (%s)", reason)
    annotation_dir.mkdir(parents=True, exist_ok=True)
    with timer.step(phase_timer_label(STEP_ANNOTATION), log=logger):
        budding_df, _ = annotate_budding_cells(
            budding_regions=budding_npy,
            output_path=annotation_dir,
            config=config.bud_tracking,
            seed=config.seed,
            input_movie=input_data,
        )
    save_step_run_config(annotation_cfg_path, annotation_run_cfg)
    cascade.note_step_ran(STEP_ANNOTATION)
    return budding_df, True


def _run_post_track_detail_phase(
    *,
    config: PipelineConfig,
    input_data: Path,
    features_npz: Path,
    budding_dir: Path,
    annotation_dir: Path,
    cascade: PipelineCascade,
    timer: StepTimer,
    upstream_ran: bool,
) -> bool:
    """Optional post-TrackPy crop detail; returns whether detail executed."""
    detail_config = resolve_post_track_detail_config(config.bud_extraction)
    if detail_config is None:
        timer.skip(
            phase_timer_label(STEP_ANNOTATION, "post-track crop detail (disabled)"),
            log=logger,
        )
        return False

    input_subdir = budding_dir.parent
    summary_path = budding_dir / "post_track_detail_summary.json"
    cache_path = budding_dir / "post_track_detail_run_config.yaml"
    run_cfg = {
        "step": "post_track_detail",
        "bud_extraction": asdict(detail_config),
        "features_npz": str(features_npz),
        "input_data": str(input_data),
        "seed": config.seed,
    }
    detail_outputs = [
        summary_path,
        annotation_dir / "regions.csv",
        budding_dir / "budding_regions_detection_masks.npz",
    ]
    detail_cached = step_cache_is_valid(
        outputs=detail_outputs,
        config_path=cache_path,
        current_payload=run_cfg,
    ) and not upstream_ran

    if cascade.should_skip(STEP_ANNOTATION, detail_cached):
        timer.skip(
            phase_timer_label(
                STEP_ANNOTATION,
                f"post-track crop detail ({detail_config.tap_residual_detail_crop_threshold_mode})",
            ),
            log=logger,
        )
        return False

    mode = detail_config.tap_residual_detail_crop_threshold_mode
    with timer.step(
        phase_timer_label(STEP_ANNOTATION, f"post-track crop detail ({mode})"),
        log=logger,
    ):
        apply_post_track_detail_to_movie_dir(
            movie_dir=input_subdir,
            features_npz=features_npz,
            feature_channel=detail_config.feature_channel,
            config=detail_config,
            input_movie=input_data,
            regenerate_visualization=bool(config.bud_tracking.save_visualizations),
        )
        summary_path.write_text(
            json.dumps(
                {
                    "mode": mode,
                    "feature_channel": int(detail_config.feature_channel),
                    "features_npz": str(features_npz),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        save_step_run_config(cache_path, run_cfg)
    cascade.note_step_ran(STEP_ANNOTATION)
    return True


def _store_step_output_paths(
    *,
    results: dict[str, str],
    cell_regions_csv: Path,
    segmentation_dir: Path,
    budding_dir: Path,
    annotation_dir: Path,
    budding_df: pd.DataFrame,
) -> None:
    """Populate canonical artifact paths produced by steps 3-5."""
    results["cell_regions"] = str(cell_regions_csv)
    results["cell_detection_masks"] = str(segmentation_dir / "cell_detection_masks.npz")
    results["budding_regions"] = str(budding_dir / "budding_regions.npy")
    results["bud_detection_masks"] = str(budding_dir / "budding_regions_detection_masks.npz")
    results["budding_annotations"] = str(annotation_dir / "budding_annotations.csv")
    results["regions"] = str(annotation_dir / "regions.csv")
    results["event_masks"] = str(annotation_dir / "bud_detection_masks.npz")
    results["n_budding_events"] = str(len(budding_df))


def run_budding_segmentation_pipeline(
    *,
    input_data: str | Path,
    experiment_dir: str | Path,
    config: PipelineConfig,
    tarrow_experiment_dir: str | Path | None = None,
    cellpose_model_path: str | Path | None = None,
    input_data_segmentation: str | Path | None = None,
    train_tarrow: bool = False,
    source_config_path: str | Path | None = None,
    cascade: PipelineCascade | None = None,
    write_config: bool = True,
) -> dict[str, str]:
    """Run steps 1-5 and write outputs under eval_<movie>/."""
    input_data = expand_path(input_data)
    experiment_dir = expand_path(experiment_dir)
    tarrow_experiment_dir = expand_path(tarrow_experiment_dir)
    cellpose_model_path = expand_path(cellpose_model_path)
    input_data_segmentation = expand_path(input_data_segmentation)

    set_random_seeds(config.seed)
    if input_data_segmentation is None:
        input_data_segmentation = input_data

    experiment_dir = Path(experiment_dir)
    experiment_dir.mkdir(parents=True, exist_ok=True)
    input_name = Path(input_data).stem.replace(".", "_")
    input_subdir = experiment_dir / f"eval_{input_name}"

    features_dir = input_subdir / "features"
    budding_dir = input_subdir / "budding_regions"
    segmentation_dir = input_subdir / "segmentation"
    annotation_dir = input_subdir / "annotations"

    results: dict[str, str] = {
        "experiment_dir": str(experiment_dir),
        "input_subdir": str(input_subdir),
        "features_dir": str(features_dir),
        "budding_dir": str(budding_dir),
        "segmentation_dir": str(segmentation_dir),
        "annotation_dir": str(annotation_dir),
    }

    _maybe_copy_source_config(
        source_config_path=source_config_path,
        experiment_dir=experiment_dir,
        results=results,
    )

    timer = StepTimer()

    cascade = cascade or PipelineCascade()
    model = _resolve_tarrow_model(
        config=config,
        train_tarrow=train_tarrow,
        input_data=Path(input_data),
        experiment_dir=experiment_dir,
        tarrow_experiment_dir=tarrow_experiment_dir,
        timer=timer,
        results=results,
    )
    features_npz = _run_feature_extraction(
        model=model,
        input_data=Path(input_data),
        features_dir=features_dir,
        config=config,
        cascade=cascade,
        timer=timer,
        tarrow_model_path=results["tarrow_model"],
    )
    results["features"] = str(features_npz)

    segmentation_movie = _resolve_segmentation_input_movie(
        config=config,
        input_data=Path(input_data),
        experiment_dir=experiment_dir,
        input_data_segmentation=Path(input_data_segmentation) if input_data_segmentation else None,
        cascade=cascade,
        timer=timer,
        results=results,
    )

    budding_npy, instance_seg_tif, cell_regions_csv, segmentation_ran = _run_cell_segmentation_phase(
        config=config,
        input_data_segmentation=segmentation_movie,
        cellpose_model_path=cellpose_model_path,
        features_npz=features_npz,
        budding_dir=budding_dir,
        segmentation_dir=segmentation_dir,
        cascade=cascade,
        timer=timer,
    )

    movie_id = config.track_stitch.movie_id or input_name
    run_cell_track_stitch_phase(
        segmentation_dir=segmentation_dir,
        movie_id=movie_id,
        cfg=config.track_stitch,
        cascade=cascade,
        timer=timer,
        upstream_ran=segmentation_ran,
    )

    if getattr(config.bud_extraction, "use_adult_masks", True):
        config.bud_extraction.adult_masks_path = str(instance_seg_tif)

    preprocess_ran = _run_budding_preprocess_phase(
        config=config,
        features_npz=features_npz,
        budding_dir=budding_dir,
        cascade=cascade,
        timer=timer,
    )
    budding_df, annotation_ran = _run_annotation_phase(
        config=config,
        input_data=Path(input_data),
        budding_npy=budding_npy,
        budding_dir=budding_dir,
        annotation_dir=annotation_dir,
        cascade=cascade,
        timer=timer,
        preprocess_ran=preprocess_ran,
    )
    _run_post_track_detail_phase(
        config=config,
        input_data=Path(input_data),
        features_npz=features_npz,
        budding_dir=budding_dir,
        annotation_dir=annotation_dir,
        cascade=cascade,
        timer=timer,
        upstream_ran=preprocess_ran or annotation_ran,
    )
    _store_step_output_paths(
        results=results,
        cell_regions_csv=cell_regions_csv,
        segmentation_dir=segmentation_dir,
        budding_dir=budding_dir,
        annotation_dir=annotation_dir,
        budding_df=budding_df,
    )

    if write_config:
        config_path = experiment_dir / "pipeline_config.yaml"
        write_resolved_pipeline_config(config, config_path)
        results["config"] = str(config_path)

    timer.log_summary(log=logger, title=f"Budding/segmentation timing summary ({input_name})")
    logger.info("Steps 1-5 complete for %s (%d events)", input_name, len(budding_df))
    return results


def main() -> dict[str, str]:
    """CLI entrypoint for running only pipeline steps 1-5 from YAML config."""
    parser = argparse.ArgumentParser(
        description="Budding detection + segmentation pipeline (steps 1-5 only)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    args = parser.parse_args()

    config = load_pipeline_config(args.config)
    if not config.input_data:
        raise ValueError("input_data must be set in config")
    if not config.base_output_dir:
        raise ValueError("base_output_dir must be set in config")

    if config.tarrow.train:
        experiment_dir = generate_output_dir(
            base_dir=config.base_output_dir,
            experiment_name=config.experiment_name,
        )
    else:
        if not config.tarrow.experiment_dir:
            raise ValueError("tarrow.experiment_dir must be set when tarrow.train=false")
        experiment_dir = Path(expand_path(config.tarrow.experiment_dir))

    return run_budding_segmentation_pipeline(
        input_data=config.input_data,
        experiment_dir=experiment_dir,
        config=config,
        tarrow_experiment_dir=config.tarrow.experiment_dir if not config.tarrow.train else None,
        cellpose_model_path=config.cellpose.model_path,
        input_data_segmentation=config.input_data_segmentation,
        train_tarrow=config.tarrow.train,
        source_config_path=args.config,
    )


if __name__ == "__main__":
    main()
