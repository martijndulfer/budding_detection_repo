"""
Configuration classes for the yeast budding detection pipeline.

All random seeds are fixed to ensure reproducibility.
"""

import os
import random
import numpy as np
import torch
import yaml
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping, Optional


def set_random_seeds(seed: int = 42):
    """
    Set all random seeds for reproducibility.

    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    os.environ["PYTHONHASHSEED"] = str(seed)


@dataclass
class TArrowConfig:
    """Configuration for TArrow model training and feature extraction."""

    train: bool = False
    experiment_dir: str | None = None

    split_train: list[tuple[float, float]] = field(default_factory=lambda: [(0.1, 1.0)])
    split_val: list[tuple[float, float]] = field(default_factory=lambda: [(0.0, 0.1)])

    epochs: int = 200
    batch_size: int = 152
    learning_rate: float = 1e-4

    backbone: str = "unet"
    projhead: str = "minimal_batchnorm"
    classhead: str = "minimal"
    features: int = 32
    n_frames: int = 2
    delta: list[int] = field(default_factory=lambda: [4, 8])

    patch_size: int = 96
    train_samples_per_epoch: int = 50000
    val_samples_per_epoch: int = 10000
    augment: int = 5

    lr_scheduler: str = "cyclic"
    lr_patience: int = 50

    cam_subsampling: int = 3
    cam_size: int | None = 512
    write_final_cams: bool = False
    visual_dataset_frequency: int = 10

    seed: int = 42
    num_workers: int = 4

    gpu: str | None = None

    save_checkpoint_every: int = 25
    tensorboard: bool = True

    channels: int = 1
    subsample: int = 1
    reject_background: bool = False
    perm_equiv: bool = True
    decor_loss: float = 0.01
    read_recursion_level: int = 0
    n_images: int | None = None
    ndim: int = 2
    binarize: bool = False

    def __post_init__(self):
        pass


@dataclass
class CellposeConfig:
    """Configuration for Cellpose inference."""

    model_path: str | None = None
    model_type: str | None = None

    use_gpu: bool = True
    diameter: float = 20
    channel_index: int = 0

    segment_min_size: int = 40
    keep_max_size: int = 1700

    cellprob_threshold: float = 0.0
    flow_threshold: float = 0.4

    seed: int = 42
    # Number of frame workers for Step-4 segmentation (1 = sequential).
    # Keep this at 1 on GPU runs; CPU runs can benefit from 2-4.
    frame_parallel_workers: int = 1

    # ROI Cellpose passes using budding masks (TArrow). ``main`` builds
    # ``budding_regions.npy`` before segmentation when any flag below is True.
    bud_roi_resegment: bool = False
    bud_roi_dilation: int = 12
    bud_roi_padding: int = 10
    bud_roi_diameter: float | None = None
    bud_roi_min_size: int = 8
    bud_roi_max_new_area: int = 2000
    bud_roi_require_centroid_in_bud: bool = True

    # Mother halo ROI: Cellpose on dilated-bud crop; keep instances overlapping
    # (dilated bud minus tight bud), not centroid-on-tight-bud; runs before bud ROI.
    mother_roi_resegment: bool = False
    mother_roi_padding: int = 16
    mother_roi_bud_dilation: int | None = None
    mother_roi_diameter: float | None = None
    mother_roi_min_size: int = 30
    # Allow small/young mothers (~90+ px^2); raise if ROI picks noise.
    mother_roi_min_area: int = 70
    mother_roi_max_area: int = 2400
    mother_roi_min_halo_overlap: int = 20
    mother_roi_max_existing_overlap: float = 0.55


@dataclass
class BudExtractionConfig:
    """
    Bud mask extraction from a single TArrow feature channel (pipeline step 3).

    YAML key: ``bud_extraction`` (legacy alias: ``feature_preprocess``).

    ``step3_preprocess_features`` supports:

    - ``extraction_mode: tap_residual_mean_dark`` — temporal average residual, Gaussian
      blur, bright threshold (ImageJ TAP macro port; production default from TAP v2 joint)
    - ``extraction_mode: tap_residual_tophat`` — same as mean_dark but white top-hat
      (``tophat_size``) replaces Gaussian blur; for isolated filter-comparison experiments
    - ``extraction_mode: tap_residual_seeded_detail`` — legacy pre-track experiment path;
      prefer :mod:`pipeline.tap_residual_post_track_detail` after production + TrackPy
    - ``extraction_mode: tophat`` — percentile normalization, white top-hat, threshold

    Both modes apply shared morphology and shape/size gates after thresholding.

    ``use_adult_masks`` / ``adult_masks_path`` are set by the budding/segmentation
    main when enabled; step 3 does not currently gate on adult masks.
    """

    feature_channel: int = 18

    extraction_mode: str = "tap_residual_mean_dark"
    tap_residual_blur_sigma: float = 5.53
    tap_residual_threshold_mode: str = "stack_percentile"
    # Brightest fraction of blurred residual to keep (percent); 0.06 = top 0.06%.
    tap_residual_threshold_percentile: float = 0.06

    # Seeded-detail mode (``tap_residual_seeded_detail``).
    tap_residual_detection_blur_sigma: float = 5.78
    tap_residual_detail_blur_sigma: float = 1.0
    tap_residual_detection_threshold_mode: str | None = None
    tap_residual_detection_threshold_percentile: float | None = None
    tap_residual_detail_threshold_mode: str | None = None
    tap_residual_detail_threshold_percentile: float | None = None
    tap_residual_seed_min_overlap_px: int = 1
    tap_residual_seed_min_overlap_fraction: float = 0.0
    tap_residual_detail_min_region_area: int | None = None
    tap_residual_detail_max_region_area: int | None = None
    tap_residual_detail_min_circularity: float | None = None
    tap_residual_detail_max_eccentricity: float | None = None
    tap_residual_detail_max_aspect_ratio: float | None = None
    # Post-track crop refinement (production centroids + TrackPy, then local detail).
    tap_residual_detail_crop_pad_px: int = 16
    tap_residual_detail_crop_pad_fraction: float = 0.75
    tap_residual_detail_crop_half_min_px: int = 24
    tap_residual_detail_crop_half_max_px: int = 32
    tap_residual_detail_crop_margin_px: int = 10
    # Post-track crop refinement (after TrackPy). Set mode to ``none`` to keep production
    # masks; ``crop_percentile`` | ``crop_otsu`` | ``sauvola`` | ``local_mean`` apply
    # local re-thresholding around each tracked detection (see crop_detail_approaches).
    tap_residual_detail_crop_threshold_mode: str = "none"
    tap_residual_detail_sauvola_window: int = 19
    tap_residual_detail_sauvola_k: float = 0.15
    tap_residual_detail_local_mean_window: int = 19
    tap_residual_detail_local_mean_k: float = 1.5

    pmin: float = 1.0
    pmax: float = 99.8

    tophat_size: int = 42

    threshold_value: float = 0.75

    min_object_size: int = 10
    max_hole_size: int = 48
    fill_holes: bool = True

    min_region_area: int = 50
    max_region_area: int = 500
    min_circularity: float = 0.5
    max_eccentricity: float = 0.8
    max_aspect_ratio: float = 2.0

    # If False, main does not set ``adult_masks_path`` from segmentation (step 3 still uses tophat only).
    use_adult_masks: bool = True
    adult_masks_path: str | None = None

    # Parallel per-frame extraction (1 = sequential).
    stage1_parallel_workers: int = 1

    # Optional capture/rescue multistage post-processing (off by default).
    multistage_enabled: bool = False
    stage1_link_spatial_dilation_px: int = 3
    stage1_link_temporal_gap: int = 2
    stage2_temporal_before: int = 5
    stage2_temporal_after: int = 10
    stage2_spatial_pad_px: int = 8
    stage2_roi_dilation_px: int = 6
    stage2_threshold_value: float = 0.08
    stage2_min_region_area: int = 3
    stage2_min_circularity: float = 0.10
    stage2_tophat_size: int | None = None
    stage2_min_seed_frames: int = 1
    stage2_min_seed_pixels: int = 1
    stage2_max_added_components_per_event_frame: int = 8

    seed: int = 42


# Backward-compatible alias used by sweeps and older YAML.
FeaturePreprocessConfig = BudExtractionConfig


@dataclass
class BudTrackingConfig:
    """
    TrackPy linking for budding detections (pipeline step 5).

    YAML key: ``bud_tracking`` (legacy alias: ``annotation``).

    Cell segmentation linking uses :class:`CellTrackingConfig` separately so
    budding relink parameters do not affect Cellpose instance tracks.
    """

    max_dist: float = 9.0
    max_frame_gap: int = 3
    max_duration: int = 214
    max_area_ratio: float = 8.0
    max_area_shrink_ratio: float | None = None
    min_duration: int = 1
    max_velocity: float = 5.0
    max_area_cv: float = 1.5

    save_masks: bool = True
    save_visualizations: bool = True
    save_csv: bool = True

    seed: int = 42


# Backward-compatible alias used by sweeps and older YAML.
AnnotationConfig = BudTrackingConfig


@dataclass
class CellTrackingConfig:
    """
    Configure TrackPy linking for Cellpose instance masks.

    This controls linking behavior in ``annotation_pipeline_cells`` /
    ``segment_cells_cellpose``.

    ``region_min_area``: minimum pixel area to keep a region when building the
    table from instance masks. If ``None``, ``segment_cells_cellpose`` uses
    ``cellpose.segment_min_size`` so extraction matches Cellpose filtering.

    ``max_area_shrink_ratio``: after linking, split a track when area drops below
    ``prev_area / R`` (e.g. ``R=4`` means more than 4× shrink vs the previous
    frame of that track). Reduces the same ``cell_id`` continuing across an
    excessive size drop (e.g. a bud right after a daughter left). ``None``
    disables this rule.
    """

    max_dist: float = 20.0
    max_frame_gap: int = 2
    max_duration: int | None = None
    max_area_ratio: float | None = None
    max_area_shrink_ratio: float | None = 4.0
    region_min_area: int | None = None
    adaptive_stop: float | None = None
    adaptive_step: float | None = None


@dataclass
class TrackStitchConfig:
    """
    Optional merge of fragmented **cell** tracks before lineage assignment.

    When ``enabled``, rewrites ``segmentation/regions.csv`` using predicted
    predecessor→successor handoffs. Budding tracks under ``annotations/`` are
    never modified. Original unstitched cell regions are kept as
    ``segmentation/regions_unstitched.csv``.
    """

    enabled: bool = False
    merge_classes: list[str] = field(
        default_factory=lambda: ["likely_same_cell_split", "ambiguous_handoff"]
    )
    min_probability: float = 0.35
    merge_predictions_csv: str | None = None
    # Movie key for filtering precomputed predictions (defaults to eval input stem).
    movie_id: str | None = None
    condition_name: str = "track_stitch"


@dataclass
class LineageConfig:
    """
    Daughter-first lineage (daughters, then mothers) and step-7 overlay parameters.

    Mother assignment now uses ``pipeline.lineages.mother_assignment`` exclusively:
    shortlist generation + model inference with optional long-cue export.
    """

    # --- mother shortlist ---
    mother_birth_frames: int = 4
    min_mother_cell_age_frames: int = 10
    max_final_candidates: int = 8
    candidate_generation_mode: str = "nearest_bud_site"
    candidate_frame_pad: int = 2
    mother_candidate_band_dilation_iters: int = 10
    mother_candidate_band_scale_from_bud_equivalent_radius: bool = False
    mother_candidate_band_width_radii: float = 1.0
    mother_candidate_band_dilation_cap_iters: int = 64

    # --- daughter assignment ---
    daughter_future_frames: int = 5
    daughter_max_frame_offset: int = 6
    daughter_max_bbox_dist: float = 30.0
    daughter_k_nearest: int = 12
    daughter_max_centroid_dist: float = 50.0
    daughter_max_final_candidates: int = 6
    min_mean_overlap: float = 0.15
    min_max_overlap: float = 0.30
    max_mean_boundary_dist: float = 15.0
    exclusive_daughter_assignment: bool = True

    # --- mother scoring movie ---
    mother_image_enable: bool = True
    # Membrane-junction cue TIFF; omit or null to use the segmentation movie.
    mother_image_movie: str | None = None
    mother_image_channel_index: int = 0
    bud_motion_future_frames: int = 3
    # Interpretable ranker preset/model selection for Step 6.
    # Presets: extra_trees (default), pairwise_logreg, logreg_classifier, linear_svm.
    # Legacy aliases still accepted: unsupervised -> extra_trees/thesis_final_13,
    # supervised -> logreg_classifier/full_v2.
    mother_model_type: str = "extra_trees"
    model_name: str | None = None
    feature_set: str | None = None
    candidate_filter: str | None = None
    model_bundle_path: str | None = None
    # Root directory containing ``{model_name}/model_bundle.joblib`` folders.
    # Defaults to the parent of ``eval_*`` when null.
    pretrained_bundles_dir: str | None = None

    mother_export_candidate_cues_long: bool = False

    fps: int = 10
    alpha_cell: float = 0.20
    alpha_bud: float = 0.45
    outline_thickness: int = 1

    seed: int = 42


@dataclass
class SegmentationPreprocessConfig:
    """Phase 0: CLAHE + median preprocessing for segmentation movies."""

    enabled: bool = False
    source: str | None = None
    output_suffix: str = "_edge_2"
    write_intermediate: bool = False
    intermediate_suffix: str = "_edge"
    stage1_clahe_block: int = 127
    stage1_clahe_max: float = 3.0
    stage2_median_radius: int = 2
    stage2_clahe_block: int = 63
    stage2_clahe_max: float = 3.0
    histogram_bins: int = 256
    output_dir: str | None = None
    channel_indices: list[int] | None = None


@dataclass
class Step8Config:
    """Optional validation of existing pipeline outputs (Step 5 budding + Step 6 mother ranker)."""

    # If None, resolved via pipeline.validation_paths from propagated ROI anchors
    # under /scratch/$USER/data/yeast/mov_{nr}/ (legacy: <eval_dir>/validation/;
    # bud_mother_rois_propagated_long.csv preferred, anchored_mother_roi_long.csv alias).
    manual_scores_csv: str | None = None

    # If None, resolved via pipeline.validation_paths (early_manual_buds.csv, then
    # manual_bud_events.csv under /scratch/$USER/data/yeast/mov_{nr}/).
    manual_buds_csv: str | None = None

    # If None, main resolves to:
    #   <eval_dir>/annotations/budding_annotations.csv
    pipeline_bud_events_csv: str | None = None

    # Hungarian matching thresholds for Step-8 budding-event validation only.
    # Mother-ranker labels use centroid_anchor_labelling defaults (15 px / 3 frames).
    bud_match_max_dist: float = 10.0
    bud_match_max_dt: float = 10.0


def _merged_yaml_section(config_dict: dict, primary: str, legacy: str) -> dict[str, Any]:
    """Merge legacy and primary YAML sections; ``primary`` values win on conflict."""
    primary_raw = config_dict.get(primary) or {}
    legacy_raw = config_dict.get(legacy) or {}
    if not isinstance(primary_raw, dict):
        primary_raw = {}
    if not isinstance(legacy_raw, dict):
        legacy_raw = {}
    return deep_merge_dict(legacy_raw, primary_raw)


def _dataclass_from_section(cls: type, raw: Mapping[str, Any]):
    """Instantiate a config dataclass, preserving unknown keys as attributes."""
    keys = {f.name for f in fields(cls)}
    cfg = cls(**{k: v for k, v in raw.items() if k in keys})
    for k, v in raw.items():
        if k not in keys:
            setattr(cfg, k, v)
    return cfg


@dataclass
class PipelineConfig:
    """
    YAML-loadable bundle of step configs (load YAML in the CLI, then ``from_dict``).

    Sub-keys: tarrow, cellpose, cell_tracking, track_stitch, bud_extraction, bud_tracking,
    lineage, mother_assignment; plus seed, input_data, base_output_dir, experiment_name, mode.

    Legacy YAML aliases ``feature_preprocess`` and ``annotation`` are still accepted.
    """

    tarrow: TArrowConfig = field(default_factory=TArrowConfig)
    cellpose: CellposeConfig = field(default_factory=CellposeConfig)
    cell_tracking: CellTrackingConfig = field(default_factory=CellTrackingConfig)
    track_stitch: TrackStitchConfig = field(default_factory=TrackStitchConfig)
    bud_extraction: BudExtractionConfig = field(default_factory=BudExtractionConfig)
    bud_tracking: BudTrackingConfig = field(default_factory=BudTrackingConfig)
    lineage: LineageConfig = field(default_factory=LineageConfig)
    mother_assignment: "MotherAssignmentConfig | None" = None
    step8: Optional[Step8Config] = None
    segmentation_preprocess: SegmentationPreprocessConfig = field(
        default_factory=SegmentationPreprocessConfig
    )

    seed: int = 42

    input_data: str | None = None
    input_data_segmentation: str | None = None

    base_output_dir: str | None = None
    experiment_name: str | None = None

    mode: str = "train"

    @property
    def feature_preprocess(self) -> BudExtractionConfig:
        """Legacy alias for :attr:`bud_extraction`."""
        return self.bud_extraction

    @feature_preprocess.setter
    def feature_preprocess(self, value: BudExtractionConfig) -> None:
        self.bud_extraction = value

    @property
    def annotation(self) -> BudTrackingConfig:
        """Legacy alias for :attr:`bud_tracking`."""
        return self.bud_tracking

    @annotation.setter
    def annotation(self, value: BudTrackingConfig) -> None:
        self.bud_tracking = value

    def __post_init__(self):
        self.tarrow.seed = self.seed
        self.cellpose.seed = self.seed
        self.bud_extraction.seed = self.seed
        self.bud_tracking.seed = self.seed
        self.lineage.seed = self.seed
        set_random_seeds(self.seed)

        if not self.base_output_dir:
            raise ValueError("base_output_dir must be specified in config YAML")

    @classmethod
    def from_dict(cls, config_dict: dict):
        """Create configuration from dictionary."""
        tarrow_cfg = TArrowConfig(**config_dict.get("tarrow", {}))
        cellpose_cfg = CellposeConfig(**config_dict.get("cellpose", {}))
        _cell_tracking_raw = config_dict.get("cell_tracking", {})
        _cell_tracking_keys = {f.name for f in fields(CellTrackingConfig)}
        cell_tracking_cfg = CellTrackingConfig(
            **{k: v for k, v in _cell_tracking_raw.items() if k in _cell_tracking_keys}
        )
        _track_stitch_raw = config_dict.get("track_stitch", {})
        _track_stitch_keys = {f.name for f in fields(TrackStitchConfig)}
        track_stitch_cfg = TrackStitchConfig(
            **{k: v for k, v in _track_stitch_raw.items() if k in _track_stitch_keys}
        )
        bud_extraction_cfg = _dataclass_from_section(
            BudExtractionConfig,
            _merged_yaml_section(config_dict, "bud_extraction", "feature_preprocess"),
        )
        _bud_tracking_raw = _merged_yaml_section(config_dict, "bud_tracking", "annotation")
        _bud_tracking_keys = {f.name for f in fields(BudTrackingConfig)}
        bud_tracking_cfg = BudTrackingConfig(
            **{k: v for k, v in _bud_tracking_raw.items() if k in _bud_tracking_keys}
        )
        _lineage_raw = config_dict.get("lineage", {})
        _lineage_keys = {f.name for f in fields(LineageConfig)}
        lineage_cfg = LineageConfig(
            **{k: v for k, v in _lineage_raw.items() if k in _lineage_keys}
        )
        from .mother_assignment_settings import (
            MotherAssignmentConfig,
            apply_mother_assignment_to_lineage,
            mother_assignment_from_dict,
        )

        ma_cfg = mother_assignment_from_dict(config_dict.get("mother_assignment"))
        experiment_dir = (
            ma_cfg.production_experiment_dir
            or config_dict.get("tarrow", {}).get("experiment_dir")
        )
        lineage_cfg = apply_mother_assignment_to_lineage(
            lineage_cfg,
            ma_cfg,
            experiment_dir=experiment_dir,
        )
        _step8_raw = config_dict.get("step8", None)
        step8_cfg = None
        if isinstance(_step8_raw, dict):
            _step8_keys = {f.name for f in fields(Step8Config)}
            step8_cfg = Step8Config(
                **{k: v for k, v in _step8_raw.items() if k in _step8_keys}
            )
        segmentation_preprocess_cfg = _dataclass_from_section(
            SegmentationPreprocessConfig,
            config_dict.get("segmentation_preprocess", {}),
        )

        return cls(
            tarrow=tarrow_cfg,
            cellpose=cellpose_cfg,
            cell_tracking=cell_tracking_cfg,
            track_stitch=track_stitch_cfg,
            bud_extraction=bud_extraction_cfg,
            bud_tracking=bud_tracking_cfg,
            step8=step8_cfg,
            lineage=lineage_cfg,
            mother_assignment=ma_cfg,
            segmentation_preprocess=segmentation_preprocess_cfg,
            seed=config_dict.get("seed", 42),
            input_data=config_dict.get("input_data", None),
            input_data_segmentation=config_dict.get("input_data_segmentation", None),
            base_output_dir=config_dict.get("base_output_dir", None),
            experiment_name=config_dict.get("experiment_name", None),
            mode=config_dict.get("mode", "train"),
        )


def deep_merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged = dict(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = deep_merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """
    Load a YAML config file, resolving optional ``extends: relative/or/base.yaml``.

    The ``extends`` key is removed before merge; paths are resolved relative to the
    file that declares ``extends``.
    """
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping: {config_path}")

    extends = raw.pop("extends", None)
    if extends is None:
        return raw

    base_path = Path(extends)
    if not base_path.is_absolute():
        base_path = (config_path.parent / base_path).resolve()
    base = load_yaml_config(base_path)
    return deep_merge_dict(base, raw)


def load_pipeline_config(path: str | Path) -> "PipelineConfig":
    """Load YAML (with optional ``extends``) into a ``PipelineConfig``."""
    return PipelineConfig.from_dict(load_yaml_config(path))