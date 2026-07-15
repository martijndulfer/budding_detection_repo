"""
Yeast budding detection pipeline: TArrow features, budding masks, Cellpose,
tracked bud events, parent/daughter assignment, and overlays.

Typical entrypoint: ``main.run_full_pipeline`` with a YAML ``PipelineConfig``.
Submodules mirror numbered steps (``step1_train_tarrow`` … ``step7_visualize_lineages``).

Lineage overlays: use ``create_lineage_overlay_2`` and
``create_lineage_event_timeline_overlay`` (see project ``README.md``). Primary
lineage table: ``bud_parent_assignments.csv``; optional
``mother_candidate_cues_long.csv`` when ``LineageConfig.mother_export_candidate_cues_long``
is true.
"""

from . import annotation_pipeline
from . import bud_region_extraction
from . import compare_annotations_to_tracks
from . import lineages
from . import metrics
from . import trackPY_clustering
from . import visualize_budding_events_from_pipeline
from . import visualize_lineages
from . import visualize_segmentation
from .config import BudExtractionConfig, BudTrackingConfig, CellTrackingConfig, PipelineConfig
from .step1_train_tarrow import train_tarrow_model
from .step2_extract_features import extract_tarrow_features
from .step3_preprocess_features import preprocess_budding_features
from .step4_segment_cells import segment_cells_cellpose
from .step5_annotate_budding_tracks import annotate_budding_cells
from .step6_track_lineages import track_lineages
from .step7_visualize_lineages import visualize_lineages
from .step8_validation import (
    execute_step8_validation,
    merge_step8_results,
    plan_step8_validation,
    step8_output_dir,
)
from .step8_mother_ranker_validation import run_step8_mother_ranker_validation
from .main_budding_segmentation import run_budding_segmentation_pipeline
from .main_lineage_assignment import run_lineage_assignment_pipeline
from .annotation_pipeline import (
    annotation_pipeline_budding_events,
    annotation_pipeline_cells,
)
from .bud_region_extraction import extract_regions_from_masks, extract_regions_from_uint16_instances
from .compare_annotations_to_tracks import (
    annotation_comparison,
    bud_matches_by_anchor,
    compare_anchor_buds_one_to_one,
    compare_bud_annotations,
    compare_bud_matches,
    global_optimized_best_fit,
    run_step8_budding_annotation_validation,
    tp_event_ids_from_matches,
)
from .lineages import (
    assign_daughters,
    assign_mothers_after_daughters,
    assign_parents,
    build_lineage_event_skeleton,
)
from .metrics import (
    event_features,
    summarize_cells,
    summarize_events,
)
from .trackPY_clustering import track_events_trackpy
from .visualize_budding_events_from_pipeline import (
    event_visualisation as visualize_budding_events,
)
from .visualize_lineages import (
    create_lineage_event_timeline_overlay,
    create_lineage_overlay_2,
)
from .visualize_segmentation import (
    event_visualisation as visualize_segmentation,
)

__all__ = [
    # submodules
    "annotation_pipeline",
    "bud_region_extraction",
    "compare_annotations_to_tracks",
    "lineages",
    "metrics",
    "trackPY_clustering",
    "visualize_budding_events_from_pipeline",
    "visualize_lineages",
    "visualize_segmentation",

    # main pipeline functions
    "annotation_pipeline_budding_events",
    "annotation_pipeline_cells",
    "extract_regions_from_masks",
    "extract_regions_from_uint16_instances",
    "track_events_trackpy",
    "assign_parents",
    "assign_daughters",
    "assign_mothers_after_daughters",
    "build_lineage_event_skeleton",

    # metrics
    "event_features",
    "summarize_events",
    "summarize_cells",

    # comparison / evaluation
    "global_optimized_best_fit",
    "annotation_comparison",
    "compare_bud_annotations",
    "compare_bud_matches",
    "compare_anchor_buds_one_to_one",
    "bud_matches_by_anchor",
    "tp_event_ids_from_matches",
    "run_step8_budding_annotation_validation",

    # visualization
    "visualize_budding_events",
    "visualize_segmentation",
    "create_lineage_overlay_2",
    "create_lineage_event_timeline_overlay",

    # pipeline steps
    "BudExtractionConfig",
    "BudTrackingConfig",
    "CellTrackingConfig",
    "PipelineConfig",
    "train_tarrow_model",
    "extract_tarrow_features",
    "preprocess_budding_features",
    "segment_cells_cellpose",
    "annotate_budding_cells",
    "track_lineages",
    "plan_step8_validation",
    "execute_step8_validation",
    "merge_step8_results",
    "step8_output_dir",
    "run_step8_mother_ranker_validation",
    "run_budding_segmentation_pipeline",
    "run_lineage_assignment_pipeline",
]
