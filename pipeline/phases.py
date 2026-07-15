"""Canonical pipeline phase names, step IDs, and module mapping."""

from __future__ import annotations

from dataclasses import dataclass

from .pipeline_cascade import (
    STEP_ANNOTATION,
    STEP_BUDDING,
    STEP_FEATURES,
    STEP_LINEAGE,
    STEP_SEGMENTATION,
    STEP_SEGMENTATION_PREPROCESS,
    STEP_TARROW,
    STEP_VALIDATION,
    STEP_VISUALIZATION,
)


@dataclass(frozen=True)
class PhaseInfo:
    """Metadata for one canonical pipeline phase/step identifier."""
    step_id: int
    slug: str
    title: str
    module: str


PHASES: dict[int, PhaseInfo] = {
    # Step IDs follow execution/cascade dependency order. They intentionally do
    # not mirror module filename numbering for steps 3 and 4:
    # - STEP_SEGMENTATION (3) -> ``step4_segment_cells``
    # - STEP_BUDDING (4) -> ``step3_preprocess_features``
    STEP_SEGMENTATION_PREPROCESS: PhaseInfo(
        STEP_SEGMENTATION_PREPROCESS,
        "segmentation_preprocess",
        "Segmentation movie preprocessing",
        "step0_preprocess_segmentation_movie",
    ),
    STEP_TARROW: PhaseInfo(STEP_TARROW, "tarrow", "TArrow model", "step1_train_tarrow"),
    STEP_FEATURES: PhaseInfo(STEP_FEATURES, "features", "Feature extraction", "step2_extract_features"),
    STEP_SEGMENTATION: PhaseInfo(
        STEP_SEGMENTATION, "segmentation", "Cell segmentation", "step4_segment_cells"
    ),
    STEP_BUDDING: PhaseInfo(
        STEP_BUDDING, "bud_masks", "Bud mask preprocessing", "step3_preprocess_features"
    ),
    STEP_ANNOTATION: PhaseInfo(
        STEP_ANNOTATION, "bud_tracks", "Bud track annotation", "step5_annotate_budding_tracks"
    ),
    STEP_LINEAGE: PhaseInfo(STEP_LINEAGE, "lineages", "Lineage assignment", "step6_track_lineages"),
    STEP_VISUALIZATION: PhaseInfo(
        STEP_VISUALIZATION, "visualize", "Lineage visualization", "step7_visualize_lineages"
    ),
    STEP_VALIDATION: PhaseInfo(STEP_VALIDATION, "validate", "Validation", "step8_validation"),
}


def phase_timer_label(step_id: int, detail: str | None = None) -> str:
    """Human-readable timer/log label for a pipeline phase."""
    info = PHASES[step_id]
    label = f"Phase {step_id} ({info.slug}): {info.title}"
    if detail:
        return f"{label} — {detail}"
    return label
