"""Enums and column contracts for manual annotation v2.1 (ImageJ-compatible)."""

from __future__ import annotations

from enum import Enum

SCHEMA_VERSION = "manual_annotation_v2.1.1"
APP_VERSION = "0.2.2"

DEFAULT_BUD_RADIUS_PX = 8.0
DEFAULT_MOTHER_RADIUS_PX = 10.0

EVENT_COLUMNS: tuple[str, ...] = (
    "movie",
    "event_id",
    "t_birth",
    "bud_centroid_x",
    "bud_centroid_y",
    "mother_status",
    "confidence",
    "suspicious",
    "notes",
    "deleted",
    "created_at",
    "updated_at",
    # ImageJ-compatible mother anchor (may differ from t_birth)
    "mother_anchor_frame",
    "mother_anchor_x",
    "mother_anchor_y",
    # Mother-ranker evaluation eligibility (independent of confidence)
    "mother_evaluation_scope",
    "mother_evaluation_reason",
    # Optional historical identifiers (not auto-filled with event_id)
    "legacy_cell",
    "legacy_source_row_index",
)

ROI_COLUMNS: tuple[str, ...] = (
    "movie",
    "event_id",
    "object_type",
    "frame",
    "present",
    "roi_type",
    "x",
    "y",
    "w",
    "h",
    "cx",
    "cy",
    "roi_source",  # manual | copied
    "review_status",  # pending | confirmed | corrected | absent | not_applicable
    "updated_at",
)

FRAME_REVIEW_COLUMNS: tuple[str, ...] = (
    "movie",
    "frame",
    "reviewed",
    "reviewed_at",
)

# Separate from positive budding events (bud_like_exclusion_annotation.ijm)
EXCLUSION_COLUMNS: tuple[str, ...] = (
    "movie",
    "exclusion_id",
    "event",
    "category",
    "x",
    "y",
    "t",
    "created_at",
)

# Historical long-format append columns (propagate_existing_bud_mother_rois.ijm)
PROPAGATED_LONG_EXTRA_COLUMNS: tuple[str, ...] = (
    "source_row_index",
    "anchor_t",
    "annotated_frame",
    "annotated_slice",
    "bud_x_frame",
    "bud_y_frame",
    "bud_roi_x",
    "bud_roi_y",
    "bud_roi_w",
    "bud_roi_h",
    "bud_radius_px",
    "bud_status",
    "mother_x_frame",
    "mother_y_frame",
    "mother_roi_x_frame",
    "mother_roi_y_frame",
    "mother_roi_w_frame",
    "mother_roi_h_frame",
    "mother_radius_px_frame",
    "mother_status_frame",
    "annotation_status",
)


class Stage(str, Enum):
    EVENTS = "events"
    MOTHERS = "mothers"
    PROPAGATE = "propagate"
    REVIEW = "review"


class ProjectMode(str, Enum):
    """Annotation depth required for project completion."""

    BUD_ONLY = "bud_only"
    BUD_MOTHER = "bud_mother"
    COMPLETE = "complete"


class MotherStatus(str, Enum):
    UNASSIGNED = "unassigned"
    PRESENT = "present"
    ABSENT = "absent"


class Confidence(str, Enum):
    UNASSIGNED = "unassigned"
    CONFIDENT = "confident"
    AMBIGUOUS = "ambiguous"


class ObjectType(str, Enum):
    BUD = "bud"
    MOTHER = "mother"


class RoiType(str, Enum):
    ELLIPSE = "ellipse"


class RoiSource(str, Enum):
    MANUAL = "manual"
    COPIED = "copied"


class ReviewStatus(str, Enum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    CORRECTED = "corrected"
    ABSENT = "absent"
    NOT_APPLICABLE = "not_applicable"


class BudLikeCategory(str, Enum):
    TRUE_BUD = "true_bud"
    NOT_A_BUD = "not_a_bud"
    AMBIGUOUS_BUD = "ambiguous_bud"
    UNOBSERVABLE = "unobservable"


class MotherEvaluationScope(str, Enum):
    UNREVIEWED = "unreviewed"
    IN_SCOPE = "in_scope"
    OUT_OF_SCOPE = "out_of_scope"
    NOT_APPLICABLE = "not_applicable"


# Historical annotation_status ↔ mother_evaluation_scope
SCOPE_TO_ANNOTATION_STATUS = {
    MotherEvaluationScope.IN_SCOPE.value: "mother_anchored",
    MotherEvaluationScope.OUT_OF_SCOPE.value: "out_of_scope_mother_ranker",
    MotherEvaluationScope.UNREVIEWED.value: "",
    MotherEvaluationScope.NOT_APPLICABLE.value: "",
}
ANNOTATION_STATUS_TO_SCOPE = {
    "mother_anchored": MotherEvaluationScope.IN_SCOPE.value,
    "out_of_scope_mother_ranker": MotherEvaluationScope.OUT_OF_SCOPE.value,
    "skipped": MotherEvaluationScope.NOT_APPLICABLE.value,
}
