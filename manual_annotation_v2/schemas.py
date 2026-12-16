"""Enums and column contracts for manual annotation v2.1."""

from __future__ import annotations

from enum import Enum

SCHEMA_VERSION = "manual_annotation_v2.1.0"
APP_VERSION = "0.2.1"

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


class Stage(str, Enum):
    EVENTS = "events"
    MOTHERS = "mothers"
    PROPAGATE = "propagate"
    REVIEW = "review"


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
