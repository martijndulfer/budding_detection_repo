"""Enums and column contracts for the manual-only v2 store."""

from __future__ import annotations

from enum import Enum

SCHEMA_VERSION = "manual_annotation_v2.1"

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
    "updated_at",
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
