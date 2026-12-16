"""Column contracts and frame-convention helpers for manual annotation.

Frame labels in all on-disk CSVs are **1-based** (first movie slice = frame 1),
matching ``scripts/imagej/`` and pipeline ``regions.csv`` / ``t_birth``.
"""

from __future__ import annotations

from enum import Enum
from typing import Iterable

import pandas as pd

# ---------------------------------------------------------------------------
# Enums — budding decision and mother assignment stay separate.
# ---------------------------------------------------------------------------


class BuddingDecision(str, Enum):
    """Is this actually a budding event? (independent of mother identity)."""

    YES = "yes"
    NO = "no"
    UNCERTAIN = "uncertain"
    UNREVIEWED = "unreviewed"


class MotherStatus(str, Enum):
    """Spatial mother-anchor status (Fiji-compatible vocabulary)."""

    MOTHER_ANCHORED = "mother_anchored"
    SKIPPED = "skipped"
    MISSING = "missing"


# ---------------------------------------------------------------------------
# Session annotation table (app autosave / resume)
# ---------------------------------------------------------------------------

SESSION_COLUMNS: tuple[str, ...] = (
    "movie",
    "event_id",
    "t_birth",  # 1-based
    "x",
    "y",
    "is_budding",  # BuddingDecision value
    "manual_mother_cell_id",  # optional; may be empty in v0
    "mother_x",
    "mother_y",
    "mother_roi_x",
    "mother_roi_y",
    "mother_roi_w",
    "mother_roi_h",
    "mother_radius_px",
    "mother_status",
    "confidence",
    "notes",
    "annotation_timestamp",
)

# ---------------------------------------------------------------------------
# Fiji / pipeline-compatible exports
# ---------------------------------------------------------------------------

EARLY_MANUAL_BUDS_COLUMNS: tuple[str, ...] = (
    "event_id",
    "Event",
    "Cell",
    "x",
    "y",
    "t",
)

MOTHER_CENTROID_EXTRA_COLUMNS: tuple[str, ...] = (
    "anchor_index",
    "mother_x",
    "mother_y",
    "mother_frame",
    "mother_roi_x",
    "mother_roi_y",
    "mother_roi_w",
    "mother_roi_h",
    "mother_radius_px",
    "mother_status",
)

DEFAULT_BUD_RADIUS_PX = 8.0
DEFAULT_MOTHER_RADIUS_PX = 10.0


def empty_session_frame() -> pd.DataFrame:
    """Return an empty session annotation table with the canonical columns."""
    return pd.DataFrame({col: pd.Series(dtype="object") for col in SESSION_COLUMNS})


def ensure_session_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add any missing session columns; do not drop extras."""
    out = df.copy()
    for col in SESSION_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    return out


def pipeline_frame_to_index(frame_1based: int) -> int:
    """Convert a 1-based CSV frame label to a 0-based array index."""
    return int(frame_1based) - 1


def index_to_pipeline_frame(index_0based: int) -> int:
    """Convert a 0-based array index to a 1-based CSV frame label."""
    return int(index_0based) + 1


def coerce_budding_decision(value: object) -> BuddingDecision:
    """Parse free-form labels into :class:`BuddingDecision`."""
    if isinstance(value, BuddingDecision):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return BuddingDecision.UNREVIEWED
    try:
        if pd.isna(value):
            return BuddingDecision.UNREVIEWED
    except (TypeError, ValueError):
        pass
    text = str(value).strip().lower()
    # Enum stringification may look like "BuddingDecision.YES".
    if "." in text:
        text = text.split(".")[-1]
    if text in {"", "nan", "none", "<na>", "unreviewed"}:
        return BuddingDecision.UNREVIEWED
    if text in {"yes", "y", "true", "1", "bud", "budding"}:
        return BuddingDecision.YES
    if text in {"no", "n", "false", "0", "not_a_bud", "notabud"}:
        return BuddingDecision.NO
    if text in {"uncertain", "u", "maybe", "ambiguous"}:
        return BuddingDecision.UNCERTAIN
    raise ValueError(f"Unknown budding decision: {value!r}")


def first_existing(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    """Return the first name from ``candidates`` present in ``columns``."""
    colset = set(columns)
    for name in candidates:
        if name in colset:
            return name
    return None
