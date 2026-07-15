"""Resolve manual validation CSV paths for per-movie annotation stores."""

from __future__ import annotations

import os
import re
from pathlib import Path

from pipeline.paths import expand_path

# Canonical propagated ROI mother labels (preferred + legacy alias).
MANUAL_MOTHER_ROI_FILENAMES: tuple[str, ...] = (
    "bud_mother_rois_propagated_long.csv",
    "anchored_mother_roi_long.csv",
)

# Step 6 training mother labels: enforce ROI-source defaults.
MANUAL_MOTHER_TRAINING_FILENAMES: tuple[str, ...] = (
    *MANUAL_MOTHER_ROI_FILENAMES,
)

# Step 8 validation mother labels: enforce ROI-source defaults.
MANUAL_MOTHER_VALIDATION_FILENAMES: tuple[str, ...] = (
    *MANUAL_MOTHER_ROI_FILENAMES,
)

# Backward-compatible alias for validation resolution order.
MANUAL_MOTHER_SCORES_FILENAMES: tuple[str, ...] = MANUAL_MOTHER_VALIDATION_FILENAMES

MANUAL_BUD_EVENTS_FILENAMES: tuple[str, ...] = (
    "early_manual_buds.csv",
    "manual_bud_events.csv",
)

MANUAL_BUD_LIKE_EXCLUSION_FILENAMES: tuple[str, ...] = (
    "manual_bud_like_exclusions.csv",
)

# Step 6 training via ROI anchors (same strict source as above).
CENTROID_ANCHOR_TRAINING_FILENAMES: tuple[str, ...] = (
    *MANUAL_MOTHER_ROI_FILENAMES,
)

LINEAGE_CANDIDATES_FILENAMES: tuple[str, ...] = (
    "interpretable_candidates_unlabelled.csv",
    "interpretable_candidates.csv",
    "mother_candidate_features.csv",
)

# Per-movie validation roots: /scratch/$USER/data/yeast/mov_{nr}/
DEFAULT_VALIDATION_DATA_ROOT = "/scratch/$USER/data/yeast"
_MOVIE_NR_RE = re.compile(r"mov_?(?P<nr>\d+)", re.IGNORECASE)


def validation_data_root() -> Path:
    """Root directory containing per-movie validation folders ``mov_{nr}/``."""
    root = os.environ.get("BUDDING_VALIDATION_DATA_ROOT", DEFAULT_VALIDATION_DATA_ROOT)
    return expand_path(root)  # type: ignore[return-value]


def extract_movie_number(movie_or_stem: str) -> int | None:
    """Parse movie index from strings like ``mov1``, ``mov_3``, or ``eval_mov4``."""
    match = _MOVIE_NR_RE.search(str(movie_or_stem))
    if match is None:
        return None
    return int(match.group("nr"))


def movie_validation_dir_name(movie_number: int) -> str:
    """Canonical folder name for one movie's validation artifacts."""
    return f"mov_{movie_number}"


def resolve_movie_validation_dir(
    movie_or_eval_stem: str,
    *,
    eval_dir: str | Path | None = None,
) -> Path:
    """Return the validation directory for one movie.

    Resolution order:
    1. ``<validation_data_root>/mov_{nr}/`` (canonical)
    2. ``<validation_data_root>/validation/mov{nr}/`` (legacy layout)
    3. ``<eval_dir>/validation/`` when present
    4. Canonical path even if missing (for stable error messages)
    """
    movie_number = extract_movie_number(movie_or_eval_stem)
    if movie_number is not None:
        root = validation_data_root()
        canonical = root / movie_validation_dir_name(movie_number)
        if canonical.is_dir():
            return canonical
        legacy_flat = root / "validation" / f"mov{movie_number}"
        if legacy_flat.is_dir():
            return legacy_flat

    if eval_dir is not None:
        eval_validation = Path(eval_dir) / "validation"
        if eval_validation.is_dir():
            return eval_validation

    if movie_number is not None:
        return validation_data_root() / movie_validation_dir_name(movie_number)
    if eval_dir is not None:
        return Path(eval_dir) / "validation"
    raise ValueError(f"Cannot resolve validation directory from {movie_or_eval_stem!r}")


def resolve_validation_dir(eval_dir: str | Path) -> Path:
    """Return validation directory for an ``eval_mov*`` tree."""
    eval_dir = Path(eval_dir)
    return resolve_movie_validation_dir(eval_dir.name, eval_dir=eval_dir)


def _first_existing(directory: Path, filenames: tuple[str, ...]) -> Path | None:
    """Return first existing ``directory/filename`` path from ordered candidates."""
    for name in filenames:
        path = directory / name
        if path.exists():
            return path
    return None


def resolve_manual_mother_training_csv(
    eval_dir: str | Path,
    override: str | Path | None = None,
) -> Path:
    """Return Step-6 training mother labels from propagated ROI sources."""
    if override is not None:
        return Path(override)
    validation = resolve_validation_dir(eval_dir)
    found = _first_existing(validation, MANUAL_MOTHER_TRAINING_FILENAMES)
    return found if found is not None else validation / MANUAL_MOTHER_TRAINING_FILENAMES[0]


def resolve_manual_mother_validation_csv(
    eval_dir: str | Path,
    override: str | Path | None = None,
) -> Path:
    """Return Step-8 mother validation labels from propagated ROI sources."""
    if override is not None:
        return Path(override)
    validation = resolve_validation_dir(eval_dir)
    found = _first_existing(validation, MANUAL_MOTHER_VALIDATION_FILENAMES)
    return found if found is not None else validation / MANUAL_MOTHER_VALIDATION_FILENAMES[0]


def resolve_manual_mother_scores_csv(
    eval_dir: str | Path,
    override: str | Path | None = None,
) -> Path:
    """Alias for :func:`resolve_manual_mother_validation_csv` (Step 8)."""
    return resolve_manual_mother_validation_csv(eval_dir, override)


def resolve_manual_bud_events_csv(
    eval_dir: str | Path,
    override: str | Path | None = None,
) -> Path:
    """Return explicit override or the first existing manual budding-events CSV."""
    if override is not None:
        return Path(override)
    validation = resolve_validation_dir(eval_dir)
    found = _first_existing(validation, MANUAL_BUD_EVENTS_FILENAMES)
    return found if found is not None else validation / MANUAL_BUD_EVENTS_FILENAMES[0]


def resolve_manual_bud_like_exclusions_csv(
    eval_dir: str | Path,
    override: str | Path | None = None,
) -> Path:
    """Return explicit override or default manual bud-like exclusion CSV."""
    if override is not None:
        return Path(override)
    validation = resolve_validation_dir(eval_dir)
    found = _first_existing(validation, MANUAL_BUD_LIKE_EXCLUSION_FILENAMES)
    return found if found is not None else validation / MANUAL_BUD_LIKE_EXCLUSION_FILENAMES[0]


def resolve_pipeline_bud_events_csv(
    eval_dir: str | Path,
    override: str | Path | None = None,
) -> Path:
    """Return explicit override or default Step 5 ``budding_annotations.csv``."""
    if override is not None:
        return Path(override)
    return Path(eval_dir) / "annotations" / "budding_annotations.csv"


def resolve_cell_regions_csv(
    eval_dir: str | Path,
    override: str | Path | None = None,
) -> Path:
    """Return explicit override or default Step 2 ``segmentation/regions.csv``."""
    if override is not None:
        return Path(override)
    return Path(eval_dir) / "segmentation" / "regions.csv"


def resolve_centroid_anchor_training_csv(
    eval_dir: str | Path,
    override: str | Path | None = None,
) -> Path | None:
    """Return ROI anchor CSV for training when present under the movie validation dir."""
    if override is not None:
        path = Path(override)
        return path if path.exists() else None
    validation = resolve_validation_dir(eval_dir)
    return _first_existing(validation, CENTROID_ANCHOR_TRAINING_FILENAMES)


def resolve_lineage_candidates_csv(
    eval_dir: str | Path,
    override: str | Path | None = None,
) -> Path | None:
    """Return the first existing candidate feature table under ``eval_dir/lineages/``."""
    if override is not None:
        path = Path(override)
        return path if path.exists() else None
    return _first_existing(Path(eval_dir) / "lineages", LINEAGE_CANDIDATES_FILENAMES)


def resolve_bud_regions_csv(
    eval_dir: str | Path,
    override: str | Path | None = None,
) -> Path:
    """Return explicit override or default Step 4/5 bud ``annotations/regions.csv``."""
    if override is not None:
        return Path(override)
    return Path(eval_dir) / "annotations" / "regions.csv"


def resolve_bud_masks_npz(
    eval_dir: str | Path,
    override: str | Path | None = None,
) -> Path:
    """Return explicit override or default budding-region detection masks NPZ."""
    if override is not None:
        return Path(override)
    return Path(eval_dir) / "budding_regions" / "budding_regions_detection_masks.npz"


def canonical_bud_match_inputs_available(eval_dir: str | Path) -> bool:
    """True when propagated ROI anchors and bud/candidate inputs exist for canonical matching."""
    eval_dir = Path(eval_dir)
    anchors = resolve_centroid_anchor_training_csv(eval_dir)
    candidates = resolve_lineage_candidates_csv(eval_dir)
    bud_regions = resolve_bud_regions_csv(eval_dir)
    bud_masks = resolve_bud_masks_npz(eval_dir)
    return (
        anchors is not None
        and anchors.exists()
        and candidates is not None
        and candidates.exists()
        and bud_regions.exists()
        and bud_masks.exists()
    )
