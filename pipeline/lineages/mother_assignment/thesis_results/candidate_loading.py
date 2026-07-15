"""Load thesis-suite candidate tables with inline derivative feature policy."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence

import pandas as pd

from mother_assignment.models.candidate_geometry_filter import requires_geometry_filter
from mother_assignment.models.data import (
    apply_candidate_filter,
    candidate_recall_stats,
    load_candidate_table,
)
from mother_assignment.models.derivative_features import enrich_derivative_coupling_features

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .config import ThesisResultsConfig
    from .discovery import ConditionInputs


def _geometry_filter_kwargs(
    candidates_df: pd.DataFrame,
    candidate_filter: str,
    *,
    cell_regions_csv: Path | str | None = None,
    bud_regions_csv: Path | str | None = None,
    crop_run_root: Path | str | None = None,
    crop_detail: str | None = None,
    daughter_inference: str | None = None,
) -> dict[str, Any]:
    if not requires_geometry_filter(candidate_filter):
        return {}
    if cell_regions_csv is None:
        raise ValueError(
            f"Filter {candidate_filter!r} requires cell_regions_csv for thesis-suite geometry filtering."
        )
    from mother_assignment.models.candidate_geometry_filter import geometry_filter_kwargs_from_paths

    kwargs: dict[str, Any] = {}
    if daughter_inference is not None:
        kwargs["daughter_inference"] = daughter_inference
    return geometry_filter_kwargs_from_paths(
        candidates_df,
        cell_regions_csv=cell_regions_csv,
        bud_regions_csv=bud_regions_csv,
        crop_run_root=crop_run_root,
        crop_detail=crop_detail,
        **kwargs,
    )


def geometry_kwargs_from_inputs(
    candidates_df: pd.DataFrame,
    candidate_filter: str,
    inputs: "ConditionInputs",
    *,
    crop_run_root: Path | str | None = None,
    daughter_inference: str | None = None,
) -> dict[str, Any]:
    return _geometry_filter_kwargs(
        candidates_df,
        candidate_filter,
        cell_regions_csv=inputs.cell_regions_csv,
        bud_regions_csv=inputs.bud_regions_csv,
        crop_run_root=crop_run_root,
        crop_detail=inputs.crop_detail,
        daughter_inference=daughter_inference,
    )


def suite_required_feature_sets(cfg: "ThesisResultsConfig") -> tuple[str, ...]:
    """All feature-set names referenced by the suite configuration."""
    names: set[str] = set()
    for family in cfg.model_families:
        names.add(family.feature_set)
        names.add(family.normalized_feature_set)
        if family.teacher_feature_set:
            names.add(family.teacher_feature_set)
    names.add(cfg.model.feature_set)
    return tuple(sorted(n for n in names if n))


def built_candidates_path(
    features_build_dir: Path,
    *,
    crop_detail: str,
    track_version: str,
) -> Path:
    if track_version == "merged":
        return (
            features_build_dir
            / crop_detail
            / track_version
            / "features_merged"
            / "candidates_labelled.csv"
        )
    return (
        features_build_dir
        / crop_detail
        / track_version
        / "features"
        / "candidates_labelled.csv"
    )


def built_candidates_out_dir(
    features_build_dir: Path,
    *,
    crop_detail: str,
    track_version: str,
) -> Path:
    path = built_candidates_path(
        features_build_dir, crop_detail=crop_detail, track_version=track_version
    )
    return path.parent


def load_suite_candidate_table(
    candidates_csv: Path | str,
    *,
    candidate_filter: str,
    feature_sets: Sequence[str],
    cell_regions_csv: Path | str | None = None,
    bud_regions_csv: Path | str | None = None,
    crop_run_root: Path | str | None = None,
    crop_detail: str | None = None,
    daughter_inference: str | None = None,
    geometry_inputs: "ConditionInputs | None" = None,
) -> pd.DataFrame:
    """Load candidates and ensure derivative columns required by ``feature_sets``."""
    original = load_candidate_table(candidates_csv)
    if geometry_inputs is not None:
        geo = geometry_kwargs_from_inputs(
            original,
            candidate_filter,
            geometry_inputs,
            crop_run_root=crop_run_root,
            daughter_inference=daughter_inference,
        )
    else:
        geo = _geometry_filter_kwargs(
            original,
            candidate_filter,
            cell_regions_csv=cell_regions_csv,
            bud_regions_csv=bud_regions_csv,
            crop_run_root=crop_run_root,
            crop_detail=crop_detail,
            daughter_inference=daughter_inference,
        )
    filtered = apply_candidate_filter(original, candidate_filter, **geo)
    return enrich_derivative_coupling_features(filtered, *feature_sets)


def resolve_centroid_anchor_batch_summary(candidates_csv: Path | str) -> Optional[Path]:
    """Return ``centroid_anchor_labelling/batch_summary.json`` beside a candidates table."""
    path = Path(candidates_csv)
    try:
        path = path.resolve()
    except OSError:
        path = Path(candidates_csv)
    batch = path.parent / "centroid_anchor_labelling" / "batch_summary.json"
    return batch if batch.is_file() else None


def load_anchor_counts_from_batch_summary(batch_summary_path: Path | str) -> Optional[Dict[str, int]]:
    """Load pooled anchor counters written during centroid-anchor labelling."""
    path = Path(batch_summary_path)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read anchor batch summary %s: %s", path, exc)
        return None

    keys = (
        "n_mother_labels_accepted",
        "n_mother_missing_from_candidates",
        "n_bud_matches",
        "n_unmatched_anchors",
        "n_anchor_mother_in_shortlist",
    )
    counts: Dict[str, int] = {}
    for key in keys:
        if key not in raw:
            continue
        try:
            counts[key] = int(raw[key])
        except (TypeError, ValueError):
            continue
    if not counts:
        nested = raw.get("candidate_recall") or {}
        for key in keys:
            if key in nested:
                try:
                    counts[key] = int(nested[key])
                except (TypeError, ValueError):
                    pass
    return counts or None


def load_anchor_counts_for_candidates_csv(candidates_csv: Path | str) -> Optional[Dict[str, int]]:
    """Resolve anchor recall counters for a condition's labelled candidates CSV."""
    batch = resolve_centroid_anchor_batch_summary(candidates_csv)
    if batch is None:
        return None
    return load_anchor_counts_from_batch_summary(batch)


def condition_candidate_recall_stats(
    candidates_csv: Path | str,
    *,
    candidate_filter: str,
    cell_regions_csv: Path | str | None = None,
    bud_regions_csv: Path | str | None = None,
    crop_run_root: Path | str | None = None,
    crop_detail: str | None = None,
    daughter_inference: str | None = None,
    geometry_inputs: "ConditionInputs | None" = None,
) -> Dict[str, Any]:
    """Candidate recall for thesis reporting (anchor shortlist when batch summary exists)."""
    original = load_candidate_table(candidates_csv)
    if geometry_inputs is not None:
        geo = geometry_kwargs_from_inputs(
            original,
            candidate_filter,
            geometry_inputs,
            crop_run_root=crop_run_root,
            daughter_inference=daughter_inference,
        )
    else:
        geo = _geometry_filter_kwargs(
            original,
            candidate_filter,
            cell_regions_csv=cell_regions_csv,
            bud_regions_csv=bud_regions_csv,
            crop_run_root=crop_run_root,
            crop_detail=crop_detail,
            daughter_inference=daughter_inference,
        )
    filtered = apply_candidate_filter(original, candidate_filter, **geo)
    anchor_counts = load_anchor_counts_for_candidates_csv(candidates_csv)
    return candidate_recall_stats(
        original,
        filtered,
        anchor_counts=anchor_counts,
    )
