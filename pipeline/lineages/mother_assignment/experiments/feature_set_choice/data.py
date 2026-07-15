"""Load thesis built-features tables for feature-set choice experiments."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mother_assignment.models.data import (
    all_detected_events,
    apply_candidate_filter,
    events_with_manual_present,
)

DEFAULT_BUILT_FEATURES_DIR = Path(
    "/scratch/p324228/runtime_data/yeast/thesis_results/experiment_30039765/"
    "inputs/built_features/crop_otsu/unmerged/features"
)
DEFAULT_CROP_RUN_ROOT = Path(
    "/scratch/p324228/runtime_data/yeast/crop_detail_threshold/run_29497240"
)
DEFAULT_CROP_DETAIL = "crop_otsu"
DEFAULT_CANDIDATE_FILTER = "fair_adult_disk_pm1"


def fair_filter_kwargs(
    *,
    crop_run_root: Path = DEFAULT_CROP_RUN_ROOT,
    crop_detail: str = DEFAULT_CROP_DETAIL,
) -> dict[str, object]:
    cell_regions_csv = crop_run_root / crop_detail / "features" / "cell_regions_all.csv"
    if not cell_regions_csv.is_file():
        raise FileNotFoundError(f"Missing cell regions for fair filter: {cell_regions_csv}")
    return {
        "cell_regions_csv": cell_regions_csv,
        "crop_run_root": crop_run_root,
        "crop_detail": crop_detail,
    }


def load_eval_tables(
    *,
    built_features_dir: Path = DEFAULT_BUILT_FEATURES_DIR,
    candidate_filter: str = DEFAULT_CANDIDATE_FILTER,
    crop_run_root: Path = DEFAULT_CROP_RUN_ROOT,
    crop_detail: str = DEFAULT_CROP_DETAIL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (labelled_eval_df, pseudo_df).

    labelled_eval_df: manually labelled events only (for validation metrics).
    pseudo_df: all detected events (for label-free selection + pseudo ET LOMO).
    """
    filter_kwargs = fair_filter_kwargs(crop_run_root=crop_run_root, crop_detail=crop_detail)
    labelled_path = built_features_dir / "candidates_labelled.csv"
    unlabelled_path = built_features_dir / "candidates_unlabelled.csv"
    if not labelled_path.is_file():
        raise FileNotFoundError(f"Missing built features table: {labelled_path}")

    labelled = pd.read_csv(labelled_path, low_memory=False)
    parts = [labelled]
    if unlabelled_path.is_file():
        parts.append(pd.read_csv(unlabelled_path, low_memory=False))
    pooled = pd.concat(parts, ignore_index=True)
    pooled = apply_candidate_filter(pooled, candidate_filter, **filter_kwargs)

    eval_df = events_with_manual_present(labelled.copy())
    eval_df = apply_candidate_filter(eval_df, candidate_filter, **filter_kwargs)
    eval_df = events_with_manual_present(eval_df)

    pseudo_df = all_detected_events(pooled.copy())
    return eval_df, pseudo_df


def movies_in(df: pd.DataFrame) -> list[str]:
    return sorted(df["movie"].astype(str).unique())
