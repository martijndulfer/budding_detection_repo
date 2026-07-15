"""Frame-wise mother mask coverage metrics for cell segmentation trials."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


def _cell_present(cell_regions: pd.DataFrame, frame: int, cell_id: int) -> bool:
    """True when ``cell_id`` appears in ``cell_regions`` at the specified frame."""
    if cell_regions.empty:
        return False
    mask = (cell_regions["frame"] == int(frame)) & (cell_regions["cell_id"] == int(cell_id))
    return bool(mask.any())


def frame_coverage_for_event(
    *,
    t_birth: int,
    manual_mother_cell_id: int,
    cell_regions: pd.DataFrame,
    mother_birth_frames: int,
) -> float:
    """Fraction of early birth-window frames where the manual mother cell_id has a mask."""
    frames = list(range(int(t_birth), int(t_birth) + int(mother_birth_frames)))
    if not frames:
        return float("nan")
    present = sum(_cell_present(cell_regions, frame, manual_mother_cell_id) for frame in frames)
    return float(present) / float(len(frames))


def aggregate_frame_coverage(
    candidates: pd.DataFrame,
    cell_regions: pd.DataFrame,
    *,
    mother_birth_frames: int,
) -> dict[str, Any]:
    """
    Compute macro mean frame coverage over labelled events.

    Uses one row per labelled event from ``candidates`` (deduped on movie/event_id).
    """
    if candidates.empty:
        return {
            "frame_coverage_macro": float("nan"),
            "frame_coverage_min": float("nan"),
            "n_labelled_events": 0,
            "per_event": [],
        }

    labelled = candidates[candidates["event_has_manual"] == 1].copy()
    if labelled.empty:
        return {
            "frame_coverage_macro": float("nan"),
            "frame_coverage_min": float("nan"),
            "n_labelled_events": 0,
            "per_event": [],
        }

    dedup = labelled.drop_duplicates(subset=["movie", "event_id"], keep="first")
    per_event: list[dict[str, Any]] = []
    coverages: list[float] = []

    for _, row in dedup.iterrows():
        mother_id = row.get("manual_mother_cell_id")
        if pd.isna(mother_id):
            continue
        cov = frame_coverage_for_event(
            t_birth=int(row["t_birth"]),
            manual_mother_cell_id=int(mother_id),
            cell_regions=cell_regions,
            mother_birth_frames=mother_birth_frames,
        )
        per_event.append(
            {
                "movie": row["movie"],
                "event_id": int(row["event_id"]),
                "t_birth": int(row["t_birth"]),
                "manual_mother_cell_id": int(mother_id),
                "frame_coverage": cov,
            }
        )
        if np.isfinite(cov):
            coverages.append(cov)

    if not coverages:
        macro = float("nan")
        minimum = float("nan")
    else:
        macro = float(np.mean(coverages))
        minimum = float(np.min(coverages))

    return {
        "frame_coverage_macro": macro,
        "frame_coverage_min": minimum,
        "n_labelled_events": len(per_event),
        "per_event": per_event,
    }


def initial_candidate_recall(candidates: pd.DataFrame) -> dict[str, float]:
    """Strict end-to-end recall: manual mother appears in initial candidate shortlist."""
    if candidates.empty:
        return {
            "initial_candidate_recall": float("nan"),
            "n_labelled_events": 0.0,
            "n_events_with_manual_in_initial": 0.0,
        }

    labelled = candidates[candidates["event_has_manual"] == 1]
    total = int(labelled.groupby(["movie", "event_id"]).ngroups)
    if total == 0:
        return {
            "initial_candidate_recall": float("nan"),
            "n_labelled_events": 0.0,
            "n_events_with_manual_in_initial": 0.0,
        }

    hits = int(
        labelled.groupby(["movie", "event_id"])["manual_in_initial_candidates"].max().sum()
    )
    return {
        "initial_candidate_recall": hits / total,
        "n_labelled_events": float(total),
        "n_events_with_manual_in_initial": float(hits),
    }


def aggregate_cross_movie_metrics(per_movie: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Macro-average recall and frame coverage across movies."""
    recalls = [float(m["initial_candidate_recall"]) for m in per_movie if np.isfinite(m.get("initial_candidate_recall", float("nan")))]
    coverages = [float(m["frame_coverage_macro"]) for m in per_movie if np.isfinite(m.get("frame_coverage_macro", float("nan")))]
    mins = [float(m["frame_coverage_min"]) for m in per_movie if np.isfinite(m.get("frame_coverage_min", float("nan")))]

    return {
        "initial_candidate_recall_macro": float(np.mean(recalls)) if recalls else float("nan"),
        "frame_coverage_macro": float(np.mean(coverages)) if coverages else float("nan"),
        "frame_coverage_min_worst_movie": float(np.min(mins)) if mins else float("nan"),
        "per_movie": list(per_movie),
    }
