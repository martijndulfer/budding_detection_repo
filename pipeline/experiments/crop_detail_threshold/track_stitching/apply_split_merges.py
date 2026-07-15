"""Stitch fragmented cell tracks before feature / candidate generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.cell_track_spatial import (
    _load_masks_silent,
    build_movie_track_grids,
)
from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.track_split_prediction import (
    SplitPredictionConfig,
    build_split_candidate_pairs,
    build_track_area_metadata,
    score_split_candidates,
    top_split_predictions_per_successor,
)
from pipeline.lineages.data import normalize_detection_key
from pipeline.track_repair import _UnionFind, compute_track_metrics

DEFAULT_MERGE_CLASSES = ("likely_same_cell_split", "ambiguous_handoff")


def prepare_regions_for_split_prediction(
    regions: pd.DataFrame,
    *,
    movie: str,
) -> pd.DataFrame:
    """Normalize per-movie eval ``regions.csv`` for split-prediction scoring."""
    work = regions.copy()
    work["movie"] = str(movie)
    work["frame"] = pd.to_numeric(work["frame"], errors="coerce").astype(int)
    work["cell_id"] = pd.to_numeric(work["cell_id"], errors="coerce").astype(int)
    if "detection_id" in work.columns:
        work["mask_key"] = work["detection_id"].map(normalize_detection_key)
    elif "mask_key" not in work.columns:
        raise ValueError("regions table needs detection_id or mask_key")
    return work


def compute_movie_split_predictions(
    regions: pd.DataFrame,
    *,
    movie: str,
    masks_npz: str | Path,
    cfg: SplitPredictionConfig | None = None,
    min_probability: float = 0.35,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score handoff pairs for one movie; return (all_scored, top_per_successor)."""
    cfg = cfg or SplitPredictionConfig()
    work = prepare_regions_for_split_prediction(regions, movie=movie)
    masks = _load_masks_silent(Path(masks_npz))
    grids = build_movie_track_grids(work, masks)
    track_area = build_track_area_metadata(work)
    candidates = build_split_candidate_pairs(track_area, cfg=cfg)
    scored = score_split_candidates(
        candidates,
        track_area,
        work,
        {movie: grids},
        {movie: masks},
        cfg=cfg,
    )
    top_preds = top_split_predictions_per_successor(scored, min_probability=min_probability)
    return scored, top_preds


def apply_split_track_merges(
    regions: pd.DataFrame,
    merge_pairs: pd.DataFrame,
    *,
    merge_classes: tuple[str, ...] | None = None,
    condition_name: str = "pre_stitch",
    probability_col: str = "split_continuation_probability",
    predecessor_col: str = "predecessor_cell_id",
    successor_col: str = "successor_cell_id",
    class_col: str = "predicted_handoff_class",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge successor tracks into predecessors; annotate regions with stitch metadata."""
    work = regions.copy()
    work["original_cell_id"] = work["cell_id"].astype(int)
    work["stitched_cell_id"] = work["cell_id"].astype(int)
    work["stitch_status"] = "unstitched"
    work["stitch_probability"] = float("nan")
    work["stitch_handoff_class"] = ""

    if merge_pairs.empty:
        return work, pd.DataFrame()

    pairs = merge_pairs.copy()
    if merge_classes is not None and class_col in pairs.columns:
        pairs = pairs.loc[pairs[class_col].astype(str).isin(merge_classes)].copy()
    if pairs.empty:
        return work, pd.DataFrame()

    if probability_col in pairs.columns:
        pairs = pairs.sort_values(probability_col, ascending=False)

    uf = _UnionFind()
    for cid in work["cell_id"].astype(int).unique():
        uf.add(int(cid))

    applied_rows: list[dict[str, Any]] = []
    used_successors: set[int] = set()
    for _, row in pairs.iterrows():
        pred_id = int(row[predecessor_col])
        succ_id = int(row[successor_col])
        if uf.find(pred_id) == uf.find(succ_id):
            continue
        if succ_id in used_successors:
            continue
        root = uf.union(pred_id, succ_id)
        used_successors.add(succ_id)
        applied_rows.append(
            {
                predecessor_col: pred_id,
                successor_col: succ_id,
                "stitched_cell_id": int(root),
                "stitch_status": condition_name,
                probability_col: float(row.get(probability_col, float("nan"))),
                class_col: str(row.get(class_col, "")),
            }
        )

    if not applied_rows:
        return work, pd.DataFrame()

    applied_df = pd.DataFrame(applied_rows)
    id_map = {int(cid): int(uf.find(int(cid))) for cid in work["original_cell_id"].unique()}
    link_meta = applied_df.set_index(successor_col)

    for idx, row in work.iterrows():
        orig = int(row["original_cell_id"])
        stitched = int(id_map.get(orig, orig))
        work.at[idx, "stitched_cell_id"] = stitched
        work.at[idx, "cell_id"] = stitched
        if orig in link_meta.index:
            meta = link_meta.loc[orig]
            if isinstance(meta, pd.DataFrame):
                meta = meta.iloc[0]
            work.at[idx, "stitch_status"] = str(meta["stitch_status"])
            work.at[idx, "stitch_probability"] = float(meta[probability_col])
            work.at[idx, "stitch_handoff_class"] = str(meta[class_col])
        elif stitched != orig:
            work.at[idx, "stitch_status"] = condition_name

    return work, applied_df.reset_index(drop=True)


def summarize_stitch_impact(
    baseline_regions: pd.DataFrame,
    stitched_regions: pd.DataFrame,
    *,
    applied_links: pd.DataFrame,
) -> dict[str, Any]:
    """Track-count and span diagnostics before vs after stitching."""
    base_metrics = compute_track_metrics(baseline_regions)
    stitch_metrics = compute_track_metrics(stitched_regions)
    return {
        "n_applied_merges": int(len(applied_links)),
        "tracks_before": int(base_metrics["n_tracks"]),
        "tracks_after": int(stitch_metrics["n_tracks"]),
        "tracks_removed": int(base_metrics["n_tracks"] - stitch_metrics["n_tracks"]),
        "median_span_frames_before": float(base_metrics["median_track_span_frames"]),
        "median_span_frames_after": float(stitch_metrics["median_track_span_frames"]),
        "median_track_pct_before": float(base_metrics["median_track_pct_of_max"]),
        "median_track_pct_after": float(stitch_metrics["median_track_pct_of_max"]),
    }


def manual_candidate_recall_after_stitch(
    *,
    movie: str,
    baseline_regions: pd.DataFrame,
    stitched_regions: pd.DataFrame,
    labelled_candidates: pd.DataFrame,
) -> dict[str, float]:
    """Fraction of manual mothers still present in candidate shortlist after stitch remap."""
    sub = labelled_candidates.loc[labelled_candidates["movie"].astype(str) == movie].copy()
    if sub.empty:
        return {"manual_candidate_recall": float("nan"), "manual_events": 0.0}

    manual = sub.loc[sub.get("is_manual_mother", 0) == 1]
    if manual.empty:
        return {"manual_candidate_recall": float("nan"), "manual_events": 0.0}

    id_map = (
        stitched_regions.groupby("original_cell_id")["cell_id"].first().astype(int).to_dict()
        if "original_cell_id" in stitched_regions.columns
        else {}
    )
    candidate_ids = set(sub["candidate_cell_id"].astype(int))
    recalled = 0
    for _, row in manual.iterrows():
        orig = int(row["candidate_cell_id"])
        mapped = int(id_map.get(orig, orig))
        if mapped in candidate_ids:
            recalled += 1
    return {
        "manual_events": float(len(manual)),
        "manual_candidate_recall": float(recalled / max(1, len(manual))),
    }
