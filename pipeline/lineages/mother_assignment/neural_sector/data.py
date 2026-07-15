"""Event index and pipeline artifact loading for sector-phase experiments."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from mother_assignment.features.interpretable_v2 import (
    MovieData,
    build_instances_by_frame_and_id,
    candidate_cells_for_event,
    clean_manual_annotations,
    event_bud_instances,
    full_mask_for_instance,
    load_movie_data,
    mask_centroid,
    merged_interpretable_config,
    paste_crop,
)
from mother_assignment.features.label_candidates_from_centroid_anchors import (
    label_candidates_from_centroid_anchors,
)

from .config import SectorExperimentConfig
from .logging_utils import get_logger


@dataclass(frozen=True)
class EventRecord:
    """One budding event with TAP-derived supervision metadata."""

    movie: str
    event_id: int
    t_birth: int
    bud_site_yx: Tuple[float, float]
    frames: Tuple[int, ...]
    manual_mother_cell_id: Optional[int] = None


def load_pipeline_movie(
    movie: str,
    movie_cfg: Mapping[str, str],
    global_cfg: Mapping[str, Any],
) -> MovieData:
    """Load pipeline artifacts for one movie (no manual CSV required)."""
    cfg = dict(movie_cfg)
    cfg.pop("manual_csv", None)
    return load_movie_data(movie, cfg, global_cfg)


def _global_cfg_from_experiment(cfg: SectorExperimentConfig) -> Dict[str, Any]:
    return {
        "image_channel_index": cfg.image_channel_index,
        "candidate_generation": cfg.candidate_generation,
        "interpretable_features": cfg.interpretable_features,
    }


def tap_bud_site_yx(
    data: MovieData,
    event_id: int,
    t_birth: int,
    birth_label_frames: int,
) -> Optional[Tuple[float, float]]:
    """Centroid of TAP bud masks over the early birth window."""
    bud_insts = event_bud_instances(data, event_id)
    if not bud_insts:
        return None

    early = [inst for inst in bud_insts if t_birth <= inst.frame < t_birth + birth_label_frames]
    if not early:
        early = [inst for inst in bud_insts if inst.frame == t_birth]
    if not early:
        early = bud_insts[:1]

    centroids: List[np.ndarray] = []
    for inst in early:
        mask = full_mask_for_instance(data, inst)
        c = mask_centroid(mask)
        if c is not None:
            centroids.append(c)
    if not centroids:
        return None
    mean_yx = np.mean(np.vstack(centroids), axis=0)
    return float(mean_yx[0]), float(mean_yx[1])


def event_frame_window(
    data: MovieData,
    t_birth: int,
    pad_before: int,
    pad_after: int,
) -> Tuple[int, ...]:
    """Return contiguous 1-based frame indices for the full padded window."""
    min_frame = int(data.bud_regions["frame"].min()) if not data.bud_regions.empty else 1
    max_frame = int(data.bud_regions["frame"].max()) if not data.bud_regions.empty else t_birth
    if data.cell_regions is not None and not data.cell_regions.empty:
        min_frame = min(min_frame, int(data.cell_regions["frame"].min()))
        max_frame = max(max_frame, int(data.cell_regions["frame"].max()))
    if data.image is not None:
        max_frame = max(max_frame, min_frame + int(data.image.shape[0]) - 1)

    start = max(min_frame, t_birth - pad_before)
    end = min(max_frame, t_birth + pad_after)
    if end < start:
        return (t_birth,)
    return tuple(range(start, end + 1))


def frames_for_window_mode(
    *,
    t_birth: int,
    cfg: SectorExperimentConfig,
    data: MovieData,
) -> Tuple[int, ...]:
    """Select temporal frames according to ``frame_window_mode``."""
    mode = str(cfg.sector_get("frame_window_mode", "birth_window")).lower()
    pad_before = int(cfg.sector_get("frame_pad_before", 5))
    pad_after = int(cfg.sector_get("frame_pad_after", 5))
    full = event_frame_window(data, t_birth, pad_before, pad_after)

    if mode in {"full_window", "birth_window"}:
        return full
    if mode == "prebirth_only":
        frames = tuple(f for f in full if f < t_birth)
        return frames if frames else (max(t_birth - 1, full[0]),)
    if mode == "postbirth_only":
        frames = tuple(f for f in full if f >= t_birth)
        return frames if frames else (t_birth,)
    raise ValueError(f"Unknown frame_window_mode: {mode}")


def manual_mother_lookup(
    data: MovieData,
    global_cfg: Mapping[str, Any],
    manual_csv: Optional[str],
) -> Dict[int, int]:
    """Load optional event-level manual mother labels for evaluation only."""
    if not manual_csv:
        return {}
    path = Path(manual_csv)
    if not path.exists():
        return {}
    manual = pd.read_csv(path)
    cleaned = clean_manual_annotations(manual, global_cfg)
    if cleaned.empty:
        return {}
    return {
        int(row["event_id"]): int(row["manual_mother_cell_id"])
        for _, row in cleaned.iterrows()
    }


def _build_nearest_candidate_table(
    data: MovieData,
    movie: str,
    global_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Build a minimal nearest-neighbor candidate table for ROI anchor projection."""
    interp_cfg = merged_interpretable_config(global_cfg)
    rows: List[Dict[str, Any]] = []

    for event_id in sorted(int(e) for e in data.bud_regions["event_id"].dropna().unique()):
        bud_insts = event_bud_instances(data, int(event_id))
        if not bud_insts:
            continue
        t_birth = min(inst.frame for inst in bud_insts)
        candidates = candidate_cells_for_event(data, int(event_id), global_cfg, interp_cfg)
        if not candidates:
            continue
        for rank, cell_id in enumerate(candidates, start=1):
            rows.append(
                {
                    "movie": movie,
                    "event_id": int(event_id),
                    "t_birth": int(t_birth),
                    "candidate_cell_id": int(cell_id),
                    "candidate_generation_rank": int(rank),
                    "manual_mother_cell_id": np.nan,
                    "is_manual_mother": 0,
                    "event_has_manual": 0,
                }
            )
    return pd.DataFrame(rows)


def anchor_mother_lookup(
    data: MovieData,
    movie: str,
    movie_cfg: Mapping[str, str],
    global_cfg: Mapping[str, Any],
    anchor_params: Mapping[str, Any],
) -> Dict[int, int]:
    """Project propagated ROI anchors onto nearest-neighbor candidate shortlists."""
    anchors_csv = movie_cfg.get("anchors_csv")
    if not anchors_csv or not Path(str(anchors_csv)).exists():
        return {}

    table = _build_nearest_candidate_table(data, movie, global_cfg)
    if table.empty:
        return {}

    label_kwargs = {
        key: anchor_params[key]
        for key in (
            "bud_match_radius_px",
            "mother_match_radius_px",
            "temporal_tolerance_frames",
            "segmentation_frame_offset",
            "drop_unmatched_anchors",
            "require_mother_within_radius",
        )
        if key in anchor_params
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        cand_path = Path(tmpdir) / "candidates.csv"
        out_path = Path(tmpdir) / "labelled.csv"
        table.to_csv(cand_path, index=False)
        label_candidates_from_centroid_anchors(
            anchors_csv=str(anchors_csv),
            candidates_csv=cand_path,
            bud_regions_csv=str(movie_cfg["bud_regions_csv"]),
            bud_masks_npz=str(movie_cfg["bud_masks_npz"]),
            cell_regions_csv=str(movie_cfg["cell_regions_csv"]),
            cell_masks_npz=str(movie_cfg["cell_masks_npz"]),
            out_csv=out_path,
            movie=movie,
            **label_kwargs,
        )
        labelled = pd.read_csv(out_path)

    lookup: Dict[int, int] = {}
    labelled_events = labelled.loc[labelled["event_has_manual"] == 1]
    for event_id, grp in labelled_events.groupby("event_id"):
        positive = grp.loc[grp["is_manual_mother"] == 1, "candidate_cell_id"]
        if not positive.empty:
            lookup[int(event_id)] = int(positive.iloc[0])
            continue
        manual_ids = pd.to_numeric(grp.get("manual_mother_cell_id"), errors="coerce").dropna()
        if not manual_ids.empty:
            lookup[int(event_id)] = int(manual_ids.iloc[0])
    return lookup


def mother_labels_for_movie(
    data: MovieData,
    movie: str,
    movie_cfg: Mapping[str, str],
    global_cfg: Mapping[str, Any],
    *,
    anchor_params: Optional[Mapping[str, Any]] = None,
) -> Dict[int, int]:
    """Resolve eval labels from ROI anchors first, then legacy manual_csv."""
    if anchor_params is not None:
        by_anchor = anchor_mother_lookup(data, movie, movie_cfg, global_cfg, anchor_params)
        if by_anchor:
            return by_anchor
    return manual_mother_lookup(data, global_cfg, movie_cfg.get("manual_csv"))


def build_event_index(
    cfg: SectorExperimentConfig,
    *,
    movies: Optional[Sequence[str]] = None,
    include_manual_for_eval: bool = True,
) -> List[EventRecord]:
    """Enumerate budding events from pipeline artifacts across movies."""
    log = get_logger("data")
    global_cfg = _global_cfg_from_experiment(cfg)
    selected = list(movies) if movies is not None else cfg.movies
    records: List[EventRecord] = []

    birth_label_frames = int(cfg.sector_get("birth_label_frames", 4))
    pad_before = int(cfg.sector_get("frame_pad_before", 5))
    pad_after = int(cfg.sector_get("frame_pad_after", 5))

    for movie in selected:
        log.info("Loading movie %s...", movie)
        movie_cfg = cfg.movie_cfg(movie)
        data = load_pipeline_movie(movie, movie_cfg, global_cfg)
        image_shape = data.image_shape_hw
        image_frames = int(data.image.shape[0]) if data.image is not None else 0
        log.info(
            "Loaded movie %s: shape=%s image_frames=%d bud_rows=%d cell_rows=%d",
            movie,
            image_shape,
            image_frames,
            len(data.bud_regions),
            len(data.cell_regions),
        )
        manual_by_event = (
            mother_labels_for_movie(
                data,
                movie,
                movie_cfg,
                global_cfg,
                anchor_params=cfg.centroid_anchor_labelling,
            )
            if include_manual_for_eval
            else {}
        )

        for event_id in sorted(int(e) for e in data.bud_regions["event_id"].dropna().unique()):
            bud_insts = event_bud_instances(data, int(event_id))
            if not bud_insts:
                continue
            t_birth = min(inst.frame for inst in bud_insts)
            site = tap_bud_site_yx(data, int(event_id), t_birth, birth_label_frames)
            if site is None:
                continue
            frames = frames_for_window_mode(t_birth=int(t_birth), cfg=cfg, data=data)
            records.append(
                EventRecord(
                    movie=movie,
                    event_id=int(event_id),
                    t_birth=int(t_birth),
                    bud_site_yx=site,
                    frames=frames,
                    manual_mother_cell_id=manual_by_event.get(int(event_id)),
                )
            )
        n_movie = sum(1 for r in records if r.movie == movie)
        n_labelled = sum(
            1 for r in records if r.movie == movie and r.manual_mother_cell_id is not None
        )
        log.info(
            "Movie %s: kept %d events (%d with manual mother labels)",
            movie,
            n_movie,
            n_labelled,
        )
    log.info("Event index complete: %d total events", len(records))
    return records


def candidate_mask_at_frame(
    data: MovieData,
    frame: int,
    candidate_cell_id: int,
) -> np.ndarray:
    """Full-frame boolean mask for one candidate cell at one frame."""
    cell_by_key = build_instances_by_frame_and_id(data.cell_regions, data.cell_masks, "cell_id")
    inst = cell_by_key.get((int(frame), int(candidate_cell_id)))
    if inst is None:
        return np.zeros(data.image_shape_hw, dtype=bool)
    return paste_crop(inst, data.image_shape_hw)


def candidates_for_event(
    data: MovieData,
    record: EventRecord,
    cfg: SectorExperimentConfig,
) -> List[int]:
    """Return mother candidates from existing geometry-only generator."""
    global_cfg = _global_cfg_from_experiment(cfg)
    interp_cfg = merged_interpretable_config(global_cfg)
    return candidate_cells_for_event(data, record.event_id, global_cfg, interp_cfg)
