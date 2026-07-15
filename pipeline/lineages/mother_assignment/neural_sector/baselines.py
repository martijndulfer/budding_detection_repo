"""Non-neural angular baselines for mother candidate ranking."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import SectorExperimentConfig
from .data import EventRecord, candidates_for_event, load_pipeline_movie
from .logging_utils import get_logger
from .polar_band import (
    angular_event_change_map,
    candidate_angle_rad,
    extract_polar_raw_band,
    score_at_theta,
    theta_bin_from_angle,
)
from .phases import tau_for_frame


def _load_data(record: EventRecord, cfg: SectorExperimentConfig, cache: dict):
    if record.movie not in cache:
        cache[record.movie] = load_pipeline_movie(
            record.movie,
            cfg.movie_cfg(record.movie),
            {
                "image_channel_index": cfg.image_channel_index,
                "candidate_generation": cfg.candidate_generation,
                "interpretable_features": cfg.interpretable_features,
            },
        )
    return cache[record.movie]


def angular_change_scores_for_event(
    data,
    record: EventRecord,
    cfg: SectorExperimentConfig,
) -> np.ndarray:
    """Return per-theta change score map for one event."""
    raw = extract_polar_raw_band(
        data,
        origin_yx=record.bud_site_yx,
        frames=record.frames,
        cfg=cfg,
    )
    taus = [tau_for_frame(f, record.t_birth) for f in record.frames]
    return angular_event_change_map(raw, taus)


def rank_candidates_by_angular_change(
    records: Sequence[EventRecord],
    cfg: SectorExperimentConfig,
    *,
    cache: Optional[dict] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Stage-2 baseline: rank candidates by |post-pre| intensity change at their angle."""
    log = get_logger("baselines")
    cache = cache if cache is not None else {}
    n_theta = int(cfg.sector_get("n_theta", 128))
    half_width = int(cfg.sector_get("candidate_angle_half_width_bins", 8))
    rows: List[Dict[str, Any]] = []

    for record in records:
        data = _load_data(record, cfg, cache)
        score_map = angular_change_scores_for_event(data, record, cfg)
        candidates = candidates_for_event(data, record, cfg)
        if not candidates:
            continue

        candidate_scores: List[Tuple[int, float, Optional[float]]] = []
        for cell_id in candidates:
            angle = candidate_angle_rad(data, record, int(cell_id), cfg)
            if angle is None:
                candidate_scores.append((int(cell_id), float("-inf"), None))
                continue
            tb = theta_bin_from_angle(angle, n_theta)
            score = score_at_theta(score_map, tb, half_width)
            candidate_scores.append((int(cell_id), score, angle))

        candidate_scores.sort(key=lambda x: x[1], reverse=True)
        manual = record.manual_mother_cell_id
        for rank, (cell_id, score, angle) in enumerate(candidate_scores, start=1):
            rows.append(
                {
                    "movie": record.movie,
                    "event_id": record.event_id,
                    "candidate_cell_id": cell_id,
                    "pred_rank": rank,
                    "angular_score": score,
                    "candidate_angle_rad": angle,
                    "manual_mother_cell_id": manual,
                    "event_has_manual": int(manual is not None),
                    "is_manual_mother": int(manual is not None and int(cell_id) == int(manual)),
                    "baseline": "angular_change",
                }
            )

    df = pd.DataFrame(rows)
    summary = _summarize_baseline(df, "angular_change")
    log.info(
        "Angular change baseline: n_events=%d top1=%.3f",
        summary.get("n_events", 0),
        summary.get("top1_accuracy", float("nan")),
    )
    return df, summary


def _summarize_baseline(df: pd.DataFrame, name: str) -> Dict[str, Any]:
    from .metrics import summarize_mother_attribution

    if df.empty:
        return {"baseline": name, "n_events": 0}
    summary = summarize_mother_attribution(df)
    summary["baseline"] = name
    return summary
