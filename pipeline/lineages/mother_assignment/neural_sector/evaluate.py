"""Evaluation for sector-phase models and mother candidate ranking."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .config import SectorExperimentConfig
from .data import EventRecord, candidates_for_event, load_pipeline_movie
from .metrics import summarize_mother_attribution
from .logging_utils import get_logger
from .model import SectorPhaseNet, angular_birth_evidence, phase_logits_to_probs
from .phases import PHASE_NAMES, phase_labels_for_frames
from .polar_band import (
    candidate_angle_rad,
    extract_event_polar_band,
    score_at_theta,
    sector_slice_from_theta,
    theta_bin_from_angle,
)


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


def eval_theta_bin_indices(n_theta: int, cfg: SectorExperimentConfig) -> List[int]:
    """Theta bins to evaluate; full grid unless ``eval_theta_stride`` > 1."""
    stride = int(cfg.sector_get("eval_theta_stride", 1))
    if stride <= 1:
        return list(range(int(n_theta)))
    return list(range(0, int(n_theta), stride))


@torch.no_grad()
def predict_sector_phases_batch(
    model: SectorPhaseNet,
    sectors: Sequence[np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 32,
) -> List[np.ndarray]:
    """Run batched sector inference; each input is ``T x C x R x W``."""
    if not sectors:
        return []
    model.eval()
    outputs: List[np.ndarray] = []
    for start in range(0, len(sectors), batch_size):
        chunk = sectors[start : start + batch_size]
        xs = [torch.from_numpy(s) for s in chunk]
        max_t = max(x.shape[0] for x in xs)
        c, r, w = xs[0].shape[1:]
        padded: List[torch.Tensor] = []
        for x in xs:
            t = x.shape[0]
            if t < max_t:
                pad = torch.zeros((max_t - t, c, r, w), dtype=x.dtype)
                x = torch.cat([x, pad], dim=0)
            padded.append(x)
        xb = torch.stack(padded, dim=0).to(device)
        logits = model(xb)
        probs = phase_logits_to_probs(logits).cpu().numpy()
        for bi in range(len(chunk)):
            valid_t = chunk[bi].shape[0]
            outputs.append(probs[bi, :valid_t].astype(np.float32))
    return outputs


@torch.no_grad()
def angular_evidence_map(
    model: SectorPhaseNet,
    polar: np.ndarray,
    taus: Sequence[int],
    cfg: SectorExperimentConfig,
    device: torch.device,
) -> np.ndarray:
    """Neural angular evidence score for each theta bin."""
    n_theta = polar.shape[-1]
    scores = np.zeros(n_theta, dtype=np.float32)
    theta_bins = eval_theta_bin_indices(n_theta, cfg)
    sectors = [sector_slice_from_theta(polar, tb, cfg) for tb in theta_bins]
    batch_size = int(cfg.sector_get("eval_batch_size", 32))
    prob_list = predict_sector_phases_batch(
        model,
        sectors,
        device,
        batch_size=batch_size,
    )
    for tb, probs in zip(theta_bins, prob_list):
        scores[tb] = angular_birth_evidence(probs, taus)
    stride = int(cfg.sector_get("eval_theta_stride", 1))
    if stride > 1:
        filled = scores.copy()
        for tb in range(n_theta):
            if filled[tb] != 0:
                continue
            nearest = min(theta_bins, key=lambda b: min((tb - b) % n_theta, (b - tb) % n_theta))
            filled[tb] = scores[nearest]
        scores = filled
    return scores


def evaluate_phase_classification(
    model: SectorPhaseNet,
    records: Sequence[EventRecord],
    cfg: SectorExperimentConfig,
    *,
    device: torch.device,
    cache: Optional[dict] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Per-frame phase accuracy using all theta sectors per event."""
    log = get_logger("evaluate")
    cache = cache if cache is not None else {}
    rows: List[Dict[str, Any]] = []

    for i, record in enumerate(records, start=1):
        data = _load_data(record, cfg, cache)
        polar, meta = extract_event_polar_band(
            data,
            origin_yx=record.bud_site_yx,
            frames=record.frames,
            t_birth=record.t_birth,
            cfg=cfg,
        )
        true_labels = phase_labels_for_frames(record.frames, record.t_birth, cfg)
        n_theta = polar.shape[-1]
        theta_bins = eval_theta_bin_indices(n_theta, cfg)
        sectors = [sector_slice_from_theta(polar, tb, cfg) for tb in theta_bins]
        batch_size = int(cfg.sector_get("eval_batch_size", 32))
        prob_list = predict_sector_phases_batch(
            model,
            sectors,
            device,
            batch_size=batch_size,
        )
        correct = 0
        total = 0
        for tb, probs in zip(theta_bins, prob_list):
            pred = probs.argmax(axis=-1)
            match = pred == true_labels
            correct += int(match.sum())
            total += int(len(true_labels))
            for fi, frame in enumerate(record.frames):
                rows.append(
                    {
                        "movie": record.movie,
                        "event_id": record.event_id,
                        "theta_bin": tb,
                        "frame": int(frame),
                        "tau": int(meta["taus"][fi]),
                        "true_phase": PHASE_NAMES[int(true_labels[fi])],
                        "pred_phase": PHASE_NAMES[int(pred[fi])],
                        "correct": int(pred[fi] == true_labels[fi]),
                    }
                )
        if i == 1 or i % max(1, len(records) // 5) == 0 or i == len(records):
            log.info(
                "Phase eval progress: event %d/%d movie=%s acc=%.3f",
                i,
                len(records),
                record.movie,
                correct / max(total, 1),
            )

    df = pd.DataFrame(rows)
    summary = {
        "n_frame_rows": int(len(df)),
        "n_events": int(len(records)),
        "frame_accuracy": float(df["correct"].mean()) if not df.empty else float("nan"),
    }
    return df, summary


def evaluate_mother_ranking(
    model: SectorPhaseNet,
    records: Sequence[EventRecord],
    cfg: SectorExperimentConfig,
    *,
    device: torch.device,
    cache: Optional[dict] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Rank mother candidates using neural angular evidence at candidate angles."""
    log = get_logger("evaluate")
    cache = cache if cache is not None else {}
    n_theta = int(cfg.sector_get("n_theta", 128))
    half_width = int(cfg.sector_get("candidate_angle_half_width_bins", 8))
    rows: List[Dict[str, Any]] = []
    labelled = [r for r in records if r.manual_mother_cell_id is not None]
    log.info("Mother ranking: %d labelled events", len(labelled))

    for i, record in enumerate(labelled, start=1):
        data = _load_data(record, cfg, cache)
        candidates = candidates_for_event(data, record, cfg)
        if not candidates:
            log.warning("Event %d: no candidates", record.event_id)
            continue

        polar, meta = extract_event_polar_band(
            data,
            origin_yx=record.bud_site_yx,
            frames=record.frames,
            t_birth=record.t_birth,
            cfg=cfg,
        )
        score_map = angular_evidence_map(model, polar, meta["taus"], cfg, device)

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
                    "angular_evidence_score": score,
                    "candidate_angle_rad": angle,
                    "manual_mother_cell_id": manual,
                    "event_has_manual": 1,
                    "is_manual_mother": int(int(cell_id) == int(manual)),
                }
            )
        if i == 1 or i % max(1, len(labelled) // 5) == 0 or i == len(labelled):
            log.info(
                "Mother ranking progress: %d/%d event_id=%d candidates=%d",
                i,
                len(labelled),
                record.event_id,
                len(candidates),
            )

    df = pd.DataFrame(rows)
    summary = summarize_mother_attribution(df) if not df.empty else {"n_events": 0}
    summary["method"] = "sector_phase_neural"
    return df, summary
