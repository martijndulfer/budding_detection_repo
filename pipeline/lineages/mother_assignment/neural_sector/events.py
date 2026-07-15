"""Sector sample construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import SectorExperimentConfig
from .data import EventRecord, load_pipeline_movie
from .logging_utils import get_logger
from .polar_band import extract_event_polar_band, sector_slice_from_theta
from .phases import phase_labels_for_frames


@dataclass(frozen=True)
class SectorSample:
    """One angular sector training/eval sample."""

    movie: str
    event_id: int
    theta_center_bin: int
    sector: np.ndarray
    phase_labels: np.ndarray
    frames: Tuple[int, ...]
    taus: Tuple[int, ...]
    manual_mother_cell_id: Optional[int] = None


def iter_sector_samples_for_event(
    data,
    record: EventRecord,
    cfg: SectorExperimentConfig,
    *,
    theta_bins: Optional[Sequence[int]] = None,
    shuffle: bool = False,
    seed: int = 0,
) -> List[SectorSample]:
    """Build sector samples for one event."""
    polar, meta = extract_event_polar_band(
        data,
        origin_yx=record.bud_site_yx,
        frames=record.frames,
        t_birth=record.t_birth,
        cfg=cfg,
    )
    n_theta = polar.shape[-1]
    if theta_bins is None:
        n_sectors = int(cfg.sector_get("sectors_per_event_train", 16))
        rng = np.random.RandomState(seed ^ int(record.event_id))
        theta_bins = rng.choice(n_theta, size=min(n_sectors, n_theta), replace=False)
    labels = phase_labels_for_frames(record.frames, record.t_birth, cfg)

    samples: List[SectorSample] = []
    for tb in theta_bins:
        sector = sector_slice_from_theta(polar, int(tb), cfg)
        samples.append(
            SectorSample(
                movie=record.movie,
                event_id=int(record.event_id),
                theta_center_bin=int(tb),
                sector=sector,
                phase_labels=labels,
                frames=tuple(meta["frames"]),
                taus=tuple(meta["taus"]),
                manual_mother_cell_id=record.manual_mother_cell_id,
            )
        )
    if shuffle:
        rng = np.random.RandomState(seed)
        rng.shuffle(samples)
    return samples


def build_sector_dataset(
    records: Sequence[EventRecord],
    cfg: SectorExperimentConfig,
    *,
    cache: Optional[Dict[str, Any]] = None,
    shuffle: bool = True,
    seed: int = 0,
) -> List[SectorSample]:
    """Build sector samples for many events."""
    log = get_logger("data")
    cache = cache if cache is not None else {}
    all_samples: List[SectorSample] = []

    for record in records:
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
        data = cache[record.movie]
        samples = iter_sector_samples_for_event(
            data,
            record,
            cfg,
            shuffle=False,
            seed=seed ^ int(record.event_id),
        )
        all_samples.extend(samples)

    log.info(
        "Built %d sector samples from %d events (%.1f sectors/event)",
        len(all_samples),
        len(records),
        len(all_samples) / max(len(records), 1),
    )
    if shuffle:
        rng = np.random.RandomState(seed)
        rng.shuffle(all_samples)
    return all_samples
