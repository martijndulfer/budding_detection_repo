"""PyTorch dataset over sector samples."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from .data import EventRecord

from .config import SectorExperimentConfig
from .events import SectorSample, build_sector_dataset


class SectorDataset(Dataset):
    """Dataset of angular sector tensors with phase labels."""

    def __init__(
        self,
        samples: Sequence[SectorSample],
    ) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, SectorSample]:
        sample = self.samples[idx]
        x = torch.from_numpy(sample.sector)
        y = torch.from_numpy(sample.phase_labels.astype("int64"))
        return x, y, sample


def collate_sectors(
    batch: Sequence[Tuple[torch.Tensor, torch.Tensor, SectorSample]],
) -> Tuple[torch.Tensor, torch.Tensor, List[SectorSample]]:
    """Pad temporal dimension to max T in batch."""
    max_t = max(item[0].shape[0] for item in batch)
    c, r, w = batch[0][0].shape[1:]
    xs = []
    ys = []
    samples: List[SectorSample] = []
    for x, y, sample in batch:
        t = x.shape[0]
        if t < max_t:
            pad_x = torch.zeros((max_t - t, c, r, w), dtype=x.dtype)
            pad_y = torch.full((max_t - t,), -100, dtype=y.dtype)
            x = torch.cat([x, pad_x], dim=0)
            y = torch.cat([y, pad_y], dim=0)
        xs.append(x)
        ys.append(y)
        samples.append(sample)
    return torch.stack(xs, dim=0), torch.stack(ys, dim=0), samples


def build_train_val_sector_datasets(
    train_records: Sequence[EventRecord],
    val_records: Sequence[EventRecord],
    cfg: SectorExperimentConfig,
    *,
    cache: Optional[dict] = None,
    seed: int = 0,
) -> Tuple[SectorDataset, Optional[SectorDataset]]:
    cache = cache if cache is not None else {}
    train_samples = build_sector_dataset(train_records, cfg, cache=cache, shuffle=True, seed=seed)
    val_samples = (
        build_sector_dataset(val_records, cfg, cache=cache, shuffle=False, seed=seed)
        if val_records
        else []
    )
    return SectorDataset(train_samples), SectorDataset(val_samples) if val_samples else None
