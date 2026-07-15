"""Compact spatio-temporal CNN for sector phase classification."""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class SectorConvBlock(nn.Module):
    """Conv-BN-ReLU block for sector tensors."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SectorPhaseNet(nn.Module):
    """Predict per-frame phase logits from ``B x T x C x R x W`` sector input."""

    def __init__(
        self,
        in_channels: int,
        n_radial: int,
        sector_width: int,
        hidden_channels: int = 32,
        n_phase_classes: int = 3,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            SectorConvBlock(in_channels, hidden_channels, stride=1),
            SectorConvBlock(hidden_channels, hidden_channels, stride=2),
            SectorConvBlock(hidden_channels, hidden_channels * 2, stride=2),
        )
        enc_r = max(1, n_radial // 4)
        enc_w = max(1, sector_width // 4)
        flat_dim = hidden_channels * 2 * enc_r * enc_w
        self.frame_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, hidden_channels),
            nn.ReLU(inplace=True),
        )
        self.temporal = nn.GRU(
            input_size=hidden_channels,
            hidden_size=hidden_channels,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.classifier = nn.Linear(hidden_channels, n_phase_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``B x T x n_phase_classes`` logits."""
        if x.ndim != 5:
            raise ValueError(f"Expected BxTxCxRxW input, got shape {tuple(x.shape)}")
        b, t, c, r, w = x.shape
        feats = self.encoder(x.view(b * t, c, r, w))
        frame_feats = self.frame_head(feats).view(b, t, -1)
        temporal_out, _ = self.temporal(frame_feats)
        return self.classifier(temporal_out)


def count_input_channels(channel_names: Iterable[str]) -> int:
    return len(list(channel_names))


def phase_logits_to_probs(logits: torch.Tensor) -> torch.Tensor:
    """Softmax over phase classes for ``B x T x 3`` logits."""
    return F.softmax(logits, dim=-1)


def angular_birth_evidence(probs: torch.Tensor, taus: Sequence[int]) -> float:
    """Scalar evidence score from per-frame phase probabilities.

    Higher when post-phase dominates after birth and pre dominates before.
    """
    taus_arr = [int(t) for t in taus]
    pre_idx = [i for i, tau in enumerate(taus_arr) if tau < 0]
    post_idx = [i for i, tau in enumerate(taus_arr) if tau > 0]
    birth_idx = [i for i, tau in enumerate(taus_arr) if tau == 0]

    pre_score = float(probs[pre_idx, 0].mean()) if pre_idx else 0.0
    post_score = float(probs[post_idx, 2].mean()) if post_idx else 0.0
    birth_score = float(probs[birth_idx, 1].mean()) if birth_idx else 0.0
    return post_score + birth_score - pre_score
