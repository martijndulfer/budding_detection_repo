"""Training utilities for sector-phase models."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import EventRecord

from .config import SectorExperimentConfig
from .dataset import SectorDataset, build_train_val_sector_datasets, collate_sectors
from .events import build_sector_dataset
from .logging_utils import get_logger
from .model import SectorPhaseNet, count_input_channels


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@dataclass
class TrainHistory:
    train_loss: List[float]
    val_loss: List[float]
    train_acc: List[float]
    val_acc: List[float]
    best_epoch: int
    best_val_loss: float
    checkpoint_mode: str = "val_loss"


def _resolve_checkpoint_mode(cfg: SectorExperimentConfig, has_validation: bool) -> str:
    mode = str(cfg.sector_get("checkpoint_mode", "auto")).lower()
    if mode == "auto":
        return "val_loss" if has_validation else "train_loss"
    if mode not in {"val_loss", "train_loss", "last_epoch"}:
        raise ValueError(f"Unknown checkpoint_mode: {mode!r}")
    if mode == "val_loss" and not has_validation:
        return "train_loss"
    return mode


def _should_update_checkpoint(
    *,
    mode: str,
    train_loss: float,
    val_loss: float,
    best_metric: float,
) -> bool:
    if mode == "last_epoch":
        return True
    if mode == "train_loss":
        return train_loss < best_metric
    return val_loss < best_metric


def _phase_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    mask = labels >= 0
    if not bool(mask.any()):
        return float("nan")
    pred = logits.argmax(dim=-1)
    return float((pred[mask] == labels[mask]).float().mean().cpu())


def train_model(
    model: SectorPhaseNet,
    train_records: Sequence[EventRecord],
    val_records: Sequence[EventRecord],
    cfg: SectorExperimentConfig,
    *,
    device: torch.device,
    cache: Optional[dict] = None,
) -> TrainHistory:
    log = get_logger("train")
    train_ds, val_ds = build_train_val_sector_datasets(
        train_records,
        val_records,
        cfg,
        cache=cache,
        seed=int(cfg.seed),
    )
    min_sectors = int(cfg.sector_get("min_train_sectors", 64))
    if len(train_ds) < min_sectors:
        log.warning(
            "Only %d train sector samples (min_train_sectors=%d); training anyway",
            len(train_ds),
            min_sectors,
        )

    batch_size = int(cfg.sector_get("batch_size", 32))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(cfg.sector_get("num_workers", 0)),
        collate_fn=collate_sectors,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=int(cfg.sector_get("num_workers", 0)),
            collate_fn=collate_sectors,
        )
        if val_ds is not None
        else None
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg.sector_get("lr", 1e-3)),
        weight_decay=float(cfg.sector_get("weight_decay", 1e-5)),
    )
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    epochs = int(cfg.sector_get("epochs", 15))
    patience = int(cfg.sector_get("early_stop_patience", 5))

    history = TrainHistory(
        train_loss=[],
        val_loss=[],
        train_acc=[],
        val_acc=[],
        best_epoch=0,
        best_val_loss=float("inf"),
        checkpoint_mode=_resolve_checkpoint_mode(cfg, val_loader is not None),
    )
    best_state: Optional[Dict[str, torch.Tensor]] = None
    stale = 0
    checkpoint_mode = history.checkpoint_mode

    model.to(device)
    log.info(
        "Training started: epochs=%d train_sectors=%d val_sectors=%d device=%s checkpoint_mode=%s",
        epochs,
        len(train_ds),
        len(val_ds) if val_ds is not None else 0,
        device,
        checkpoint_mode,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: List[float] = []
        train_accs: List[float] = []
        for xb, yb, _ in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            b, t, k = logits.shape
            loss = criterion(logits.view(b * t, k), yb.view(b * t))
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
            train_accs.append(_phase_accuracy(logits, yb))

        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        train_acc = float(np.nanmean(train_accs)) if train_accs else float("nan")
        history.train_loss.append(train_loss)
        history.train_acc.append(train_acc)

        if val_loader is None:
            history.val_loss.append(float("nan"))
            history.val_acc.append(float("nan"))
            metric = train_loss
            improved = _should_update_checkpoint(
                mode=checkpoint_mode,
                train_loss=train_loss,
                val_loss=float("nan"),
                best_metric=history.best_val_loss,
            )
            if improved:
                history.best_val_loss = metric
                history.best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
                log.info(
                    "Epoch %d/%d train_loss=%.4f train_acc=%.3f (new best, mode=%s)",
                    epoch,
                    epochs,
                    train_loss,
                    train_acc,
                    checkpoint_mode,
                )
            else:
                stale += 1
                log.info(
                    "Epoch %d/%d train_loss=%.4f train_acc=%.3f (patience %d/%d, mode=%s)",
                    epoch,
                    epochs,
                    train_loss,
                    train_acc,
                    stale,
                    patience,
                    checkpoint_mode,
                )
                if stale >= patience:
                    log.info("Early stopping at epoch %d", epoch)
                    break
            continue

        model.eval()
        val_losses: List[float] = []
        val_accs: List[float] = []
        with torch.no_grad():
            for xb, yb, _ in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                b, t, k = logits.shape
                val_losses.append(float(criterion(logits.view(b * t, k), yb.view(b * t)).cpu()))
                val_accs.append(_phase_accuracy(logits, yb))
        val_loss = float(np.mean(val_losses)) if val_losses else float("nan")
        val_acc = float(np.nanmean(val_accs)) if val_accs else float("nan")
        history.val_loss.append(val_loss)
        history.val_acc.append(val_acc)

        if val_loss < history.best_val_loss:
            history.best_val_loss = val_loss
            history.best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
            log.info(
                "Epoch %d/%d train_loss=%.4f val_loss=%.4f train_acc=%.3f val_acc=%.3f (new best)",
                epoch,
                epochs,
                train_loss,
                val_loss,
                train_acc,
                val_acc,
            )
        else:
            stale += 1
            log.info(
                "Epoch %d/%d train_loss=%.4f val_loss=%.4f train_acc=%.3f val_acc=%.3f (patience %d/%d)",
                epoch,
                epochs,
                train_loss,
                val_loss,
                train_acc,
                val_acc,
                stale,
                patience,
            )
            if stale >= patience:
                log.info("Early stopping at epoch %d", epoch)
                break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.best_epoch = len(history.train_loss)
        history.best_val_loss = history.train_loss[-1] if history.train_loss else float("inf")
    model.load_state_dict(best_state)
    log.info(
        "Training finished: best_epoch=%d best_%s=%.6f",
        history.best_epoch,
        "val_loss" if checkpoint_mode == "val_loss" else "train_loss",
        history.best_val_loss,
    )
    return history


def build_model(cfg: SectorExperimentConfig) -> SectorPhaseNet:
    channels = count_input_channels(cfg.sector_get("input_channels", ["raw", "prebirth_sub", "temporal_diff"]))
    return SectorPhaseNet(
        in_channels=channels,
        n_radial=int(cfg.sector_get("n_radial", 16)),
        sector_width=int(cfg.sector_get("sector_width_bins", 16)),
        hidden_channels=int(cfg.sector_get("hidden_channels", 32)),
    )


def split_train_val(
    records: Sequence[EventRecord],
    val_fraction: float,
    seed: int,
) -> Tuple[List[EventRecord], List[EventRecord]]:
    items = list(records)
    rng = random.Random(seed)
    rng.shuffle(items)
    if not items:
        return [], []
    if len(items) < 4 or val_fraction <= 0:
        return items, []
    n_val = max(1, int(round(len(items) * val_fraction)))
    return items[n_val:], items[:n_val]


def save_checkpoint(
    path: Path,
    *,
    model: SectorPhaseNet,
    cfg: SectorExperimentConfig,
    history: TrainHistory,
    test_movie: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "sector": cfg.sector,
        "image_channel_index": cfg.image_channel_index,
        "candidate_generation": cfg.candidate_generation,
        "interpretable_features": cfg.interpretable_features,
        "history": {
            "train_loss": history.train_loss,
            "val_loss": history.val_loss,
            "train_acc": history.train_acc,
            "val_acc": history.val_acc,
            "best_epoch": history.best_epoch,
            "best_val_loss": history.best_val_loss,
            "checkpoint_mode": history.checkpoint_mode,
        },
        "test_movie": test_movie,
    }
    torch.save(payload, path)


def load_checkpoint(path: Path, device: torch.device) -> Tuple[SectorPhaseNet, Dict]:
    payload = torch.load(path, map_location=device)
    sector = payload.get("sector", {})
    model = SectorPhaseNet(
        in_channels=count_input_channels(sector.get("input_channels", ["raw", "prebirth_sub", "temporal_diff"])),
        n_radial=int(sector.get("n_radial", 16)),
        sector_width=int(sector.get("sector_width_bins", 16)),
        hidden_channels=int(sector.get("hidden_channels", 32)),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload
