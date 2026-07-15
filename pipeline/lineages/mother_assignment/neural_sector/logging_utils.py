"""Logging helpers for sector-phase experiments."""

from __future__ import annotations

import logging
import sys
from typing import Optional


class _FlushStreamHandler(logging.StreamHandler):
    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    root = logging.getLogger("mother_assignment.neural_sector")
    root.setLevel(level)
    if not root.handlers:
        handler = _FlushStreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s [%(levelname)s] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        root.addHandler(handler)
    root.propagate = False
    return root


def get_logger(name: Optional[str] = None) -> logging.Logger:
    if not logging.getLogger("mother_assignment.neural_sector").handlers:
        configure_logging()
    if name:
        return logging.getLogger(f"mother_assignment.neural_sector.{name}")
    return logging.getLogger("mother_assignment.neural_sector")
