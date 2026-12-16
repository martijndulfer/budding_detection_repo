"""Ellipse ROI helpers (ImageJ-compatible selection bounds)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EllipseRoi:
    """Axis-aligned ellipse stored as ImageJ-style bounds ``(x, y, w, h)``."""

    x: float
    y: float
    w: float
    h: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "w", float(self.w) if float(self.w) > 0 else 1.0)
        object.__setattr__(self, "h", float(self.h) if float(self.h) > 0 else 1.0)

    @property
    def cx(self) -> float:
        return float(self.x) + float(self.w) / 2.0

    @property
    def cy(self) -> float:
        return float(self.y) + float(self.h) / 2.0

    def as_dict(self) -> dict[str, float]:
        return {
            "x": float(self.x),
            "y": float(self.y),
            "w": float(self.w),
            "h": float(self.h),
            "cx": self.cx,
            "cy": self.cy,
        }

    def copy(self) -> EllipseRoi:
        return EllipseRoi(self.x, self.y, self.w, self.h)

    @classmethod
    def from_center(
        cls, cx: float, cy: float, *, radius_x: float = 8.0, radius_y: float | None = None
    ) -> EllipseRoi:
        ry = float(radius_y) if radius_y is not None else float(radius_x)
        return cls(float(cx) - float(radius_x), float(cy) - ry, 2.0 * float(radius_x), 2.0 * ry)

    @classmethod
    def from_napari_ellipse(cls, coords: np.ndarray) -> EllipseRoi:
        """Build from a napari ellipse shape array of corner vertices ``(N, 2)`` in ``(y, x)``."""
        arr = np.asarray(coords, dtype=float)
        ys, xs = arr[:, 0], arr[:, 1]
        y0, y1 = float(ys.min()), float(ys.max())
        x0, x1 = float(xs.min()), float(xs.max())
        return cls(x=x0, y=y0, w=max(1.0, x1 - x0), h=max(1.0, y1 - y0))

    def to_napari_ellipse(self) -> np.ndarray:
        """Return napari ellipse vertices in ``(y, x)`` order."""
        x0, y0, x1, y1 = self.x, self.y, self.x + self.w, self.y + self.h
        # napari Ellipses layer accepts 4 corner-like points for an axis-aligned ellipse bbox.
        return np.array(
            [
                [y0, x0],
                [y0, x1],
                [y1, x1],
                [y1, x0],
            ],
            dtype=float,
        )
