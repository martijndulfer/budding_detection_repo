"""ROI geometry helpers mirroring Fiji macro conventions."""

from __future__ import annotations

from dataclasses import dataclass

from .schemas import DEFAULT_MOTHER_RADIUS_PX


@dataclass(frozen=True)
class MotherRoi:
    """Axis-aligned mother ROI expressed like ImageJ selection bounds."""

    x: float
    y: float
    w: float
    h: float

    @property
    def centroid_x(self) -> float:
        return self.x + self.w / 2.0

    @property
    def centroid_y(self) -> float:
        return self.y + self.h / 2.0

    @property
    def radius_px(self) -> float:
        return max(DEFAULT_MOTHER_RADIUS_PX, 0.5 * max(self.w, self.h))


def mother_roi_from_point(
    x: float,
    y: float,
    *,
    radius_px: float = DEFAULT_MOTHER_RADIUS_PX,
) -> MotherRoi:
    """Build a square ROI centred on ``(x, y)`` (ImageJ-style bounds)."""
    r = float(radius_px)
    if r <= 0:
        r = DEFAULT_MOTHER_RADIUS_PX
    return MotherRoi(x=float(x) - r, y=float(y) - r, w=2.0 * r, h=2.0 * r)


def mother_roi_from_bounds(x: float, y: float, w: float, h: float) -> MotherRoi:
    """Normalise ImageJ-like bounds; empty width/height become 1 px."""
    ww = float(w) if float(w) > 0 else 1.0
    hh = float(h) if float(h) > 0 else 1.0
    return MotherRoi(x=float(x), y=float(y), w=ww, h=hh)
