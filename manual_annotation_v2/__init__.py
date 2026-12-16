"""Manual-only budding annotation workflow (Napari).

Four stages: events → mothers → ROI propagation → suspicious flags.
Does not use TAP, automatic detections, mother ranking, or lineage models.

The older ``manual_annotation`` package and ``scripts/imagej`` macros are left intact.
"""

from __future__ import annotations

__version__ = "0.2.0"

__all__ = ["__version__"]
