"""Optional exporters toward Fiji-like CSVs (documented window differences)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .schemas import MotherStatus, ObjectType
from .store import AnnotationStore, _as_bool


def export_early_manual_buds(store: AnnotationStore, path: str | Path) -> Path:
    """Write ``event_id,Event,Cell,x,y,t`` for active events (1-based ``t``)."""
    path = Path(path)
    rows = []
    for _, ev in store.active_events().iterrows():
        rows.append(
            {
                "event_id": int(ev["event_id"]),
                "Event": "Bud",
                "Cell": int(ev["event_id"]),
                "x": float(ev["bud_centroid_x"]),
                "y": float(ev["bud_centroid_y"]),
                "t": int(ev["t_birth"]),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def export_mother_centroid_annotations(store: AnnotationStore, path: str | Path) -> Path:
    """Fiji-like mother centroid table for events with mother_status=present."""
    path = Path(path)
    rows = []
    for _, ev in store.active_events().iterrows():
        if str(ev["mother_status"]) != MotherStatus.PRESENT.value:
            continue
        eid = int(ev["event_id"])
        t = int(ev["t_birth"])
        roi_row = store.get_roi(eid, ObjectType.MOTHER, t)
        if roi_row is None or not _as_bool(roi_row["present"]):
            continue
        rows.append(
            {
                "event_id": eid,
                "Event": "Bud",
                "Cell": eid,
                "x": float(ev["bud_centroid_x"]),
                "y": float(ev["bud_centroid_y"]),
                "t": t,
                "anchor_index": eid,
                "mother_x": float(roi_row["cx"]),
                "mother_y": float(roi_row["cy"]),
                "mother_frame": t,
                "mother_roi_x": float(roi_row["x"]),
                "mother_roi_y": float(roi_row["y"]),
                "mother_roi_w": float(roi_row["w"]),
                "mother_roi_h": float(roi_row["h"]),
                "mother_radius_px": 0.5 * max(float(roi_row["w"]), float(roi_row["h"])),
                "mother_status": "mother_anchored",
                "confidence": ev["confidence"],
                "suspicious": bool(ev["suspicious"]),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
