"""Loading masks, row indices, per-frame cell caches, bud object cache."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .geometry import compute_centroid, mask_to_boundary


def normalize_detection_key(x):
    """Return NPZ-style detection key (``d<id>``) for a detection identifier."""
    s = str(x)
    return s if s.startswith("d") else f"d{s}"


def load_masks_by_detection(npz_path):
    """Load detection masks from an NPZ into a ``mask_key -> ndarray`` mapping."""
    data = np.load(npz_path, allow_pickle=True)
    print(f"{npz_path} keys: {data.files[:10]} ... total={len(data.files)}")
    return {k: data[k] for k in data.files}


def crop_to_bool_mask(arr, label=None):
    """Convert a crop array into a boolean mask, optionally selecting one label id."""
    vals = np.unique(arr)

    if set(vals.tolist()).issubset({0, 1}):
        return arr.astype(bool)

    if label is None:
        return arr > 0

    return arr == label


def safe_int(x):
    """Convert non-null numeric-like values to ``int``; return ``None`` for nulls."""
    return int(x) if pd.notna(x) else None


def t_birth_frame_from_bud_lookup(bud_lookup, event_id):
    """
    Earliest frame index for ``event_id`` in ``bud_lookup`` keys ``(frame, event_id)``.
    Returns None if the event is missing (avoids empty ``min()``).
    """
    eid = int(event_id)
    frames = [k[0] for k in bud_lookup if k[1] == eid]
    if not frames:
        return None
    t0 = min(frames)
    row = bud_lookup.get((t0, eid))
    if row is None:
        return None
    return int(row["frame"])


def build_row_dicts(df, id_col):
    """Convert regions rows into compact dict records used by lineage indexing."""
    records = []
    for row in df.itertuples(index=False):
        rec = {
            "frame": int(row.frame),
            "id": int(getattr(row, id_col)),
            "label": int(row.label),
            "mask_key": row.mask_key,
            "bbox": (int(row.y0), int(row.y1), int(row.x0), int(row.x1)),
        }
        records.append(rec)
    return records


def build_indices(bud_df, cell_df):
    """Build lookup tables keyed by frame/event/cell for fast candidate retrieval."""
    bud_rows = build_row_dicts(bud_df, "event_id")
    cell_rows = build_row_dicts(cell_df, "cell_id")

    bud_lookup = {}
    cell_lookup = {}
    buds_by_event = {}
    cells_by_frame = {}
    cell_frames_by_id = {}
    cell_first_frame = {}

    for r in bud_rows:
        bud_lookup[(r["frame"], r["id"])] = r
        buds_by_event.setdefault(r["id"], []).append(r)

    for r in cell_rows:
        cell_lookup[(r["frame"], r["id"])] = r
        cells_by_frame.setdefault(r["frame"], []).append(r)
        cell_frames_by_id.setdefault(r["id"], set()).add(r["frame"])

        if r["id"] not in cell_first_frame:
            cell_first_frame[r["id"]] = r["frame"]
        else:
            cell_first_frame[r["id"]] = min(cell_first_frame[r["id"]], r["frame"])

    for event_id in buds_by_event:
        buds_by_event[event_id] = sorted(buds_by_event[event_id], key=lambda x: x["frame"])

    return {
        "bud_lookup": bud_lookup,
        "cell_lookup": cell_lookup,
        "buds_by_event": buds_by_event,
        "cells_by_frame": cells_by_frame,
        "cell_frames_by_id": cell_frames_by_id,
        "cell_first_frame": cell_first_frame,
    }


def build_detection_object(row, raw_masks):
    """Build geometry payload (mask, bbox, area, centroid, boundary) for one region row."""
    key = row["mask_key"]
    if key not in raw_masks:
        return None

    mask = crop_to_bool_mask(raw_masks[key], row["label"])
    if mask.sum() == 0:
        return None

    bbox = row["bbox"]
    area = int(mask.sum())
    centroid = compute_centroid(mask, bbox)
    boundary = mask_to_boundary(mask)

    return {
        "mask": mask,
        "bbox": bbox,
        "area": area,
        "centroid": centroid,
        "boundary": boundary,
    }


def get_bud_object(row, bud_masks_raw):
    """Return bud row enriched with geometry payload, or ``None`` if mask is unavailable."""
    obj = build_detection_object(row, bud_masks_raw)
    if obj is None:
        return None
    return {
        **row,
        **obj,
    }


def bud_growth_unit_vector(
    bud_lookup,
    bud_masks_raw,
    event_id: int,
    t_birth: int,
    mother_birth_frames: int,
    *,
    min_displacement: float = 1.0,
) -> tuple[float, float] | None:
    """
    Return normalized ``(dy, dx)`` displacement from bud birth to early mean centroid.

    Compute displacement over the first ``mother_birth_frames`` frames (image row, col).
    Use this vector for
    timeline overlays and the optional local bud-outgrowth mother prior.
    """
    eid = int(event_id)
    t0 = int(t_birth)
    n = max(1, int(mother_birth_frames))
    centroids: list[tuple[float, float]] = []
    for dt in range(n):
        row = bud_lookup.get((t0 + dt, eid))
        if row is None:
            continue
        obj = get_bud_object(row, bud_masks_raw)
        if obj is None:
            continue
        cy, cx = obj["centroid"]
        centroids.append((float(cy), float(cx)))
    if len(centroids) < 2:
        return None
    c0 = np.array(centroids[0], dtype=float)
    c1 = np.mean(np.array(centroids, dtype=float), axis=0)
    v = c1 - c0
    nrm = float(np.hypot(v[0], v[1]))
    if nrm < float(min_displacement):
        return None
    return (float(v[0] / nrm), float(v[1] / nrm))


class BudObjectCache:
    """Memoize ``get_bud_object`` by (frame, event id) for hot paths in feature loops."""

    __slots__ = ("_raw", "_cache")

    def __init__(self, bud_masks_raw: dict):
        """Create a cache over raw bud masks keyed by ``(frame, event_id)``."""
        self._raw = bud_masks_raw
        self._cache: dict[tuple[int, int], dict | None] = {}

    def from_row(self, row) -> dict | None:
        """Fetch cached bud object for a row, computing it once if needed."""
        key = (int(row["frame"]), int(row["id"]))
        if key not in self._cache:
            self._cache[key] = get_bud_object(row, self._raw)
        return self._cache[key]

    def lookup(self, bud_lookup, frame: int, event_id: int) -> dict | None:
        """Return cached bud object for ``(frame, event_id)`` from a bud lookup table."""
        row = bud_lookup.get((int(frame), int(event_id)))
        if row is None:
            return None
        return self.from_row(row)

    def has_mask_key(self, mask_key) -> bool:
        """Check whether the raw mask dictionary contains ``mask_key``."""
        return mask_key in self._raw

    @property
    def raw_masks(self) -> dict:
        """Underlying detection-id → mask array map (for helpers like ``bud_growth_unit_vector``)."""
        return self._raw


def precompute_frame_cache(cell_rows_by_frame, cell_masks_raw):
    """Precompute per-frame cell objects and optional centroid KD-tree for neighbor queries."""
    frame_cache = {}

    for frame, rows in cell_rows_by_frame.items():
        obj_by_cell = {}
        centroids = []
        cell_ids = []

        for row in rows:
            obj = build_detection_object(row, cell_masks_raw)
            if obj is None:
                continue

            cell_id = row["id"]
            obj_by_cell[cell_id] = {
                **row,
                **obj,
            }
            centroids.append(obj["centroid"])
            cell_ids.append(cell_id)

        if len(centroids) > 0:
            centroids_array = np.asarray(centroids, dtype=float)
            kdtree = cKDTree(centroids_array)
        else:
            centroids_array = np.zeros((0, 2), dtype=float)
            kdtree = None

        frame_cache[frame] = {
            "cell_ids": cell_ids,
            "objects": obj_by_cell,
            "centroids": centroids_array,
            "kdtree": kdtree,
        }

    return frame_cache


def query_nearby_cells(frame_entry, bud_centroid, k_nearest=8, max_centroid_dist=None):
    """Return nearest ``(cell_id, distance)`` pairs for a bud centroid in one frame."""
    if frame_entry["kdtree"] is None or len(frame_entry["cell_ids"]) == 0:
        return []

    n = len(frame_entry["cell_ids"])
    k = min(k_nearest, n)

    dists, idxs = frame_entry["kdtree"].query(np.asarray(bud_centroid, dtype=float), k=k)

    if k == 1:
        dists = np.array([dists], dtype=float)
        idxs = np.array([idxs], dtype=int)

    out = []
    for d, idx in zip(dists, idxs):
        if max_centroid_dist is not None and float(d) > max_centroid_dist:
            continue
        out.append((frame_entry["cell_ids"][int(idx)], float(d)))

    return out
