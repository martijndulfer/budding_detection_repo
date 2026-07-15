"""Evaluate manually annotated track identity against a regions table."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .relink_cell_tracks import map_baseline_cell_ids


def load_identity_validation(path: Path) -> pd.DataFrame:
    """Load identity validation CSV; empty frame if missing."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def evaluate_identity_validation(
    validation: pd.DataFrame,
    regions: pd.DataFrame,
    *,
    baseline_regions: pd.DataFrame | None = None,
    id_col: str = "cell_id",
) -> dict[str, float]:
    """Compute identity precision / merge / split rates from manual labels.

    Expected columns:
    ``movie``, ``biological_cell_label``, ``reference_cell_id``, ``identity_correct``
    (1 = track matches one biological cell, 0 = merge or split error).

    Optional: ``is_merge_error``, ``is_split_error`` for explicit error typing.
    """
    if validation.empty:
        return {}

    work = validation.copy()
    if "identity_correct" not in work.columns:
        return {"n_annotated": float(len(work))}

    labeled = work.loc[work["identity_correct"].notna()].copy()
    if labeled.empty:
        return {"n_annotated": 0.0}

    n = len(labeled)
    correct = int((labeled["identity_correct"].astype(float) >= 0.5).sum())
    out: dict[str, float] = {
        "n_annotated": float(n),
        "identity_precision": float(correct / max(1, n)),
    }
    if "is_merge_error" in labeled.columns:
        out["merge_rate"] = float(labeled["is_merge_error"].fillna(0).astype(float).mean())
    if "is_split_error" in labeled.columns:
        out["split_rate"] = float(labeled["is_split_error"].fillna(0).astype(float).mean())

    if baseline_regions is not None and "reference_cell_id" in labeled.columns:
        id_map = map_baseline_cell_ids(baseline_regions, regions)
        n_split = 0
        n_merge = 0
        for _, row in labeled.iterrows():
            ref = int(row["reference_cell_id"])
            mapped = id_map.get(ref, {ref})
            if len(mapped) > 1:
                n_merge += 1
            elif len(mapped) == 1:
                # split if reference track detections span multiple new ids — already merge check
                pass
            else:
                n_split += 1
        out["auto_detected_merge_tracks"] = float(n_merge)
        out["auto_detected_orphan_tracks"] = float(n_split)

    return out
