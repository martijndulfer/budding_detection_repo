"""Per-cell track metrics for thesis reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from mother_assignment.validation.track_metrics import compute_step8_track_metrics


def write_cell_track_metrics(
    *,
    candidate_pred: pd.DataFrame,
    cell_regions_csv: Optional[Path],
    out_dir: Path,
    crop_detail: str,
    track_version: str,
    model: str,
    feature_set: str,
    candidate_filter: str,
    representative_cells: Optional[pd.DataFrame] = None,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "crop_detail": crop_detail,
        "track_version": track_version,
        "model": model,
        "feature_set": feature_set,
        "candidate_filter": candidate_filter,
    }
    if cell_regions_csv is None or not Path(cell_regions_csv).is_file():
        pd.DataFrame([{**meta, "warning": "cell_regions_csv_missing"}]).to_csv(
            out_dir / "cell_track_metrics.csv",
            index=False,
        )
        return
    result = compute_step8_track_metrics(candidate_pred, cell_regions_csv=cell_regions_csv)
    if result is None or result.per_track.empty:
        pd.DataFrame([{**meta, "warning": "no_track_metrics"}]).to_csv(
            out_dir / "cell_track_metrics.csv",
            index=False,
        )
        return
    tracks = result.per_track.copy()
    tracks = tracks.assign(**meta)
    if representative_cells is not None and not representative_cells.empty:
        rep_keys = set(
            zip(
                representative_cells["movie"].astype(str),
                representative_cells["mother_cell_id"].astype(int),
            )
        )
        tracks["representative_15"] = tracks.apply(
            lambda r: (str(r.get("movie", "")), int(r.get("cell_id", r.get("candidate_cell_id", -1))))
            in rep_keys,
            axis=1,
        )
    tracks.to_csv(out_dir / "cell_track_metrics.csv", index=False)
