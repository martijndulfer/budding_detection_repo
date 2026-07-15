"""Config helpers for cell segmentation sweep experiments."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

from pipeline.experiments.bud_detection_sweep.config import deep_update, load_base_config


def build_trial_config_dict(
    base_config: Mapping[str, Any],
    *,
    feature_preprocess: Mapping[str, Any] | None = None,
    cellpose: Mapping[str, Any] | None = None,
    cell_tracking: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge trial overrides into nested pipeline config sections."""
    patch: dict[str, Any] = {}
    if feature_preprocess:
        patch["feature_preprocess"] = dict(feature_preprocess)
    if cellpose:
        patch["cellpose"] = dict(cellpose)
    if cell_tracking:
        patch["cell_tracking"] = dict(cell_tracking)
    return deep_update(base_config, patch)


def write_trial_config(
    base_config: Mapping[str, Any],
    trial_params: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Write resolved trial config JSON for reproducibility."""
    fp_patch = dict(trial_params.get("feature_preprocess", {}))
    cellpose_patch = dict(trial_params.get("cellpose", {}))
    tracking_patch = dict(trial_params.get("cell_tracking", {}))
    for key, value in trial_params.items():
        if key.startswith("feature_preprocess."):
            fp_patch[key.split(".", 1)[1]] = value
        elif key.startswith("cellpose."):
            cellpose_patch[key.split(".", 1)[1]] = value
        elif key.startswith("cell_tracking."):
            tracking_patch[key.split(".", 1)[1]] = value

    resolved = build_trial_config_dict(
        base_config,
        feature_preprocess=fp_patch or None,
        cellpose=cellpose_patch or None,
        cell_tracking=tracking_patch or None,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(resolved, handle, indent=2)
    return out_path


def load_frozen_preprocess(path: str | Path) -> dict[str, Any]:
    """Load ``feature_preprocess`` section from rescue/bud-preprocess winner JSON."""
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    fp = payload.get("feature_preprocess", payload)
    if not isinstance(fp, dict):
        raise ValueError(f"Expected feature_preprocess dict in {path}")
    return dict(fp)
