"""Config helpers for bud detection sweep experiments."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

import yaml

from pipeline.config import PipelineConfig, load_pipeline_config, load_yaml_config


def load_base_config(path: str | Path) -> dict[str, Any]:
    """Load YAML/JSON base config without mutating the source file."""
    path = Path(path)
    if path.suffix.lower() in {".yaml", ".yml"}:
        return load_yaml_config(path)
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    raise ValueError(f"Unsupported config format: {path}")


def deep_update(base: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``patch`` into a copy of ``base``."""
    merged = copy.deepcopy(dict(base))
    for key, value in patch.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def build_trial_config_dict(
    base_config: Mapping[str, Any],
    *,
    feature_preprocess: Mapping[str, Any] | None = None,
    annotation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge trial overrides into nested pipeline config sections."""
    patch: dict[str, Any] = {}
    if feature_preprocess:
        patch["feature_preprocess"] = dict(feature_preprocess)
    if annotation:
        patch["annotation"] = dict(annotation)
    return deep_update(base_config, patch)


def write_trial_config(
    base_config: Mapping[str, Any],
    trial_params: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Write resolved trial config JSON for reproducibility."""
    fp_patch = dict(trial_params.get("feature_preprocess", {}))
    ann_patch = dict(trial_params.get("annotation", {}))
    for key, value in trial_params.items():
        if key.startswith("feature_preprocess."):
            fp_patch[key.split(".", 1)[1]] = value
        elif key.startswith("annotation."):
            ann_patch[key.split(".", 1)[1]] = value

    resolved = build_trial_config_dict(
        base_config,
        feature_preprocess=fp_patch or None,
        annotation=ann_patch or None,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(resolved, handle, indent=2)
    return out_path


def pipeline_config_from_dict(config_dict: Mapping[str, Any]) -> PipelineConfig:
    """Materialize ``PipelineConfig`` from a resolved dict."""
    return PipelineConfig.from_dict(dict(config_dict))


def load_pipeline_config_file(path: str | Path) -> PipelineConfig:
    """Load and validate a pipeline config file into ``PipelineConfig``."""
    return load_pipeline_config(path)
