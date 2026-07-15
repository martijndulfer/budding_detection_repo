"""Helpers for config-aware step caching.

Each step cache is valid only when:
1) all expected output artifacts exist, and
2) a saved run-config file exists and matches the current run config exactly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import yaml


def _canonical_json(value: Any) -> str:
    """Return canonical JSON representation used for equality checks."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _normalize(value: Any) -> Any:
    """Normalize nested payloads into JSON/YAML-serializable primitives."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    return value


def save_step_run_config(path: str | Path, payload: dict[str, Any]) -> Path:
    """Persist normalized run config for one step."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    normalized = _normalize(payload)
    with out.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(normalized, handle, default_flow_style=False, sort_keys=True)
    return out


def step_cache_is_valid(
    *,
    outputs: Iterable[str | Path],
    config_path: str | Path,
    current_payload: dict[str, Any],
) -> bool:
    """Return True when outputs exist and cached run-config matches exactly."""
    output_paths = [Path(p) for p in outputs]
    if not output_paths or not all(path.exists() for path in output_paths):
        return False

    cfg_path = Path(config_path)
    if not cfg_path.exists():
        return False

    with cfg_path.open("r", encoding="utf-8") as handle:
        cached = yaml.safe_load(handle) or {}
    current = _normalize(current_payload)
    return _canonical_json(cached) == _canonical_json(current)
