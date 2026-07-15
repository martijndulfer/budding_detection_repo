"""Write resolved pipeline configuration snapshots to YAML."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import yaml

from .config import PipelineConfig


def pipeline_config_to_dict(config: PipelineConfig) -> dict:
    """Serialize a loaded ``PipelineConfig`` to a plain dict for YAML output."""
    return {
        "seed": config.seed,
        "mode": config.mode,
        "input_data": config.input_data,
        "input_data_segmentation": config.input_data_segmentation,
        "base_output_dir": config.base_output_dir,
        "experiment_name": config.experiment_name,
        "tarrow": asdict(config.tarrow),
        "bud_extraction": asdict(config.bud_extraction),
        "cellpose": asdict(config.cellpose),
        "cell_tracking": asdict(config.cell_tracking),
        "bud_tracking": asdict(config.bud_tracking),
        "lineage": asdict(config.lineage),
        "step8": asdict(config.step8) if config.step8 is not None else None,
    }


def write_resolved_pipeline_config(config: PipelineConfig, path: str | Path) -> Path:
    """Write ``pipeline_config.yaml`` snapshot next to experiment outputs."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        yaml.dump(pipeline_config_to_dict(config), f, default_flow_style=False)
    return out
