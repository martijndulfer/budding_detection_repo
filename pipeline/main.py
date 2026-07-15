"""
Main pipeline runner for yeast budding detection.

Orchestrates steps 1–8 by delegating to:

- ``main_budding_segmentation.run_budding_segmentation_pipeline`` (steps 1–5)
- ``main_lineage_assignment.run_lineage_assignment_pipeline`` (steps 6–8)

For each input movie, writes under ``experiment_dir / eval_<input_stem> /``.
See split entrypoints in ``configs/README.md`` for running phases independently.

Phase names, module mapping, and artifact layout: ``docs/pipeline_flow.md``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import PipelineConfig, load_pipeline_config
from .config_snapshot import write_resolved_pipeline_config
from .main_budding_segmentation import run_budding_segmentation_pipeline
from .main_lineage_assignment import run_lineage_assignment_pipeline
from .paths import expand_path, generate_output_dir
from .pipeline_cascade import PipelineCascade

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_full_pipeline(
    input_data: str | Path,
    experiment_dir: str | Path,
    config: PipelineConfig | None = None,
    tarrow_experiment_dir: str | Path | None = None,
    cellpose_model_path: str | Path | None = None,
    input_data_segmentation: str | Path | None = None,
    train_tarrow: bool = False,
    source_config_path: str | Path | None = None,
) -> dict[str, str]:
    """Run steps 1–8 via the budding and lineage phase runners."""
    if config is None:
        config = PipelineConfig()

    cascade = PipelineCascade()
    budding_results = run_budding_segmentation_pipeline(
        input_data=input_data,
        experiment_dir=experiment_dir,
        config=config,
        tarrow_experiment_dir=tarrow_experiment_dir,
        cellpose_model_path=cellpose_model_path,
        input_data_segmentation=input_data_segmentation,
        train_tarrow=train_tarrow,
        source_config_path=source_config_path,
        cascade=cascade,
        write_config=False,
    )

    lineage_results = run_lineage_assignment_pipeline(
        input_data=input_data,
        experiment_dir=experiment_dir,
        config=config,
        input_data_segmentation=budding_results.get("input_data_segmentation")
        or input_data_segmentation,
        cascade=cascade,
    )

    results = {**budding_results, **lineage_results}

    experiment_dir = expand_path(experiment_dir)
    config_path = Path(experiment_dir) / "pipeline_config.yaml"
    logger.info("Saving resolved pipeline configuration to %s", config_path)
    write_resolved_pipeline_config(config, config_path)
    results["config"] = str(config_path)

    n_events = int(results.get("n_budding_events", "0"))
    if n_events > 0:
        logger.info("Detected %d budding events", n_events)
    else:
        logger.warning("No budding events detected")

    return results


def main() -> dict[str, str]:
    """CLI entrypoint that runs the full steps 1-8 pipeline from YAML config."""
    parser = argparse.ArgumentParser(
        description="Yeast Budding Detection Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file (supports extends: base.yaml)",
    )
    args = parser.parse_args()

    logger.info("Loading configuration from %s", args.config)
    config = load_pipeline_config(args.config)

    if not config.input_data:
        raise ValueError("input_data must be specified in config YAML file")
    if not config.base_output_dir:
        raise ValueError("base_output_dir must be specified in config YAML file")

    if config.tarrow.train:
        experiment_dir = generate_output_dir(
            base_dir=config.base_output_dir,
            experiment_name=config.experiment_name,
        )
    else:
        if not config.tarrow.experiment_dir:
            raise ValueError("tarrow.experiment_dir must be specified when tarrow.train=false")
        experiment_dir = Path(expand_path(config.tarrow.experiment_dir))
        logger.info("Using existing experiment directory: %s", experiment_dir)

    return run_full_pipeline(
        input_data=config.input_data,
        experiment_dir=experiment_dir,
        config=config,
        tarrow_experiment_dir=config.tarrow.experiment_dir if not config.tarrow.train else None,
        cellpose_model_path=config.cellpose.model_path,
        input_data_segmentation=config.input_data_segmentation,
        train_tarrow=config.tarrow.train,
        source_config_path=args.config,
    )


if __name__ == "__main__":
    main()
