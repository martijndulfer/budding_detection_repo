#!/usr/bin/env python3
"""Ensure a TArrow checkpoint exists; train on mov1 when missing (thesis default)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from pipeline.config import load_pipeline_config
from pipeline.paths import expand_path
from pipeline.step1_train_tarrow import train_tarrow_model


def resolve_checkpoint(tarrow_dir: Path) -> Path | None:
    """Return existing ``model_state.pt`` under *tarrow_dir* (root or ``tarrow/``)."""
    for candidate in (tarrow_dir / "model_state.pt", tarrow_dir / "tarrow" / "model_state.pt"):
        if candidate.is_file():
            return candidate
    return None


def ensure_tarrow_model(
    *,
    tarrow_dir: Path,
    train_movie_tif: Path,
    config_path: Path,
    force: bool = False,
) -> Path:
    """Train TArrow on *train_movie_tif* when no checkpoint exists under *tarrow_dir*."""
    tarrow_dir = Path(expand_path(tarrow_dir))
    train_movie_tif = Path(expand_path(train_movie_tif))

    existing = resolve_checkpoint(tarrow_dir)
    if existing is not None and not force:
        print(f"TArrow checkpoint present: {existing}")
        return existing

    if not train_movie_tif.is_file():
        raise FileNotFoundError(f"Training movie missing: {train_movie_tif}")

    config = load_pipeline_config(config_path)
    config.tarrow.train = True
    config.tarrow.split_train = config.tarrow.split_train or [(0.1, 1.0)]
    config.tarrow.split_val = config.tarrow.split_val or [(0.0, 0.1)]

    # TimeArrowNet refuses to write into an existing directory.
    tarrow_dir.parent.mkdir(parents=True, exist_ok=True)
    if tarrow_dir.exists():
        if any(tarrow_dir.iterdir()):
            raise RuntimeError(
                f"TArrow output directory exists but has no checkpoint: {tarrow_dir}. "
                "Remove it or set TARROW_MODEL_EXPERIMENT_DIR to a fresh path."
            )
        tarrow_dir.rmdir()

    print(f"Training TArrow on {train_movie_tif}")
    print(f"  output: {tarrow_dir}")
    print(f"  hyperparameters from: {config_path}")

    train_tarrow_model(
        config=config.tarrow,
        input_train=[str(train_movie_tif)],
        output_dir=str(tarrow_dir),
    )

    checkpoint = resolve_checkpoint(tarrow_dir)
    if checkpoint is None:
        raise RuntimeError(f"Training finished but no model_state.pt under {tarrow_dir}")
    print(f"TArrow training complete: {checkpoint}")
    return checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tarrow-dir",
        default=os.environ.get(
            "TARROW_MODEL_EXPERIMENT_DIR",
            f"/scratch/{os.environ.get('USER', '')}/runtime_data/yeast/experiments/repro_tarrow",
        ),
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("BUDDING_DATA_ROOT", f"/scratch/{os.environ.get('USER', '')}/data/yeast"),
    )
    parser.add_argument(
        "--train-movie",
        default=os.environ.get("TARROW_TRAIN_MOVIE", "mov1"),
        help="Movie stem for training (default: mov1, matching thesis delta_1).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Pipeline YAML with TArrow hyperparameters (default: configs/pipeline_config_repro_base.yaml).",
    )
    parser.add_argument("--force", action="store_true", help="Retrain even when checkpoint exists.")
    args = parser.parse_args()

    repo = Path(os.environ.get("BUDDING_DETECTION_ROOT", Path(__file__).resolve().parents[1]))
    config_path = args.config or (repo / "configs" / "pipeline_config_repro_base.yaml")
    movie_num = int(str(args.train_movie).replace("mov", ""))
    train_movie_tif = Path(expand_path(args.data_root)) / f"mov{movie_num}.tif"

    try:
        ensure_tarrow_model(
            tarrow_dir=Path(args.tarrow_dir),
            train_movie_tif=train_movie_tif,
            config_path=config_path,
            force=args.force,
        )
    except Exception as exc:
        print(f"TArrow ensure failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
