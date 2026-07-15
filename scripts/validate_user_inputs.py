#!/usr/bin/env python3
"""Validate movies + manual annotation layout for public reproduction."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from pipeline.paths import expand_path
from pipeline.validation_paths import (
    MANUAL_BUD_EVENTS_FILENAMES,
    MANUAL_MOTHER_ROI_FILENAMES,
    movie_validation_dir_name,
)

REQUIRED_MOVIES = tuple(f"mov{n}" for n in range(1, 7))


def _resolve_tarrow_checkpoint(tarrow_dir: Path) -> Path | None:
    for candidate in (tarrow_dir / "model_state.pt", tarrow_dir / "tarrow" / "model_state.pt"):
        if candidate.is_file():
            return candidate
    return None


def _expand(path: str) -> Path:
    return Path(expand_path(path))


def _first_existing(directory: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def validate(
    *,
    data_root: Path,
    validation_root: Path,
    tarrow_dir: Path | None,
    movies: tuple[str, ...] = REQUIRED_MOVIES,
    require_tarrow: bool = False,
) -> list[str]:
    errors: list[str] = []

    if not data_root.is_dir():
        errors.append(f"BUDDING_DATA_ROOT is not a directory: {data_root}")

    if not validation_root.is_dir():
        errors.append(f"BUDDING_VALIDATION_DATA_ROOT is not a directory: {validation_root}")

    for movie in movies:
        num = int(movie.replace("mov", ""))
        movie_tif = data_root / f"mov{num}.tif"
        if not movie_tif.is_file():
            errors.append(f"Missing movie TIFF: {movie_tif}")

        val_dir = validation_root / movie_validation_dir_name(num)
        if not val_dir.is_dir():
            errors.append(f"Missing annotation directory: {val_dir}")
            continue

        buds = _first_existing(val_dir, MANUAL_BUD_EVENTS_FILENAMES)
        if buds is None:
            errors.append(
                f"Missing bud events CSV in {val_dir} "
                f"(expected one of: {', '.join(MANUAL_BUD_EVENTS_FILENAMES)})"
            )

        mothers = _first_existing(val_dir, MANUAL_MOTHER_ROI_FILENAMES)
        if mothers is None:
            errors.append(
                f"Missing mother ROI CSV in {val_dir} "
                f"(expected one of: {', '.join(MANUAL_MOTHER_ROI_FILENAMES)})"
            )

    if tarrow_dir is not None:
        if not tarrow_dir.is_dir():
            msg = f"TArrow model directory missing: {tarrow_dir} (will be trained on first run)"
            if require_tarrow:
                errors.append(msg.replace(" (will be trained on first run)", ""))
            else:
                print(f"  note: {msg}")
        elif _resolve_tarrow_checkpoint(tarrow_dir) is None:
            msg = f"TArrow checkpoint missing under {tarrow_dir} (will be trained on first run)"
            if require_tarrow:
                errors.append(msg.replace(" (will be trained on first run)", ""))
            else:
                print(f"  note: {msg}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        default=os.environ.get("BUDDING_DATA_ROOT", f"/scratch/{os.environ.get('USER', '')}/data/yeast"),
    )
    parser.add_argument(
        "--validation-root",
        default=os.environ.get("BUDDING_VALIDATION_DATA_ROOT"),
    )
    parser.add_argument(
        "--tarrow-dir",
        default=os.environ.get("TARROW_MODEL_EXPERIMENT_DIR"),
    )
    parser.add_argument(
        "--require-tarrow",
        action="store_true",
        help="Fail when TArrow checkpoint is missing (default: warn only; training runs on first E2E).",
    )
    parser.add_argument(
        "--movies",
        nargs="*",
        default=list(REQUIRED_MOVIES),
        help="Movie stems to validate (default: mov1 … mov6).",
    )
    args = parser.parse_args()

    validation_root = args.validation_root or args.data_root
    errors = validate(
        data_root=_expand(args.data_root),
        validation_root=_expand(validation_root),
        tarrow_dir=_expand(args.tarrow_dir) if args.tarrow_dir else None,
        movies=tuple(args.movies),
        require_tarrow=args.require_tarrow,
    )

    if errors:
        print("Input validation FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("Input validation OK.")
    print(f"  movies:       {_expand(args.data_root)}")
    print(f"  annotations:  {_expand(validation_root)}")
    if args.tarrow_dir:
        print(f"  tarrow model: {_expand(args.tarrow_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
