#!/usr/bin/env python3
"""Write per-movie pipeline configs from BUDDING_DATA_ROOT."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from pipeline.paths import expand_path

TEMPLATE = """extends: pipeline_config_repro_base.yaml

input_data: {movie_tif}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        default=os.environ.get("BUDDING_DATA_ROOT", f"/scratch/{os.environ.get('USER', '')}/data/yeast"),
    )
    parser.add_argument(
        "--config-dir",
        default=os.environ.get("BUDDING_DETECTION_ROOT", "."),
        help="Repository root; configs written to <root>/configs/",
    )
    parser.add_argument("--movies", type=int, nargs="*", default=list(range(1, 7)))
    args = parser.parse_args()

    repo = Path(args.config_dir).resolve()
    config_dir = repo / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(expand_path(args.data_root))

    for mov in args.movies:
        movie_tif = data_root / f"mov{mov}.tif"
        out = config_dir / f"pipeline_config_repro_mov{mov}.yaml"
        out.write_text(
            TEMPLATE.format(movie_tif=movie_tif),
            encoding="utf-8",
        )
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
