#!/usr/bin/env python3
"""Render six-panel mother-assignment / bud-validation error audit figure."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from pipeline.mother_assignment_error_audit_montage import (
    DEFAULT_PANELS,
    panels_from_mapping,
    render_mother_assignment_error_audit_montage,
)

logger = logging.getLogger(__name__)

DEFAULT_CROP_RUN = "/scratch/p324228/runtime_data/yeast/crop_detail_threshold/run_29497240"
DEFAULT_PREDICTIONS = (
    "/scratch/p324228/runtime_data/yeast/thesis_results/experiment_30039765/"
    "suite/crop_percentile/tracks_unmerged/models/pairwise_logreg/inference/"
    "heldout_bundle_predictions.csv"
)
DEFAULT_CANDIDATES = (
    "/scratch/p324228/runtime_data/yeast/thesis_results/experiment_30039765/"
    "inputs/built_features/crop_percentile/unmerged/features/candidates_labelled.csv"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render 6-panel mother-assignment error audit montage",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--crop-run-root", type=str, default=DEFAULT_CROP_RUN)
    parser.add_argument("--crop-detail", type=str, default="crop_percentile")
    parser.add_argument("--predictions-csv", type=str, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--candidates-csv", type=str, default=DEFAULT_CANDIDATES)
    parser.add_argument(
        "--panels-json",
        type=str,
        default=None,
        help="Optional JSON list of panel specs (overrides built-in defaults)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="figures/mother_assignment_error_audit.png",
    )
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    panels = DEFAULT_PANELS
    if args.panels_json:
        raw = json.loads(Path(args.panels_json).read_text(encoding="utf-8"))
        panels = panels_from_mapping(raw)

    meta = render_mother_assignment_error_audit_montage(
        crop_run_root=args.crop_run_root,
        crop_detail=args.crop_detail,
        predictions_csv=args.predictions_csv,
        candidates_csv=args.candidates_csv,
        panels=panels,
        output_path=args.output,
        dpi=int(args.dpi),
    )
    print(meta["output_png"])
    failed = [r for r in meta["rendered"] if r.get("status") != "ok"]
    if failed:
        logger.warning("Some panels failed: %s", failed)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
