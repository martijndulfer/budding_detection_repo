#!/usr/bin/env python3
"""Build six-panel thesis error-audit figure from real microscopy and pipeline outputs.

Expected inputs
---------------
- Crop eval trees: ``{crop_run_root}/{crop_detail}/eval_movN/``
  - brightfield source movie via ``configs/pipeline_config_delta_1_movN.yaml``
  - ``annotations/regions.csv``, ``budding_regions/*.npz``
  - ``segmentation/regions.csv``, ``segmentation/cell_detection_masks.npz``
  - propagated ROI anchors under the movie validation dir
- Thesis results:
  - ``candidates_labelled.csv`` (shortlist membership)
  - ``heldout_bundle_predictions.csv`` (ranker scores / ranks)

Edit the six entries in ``ERROR_CASES`` below to change which events are shown.
Most fields are optional: ``event_id`` is enough for mother-assignment panels;
the script resolves frame, mothers, scores, and shortlist sizes from pipeline tables.

Run
---
    python scripts/make_error_audit_real_figure.py

Outputs
-------
    figures/experiments_error_audit_real.png
    figures/experiments_error_audit_real.pdf
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from pipeline.error_audit_real_figure import build_figure, save_figure

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Layer A: manual case specification (edit these six examples)
# ---------------------------------------------------------------------------

DEFAULT_CROP_RUN_ROOT = "/scratch/p324228/runtime_data/yeast/crop_detail_threshold/run_29497240"
DEFAULT_PREDICTIONS_CSV = (
    "/scratch/p324228/runtime_data/yeast/thesis_results/experiment_30039765/"
    "suite/crop_percentile/tracks_unmerged/models/pairwise_logreg/inference/"
    "heldout_bundle_predictions.csv"
)
DEFAULT_CANDIDATES_CSV = (
    "/scratch/p324228/runtime_data/yeast/thesis_results/experiment_30039765/"
    "inputs/built_features/crop_percentile/unmerged/features/candidates_labelled.csv"
)

ERROR_CASES: list[dict[str, Any]] = [
    {
        "title": "1. False positive bud",
        "case_type": "false_positive_bud",
        "movie": "mov1",
        "event_id": 20,
        "crop_half": 72,
        "note": "No true bud at predicted location",
    },
    {
        "title": "2. False negative bud",
        "case_type": "false_negative_bud",
        "movie": "mov1",
        "anchor_id": 4,
        "frame": 18,
        "true_bud_xy": (314.0, 2.0),
        "center_y": 40.0,
        "crop_half": 72,
        "note": "Bud present but not predicted",
    },
    {
        "title": "3. Features point in the wrong direction",
        "case_type": "wrong_direction",
        "movie": "mov2",
        "event_id": 23,
        "true_mother_cell_id": 18,
        "predicted_mother_cell_id": 64,
        "crop_half": 72,
    },
    {
        "title": "4. Features point confidently at the wrong mother",
        "case_type": "confident_wrong",
        "movie": "mov2",
        "event_id": 58,
        "true_mother_cell_id": 192,
        "predicted_mother_cell_id": 189,
        "crop_half": 72,
    },
    {
        "title": "5. Mother was not in filtered shortlist",
        "case_type": "filtered_shortlist",
        "movie": "mov4",
        "event_id": 4,
        "anchor_id": 1,
        "true_mother_cell_id": 20,
        "predicted_mother_cell_id": 18,
        "crop_half": 72,
    },
    {
        "title": "6. Mother was not present in all candidates",
        "case_type": "not_in_candidates",
        "movie": "mov2",
        "event_id": 57,
        "true_mother_xy": (50.0, 489.0),
        "anchor_id": 75,
        "crop_half": 80,
    },
]


# ---------------------------------------------------------------------------
# Layer B: optional discovery helpers (stubs for later auto-mining)
# ---------------------------------------------------------------------------


def list_labelled_events(candidates_csv: Path, *, movie: str | None = None) -> list[dict[str, Any]]:
    """Return labelled events with manual mother IDs (helper for case picking)."""
    import pandas as pd

    df = pd.read_csv(candidates_csv)
    if movie is not None:
        df = df.loc[df["movie"].astype(str) == str(movie)]
    rows: list[dict[str, Any]] = []
    for (mov, eid), grp in df.groupby(["movie", "event_id"]):
        manual = grp.loc[grp.get("is_manual_mother", 0) == 1]
        if manual.empty:
            continue
        rows.append(
            {
                "movie": str(mov),
                "event_id": int(eid),
                "manual_mother_cell_id": int(manual.iloc[0]["candidate_cell_id"]),
                "n_candidates": int(grp["candidate_cell_id"].nunique()),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render six-panel real-microscopy error audit figure",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--crop-run-root", type=str, default=DEFAULT_CROP_RUN_ROOT)
    parser.add_argument("--crop-detail", type=str, default="crop_percentile")
    parser.add_argument("--predictions-csv", type=str, default=DEFAULT_PREDICTIONS_CSV)
    parser.add_argument("--candidates-csv", type=str, default=DEFAULT_CANDIDATES_CSV)
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--delta-pattern", type=str, default="delta_1")
    parser.add_argument("--cases-json", type=str, default=None, help="Optional JSON list overriding ERROR_CASES")
    parser.add_argument("--png", type=str, default="figures/experiments/experiments_error_audit_real.png")
    parser.add_argument("--pdf", type=str, default="figures/experiments/experiments_error_audit_real.pdf")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--crop-half", type=int, default=72)
    parser.add_argument("--export-panels-dir", type=str, default=None, help="Optional per-panel PNG export directory")
    parser.add_argument("--list-events", action="store_true", help="Print labelled events and exit")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    candidates_csv = Path(args.candidates_csv)
    if args.list_events:
        for row in list_labelled_events(candidates_csv):
            print(json.dumps(row))
        return 0

    cases = ERROR_CASES
    if args.cases_json:
        cases = json.loads(Path(args.cases_json).read_text(encoding="utf-8"))

    fig = build_figure(
        cases,
        crop_run_root=Path(args.crop_run_root),
        crop_detail=str(args.crop_detail),
        predictions_csv=Path(args.predictions_csv) if args.predictions_csv else None,
        candidates_csv=candidates_csv,
        config_dir=Path(args.config_dir),
        delta_pattern=str(args.delta_pattern),
        default_crop_half=int(args.crop_half),
        dpi=int(args.dpi),
    )

    png_path = Path(args.png)
    pdf_path = Path(args.pdf)
    save_figure(fig, png_path, pdf_path, dpi=int(args.dpi))
    logger.info("Wrote %s", png_path)
    logger.info("Wrote %s", pdf_path)

    if args.export_panels_dir:
        # Re-render individual panels for slide/debug use.
        import matplotlib.pyplot as plt

        out_dir = Path(args.export_panels_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, case in enumerate(cases):
            single = build_figure(
                [case],
                crop_run_root=Path(args.crop_run_root),
                crop_detail=str(args.crop_detail),
                predictions_csv=Path(args.predictions_csv) if args.predictions_csv else None,
                candidates_csv=candidates_csv,
                config_dir=Path(args.config_dir),
                delta_pattern=str(args.delta_pattern),
                default_crop_half=int(args.crop_half),
                dpi=int(args.dpi),
                require_six_panels=False,
                suptitle=str(case.get("title", "")),
            )
            slug = str(case.get("case_type", f"panel_{i+1}"))
            single.savefig(out_dir / f"{i+1:02d}_{slug}.png", dpi=int(args.dpi), bbox_inches="tight", facecolor="white")
            plt.close(single)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
