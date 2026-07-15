#!/usr/bin/env python3
"""Re-score existing TAP sweep trial dirs with production-comparable metrics."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.experiments.tap_residual_sweep.evaluate import build_movie_specs, select_best_trial
from pipeline.experiments.tap_residual_sweep.score_production import (
    score_trial_dir_cross_movie,
    trial_row_from_payload,
)
from pipeline.experiments.tap_residual_sweep.summarize import log_winners_summary
from pipeline.experiments.tap_residual_sweep.winners import select_trials_by_objective, winner_payload

logger = logging.getLogger(__name__)


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )


def _discover_trial_dirs(sweep_root: Path) -> list[Path]:
    """Find rescorable trial directories under a sweep root."""
    dirs: list[Path] = []
    patterns = (
        "trial_*",
        "threshold_*",
        "trackpy_*",
        "postfilter_*",
    )
    for sub in ("", "phase_baseline", "phase_threshold", "phase_trackpy", "phase_postfilter"):
        base = sweep_root / sub if sub else sweep_root
        if not base.is_dir():
            continue
        for pattern in patterns:
            dirs.extend(sorted(p for p in base.glob(pattern) if p.is_dir()))
    # de-dup while preserving order
    seen: set[str] = set()
    unique: list[Path] = []
    for path in dirs:
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        if (path / "mov1" / "annotations" / "regions.csv").is_file():
            unique.append(path)
    return unique


def _log_rescore_validation(rows: list[dict[str, Any]], *, sweep_root: Path) -> None:
    """Sanity-check rescored rows for expected scoring mode and metric variation."""
    if not rows:
        logger.warning("No trials rescored under %s", sweep_root)
        return

    modes = {str(row.get("scoring_mode", "")) for row in rows}
    if modes != {"bud_annotation_canonical"}:
        logger.warning("Unexpected scoring_mode values: %s", modes)
    else:
        logger.info("All %d trials use scoring_mode=bud_annotation_canonical", len(rows))

    fp_values = [int(row["false_positives"]) for row in rows]
    tp_values = [int(row["true_positives"]) for row in rows]
    if len(rows) > 1 and len(set(fp_values)) == 1 and len(set(tp_values)) == 1:
        logger.warning(
            "All trials identical TP=%d FP=%d — scoring may still use production artifacts",
            tp_values[0],
            fp_values[0],
        )
    else:
        logger.info(
            "Trial metrics vary: TP range [%d, %d], FP range [%d, %d]",
            min(tp_values),
            max(tp_values),
            min(fp_values),
            max(fp_values),
        )

    has_track = any(str(key).startswith("track_all_") for row in rows for key in row)
    if has_track:
        logger.info("Track metric columns present in rescored rows")
    else:
        logger.warning("No track_all_* columns in rescored rows")


def rescore_trial_dir(
    *,
    trial_dir: Path,
    movie_specs: list,
    max_dist: float,
    max_dt: float,
) -> dict[str, Any]:
    payload = score_trial_dir_cross_movie(
        trial_dir=trial_dir,
        movie_specs=movie_specs,
        max_dist=max_dist,
        max_dt=max_dt,
    )
    trial_dir.mkdir(parents=True, exist_ok=True)
    with (trial_dir / "cross_movie_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    row = trial_row_from_payload(trial_dir, payload)
    (trial_dir / "trial_metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    logger.info(
        "Rescored %s: scoring_mode=%s R_macro=%.3f P_macro=%.3f TP=%d FP=%d",
        trial_dir.name,
        row.get("scoring_mode", "?"),
        row["R_macro"],
        row["P_macro"],
        row["true_positives"],
        row["false_positives"],
    )
    return row


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rescore TAP sweep trials in place")
    parser.add_argument("--sweep-root", type=str, required=True)
    parser.add_argument("--base-config", type=str, default="configs/pipeline_config_delta_1_base.yaml")
    parser.add_argument("--experiment-dir", type=str, default=None)
    parser.add_argument("--movies", nargs="+", default=["mov1", "mov2", "mov3", "mov4", "mov5", "mov6"])
    parser.add_argument("--max-dist", type=float, default=10.0)
    parser.add_argument("--max-dt", type=float, default=10.0)
    parser.add_argument("--min-precision-target", type=float, default=0.88)
    parser.add_argument("--min-recall-floor", type=float, default=0.55)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    _configure_logging(args.verbose)

    sweep_root = Path(args.sweep_root)
    experiment_dir = Path(
        args.experiment_dir
        or "/scratch/p324228/runtime_data/yeast/experiments/delta_1_27206857"
    )
    movie_specs = build_movie_specs(
        base_config_path=args.base_config,
        experiment_dir=experiment_dir,
        movies=list(args.movies),
    )

    trial_dirs = _discover_trial_dirs(sweep_root)
    if not trial_dirs:
        raise FileNotFoundError(f"No rescorable trial dirs under {sweep_root}")

    logger.info("Rescoring %d trial dirs under %s", len(trial_dirs), sweep_root)
    rows: list[dict[str, Any]] = []
    for index, trial_dir in enumerate(trial_dirs, start=1):
        logger.info("Rescore trial %d/%d START: %s", index, len(trial_dirs), trial_dir)
        rows.append(
            rescore_trial_dir(
                trial_dir=trial_dir,
                movie_specs=movie_specs,
                max_dist=float(args.max_dist),
                max_dt=float(args.max_dt),
            )
        )

    # Write per-phase trials.csv where applicable
    by_parent: dict[Path, list[dict[str, Any]]] = {}
    for row in rows:
        parent = Path(str(row["trial_dir"])).parent
        by_parent.setdefault(parent, []).append(row)

    for parent, parent_rows in by_parent.items():
        if parent.name.startswith("phase_") or parent == sweep_root:
            parent_rows.sort(key=lambda r: int(r.get("trial_id", 0)))
            pd.DataFrame(parent_rows).to_csv(parent / "trials.csv", index=False)

    pd.DataFrame(rows).to_csv(sweep_root / "trials_rescored.csv", index=False)

    winners = select_trials_by_objective(
        rows,
        min_precision_target=float(args.min_precision_target),
        min_recall_floor=float(args.min_recall_floor),
    )
    payload = {
        "scoring_mode": "bud_annotation_canonical",
        "winners": {
            role: winner_payload(role.replace("_optimum", ""), row, phase="rescored")
            if row is not None
            else None
            for role, row in winners.items()
        },
    }
    (sweep_root / "best_winners_rescored.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    _log_rescore_validation(rows, sweep_root=sweep_root)

    best_recall = select_best_trial(rows)
    (sweep_root / "best_params_rescored.json").write_text(
        json.dumps(
            {
                "trial_id": int(best_recall.get("trial_id", -1)),
                "trial_dir": str(best_recall.get("trial_dir", "")),
                "metrics": {
                    k: best_recall[k]
                    for k in (
                        "R_macro",
                        "P_macro",
                        "R_micro",
                        "P_micro",
                        "true_positives",
                        "false_negatives",
                        "false_positives",
                    )
                    if k in best_recall
                },
                "params": {
                    k: best_recall[k]
                    for k in best_recall
                    if k.startswith("tap_residual_") or k in ("postfilter", "max_area_ratio", "max_dist")
                },
                "scoring_mode": "bud_annotation_canonical",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    logger.info("Rescore complete: %s", sweep_root / "trials_rescored.csv")
    log_winners_summary(payload["winners"], logger=logger)


if __name__ == "__main__":
    main()
