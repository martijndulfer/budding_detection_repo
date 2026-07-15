"""Re-run TrackPy annotation from cached budding masks with varied linking params."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.bud_preprocess_optimization import (
    _compare_or_zero_summary,
    apply_annotation_overrides,
    cross_movie_metrics,
)
from pipeline.config import AnnotationConfig
from pipeline.step5_annotate_budding_tracks import annotate_budding_cells

logger = logging.getLogger(__name__)


def _parse_max_area_ratio(value: Any) -> float:
    """Map disabled area splitting to a very large ratio (AnnotationConfig is non-optional float)."""
    if value is None:
        return 999.0
    if isinstance(value, str) and value.lower() in {"none", "null", "disabled"}:
        return 999.0
    ratio = float(value)
    return 999.0 if ratio <= 0 else ratio


def evaluate_trackpy_trial(
    *,
    trial_id: int,
    trial_params: Mapping[str, Any],
    movies: Sequence,
    anchor_trial_dir: str | Path,
    base_annotation: AnnotationConfig,
    out_dir: str | Path,
    seed: int,
    max_dist: float,
    max_dt: float,
) -> dict[str, Any]:
    """Re-annotate budding masks from an anchor trial with TrackPy overrides."""
    anchor_trial_dir = Path(anchor_trial_dir)
    trial_dir = Path(out_dir) / f"trackpy_{trial_id:03d}"
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)

    overrides = dict(trial_params)
    if "max_area_ratio" in overrides:
        overrides["max_area_ratio"] = _parse_max_area_ratio(overrides["max_area_ratio"])
    annotation = apply_annotation_overrides(base_annotation, overrides)

    per_movie: list[dict[str, Any]] = []
    for movie in movies:
        anchor_movie_dir = anchor_trial_dir / movie.name
        budding_npy = anchor_movie_dir / "budding_regions" / "budding_regions.npy"
        if not budding_npy.is_file():
            raise FileNotFoundError(f"Missing anchor budding masks: {budding_npy}")

        trial_movie_dir = trial_dir / movie.name
        trial_bud_dir = trial_movie_dir / "budding_regions"
        trial_bud_dir.mkdir(parents=True, exist_ok=True)
        trial_budding_npy = trial_bud_dir / "budding_regions.npy"
        shutil.copy2(budding_npy, trial_budding_npy)

        annotation_dir = trial_movie_dir / "annotations"
        annotation_dir.mkdir(parents=True, exist_ok=True)

        annotate_budding_cells(
            budding_regions=trial_budding_npy,
            input_movie=movie.input_movie,
            output_path=annotation_dir,
            config=annotation,
            seed=seed,
            save_visualizations=False,
        )
        per_movie.append(
            _compare_or_zero_summary(
                manual_csv=movie.manual_buds_csv,
                pipeline_events_csv=annotation_dir / "budding_annotations.csv",
                max_dist=max_dist,
                max_dt=max_dt,
                movie=movie.name,
                eval_dir=movie.eval_dir,
                trial_movie_dir=trial_movie_dir,
                production_eval_dir=movie.eval_dir,
            )
        )

    aggregate = cross_movie_metrics(per_movie)
    row: dict[str, Any] = {
        "trial_id": int(trial_id),
        "phase": "trackpy",
        "anchor_trial_dir": str(anchor_trial_dir),
        "trial_dir": str(trial_dir),
        "R_macro": float(aggregate["R_macro"]),
        "P_macro": float(aggregate["P_macro"]),
        "R_micro": float(aggregate["R_micro"]),
        "P_micro": float(aggregate["P_micro"]),
        "R_min": float(aggregate["R_min"]),
        "P_min": float(aggregate["P_min"]),
        "true_positives": int(aggregate["true_positives"]),
        "false_negatives": int(aggregate["false_negatives"]),
        "false_positives": int(aggregate["false_positives"]),
        **dict(overrides),
    }
    for movie_summary in aggregate["per_movie"]:
        movie = str(movie_summary["movie"])
        row[f"{movie}_recall"] = float(movie_summary["recall"])
        row[f"{movie}_precision"] = float(movie_summary["precision"])
        row[f"{movie}_fp"] = int(movie_summary["false_positives"])

    (trial_dir / "trial_metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    logger.info(
        "TrackPy trial %03d: max_area_ratio=%s max_dist=%s | R_macro=%.3f P_macro=%.3f FP=%d",
        trial_id,
        row.get("max_area_ratio"),
        row.get("max_dist"),
        row["R_macro"],
        row["P_macro"],
        row["false_positives"],
    )
    return row
