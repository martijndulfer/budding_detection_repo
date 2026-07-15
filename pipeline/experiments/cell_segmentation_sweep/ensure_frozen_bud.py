"""Ensure eval directories use a frozen bud-detection anchor before cell-seg trials."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from pipeline.bud_preprocess_optimization import MovieEvalSpec, validate_movie_specs
from pipeline.experiments.bud_detection_sweep.apply_winner import (
    apply_postfilter_to_eval_dir,
    load_winner_sections,
)
from pipeline.experiments.bud_detection_sweep.config import build_trial_config_dict, pipeline_config_from_dict
from pipeline.experiments.cell_segmentation_sweep.config import load_frozen_preprocess
from pipeline.main_budding_segmentation import run_budding_segmentation_pipeline
from pipeline.pipeline_cascade import STEP_BUDDING, PipelineCascade

logger = logging.getLogger(__name__)

BudAnchorMode = Literal["trackpy_postfilter", "rescue_preprocess"]


def invalidate_bud_annotations_only(eval_dir: str | Path) -> list[str]:
    """Remove budding + annotation caches without touching cell segmentation."""
    eval_dir = Path(eval_dir)
    removed: list[str] = []
    for name in ("budding_regions", "annotations"):
        path = eval_dir / name
        if path.exists():
            shutil.rmtree(path)
            removed.append(name)
    return removed


def _run_bud_pipeline_anchor(
    movie: MovieEvalSpec,
    *,
    base_config_dict: Mapping[str, Any],
    feature_preprocess: Mapping[str, Any] | None = None,
    annotation: Mapping[str, Any] | None = None,
    cellpose_model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Refresh budding regions + bud annotations; preserve existing segmentation."""
    removed = invalidate_bud_annotations_only(movie.eval_dir)
    config_dict = build_trial_config_dict(
        base_config_dict,
        feature_preprocess=feature_preprocess,
        annotation=annotation,
    )
    pipeline_config = pipeline_config_from_dict(config_dict)

    cascade = PipelineCascade()
    cascade.note_step_ran(STEP_BUDDING)

    input_segmentation = movie.pipeline_config.input_data_segmentation or movie.input_movie
    run_budding_segmentation_pipeline(
        input_data=movie.input_movie,
        experiment_dir=movie.eval_dir.parent,
        config=pipeline_config,
        tarrow_experiment_dir=movie.pipeline_config.tarrow.experiment_dir,
        cellpose_model_path=cellpose_model_path,
        input_data_segmentation=input_segmentation,
        train_tarrow=False,
        cascade=cascade,
        write_config=False,
    )

    budding_npy = movie.eval_dir / "budding_regions" / "budding_regions.npy"
    bud_regions = movie.eval_dir / "annotations" / "regions.csv"
    summary: dict[str, Any] = {
        "movie": movie.name,
        "eval_dir": str(movie.eval_dir),
        "removed": removed,
        "budding_regions_npy": str(budding_npy),
        "bud_regions_csv": str(bud_regions),
        "ok": budding_npy.is_file() and bud_regions.is_file(),
    }
    if not summary["ok"]:
        raise RuntimeError(f"Bud anchor pipeline failed for {movie.name}: {summary}")
    return summary


def ensure_trackpy_postfilter_anchor_for_movie(
    movie: MovieEvalSpec,
    *,
    base_config_dict: Mapping[str, Any],
    winner_sections: Mapping[str, Any],
    cellpose_model_path: str | Path | None = None,
    apply_postfilter: bool = True,
) -> dict[str, Any]:
    """Run trackpy joint winner (preprocess + annotation), then optional postfilter."""
    summary = _run_bud_pipeline_anchor(
        movie,
        base_config_dict=base_config_dict,
        feature_preprocess=winner_sections.get("feature_preprocess"),
        annotation=winner_sections.get("annotation"),
        cellpose_model_path=cellpose_model_path,
    )
    summary["anchor_mode"] = "trackpy_postfilter"

    postfilter = winner_sections.get("postfilter")
    if apply_postfilter and postfilter:
        summary["postfilter"] = apply_postfilter_to_eval_dir(
            movie.eval_dir,
            postfilter=postfilter,
            base_annotation=winner_sections.get("annotation", {}),
        )
    elif apply_postfilter:
        logger.warning("No postfilter section in winner config; skipping postfilter for %s", movie.name)
    return summary


def ensure_frozen_bud_preprocess_for_movie(
    movie: MovieEvalSpec,
    *,
    base_config_dict: Mapping[str, Any],
    frozen_preprocess: Mapping[str, Any],
    cellpose_model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Refresh budding regions + bud annotations using rescue preprocess only."""
    summary = _run_bud_pipeline_anchor(
        movie,
        base_config_dict=base_config_dict,
        feature_preprocess=frozen_preprocess,
        annotation=None,
        cellpose_model_path=cellpose_model_path,
    )
    summary["anchor_mode"] = "rescue_preprocess"
    return summary


def ensure_bud_anchor(
    movies: Sequence[MovieEvalSpec],
    *,
    base_config_dict: Mapping[str, Any],
    mode: BudAnchorMode = "trackpy_postfilter",
    trackpy_config: str | Path | None = None,
    postfilter_json: str | Path | None = None,
    frozen_preprocess_json: str | Path | None = None,
    cellpose_model_path: str | Path | None = None,
    out_summary: str | Path | None = None,
) -> dict[str, Any]:
    """Run Phase 0 bud anchor for all movies."""
    validate_movie_specs(movies)

    if mode == "trackpy_postfilter":
        if not trackpy_config:
            raise ValueError("trackpy_postfilter mode requires --trackpy-config")
        winner_sections = load_winner_sections(
            trackpy_config=trackpy_config,
            postfilter_json=postfilter_json,
        )
        summaries = [
            ensure_trackpy_postfilter_anchor_for_movie(
                movie,
                base_config_dict=base_config_dict,
                winner_sections=winner_sections,
                cellpose_model_path=cellpose_model_path,
                apply_postfilter=bool(postfilter_json),
            )
            for movie in movies
        ]
        payload: dict[str, Any] = {
            "anchor_mode": mode,
            "trackpy_config": str(trackpy_config),
            "postfilter_json": str(postfilter_json) if postfilter_json else None,
            "feature_preprocess": winner_sections.get("feature_preprocess"),
            "annotation": winner_sections.get("annotation"),
            "postfilter": winner_sections.get("postfilter"),
            "movies": summaries,
        }
    elif mode == "rescue_preprocess":
        if not frozen_preprocess_json:
            raise ValueError("rescue_preprocess mode requires --frozen-preprocess-json")
        frozen_preprocess = load_frozen_preprocess(frozen_preprocess_json)
        summaries = [
            ensure_frozen_bud_preprocess_for_movie(
                movie,
                base_config_dict=base_config_dict,
                frozen_preprocess=frozen_preprocess,
                cellpose_model_path=cellpose_model_path,
            )
            for movie in movies
        ]
        payload = {
            "anchor_mode": mode,
            "frozen_preprocess_json": str(frozen_preprocess_json),
            "feature_preprocess": frozen_preprocess,
            "movies": summaries,
        }
    else:
        raise ValueError(f"Unknown bud anchor mode: {mode!r}")

    if out_summary is not None:
        out_path = Path(out_summary)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    logger.info("Bud anchor (%s) ready for %d movies", mode, len(summaries))
    return payload


def ensure_frozen_bud_preprocess(
    movies: Sequence[MovieEvalSpec],
    *,
    base_config_dict: Mapping[str, Any],
    frozen_preprocess_json: str | Path,
    cellpose_model_path: str | Path | None = None,
    out_summary: str | Path | None = None,
) -> dict[str, Any]:
    """Backward-compatible alias for rescue-preprocess-only anchor."""
    return ensure_bud_anchor(
        movies,
        base_config_dict=base_config_dict,
        mode="rescue_preprocess",
        frozen_preprocess_json=frozen_preprocess_json,
        cellpose_model_path=cellpose_model_path,
        out_summary=out_summary,
    )
