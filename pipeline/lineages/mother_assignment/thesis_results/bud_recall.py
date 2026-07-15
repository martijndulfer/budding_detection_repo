"""Step-8-compatible budding recall for thesis suite conditions."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from pipeline.compare_annotations_to_tracks import compare_bud_matches
from pipeline.config import load_pipeline_config
from pipeline.paths import expand_path
from pipeline.validation_paths import (
    resolve_bud_masks_npz,
    resolve_bud_regions_csv,
    resolve_centroid_anchor_training_csv,
    resolve_pipeline_bud_events_csv,
)

from .config import ThesisResultsConfig
from .discovery import ConditionInputs

logger = logging.getLogger(__name__)

DEFAULT_BUD_MATCH_MAX_DIST = 10.0
DEFAULT_BUD_MATCH_MAX_DT = 10.0


def _movie_config_path(cfg: ThesisResultsConfig, movie: str) -> Path:
    return Path(cfg.data.config_dir) / f"pipeline_config_{cfg.data.delta_pattern}_{movie}.yaml"


def movie_eval_stem(cfg: ThesisResultsConfig, movie: str) -> str:
    """Return ``eval_mov*`` stem for one configured movie."""
    config_path = _movie_config_path(cfg, movie)
    config = load_pipeline_config(config_path)
    input_data = expand_path(config.input_data)
    return Path(input_data).stem.replace(".", "_")


def resolve_movie_eval_dir(
    cfg: ThesisResultsConfig,
    *,
    crop_detail: str,
    movie: str,
) -> Path:
    """Prefer crop-detail eval trees (same as candidate generation); fall back to production."""
    movie_stem = movie_eval_stem(cfg, movie)
    crop_run = expand_path(cfg.data.crop_run_root) if cfg.data.crop_run_root else None
    if crop_run is not None:
        crop_eval = Path(crop_run) / crop_detail / f"eval_{movie_stem}"
        if (crop_eval / "annotations" / "regions.csv").is_file():
            return crop_eval

    production = expand_path(cfg.data.production_experiment_dir)
    if production is None:
        raise FileNotFoundError(
            "Cannot resolve eval dir: crop_run_root eval trees missing and "
            "production_experiment_dir is unset"
        )
    prod_eval = Path(production) / f"eval_{movie_stem}"
    if not (prod_eval / "annotations" / "regions.csv").is_file():
        raise FileNotFoundError(f"Missing bud regions for {movie}: {prod_eval}")
    return prod_eval


def per_movie_candidates_csv(inputs: ConditionInputs, movie: str) -> Path:
    """Per-movie unlabelled candidates when available; otherwise the pooled table."""
    candidates_csv = Path(inputs.candidates_csv)
    try:
        candidates_csv = candidates_csv.resolve()
    except OSError:
        candidates_csv = Path(inputs.candidates_csv)
    beside_built = (
        candidates_csv.parent
        / "centroid_anchor_labelling"
        / f"{movie}_candidates_unlabelled.csv"
    )
    if beside_built.is_file():
        return beside_built
    diag = (
        inputs.crop_root
        / "features"
        / "centroid_anchor_labelling"
        / f"{movie}_candidates_unlabelled.csv"
    )
    if diag.is_file():
        return diag
    return inputs.candidates_csv


def compute_movie_bud_recall(
    cfg: ThesisResultsConfig,
    inputs: ConditionInputs,
    *,
    movie: str,
    max_dist: float = DEFAULT_BUD_MATCH_MAX_DIST,
    max_dt: float = DEFAULT_BUD_MATCH_MAX_DT,
) -> Dict[str, Any]:
    """Run the canonical Step-8 budding matcher for one movie."""
    eval_dir = resolve_movie_eval_dir(cfg, crop_detail=inputs.crop_detail, movie=movie)
    candidates_csv = per_movie_candidates_csv(inputs, movie)
    _, summary = compare_bud_matches(
        movie=movie,
        pipeline_events_csv=resolve_pipeline_bud_events_csv(eval_dir),
        eval_dir=eval_dir,
        anchors_csv=resolve_centroid_anchor_training_csv(eval_dir),
        candidates_csv=candidates_csv,
        bud_regions_csv=resolve_bud_regions_csv(eval_dir),
        bud_masks_npz=resolve_bud_masks_npz(eval_dir),
        max_dist=max_dist,
        max_dt=max_dt,
    )
    return {
        "movie": movie,
        "eval_dir": str(eval_dir.resolve()),
        "candidates_csv": str(candidates_csv.resolve()),
        "matcher": summary.get("matcher"),
        "bud_recall": float(summary.get("recall", float("nan"))),
        "bud_precision": float(summary.get("precision", float("nan"))),
        "bud_f1": float(summary.get("f1", float("nan"))),
        "true_positives": int(summary.get("true_positives", 0)),
        "false_negatives": int(summary.get("false_negatives", 0)),
        "false_positives": int(summary.get("false_positives", 0)),
        "n_manual_anchors": int(
            summary.get("n_manual_anchors", summary.get("n_manual_events", 0))
        ),
        "n_pipeline_events": int(summary.get("n_pipeline_events", 0)),
        "bud_match_max_dist": float(max_dist),
        "bud_match_max_dt": float(max_dt),
    }


def compute_condition_bud_recall(
    cfg: ThesisResultsConfig,
    inputs: ConditionInputs,
    *,
    max_dist: float = DEFAULT_BUD_MATCH_MAX_DIST,
    max_dt: float = DEFAULT_BUD_MATCH_MAX_DT,
) -> pd.DataFrame:
    """Per-movie budding recall plus micro-pooled ALL row (same matcher as Step 8)."""
    rows: List[Dict[str, Any]] = []
    meta = {
        "crop_detail": inputs.crop_detail,
        "track_version": inputs.track_version,
        "bud_match_max_dist": float(max_dist),
        "bud_match_max_dt": float(max_dt),
    }
    for movie in cfg.data.movies:
        try:
            row = compute_movie_bud_recall(
                cfg,
                inputs,
                movie=movie,
                max_dist=max_dist,
                max_dt=max_dt,
            )
            rows.append({**row, **meta})
        except Exception as exc:
            logger.warning(
                "Bud recall failed for %s / %s / %s: %s",
                inputs.crop_detail,
                inputs.track_version,
                movie,
                exc,
            )

    if not rows:
        return pd.DataFrame()

    total_tp = int(sum(int(r["true_positives"]) for r in rows))
    total_anchors = int(sum(int(r["n_manual_anchors"]) for r in rows))
    total_events = int(sum(int(r["n_pipeline_events"]) for r in rows))
    pooled_recall = float(total_tp / total_anchors) if total_anchors else float("nan")
    pooled_precision = float(total_tp / total_events) if total_events else float("nan")
    pooled_f1 = (
        float(2 * pooled_recall * pooled_precision / (pooled_recall + pooled_precision))
        if total_anchors and total_events and pooled_recall + pooled_precision > 0
        else float("nan")
    )
    rows.append(
        {
            "movie": "ALL",
            "eval_dir": "",
            "candidates_csv": str(inputs.candidates_csv.resolve()),
            "matcher": "pooled_micro",
            "bud_recall": pooled_recall,
            "bud_precision": pooled_precision,
            "bud_f1": pooled_f1,
            "true_positives": total_tp,
            "false_negatives": int(total_anchors - total_tp),
            "false_positives": int(total_events - total_tp),
            "n_manual_anchors": total_anchors,
            "n_pipeline_events": total_events,
            **meta,
        }
    )
    return pd.DataFrame(rows)


def load_pooled_bud_recall(bud_recall_csv: Path) -> Optional[float]:
    """Return pooled budding recall from a condition ``bud_recall.csv``."""
    if not bud_recall_csv.is_file() or bud_recall_csv.stat().st_size == 0:
        return None
    df = pd.read_csv(bud_recall_csv)
    if df.empty or "movie" not in df.columns or "bud_recall" not in df.columns:
        return None
    pooled = df.loc[df["movie"].astype(str) == "ALL", "bud_recall"]
    if pooled.empty:
        return None
    value = float(pooled.iloc[0])
    return value if np.isfinite(value) else None


def ensure_condition_bud_recall(
    cfg: ThesisResultsConfig,
    inputs: ConditionInputs,
    *,
    cond_dir: Path,
    reuse: bool = False,
    overwrite: bool = False,
) -> Optional[float]:
    """Write ``metrics/bud_recall.csv`` once per condition and return pooled recall."""
    metrics_dir = Path(cond_dir) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_path = metrics_dir / "bud_recall.csv"

    if reuse and not overwrite and out_path.is_file() and out_path.stat().st_size > 0:
        pooled = load_pooled_bud_recall(out_path)
        if pooled is not None:
            return pooled

    df = compute_condition_bud_recall(cfg, inputs)
    if df.empty:
        logger.warning(
            "No budding recall rows for %s / %s",
            inputs.crop_detail,
            inputs.track_version,
        )
        return None
    df.to_csv(out_path, index=False)
    pooled = load_pooled_bud_recall(out_path)
    logger.info(
        "Bud recall for %s / %s: %.3f (%d/%d anchors matched)",
        inputs.crop_detail,
        inputs.track_version,
        pooled if pooled is not None else float("nan"),
        int(df.loc[df["movie"].astype(str) == "ALL", "true_positives"].iloc[0]),
        int(df.loc[df["movie"].astype(str) == "ALL", "n_manual_anchors"].iloc[0]),
    )
    return pooled
