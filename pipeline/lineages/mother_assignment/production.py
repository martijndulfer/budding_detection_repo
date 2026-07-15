"""Runtime entrypoint for mother assignment in the lineage pipeline.

This module builds interpretable candidate features, loads or trains a ranker
bundle, scores mother candidates per event, and writes pipeline output tables.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .exports import build_bud_parent_assignments, build_mother_candidate_cues_long
from .pickle_compat import load_model_bundle
from .features.apply_centroid_anchor_labels_batch import DEFAULT_LABEL_PARAMS
from .features.interpretable_v2 import (
    build_candidate_feature_table,
    load_movie_data,
    merged_interpretable_config,
)
from .features.label_candidates_from_centroid_anchors import label_candidates_from_centroid_anchors
from .models.candidate_geometry_filter import build_geometry_context_from_movie_data
from .models.data import apply_candidate_filter
from .models.evaluate import score_and_rank
from .models.feature_sets import DEFAULT_PIPELINE_FEATURE_SET, get_feature_set
from .models.rankers import model_uses_c_tuning
from .models.train import train_final_model
from .types import MotherAssignmentInputs
from .validation.track_metrics import add_event_margins_all_events

try:
    from ...paths import resolve_mother_ranker_bundle_path
    from ...validation_paths import resolve_centroid_anchor_training_csv
except ImportError:  # ``python -m mother_assignment.*`` with PYTHONPATH=.../pipeline/lineages
    from pipeline.paths import resolve_mother_ranker_bundle_path
    from pipeline.validation_paths import resolve_centroid_anchor_training_csv


MODEL_PRESETS: dict[str, dict[str, str]] = {
    "extra_trees": {
        "model_name": "extra_trees",
        "feature_set": DEFAULT_PIPELINE_FEATURE_SET,
        "candidate_filter": "fair_adult_disk_pm1",
    },
    "unsupervised": {
        "model_name": "extra_trees",
        "feature_set": DEFAULT_PIPELINE_FEATURE_SET,
        "candidate_filter": "fair_adult_disk_pm1",
    },
    "pairwise_logreg": {
        "model_name": "pairwise_logreg",
        "feature_set": DEFAULT_PIPELINE_FEATURE_SET,
        "candidate_filter": "fair_adult_disk_pm1",
    },
    "supervised": {
        "model_name": "logreg_classifier",
        "feature_set": "full_v2",
        "candidate_filter": "fair_adult_disk_pm1",
    },
}


def _filter_candidates(
    features_df: pd.DataFrame,
    candidate_filter: str,
    *,
    data: Any | None = None,
) -> pd.DataFrame:
    if candidate_filter == "none":
        return features_df
    geo: dict[str, Any] = {}
    if data is not None:
        geo["geometry_context"] = build_geometry_context_from_movie_data(data)
    return apply_candidate_filter(features_df, candidate_filter, **geo)


@dataclass
class MotherAssignmentConfig:
    """Interpretable-feature mother assignment settings for Step 6."""

    max_candidates: int = 8
    min_age_frames: int = 10
    mother_birth_frames: int = 4
    candidate_generation_mode: str = "nearest_bud_site"
    candidate_frame_pad: int = 2
    mother_candidate_band_dilation_iters: int = 10
    mother_candidate_band_scale_from_bud_equivalent_radius: bool = False
    mother_candidate_band_dilation_cap_iters: int = 64
    bud_motion_future_frames: int = 3
    candidate_parallel_workers: int = 4
    model_bundle_path: str | None = None
    pretrained_bundles_dir: str | None = None
    pipeline_mode: str = "inference"
    mother_model_type: str = "extra_trees"
    model_name: str | None = None
    feature_set: str | None = None
    candidate_filter: str | None = None
    seed: int = 7
    max_iter: int = 100000
    class_weight: str | None = "balanced"
    C_values: list[float] = field(default_factory=lambda: [0.001, 0.01, 0.1, 1.0, 10.0])


def _resolve_model_settings(config: MotherAssignmentConfig) -> dict[str, str]:
    """Resolve model name, feature set, and candidate filter from config/preset defaults."""
    preset_key = str(config.mother_model_type).strip().lower()
    preset = MODEL_PRESETS.get(preset_key, {})
    return {
        "model_name": str(config.model_name or preset.get("model_name") or preset_key),
        "feature_set": str(
            config.feature_set or preset.get("feature_set") or DEFAULT_PIPELINE_FEATURE_SET
        ),
        "candidate_filter": str(
            config.candidate_filter or preset.get("candidate_filter") or "fair_adult_disk_pm1"
        ),
    }


def _resolve_bundle_path(
    config: MotherAssignmentConfig,
    output_dir: Path,
    *,
    model_name: str,
) -> Path:
    """Resolve bundle path for train/inference mode using pipeline path conventions."""
    return resolve_mother_ranker_bundle_path(
        model_name=model_name,
        output_dir=output_dir,
        explicit_path=config.model_bundle_path,
        pretrained_bundles_dir=config.pretrained_bundles_dir,
        pipeline_mode=config.pipeline_mode,
    )


def _infer_movie_name(inputs: MotherAssignmentInputs) -> str:
    """Infer stable movie identifier from the bud-regions parent directory."""
    eval_dir = Path(inputs.bud_regions_csv).parent.parent
    stem = eval_dir.name
    if stem.startswith("eval_"):
        return stem[len("eval_") :]
    return stem.replace(".", "_")


def _resolve_manual_csv(inputs: MotherAssignmentInputs, output_dir: Path, *, mode: str) -> Path | None:
    """Training-only manual labels; inference does not load validation CSVs."""
    if str(mode).strip().lower() != "train":
        return None
    path = resolve_centroid_anchor_training_csv(output_dir.parent, override=None)
    if path is None or not path.exists():
        raise FileNotFoundError(
            "Training mode requires ROI anchors under <eval_dir>/validation/. "
            "Expected bud_mother_rois_propagated_long.csv or anchored_mother_roi_long.csv."
        )
    return path


def _build_runtime_config(
    config: MotherAssignmentConfig,
    inputs: MotherAssignmentInputs,
) -> dict[str, Any]:
    """Build runtime configuration dict consumed by feature extraction helpers."""
    return {
        "manual_event_col": "event_id",
        "manual_mother_col": "manual_mother_cell_id",
        "annotation_status_col": "annotation_status",
        "annotation_status_include": ["accepted_prediction", "candidate_override"],
        "manual_duplicate_keep": "last",
        "image_channel_index": int(inputs.image_channel_index),
        "candidate_generation": {
            "mode": str(config.candidate_generation_mode),
            "max_candidates": int(config.max_candidates),
            "min_age_frames": int(config.min_age_frames),
            "mother_birth_frames": int(config.mother_birth_frames),
            "candidate_frame_pad": int(config.candidate_frame_pad),
            "mother_candidate_band_dilation_iters": int(config.mother_candidate_band_dilation_iters),
            "mother_candidate_band_scale_from_bud_equivalent_radius": bool(
                config.mother_candidate_band_scale_from_bud_equivalent_radius
            ),
            "mother_candidate_band_dilation_cap_iters": int(
                config.mother_candidate_band_dilation_cap_iters
            ),
            "bud_motion_future_frames": int(config.bud_motion_future_frames),
        },
        "feature_build": {
            "drop_missing_manual_candidates": False,
            "candidate_parallel_workers": int(config.candidate_parallel_workers),
        },
        "interpretable_features": {
            "force_include_manual_mother": False,
        },
    }


def _build_movie_cfg(inputs: MotherAssignmentInputs, manual_csv: Path | None) -> dict[str, str]:
    """Build per-movie file-path configuration for feature extraction."""
    movie_cfg = {
        "bud_regions_csv": str(inputs.bud_regions_csv),
        "bud_masks_npz": str(inputs.bud_masks_npz),
        "cell_regions_csv": str(inputs.cell_regions_csv),
        "cell_masks_npz": str(inputs.cell_masks_npz),
    }
    if inputs.image_movie_tif:
        movie_cfg["image_movie_tif"] = str(inputs.image_movie_tif)
    if manual_csv is not None:
        movie_cfg["manual_csv"] = str(manual_csv)
    return movie_cfg


def _apply_anchor_labels_to_features(
    features_df: pd.DataFrame,
    *,
    movie: str,
    anchor_csv: Path,
    inputs: MotherAssignmentInputs,
) -> pd.DataFrame:
    """Project ROI anchor labels onto an unlabelled candidate feature table."""
    label_kwargs = {
        key: DEFAULT_LABEL_PARAMS[key]
        for key in (
            "bud_match_radius_px",
            "mother_match_radius_px",
            "temporal_tolerance_frames",
            "segmentation_frame_offset",
            "drop_unmatched_anchors",
            "require_mother_within_radius",
            "min_mother_roi_overlap_fraction_cell",
            "min_mother_roi_overlap_fraction_roi",
            "mother_overlap_scan_propagated_frames",
        )
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        cand_path = Path(tmpdir) / "candidates.csv"
        out_path = Path(tmpdir) / "labelled.csv"
        features_df.to_csv(cand_path, index=False)
        label_candidates_from_centroid_anchors(
            anchors_csv=anchor_csv,
            candidates_csv=cand_path,
            bud_regions_csv=inputs.bud_regions_csv,
            bud_masks_npz=inputs.bud_masks_npz,
            cell_regions_csv=inputs.cell_regions_csv,
            cell_masks_npz=inputs.cell_masks_npz,
            out_csv=out_path,
            movie=movie,
            **label_kwargs,
        )
        return pd.read_csv(out_path)


def _build_predictions_table(ranked_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse ranked candidates to one prediction row per event (winner + margin)."""
    events = add_event_margins_all_events(ranked_df)
    if events.empty:
        return pd.DataFrame(
            columns=[
                "movie",
                "event_id",
                "predicted_mother_cell_id",
                "model_score",
                "top1_minus_top2_margin",
                "confidence_bin",
                "n_mother_candidates",
            ]
        )

    winners = ranked_df.loc[ranked_df["pred_rank"] == 1].copy()
    pred = winners.rename(columns={"candidate_cell_id": "predicted_mother_cell_id"})
    pred = pred.rename(columns={"model_score": "model_score"})
    merge_cols = [
        "movie",
        "event_id",
        "predicted_mother_cell_id",
        "top1_minus_top2_margin",
        "confidence_bin",
        "n_candidates",
    ]
    event_cols = events[[c for c in merge_cols if c in events.columns]].copy()
    event_cols = event_cols.rename(columns={"n_candidates": "n_mother_candidates"})
    pred = pred.merge(
        event_cols,
        on=["movie", "event_id", "predicted_mother_cell_id"],
        how="left",
    )
    keep = [
        c
        for c in [
            "movie",
            "event_id",
            "predicted_mother_cell_id",
            "model_score",
            "top1_minus_top2_margin",
            "confidence_bin",
            "n_mother_candidates",
            "pred_rank",
            "candidate_generation_rank",
        ]
        if c in pred.columns
    ]
    return pred[keep].drop_duplicates(subset=["movie", "event_id"], keep="first").reset_index(drop=True)


def _train_and_save_bundle(
    features_df: pd.DataFrame,
    *,
    model_name: str,
    feature_set: str,
    candidate_filter: str,
    bundle_path: Path,
    seed: int,
    max_iter: int,
    class_weight: str | None,
    C_values: list[float],
    data: Any | None = None,
) -> dict[str, Any]:
    """Train a final ranker from labelled rows and persist a joblib model bundle."""
    from mother_assignment.models.feature_normalization import (
        NORMALIZED_FEATURE_SET_THESIS13,
        resolve_normalized_allowlist,
    )

    filtered = _filter_candidates(features_df, candidate_filter, data=data)
    labelled = filtered[filtered["event_has_manual"] == 1].copy()
    if labelled.empty:
        raise ValueError(
            "Training mode requires ROI-anchor labels under <eval_dir>/validation/ "
            "(bud_mother_rois_propagated_long.csv or anchored_mother_roi_long.csv)."
        )
    if labelled["is_manual_mother"].nunique() < 2:
        raise ValueError("Training labels must contain both positive and negative candidate rows.")

    final_C = float(C_values[len(C_values) // 2])
    if not model_uses_c_tuning(model_name):
        final_C = float(C_values[0])

    stored_feature_set = NORMALIZED_FEATURE_SET_THESIS13
    if model_name == "pairwise_logreg":
        from pipeline.experiments.crop_detail_threshold.normalized_pairwise_ranker import (
            NormalizedPairwiseLogisticRanker,
        )

        allowlist = resolve_normalized_allowlist(stored_feature_set, filtered)
        ranker = NormalizedPairwiseLogisticRanker(
            C=final_C,
            seed=seed,
            max_iter=max_iter,
            feature_allowlist=allowlist,
        )
        ranker.fit(labelled)
        feature_cols = list(ranker.feature_cols)
    else:
        raw_cols = get_feature_set(feature_set, filtered.columns)
        ranker = train_final_model(
            filtered,
            raw_cols,
            model_name=model_name,
            C=final_C,
            seed=seed,
            max_iter=max_iter,
            class_weight=class_weight,
        )
        feature_cols = list(getattr(ranker, "feature_cols", raw_cols))

    bundle = {
        "ranker": ranker,
        "model": model_name,
        "feature_set": stored_feature_set,
        "feature_columns": feature_cols,
        "candidate_filter": candidate_filter,
        "C": final_C,
        "seed": seed,
        "max_iter": max_iter,
        "class_weight": class_weight,
    }
    if model_name in {"extra_trees", "extra_trees_normalized", "pairwise_logreg"}:
        bundle["normalized_feature_set"] = stored_feature_set
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, bundle_path)
    return bundle


def run_mother_assignment(
    inputs: MotherAssignmentInputs,
    output_dir: str | Path,
    config: MotherAssignmentConfig | None = None,
    **overrides: Any,
):
    """Run the end-to-end mother-assignment stage and write all output artifacts.

    Inputs are movie-level paths and parent-event rows. Output is a dictionary of
    DataFrames/paths including assignments, predictions, candidate scores, and
    generated metadata.
    """
    cfg = config if config is not None else MotherAssignmentConfig()
    if overrides:
        cfg = MotherAssignmentConfig(**{**cfg.__dict__, **overrides})

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    settings = _resolve_model_settings(cfg)
    mode = str(cfg.pipeline_mode).strip().lower()
    anchor_csv = _resolve_manual_csv(inputs, out_dir, mode=mode)

    runtime_cfg = _build_runtime_config(cfg, inputs)
    interp_cfg = merged_interpretable_config(runtime_cfg)
    movie_name = _infer_movie_name(inputs)
    movie_cfg = _build_movie_cfg(inputs, manual_csv=None)

    data = load_movie_data(movie_name, movie_cfg, runtime_cfg)
    features_df = build_candidate_feature_table(data, runtime_cfg, interp_cfg)
    if mode == "train":
        if anchor_csv is None:
            raise FileNotFoundError(
                "Training mode requires ROI anchors under <eval_dir>/validation/. "
                "Expected bud_mother_rois_propagated_long.csv or anchored_mother_roi_long.csv."
            )
        features_df = _apply_anchor_labels_to_features(
            features_df,
            movie=movie_name,
            anchor_csv=anchor_csv,
            inputs=inputs,
        )
    features_df.to_csv(out_dir / "interpretable_candidates.csv", index=False)

    bundle_path = _resolve_bundle_path(cfg, out_dir, model_name=settings["model_name"])
    if mode == "train":
        _train_and_save_bundle(
            features_df,
            model_name=settings["model_name"],
            feature_set=settings["feature_set"],
            candidate_filter=settings["candidate_filter"],
            bundle_path=bundle_path,
            seed=int(cfg.seed),
            max_iter=int(cfg.max_iter),
            class_weight=cfg.class_weight,
            C_values=list(cfg.C_values),
            data=data,
        )

    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Mother assignment bundle not found at {bundle_path}. "
            "Expected a pretrained bundle under "
            f"{settings['model_name']}/ or {settings['model_name']}_lomo/ "
            "in the experiment directory (or set lineage.pretrained_bundles_dir / "
            "lineage.model_bundle_path), or run with mode=train when manual labels "
            "are available."
        )

    bundle = load_model_bundle(bundle_path)
    ranker = bundle["ranker"]
    feature_cols = list(bundle.get("feature_columns") or bundle.get("feature_cols") or [])
    candidate_filter = str(bundle.get("candidate_filter", settings["candidate_filter"]))
    model_name = str(bundle.get("model", settings["model_name"]))

    filtered = _filter_candidates(features_df, candidate_filter, data=data)
    from pipeline.experiments.crop_detail_threshold.train_standard_model_bundles import (
        score_with_ranker,
    )

    ranked_df = score_with_ranker(
        filtered,
        ranker,
        feature_cols,
        model_type=model_name,
    )
    ranked_df["local_is_winner"] = ranked_df["pred_rank"] == 1

    parent_df = pd.read_csv(inputs.parent_events_csv)
    assignments_df = build_bud_parent_assignments(parent_df, ranked_df)
    pred_df = _build_predictions_table(ranked_df)
    cues_long_df = build_mother_candidate_cues_long(ranked_df)

    ranked_df.to_csv(out_dir / "local_scored_candidates.csv", index=False)
    features_df.to_csv(out_dir / "mother_candidate_features.csv", index=False)
    pred_df.to_csv(out_dir / "mother_assignment_predictions.csv", index=False)
    assignments_df.to_csv(out_dir / "bud_parent_assignments.csv", index=False)
    cues_long_df.to_csv(out_dir / "mother_candidate_cues_long.csv", index=False)

    metadata = {
        "movie": movie_name,
        "model_name": settings["model_name"],
        "feature_set": bundle.get("feature_set", settings["feature_set"]),
        "candidate_filter": candidate_filter,
        "bundle_path": str(bundle_path),
        "pipeline_mode": mode,
    }
    (out_dir / "mother_assignment_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    return {
        "parent_df": parent_df,
        "candidate_df": features_df,
        "features_df": features_df,
        "predictions_df": pred_df,
        "local_scored_df": ranked_df,
        "assignments_df": assignments_df,
        "long_df": cues_long_df,
        "bundle_path": str(bundle_path),
    }
