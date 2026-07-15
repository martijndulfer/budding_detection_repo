"""Step 8 validation: budding annotation matching + mother-ranker scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .compare_annotations_to_tracks import run_step8_budding_annotation_validation
from .daughter_roi_validation import run_step8_daughter_roi_validation
from .config import Step8Config
from .pipeline_cascade import PipelineCascade, STEP_VALIDATION
from .step8_mother_ranker_validation import run_step8_mother_ranker_validation
from .validation_paths import (
    resolve_bud_masks_npz,
    resolve_bud_regions_csv,
    resolve_cell_regions_csv,
    resolve_centroid_anchor_training_csv,
    resolve_lineage_candidates_csv,
    resolve_manual_bud_events_csv,
    resolve_manual_mother_scores_csv,
    resolve_pipeline_bud_events_csv,
)

STEP8_DIRNAME = "step8_validation"
_LEGACY_STEP8_DIRNAME = "step8_mother_ranker_validation"


@dataclass(frozen=True)
class Step8ValidationPlan:
    """Execution plan for Step 8 including cache paths and which checks must run."""
    step8_dir: Path
    cached: dict[str, Any]
    run_mother_ranker: bool
    run_budding: bool
    run_daughter: bool
    manual_scores_csv: Path
    manual_buds_csv: Path
    pipeline_bud_events_csv: Path

    @property
    def fully_skipped(self) -> bool:
        return not self.run_mother_ranker and not self.run_budding and not self.run_daughter


def step8_output_dir(eval_dir: str | Path) -> Path:
    """Return canonical Step 8 output directory under one movie eval folder."""
    return Path(eval_dir) / STEP8_DIRNAME


def _legacy_step8_output_dir(eval_dir: str | Path) -> Path:
    """Return legacy Step 8 output directory kept for backward compatibility."""
    return Path(eval_dir) / _LEGACY_STEP8_DIRNAME


def _resolve_step8_work_dir(eval_dir: str | Path) -> Path:
    """Prefer the new step8 dir; fall back to legacy only when it already has outputs."""
    eval_dir = Path(eval_dir)
    new_dir = step8_output_dir(eval_dir)
    legacy_dir = _legacy_step8_output_dir(eval_dir)
    if new_dir.exists() or not legacy_dir.exists():
        return new_dir
    return legacy_dir


def cached_step8_outputs(step8_dir: str | Path) -> dict[str, Any]:
    """Return expected Step 8 artifact paths under ``step8_dir``."""
    root = Path(step8_dir)
    return {
        "summary_json": root / "step8_mother_ranker_validation_summary.json",
        "summary_csv": root / "step8_mother_ranker_validation_summary.csv",
        "validation_predictions_scored_csv": root / "validation_predictions_scored.csv",
        "failure_histogram_by_frame_bin_csv": root / "failure_histogram_by_frame_bin.csv",
        "failure_histogram_by_mother_candidate_count_csv": root
        / "failure_histogram_by_mother_candidate_count.csv",
        "manual_mother_anchor_overlay_dir": root / "manual_mother_anchor_pair_overlays",
        "manual_mother_anchor_overlay_index_csv": root / "manual_mother_anchor_pair_overlays.csv",
        "manual_candidate_track_link_visuals_dir": root / "manual_candidate_track_links",
        "manual_candidate_track_link_index_csv": root / "manual_candidate_track_links.csv",
        "budding_validation_summary_json": root / "step8_budding_annotation_validation_summary.json",
        "budding_validation_summary_csv": root / "step8_budding_annotation_validation_summary.csv",
        "budding_annotation_matches_csv": root / "step8_budding_annotation_matches.csv",
        "daughter_validation_summary_json": root / "step8_daughter_roi_validation_summary.json",
        "daughter_validation_summary_csv": root / "step8_daughter_roi_validation_summary.csv",
        "daughter_validation_details_csv": root / "step8_daughter_roi_validation_details.csv",
        "per_mother_track_metrics_csv": root / "per_mother_track_metrics.csv",
        "event_margin_confidence_csv": root / "event_margin_confidence.csv",
        "margin_calibration_csv": root / "margin_calibration.csv",
        "track_confidence_summary_json": root / "track_confidence_summary.json",
    }


def _step8_artifact_exists(eval_dir: Path, relative_name: str) -> bool:
    """True when artifact exists in either canonical or legacy Step-8 directory."""
    for subdir in (STEP8_DIRNAME, _LEGACY_STEP8_DIRNAME):
        if (eval_dir / subdir / relative_name).exists():
            return True
    return False


def plan_step8_validation(
    *,
    eval_dir: str | Path,
    step8_cfg: Step8Config,
    cascade: PipelineCascade,
) -> Step8ValidationPlan:
    """Decide which Step 8 sub-validations to run based on cache + cascade."""
    eval_dir = Path(eval_dir)
    step8_dir = _resolve_step8_work_dir(eval_dir)
    cached = cached_step8_outputs(step8_dir)
    return Step8ValidationPlan(
        step8_dir=step8_dir,
        cached=cached,
        run_mother_ranker=not cascade.should_skip(
            STEP_VALIDATION,
            _step8_artifact_exists(eval_dir, "step8_mother_ranker_validation_summary.json"),
        ),
        run_budding=not cascade.should_skip(
            STEP_VALIDATION,
            _step8_artifact_exists(eval_dir, "step8_budding_annotation_validation_summary.json"),
        ),
        run_daughter=not cascade.should_skip(
            STEP_VALIDATION,
            _step8_artifact_exists(eval_dir, "step8_daughter_roi_validation_summary.json"),
        ),
        manual_scores_csv=resolve_manual_mother_scores_csv(
            eval_dir, step8_cfg.manual_scores_csv
        ),
        manual_buds_csv=resolve_manual_bud_events_csv(eval_dir, step8_cfg.manual_buds_csv),
        pipeline_bud_events_csv=resolve_pipeline_bud_events_csv(
            eval_dir, step8_cfg.pipeline_bud_events_csv
        ),
    )


def _cached_mother_ranker_outputs(cached: dict[str, Any]) -> dict[str, Any]:
    """Select only mother-ranker artifact paths from cached Step-8 outputs map."""
    return {
        k: cached[k]
        for k in cached
        if k.startswith(("summary_", "validation_", "failure_", "manual_"))
    }


def execute_step8_validation(
    plan: Step8ValidationPlan,
    *,
    input_name: str,
    lineage_dir: str | Path,
    step8_cfg: Step8Config,
    input_movie: str | Path | None = None,
) -> dict[str, Any]:
    """Run planned Step 8 sub-validations and return combined output paths."""
    if plan.fully_skipped:
        return dict(plan.cached)

    step8_dir = step8_output_dir(Path(plan.step8_dir).parent)
    step8_dir.mkdir(parents=True, exist_ok=True)

    lineage_dir = Path(lineage_dir)
    outputs: dict[str, Any] = {}
    if plan.run_mother_ranker:
        eval_root = Path(plan.step8_dir).parent
        outputs = run_step8_mother_ranker_validation(
            input_name=input_name,
            mother_assignment_predictions_csv=lineage_dir / "mother_assignment_predictions.csv",
            mother_candidate_features_csv=lineage_dir / "mother_candidate_features.csv",
            output_dir=step8_dir,
            manual_scores_csv=plan.manual_scores_csv,
            pipeline_bud_events_csv=plan.pipeline_bud_events_csv,
            cell_regions_csv=resolve_cell_regions_csv(eval_root),
            bud_regions_csv=eval_root / "annotations" / "regions.csv",
            bud_masks_npz=eval_root / "budding_regions" / "budding_regions_detection_masks.npz",
            cell_masks_npz=eval_root / "segmentation" / "cell_detection_masks.npz",
            bud_match_max_dist=step8_cfg.bud_match_max_dist,
            bud_match_max_dt=step8_cfg.bud_match_max_dt,
            input_movie_tif=input_movie,
            local_scored_candidates_csv=lineage_dir / "local_scored_candidates.csv",
        )
    else:
        outputs = _cached_mother_ranker_outputs(plan.cached)

    if plan.run_budding:
        eval_root = Path(plan.step8_dir).parent
        candidates_csv = None
        for override in (
            lineage_dir / "interpretable_candidates_unlabelled.csv",
            lineage_dir / "interpretable_candidates.csv",
            lineage_dir / "mother_candidate_features.csv",
        ):
            candidates_csv = resolve_lineage_candidates_csv(eval_root, override=override)
            if candidates_csv is not None:
                break
        if candidates_csv is None:
            candidates_csv = resolve_lineage_candidates_csv(eval_root)
        outputs.update(
            run_step8_budding_annotation_validation(
                input_name=input_name,
                manual_buds_csv=plan.manual_buds_csv,
                pipeline_bud_events_csv=plan.pipeline_bud_events_csv,
                output_dir=step8_dir,
                max_dist=step8_cfg.bud_match_max_dist,
                max_dt=step8_cfg.bud_match_max_dt,
                eval_dir=eval_root,
                anchors_csv=resolve_centroid_anchor_training_csv(eval_root),
                candidates_csv=candidates_csv,
                bud_regions_csv=resolve_bud_regions_csv(eval_root),
                bud_masks_npz=resolve_bud_masks_npz(eval_root),
            )
        )
    else:
        outputs.update(
            {
                "budding_validation_summary_json": plan.cached["budding_validation_summary_json"],
                "budding_validation_summary_csv": plan.cached["budding_validation_summary_csv"],
                "budding_annotation_matches_csv": plan.cached["budding_annotation_matches_csv"],
            }
        )

    if plan.run_daughter:
        eval_root = Path(plan.step8_dir).parent
        candidates_csv = None
        for override in (
            lineage_dir / "interpretable_candidates_unlabelled.csv",
            lineage_dir / "interpretable_candidates.csv",
            lineage_dir / "mother_candidate_features.csv",
        ):
            candidates_csv = resolve_lineage_candidates_csv(eval_root, override=override)
            if candidates_csv is not None:
                break
        if candidates_csv is None:
            candidates_csv = resolve_lineage_candidates_csv(eval_root)
        outputs.update(
            run_step8_daughter_roi_validation(
                input_name=input_name,
                anchors_csv=resolve_centroid_anchor_training_csv(eval_root),
                candidates_csv=candidates_csv,
                bud_regions_csv=resolve_bud_regions_csv(eval_root),
                bud_masks_npz=resolve_bud_masks_npz(eval_root),
                cell_regions_csv=resolve_cell_regions_csv(eval_root),
                cell_masks_npz=eval_root / "segmentation" / "cell_detection_masks.npz",
                bud_parent_assignments_csv=lineage_dir / "bud_parent_assignments.csv",
                output_dir=step8_dir,
            )
        )
    else:
        outputs.update(
            {
                "daughter_validation_summary_json": plan.cached["daughter_validation_summary_json"],
                "daughter_validation_summary_csv": plan.cached["daughter_validation_summary_csv"],
                "daughter_validation_details_csv": plan.cached["daughter_validation_details_csv"],
            }
        )
    return outputs


def merge_step8_results(results: dict[str, str], step8_out: dict[str, Any]) -> None:
    """Add standard Step 8 result keys to a pipeline results dict."""
    out = {key: str(value) for key, value in step8_out.items()}
    results["step8_validation_summary_json"] = out["summary_json"]
    results["step8_validation_summary_csv"] = out["summary_csv"]
    results["step8_validation_predictions_scored_csv"] = out["validation_predictions_scored_csv"]
    results["step8_failure_histogram_by_frame_bin_csv"] = out["failure_histogram_by_frame_bin_csv"]
    results["step8_failure_histogram_by_mother_candidate_count_csv"] = out[
        "failure_histogram_by_mother_candidate_count_csv"
    ]
    results["step8_manual_mother_anchor_overlay_dir"] = out["manual_mother_anchor_overlay_dir"]
    results["step8_manual_mother_anchor_overlay_index_csv"] = out[
        "manual_mother_anchor_overlay_index_csv"
    ]
    results["step8_manual_candidate_track_link_visuals_dir"] = out[
        "manual_candidate_track_link_visuals_dir"
    ]
    results["step8_manual_candidate_track_link_index_csv"] = out[
        "manual_candidate_track_link_index_csv"
    ]
    results["step8_budding_validation_summary_json"] = out["budding_validation_summary_json"]
    results["step8_budding_validation_summary_csv"] = out["budding_validation_summary_csv"]
    results["step8_budding_annotation_matches_csv"] = out["budding_annotation_matches_csv"]
    results["step8_daughter_validation_summary_json"] = out["daughter_validation_summary_json"]
    results["step8_daughter_validation_summary_csv"] = out["daughter_validation_summary_csv"]
    results["step8_daughter_validation_details_csv"] = out["daughter_validation_details_csv"]
    if "per_mother_track_metrics_csv" in out:
        results["step8_per_mother_track_metrics_csv"] = out["per_mother_track_metrics_csv"]
    if "track_confidence_summary_json" in out:
        results["step8_track_confidence_summary_json"] = out["track_confidence_summary_json"]
