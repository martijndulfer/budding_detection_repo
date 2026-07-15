"""Orchestrate thesis results suite across crop_detail x track_version conditions.

Evaluates a 3×2 grid (baseline / crop_otsu / crop_percentile × unmerged / merged)
with seven model families under LOMO held-out inference (``holdout_k=1``).

Headline thesis metrics use ``crop_percentile`` / merged /
``pseudo_extra_trees_q50`` or ``q75``. Production bud pipeline defaults to
post-track ``crop_otsu`` (see ``configs/pipeline_config_delta_1_base.yaml``).
"""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from pipeline.paths import expand_path

from .bud_recall import ensure_condition_bud_recall, load_pooled_bud_recall
from .config import ThesisResultsConfig, load_thesis_config, write_resolved_config
from .disk_utils import maybe_prune_training_bundles
from .discovery import ConditionInputs, discover_condition_inputs, stage_condition_inputs
from .candidate_loading import condition_candidate_recall_stats, suite_required_feature_sets
from .experiment import write_experiment_provenance, write_reproduce_script
from .figures import write_condition_figures
from .inference import (
    build_event_predictions,
    run_heldout_inference,
    run_production_bundle_inference,
)
from .metrics import write_condition_metrics
from .event_matching import write_hungarian_outputs
from .intervals import load_condition_bud_event_spans, write_interval_metrics
from .pipeline_metrics import write_pipeline_metrics
from .model_comparison import aggregate_suite_per_model_results, write_per_model_results
from .report import write_condition_report, write_suite_report
from .slurm_prepare import resolve_manifest
from .track_metrics import write_cell_track_metrics
from .train_schedules import (
    train_combinatorial_for_family,
    train_full_all_detected,
    train_full_all_detected_for_family,
)

logger = logging.getLogger(__name__)


def _suite_crop_run_root(cfg: ThesisResultsConfig) -> Path | None:
    if not cfg.data.crop_run_root:
        return None
    expanded = expand_path(cfg.data.crop_run_root)
    return Path(expanded) if expanded else None


@dataclass(frozen=True)
class JobSpec:
    crop_detail: str
    track_version: str
    model_family: str
    training_regime: str
    split_id: Optional[str] = None

    @property
    def job_id(self) -> str:
        base = f"{self.crop_detail}__{self.track_version}__{self.model_family}__{self.training_regime}"
        if self.split_id:
            return f"{base}__{self.split_id}"
        return base


def plan_jobs(cfg: ThesisResultsConfig, *, max_combinations: Optional[int] = None) -> List[JobSpec]:
    jobs: List[JobSpec] = []
    families = cfg.model_families
    for crop_detail in cfg.resolved_crop_roots():
        for track_version in cfg.data.track_versions:
            for family in families:
                for regime in cfg.training.regimes:
                    if regime == "combinatorial_holdout_all_detected":
                        from mother_assignment.experiments.splits import heldout_combinations

                        combos = heldout_combinations(
                            cfg.data.movies,
                            cfg.training.combinatorial.min_heldout,
                            cfg.training.combinatorial.max_heldout,
                        )
                        if max_combinations is not None:
                            combos = combos[: int(max_combinations)]
                        for combo in combos:
                            split_id = f"holdout_{len(combo)}__{'+'.join(combo)}"
                            jobs.append(
                                JobSpec(
                                    crop_detail=crop_detail,
                                    track_version=track_version,
                                    model_family=family.id,
                                    training_regime=regime,
                                    split_id=split_id,
                                )
                            )
                    else:
                        jobs.append(
                            JobSpec(
                                crop_detail=crop_detail,
                                track_version=track_version,
                                model_family=family.id,
                                training_regime=regime,
                            )
                        )
    return jobs


def _condition_dir(suite_out: Path, crop_detail: str, track_version: str) -> Path:
    crop_label = crop_detail if crop_detail.startswith("crop_") else f"crop_{crop_detail}"
    return suite_out / crop_label / f"tracks_{track_version}"


def _is_complete(marker: Path) -> bool:
    return marker.is_file()


def _append_manifest_row(manifest_path: Path, row: Dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not manifest_path.is_file()
    with manifest_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _model_dir(cond_dir: Path, model_family_id: str) -> Path:
    return cond_dir / "models" / model_family_id


def _nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _inference_complete(inference_dir: Path) -> bool:
    return _nonempty_file(inference_dir / "heldout_bundle_predictions.csv")


def _inference_matches_holdout_k(inference_dir: Path, primary_holdout_k: int) -> bool:
    summary_path = inference_dir / "heldout_bundle_pooled_summary.csv"
    if not summary_path.is_file():
        return False
    try:
        summary = pd.read_csv(summary_path)
    except Exception:
        return False
    if summary.empty or "primary_holdout_k" not in summary.columns:
        return False
    try:
        return int(summary["primary_holdout_k"].iloc[0]) == int(primary_holdout_k)
    except (TypeError, ValueError):
        return False


def _metrics_complete(metrics_dir: Path) -> bool:
    required = (
        "pooled_accuracy.csv",
        "hungarian_event_matching_summary.csv",
        "hungarian_event_matching_events.csv",
        "cell_track_metrics.csv",
        "budding_interval_summary.json",
    )
    return all(_nonempty_file(metrics_dir / name) for name in required)


def _model_family_complete(model_dir: Path) -> bool:
    return _inference_complete(model_dir / "inference") and _metrics_complete(
        model_dir / "metrics"
    )


def _interval_end_to_begin_missing(metrics_dir: Path) -> bool:
    summary_path = metrics_dir / "budding_interval_summary.json"
    if not summary_path.is_file():
        return True
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return True
    bb_n = int((summary.get("birth_to_birth") or {}).get("n", 0) or 0)
    eb_n = int((summary.get("end_to_begin") or {}).get("n", 0) or 0)
    return bb_n > 0 and eb_n == 0


def _condition_needs_metrics_refresh(cond_dir: Path, families: Sequence["ModelFamilySpec"]) -> bool:
    for family in families:
        model_dir = _model_dir(cond_dir, family.id)
        if not _model_family_complete(model_dir):
            return True
        if _interval_end_to_begin_missing(model_dir / "metrics"):
            return True
    return False


def _condition_needs_e2e_refresh(cond_dir: Path, families: Sequence["ModelFamilySpec"]) -> bool:
    bud_path = cond_dir / "metrics" / "bud_recall.csv"
    if load_pooled_bud_recall(bud_path) is None:
        return True
    for family in families:
        e2e_path = _model_dir(cond_dir, family.id) / "metrics" / "e2e_recall.csv"
        if not e2e_path.is_file() or e2e_path.stat().st_size == 0:
            return True
        try:
            e2e = pd.read_csv(e2e_path)
        except Exception:
            return True
        if e2e.empty or "e2e_top1" not in e2e.columns:
            return True
        if not pd.to_numeric(e2e["e2e_top1"], errors="coerce").apply(pd.notna).any():
            return True
    return False


def _combinatorial_training_complete(comb_out: Path) -> bool:
    if not _is_complete(comb_out / "heldout_combo_predictions.csv"):
        return False
    bundles_root = comb_out / "bundles_by_split"
    if not bundles_root.is_dir():
        return False
    return any(bundles_root.iterdir())


def _candidate_recall_details(recall: Dict[str, Any]) -> Dict[str, Any]:
    """Audit fields written alongside headline candidate recall."""
    keys = (
        "candidate_recall_anchor_shortlist",
        "candidate_recall_ranker_evaluable",
        "n_anchor_mother_in_shortlist",
        "n_anchor_bud_matched_evaluable",
        "n_anchor_mother_missing_from_candidates",
        "n_anchor_mother_labels_accepted",
    )
    return {k: recall[k] for k in keys if k in recall}


def _load_inference_tables(
    inference_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidate_pred = pd.read_csv(inference_dir / "heldout_bundle_predictions.csv")
    event_path = inference_dir / "heldout_bundle_event_predictions.csv"
    if _nonempty_file(event_path):
        event_pred = pd.read_csv(event_path)
    else:
        event_pred = build_event_predictions(candidate_pred)
    return candidate_pred, event_pred


def _write_model_family_outputs(
    cfg: ThesisResultsConfig,
    inputs: ConditionInputs,
    family: "ModelFamilySpec",
    *,
    model_dir: Path,
    inference_dir: Path,
    metrics_dir: Path,
    figures_dir: Path,
    panels_dir: Path,
    report_dir: Path,
    candidate_pred: pd.DataFrame,
    event_pred: pd.DataFrame,
    combo_summary: Optional[pd.DataFrame],
    movie_paths: Optional[Dict[str, Dict[str, str]]],
    run_manifest_path: Path,
    bud_recall: Optional[float],
    bud_event_spans: Optional[pd.DataFrame] = None,
) -> None:
    m = cfg.model
    crop_run_root = _suite_crop_run_root(cfg)
    recall = condition_candidate_recall_stats(
        inputs.candidates_csv,
        candidate_filter=m.candidate_filter,
        geometry_inputs=inputs,
        crop_run_root=crop_run_root,
        daughter_inference=m.daughter_inference,
    )

    write_condition_metrics(
        out_dir=metrics_dir,
        candidate_pred=candidate_pred,
        event_pred=event_pred,
        crop_detail=inputs.crop_detail,
        track_version=inputs.track_version,
        model=family.id,
        feature_set=family.effective_feature_set(),
        candidate_filter=m.candidate_filter,
        candidate_recall_value=float(recall.get("candidate_recall", float("nan"))),
        candidate_recall_details=_candidate_recall_details(recall),
        bud_recall=bud_recall,
    )

    write_pipeline_metrics(
        out_dir=metrics_dir,
        candidate_pred=candidate_pred,
        crop_detail=inputs.crop_detail,
        track_version=inputs.track_version,
        model=family.id,
        feature_set=family.effective_feature_set(),
        candidate_filter=m.candidate_filter,
        training_candidates_csv=inputs.candidates_csv,
        bud_recall=bud_recall,
        geometry_inputs=inputs,
        crop_run_root=crop_run_root,
        daughter_inference=m.daughter_inference,
    )

    if not candidate_pred.empty:
        write_hungarian_outputs(
            out_dir=metrics_dir,
            candidate_pred=candidate_pred,
            max_dt=cfg.figures.frame_tolerance,
            crop_detail=inputs.crop_detail,
            track_version=inputs.track_version,
            model=family.id,
            feature_set=family.effective_feature_set(),
            candidate_filter=m.candidate_filter,
        )
        write_interval_metrics(
            event_pred=event_pred,
            out_dir=metrics_dir,
            frame_interval_min=cfg.data.frame_interval_min,
            crop_detail=inputs.crop_detail,
            track_version=inputs.track_version,
            model=family.id,
            feature_set=family.effective_feature_set(),
            candidate_filter=m.candidate_filter,
            bud_event_spans=bud_event_spans,
        )

    write_cell_track_metrics(
        candidate_pred=candidate_pred,
        cell_regions_csv=inputs.cell_regions_csv,
        out_dir=metrics_dir,
        crop_detail=inputs.crop_detail,
        track_version=inputs.track_version,
        model=family.id,
        feature_set=family.effective_feature_set(),
        candidate_filter=m.candidate_filter,
    )

    acc = (
        pd.read_csv(metrics_dir / "per_movie_accuracy.csv")
        if (metrics_dir / "per_movie_accuracy.csv").is_file()
        else pd.DataFrame()
    )
    write_condition_figures(
        figures_dir=figures_dir,
        candidate_pred=candidate_pred,
        combo_summary=combo_summary,
        acc=acc,
        event_pred=event_pred,
        crop_detail=inputs.crop_detail,
        track_version=inputs.track_version,
        frame_interval_min=cfg.data.frame_interval_min,
        n_representative_cells=cfg.figures.n_representative_cells,
        dpi=cfg.figures.dpi,
    )

    from .lineage_tree import (
        build_lineage_context,
        model_lineage_figure_paths,
        write_model_lineage_tree_figures,
    )

    lineage_context = None
    if inputs.candidates_csv.is_file():
        try:
            lineage_context = build_lineage_context(
                candidates_csv=inputs.candidates_csv,
                geometry_inputs=inputs,
                crop_run_root=crop_run_root,
                daughter_inference=m.daughter_inference,
            )
        except Exception as exc:
            logger.warning(
                "Lineage context failed for %s / %s: %s",
                inputs.crop_detail,
                inputs.track_version,
                exc,
            )

    if lineage_context is not None:
        try:
            write_model_lineage_tree_figures(
                figures_dir=figures_dir,
                candidate_pred=candidate_pred,
                lineage_context=lineage_context,
                crop_detail=inputs.crop_detail,
                track_version=inputs.track_version,
                model_family=family.id,
                model_label=family.label,
                movies=cfg.data.movies,
                frame_interval_min=cfg.data.frame_interval_min,
                dpi=cfg.figures.dpi,
            )
        except Exception as exc:
            logger.warning(
                "Lineage tree figures failed for %s / %s / %s: %s",
                inputs.crop_detail,
                inputs.track_version,
                family.id,
                exc,
            )

    from . import panels

    panels.make_before_during_after_event_panels(
        None,
        None,
        None,
        event_pred,
        panels_dir,
        offsets=cfg.figures.before_during_after_offsets,
        movie_paths=movie_paths,
        n_examples=cfg.figures.event_panel_examples_per_condition,
        dpi=cfg.figures.dpi,
        cfg=cfg,
        condition=inputs,
    )
    panels.write_panel_montages_placeholder(panels_dir.parent)

    skipped = (
        pd.read_csv(inference_dir / "skipped_inference_jobs.csv")
        if (inference_dir / "skipped_inference_jobs.csv").is_file()
        else pd.DataFrame()
    )
    lineage_figure_paths = model_lineage_figure_paths(model_dir, cfg.data.movies)
    write_condition_report(
        report_dir=report_dir,
        crop_detail=inputs.crop_detail,
        track_version=inputs.track_version,
        model_family=family.id,
        model_label=family.label,
        acc=acc,
        skipped_jobs=skipped,
        metrics_dir=metrics_dir,
        figure_paths=[
            str(figures_dir / "representative_15_cell_raster.png"),
            str(figures_dir / "training_curve_accuracy_vs_training_data.png"),
            *lineage_figure_paths,
        ],
    )
    _append_manifest_row(
        run_manifest_path,
        {
            "job_id": f"{inputs.crop_detail}__{inputs.track_version}__{family.id}",
            "model_family": family.id,
            "status": "completed",
            "out_dir": str(model_dir),
            "finished_at": datetime.now(timezone.utc).isoformat(),
        },
    )


def _model_family_e2e_missing(metrics_dir: Path) -> bool:
    e2e_path = metrics_dir / "e2e_recall.csv"
    if not e2e_path.is_file() or e2e_path.stat().st_size == 0:
        return True
    try:
        e2e = pd.read_csv(e2e_path)
    except Exception:
        return True
    if e2e.empty or "e2e_top1" not in e2e.columns:
        return True
    return not pd.to_numeric(e2e["e2e_top1"], errors="coerce").apply(pd.notna).any(    )


def _refresh_model_family_metrics(
    cfg: ThesisResultsConfig,
    inputs: ConditionInputs,
    family: "ModelFamilySpec",
    *,
    model_dir: Path,
    inference_dir: Path,
    metrics_dir: Path,
    bud_recall: Optional[float],
    bud_event_spans: Optional[pd.DataFrame] = None,
) -> None:
    """Recompute bud-chain and track metrics from saved inference tables."""
    if not _inference_complete(inference_dir):
        logger.warning("Skipping metrics refresh (no inference): %s", model_dir)
        return

    candidate_pred, event_pred = _load_inference_tables(inference_dir)
    m = cfg.model
    crop_run_root = _suite_crop_run_root(cfg)
    recall = condition_candidate_recall_stats(
        inputs.candidates_csv,
        candidate_filter=m.candidate_filter,
        geometry_inputs=inputs,
        crop_run_root=crop_run_root,
        daughter_inference=m.daughter_inference,
    )

    write_condition_metrics(
        out_dir=metrics_dir,
        candidate_pred=candidate_pred,
        event_pred=event_pred,
        crop_detail=inputs.crop_detail,
        track_version=inputs.track_version,
        model=family.id,
        feature_set=family.effective_feature_set(),
        candidate_filter=m.candidate_filter,
        candidate_recall_value=float(recall.get("candidate_recall", float("nan"))),
        candidate_recall_details=_candidate_recall_details(recall),
        bud_recall=bud_recall,
    )
    write_pipeline_metrics(
        out_dir=metrics_dir,
        candidate_pred=candidate_pred,
        crop_detail=inputs.crop_detail,
        track_version=inputs.track_version,
        model=family.id,
        feature_set=family.effective_feature_set(),
        candidate_filter=m.candidate_filter,
        training_candidates_csv=inputs.candidates_csv,
        bud_recall=bud_recall,
        geometry_inputs=inputs,
        crop_run_root=crop_run_root,
        daughter_inference=m.daughter_inference,
    )
    if not candidate_pred.empty:
        write_hungarian_outputs(
            out_dir=metrics_dir,
            candidate_pred=candidate_pred,
            max_dt=cfg.figures.frame_tolerance,
            crop_detail=inputs.crop_detail,
            track_version=inputs.track_version,
            model=family.id,
            feature_set=family.effective_feature_set(),
            candidate_filter=m.candidate_filter,
        )
        write_interval_metrics(
            event_pred=event_pred,
            out_dir=metrics_dir,
            frame_interval_min=cfg.data.frame_interval_min,
            crop_detail=inputs.crop_detail,
            track_version=inputs.track_version,
            model=family.id,
            feature_set=family.effective_feature_set(),
            candidate_filter=m.candidate_filter,
            bud_event_spans=bud_event_spans,
        )
    write_cell_track_metrics(
        candidate_pred=candidate_pred,
        cell_regions_csv=inputs.cell_regions_csv,
        out_dir=metrics_dir,
        crop_detail=inputs.crop_detail,
        track_version=inputs.track_version,
        model=family.id,
        feature_set=family.effective_feature_set(),
        candidate_filter=m.candidate_filter,
    )


def _discover_staged_condition_inputs(
    cfg: ThesisResultsConfig,
    *,
    crop_detail: str,
    track_version: str,
    experiment_root: Path,
) -> Optional[ConditionInputs]:
    features_build_dir = experiment_root / "inputs" / "built_features"
    inputs = discover_condition_inputs(
        cfg,
        crop_detail=crop_detail,
        track_version=track_version,
        features_build_dir=features_build_dir if features_build_dir.is_dir() else None,
    )
    if inputs is None:
        return None
    if cfg.stage_inputs != "none":
        inputs = stage_condition_inputs(
            inputs,
            experiment_root / "inputs" / "staged",
            cfg.stage_inputs,
        )
    return inputs


def refresh_e2e_metrics(
    cfg: ThesisResultsConfig,
    *,
    suite_out: Path,
    only_crop_detail: Optional[str] = None,
    only_track_version: Optional[str] = None,
) -> None:
    """Recompute budding recall, e2e, Hungarian, and cell-track metrics from saved inference."""
    suite_out = Path(suite_out)
    experiment_root = suite_out.parent
    crop_details = list(cfg.resolved_crop_roots().keys())
    track_versions = list(cfg.data.track_versions.keys())
    if only_crop_detail:
        crop_details = [only_crop_detail]
    if only_track_version:
        track_versions = [only_track_version]

    for crop_detail in crop_details:
        for track_version in track_versions:
            cond_dir = _condition_dir(suite_out, crop_detail, track_version)
            if not cond_dir.is_dir():
                continue
            inputs = _discover_staged_condition_inputs(
                cfg,
                crop_detail=crop_detail,
                track_version=track_version,
                experiment_root=experiment_root,
            )
            if inputs is None:
                logger.warning("Skipping e2e refresh for missing inputs: %s / %s", crop_detail, track_version)
                continue

            bud_recall = ensure_condition_bud_recall(
                cfg,
                inputs,
                cond_dir=cond_dir,
                reuse=False,
                overwrite=True,
            )
            bud_event_spans = load_condition_bud_event_spans(cfg, inputs)
            for family in cfg.model_families:
                model_dir = _model_dir(cond_dir, family.id)
                _refresh_model_family_metrics(
                    cfg,
                    inputs,
                    family,
                    model_dir=model_dir,
                    inference_dir=model_dir / "inference",
                    metrics_dir=model_dir / "metrics",
                    bud_recall=bud_recall,
                    bud_event_spans=bud_event_spans,
                )
                logger.info(
                    "Refreshed e2e metrics for %s / %s / %s",
                    crop_detail,
                    track_version,
                    family.id,
                )

            write_per_model_results(
                cond_dir=cond_dir,
                families=cfg.model_families,
                crop_detail=crop_detail,
                track_version=track_version,
                candidate_filter=cfg.model.candidate_filter,
                dpi=cfg.figures.dpi,
            )

    aggregate_suite_per_model_results(suite_out)
    finalize_suite_outputs(cfg, suite_out=suite_out, n_bootstrap=0)
    logger.info("Refreshed e2e metrics under %s", suite_out)


def run_model_family(
    cfg: ThesisResultsConfig,
    inputs: ConditionInputs,
    family: "ModelFamilySpec",
    *,
    cond_dir: Path,
    max_combinations: Optional = None,
    overwrite: bool = False,
    reuse: bool = False,
    movie_paths: Optional[Dict[str, Dict[str, str]]] = None,
    run_manifest_path: Path,
    experiment_root: Optional[Path] = None,
    bud_recall: Optional[float] = None,
    bud_event_spans: Optional[pd.DataFrame] = None,
) -> None:
    from .model_families import ModelFamilySpec

    model_dir = _model_dir(cond_dir, family.id)
    training_dir = model_dir / "training"
    inference_dir = model_dir / "inference"
    metrics_dir = model_dir / "metrics"
    figures_dir = model_dir / "figures"
    panels_dir = model_dir / "panels" / "before_during_after"
    report_dir = model_dir / "report"

    metrics_incomplete = not _metrics_complete(metrics_dir)
    e2e_refresh = bud_recall is not None and _model_family_e2e_missing(metrics_dir)
    interval_refresh = _interval_end_to_begin_missing(metrics_dir)

    if (
        reuse
        and not overwrite
        and _model_family_complete(model_dir)
        and not (bud_recall is not None and _model_family_e2e_missing(metrics_dir))
        and not interval_refresh
    ):
        logger.info("Reusing complete model family %s / %s", inputs.crop_detail, family.id)
        return

    m = cfg.model
    crop_run_root = _suite_crop_run_root(cfg)
    combo_summary = None
    comb_out = training_dir / "combinatorial_holdout_all_detected"
    primary_holdout_k = cfg.training.inference.primary_holdout_k
    inference_ready = _inference_complete(inference_dir) and _inference_matches_holdout_k(
        inference_dir, primary_holdout_k
    )

    if (
        reuse
        and not overwrite
        and inference_ready
        and (metrics_incomplete or e2e_refresh or interval_refresh)
    ):
        logger.info(
            "Repairing incomplete metrics for %s / %s from saved inference tables",
            inputs.crop_detail,
            family.id,
        )
        if (comb_out / "heldout_combo_summary.csv").is_file():
            combo_summary = pd.read_csv(comb_out / "heldout_combo_summary.csv")
        candidate_pred, event_pred = _load_inference_tables(inference_dir)
        _write_model_family_outputs(
            cfg,
            inputs,
            family,
            model_dir=model_dir,
            inference_dir=inference_dir,
            metrics_dir=metrics_dir,
            figures_dir=figures_dir,
            panels_dir=panels_dir,
            report_dir=report_dir,
            candidate_pred=candidate_pred,
            event_pred=event_pred,
            combo_summary=combo_summary,
            movie_paths=movie_paths,
            run_manifest_path=run_manifest_path,
            bud_recall=bud_recall,
            bud_event_spans=bud_event_spans,
        )
        return

    if "full_all_detected" in cfg.training.regimes and family.kind == "supervised":
        full_out = training_dir / "full_all_detected"
        if overwrite or not _is_complete(full_out / "model_metadata.json"):
            train_full_all_detected(
                inputs=inputs,
                out_dir=full_out,
                model_name=family.model,
                feature_set=family.effective_feature_set(),
                candidate_filter=m.candidate_filter,
                C_values=m.C,
                seed=m.seed,
                max_iter=m.max_iter,
                class_weight=m.class_weight,
                movies=cfg.data.movies,
                crop_run_root=crop_run_root,
                daughter_inference=m.daughter_inference,
            )

    if "full_all_detected" in cfg.training.regimes and family.kind in {"pseudo", "hybrid"}:
        full_out = training_dir / "full_all_detected"
        if overwrite or not _is_complete(full_out / "model_metadata.json"):
            train_full_all_detected_for_family(
                family,
                inputs=inputs,
                out_dir=full_out,
                candidate_filter=m.candidate_filter,
                C_values=m.C,
                seed=m.seed,
                max_iter=m.max_iter,
                class_weight=m.class_weight,
                tune_c=m.tune_c,
                movies=cfg.data.movies,
                event_universe=cfg.training.event_universe,
                crop_run_root=crop_run_root,
                daughter_inference=m.daughter_inference,
            )

    if "combinatorial_holdout_all_detected" in cfg.training.regimes:
        if overwrite or (not _combinatorial_training_complete(comb_out) and not inference_ready):
            comb_result = train_combinatorial_for_family(
                family,
                inputs=inputs,
                out_dir=comb_out,
                candidate_filter=m.candidate_filter,
                C_values=m.C,
                seed=m.seed,
                max_iter=m.max_iter,
                class_weight=m.class_weight,
                tune_c=m.tune_c,
                min_heldout=cfg.training.combinatorial.min_heldout,
                max_heldout=cfg.training.combinatorial.max_heldout,
                max_combinations=max_combinations,
                event_universe=cfg.training.event_universe,
                crop_run_root=crop_run_root,
                daughter_inference=m.daughter_inference,
            )
            combo_summary = comb_result.get("combo_summary")
        elif (comb_out / "heldout_combo_summary.csv").is_file():
            combo_summary = pd.read_csv(comb_out / "heldout_combo_summary.csv")

    bundles_root = comb_out / "bundles_by_split"
    if overwrite or not inference_ready:
        infer_result = run_heldout_inference(
            bundles_root=bundles_root,
            candidates_csv=inputs.candidates_csv,
            movies=cfg.data.movies,
            crop_detail=inputs.crop_detail,
            track_version=inputs.track_version,
            feature_set=family.effective_feature_set(),
            candidate_filter=m.candidate_filter,
            model_family=family.id,
            out_dir=inference_dir,
            primary_holdout_k=primary_holdout_k,
            suite_feature_sets=suite_required_feature_sets(cfg),
            geometry_inputs=inputs,
            crop_run_root=crop_run_root,
            daughter_inference=m.daughter_inference,
        )
        candidate_pred = infer_result.get("predictions", pd.DataFrame())
        event_pred = infer_result.get("events", pd.DataFrame())
        maybe_prune_training_bundles(
            bundles_root,
            min_free_gb=cfg.training.prune_bundles_min_free_gb,
            check_path=experiment_root or cond_dir,
        )
    else:
        candidate_pred, event_pred = _load_inference_tables(inference_dir)

    production_dir = inference_dir / "production"
    full_bundle_dir = training_dir / "full_all_detected" / "bundles"
    if (
        family.kind in {"pseudo", "hybrid"}
        and full_bundle_dir.is_dir()
        and any(full_bundle_dir.iterdir())
        and (overwrite or not _nonempty_file(production_dir / "production_bundle_predictions.csv"))
    ):
        run_production_bundle_inference(
            bundle_dir=full_bundle_dir,
            candidates_csv=inputs.candidates_csv,
            movies=cfg.data.movies,
            crop_detail=inputs.crop_detail,
            track_version=inputs.track_version,
            feature_set=family.effective_feature_set(),
            candidate_filter=m.candidate_filter,
            model_family=family.id,
            out_dir=production_dir,
            geometry_inputs=inputs,
            crop_run_root=crop_run_root,
            daughter_inference=m.daughter_inference,
        )

    _write_model_family_outputs(
        cfg,
        inputs,
        family,
        model_dir=model_dir,
        inference_dir=inference_dir,
        metrics_dir=metrics_dir,
        figures_dir=figures_dir,
        panels_dir=panels_dir,
        report_dir=report_dir,
        candidate_pred=candidate_pred,
        event_pred=event_pred,
        combo_summary=combo_summary,
        movie_paths=movie_paths,
        run_manifest_path=run_manifest_path,
        bud_recall=bud_recall,
        bud_event_spans=bud_event_spans,
    )


def run_condition(
    cfg: ThesisResultsConfig,
    inputs: ConditionInputs,
    *,
    suite_out: Path,
    max_combinations: Optional = None,
    only_model_families: Optional[Sequence[str]] = None,
    reuse: bool = False,
    overwrite: bool = False,
    movie_paths: Optional[Dict[str, Dict[str, str]]] = None,
    run_manifest_path: Path,
) -> Dict[str, Any]:
    cond_dir = _condition_dir(suite_out, inputs.crop_detail, inputs.track_version)
    complete_marker = cond_dir / "COMPLETE.json"
    if (
        reuse
        and not overwrite
        and _is_complete(complete_marker)
        and not _condition_needs_metrics_refresh(cond_dir, cfg.model_families)
        and not _condition_needs_e2e_refresh(cond_dir, cfg.model_families)
    ):
        logger.info("Reusing complete condition %s", cond_dir)
        return {"status": "reused", "condition_dir": str(cond_dir)}

    bud_recall = ensure_condition_bud_recall(
        cfg,
        inputs,
        cond_dir=cond_dir,
        reuse=reuse,
        overwrite=overwrite,
    )
    bud_event_spans = load_condition_bud_event_spans(cfg, inputs)
    if bud_event_spans is None:
        logger.warning(
            "No bud event spans for %s / %s; end-to-begin intervals will be empty",
            inputs.crop_detail,
            inputs.track_version,
        )

    train_families = cfg.model_families
    if only_model_families:
        wanted = {str(x) for x in only_model_families}
        train_families = [f for f in cfg.model_families if f.id in wanted]

    for family in train_families:
        run_model_family(
            cfg,
            inputs,
            family,
            cond_dir=cond_dir,
            max_combinations=max_combinations,
            overwrite=overwrite,
            reuse=reuse,
            movie_paths=movie_paths,
            run_manifest_path=run_manifest_path,
            experiment_root=suite_out.parent,
            bud_recall=bud_recall,
            bud_event_spans=bud_event_spans,
        )

    write_per_model_results(
        cond_dir=cond_dir,
        families=cfg.model_families,
        crop_detail=inputs.crop_detail,
        track_version=inputs.track_version,
        candidate_filter=cfg.model.candidate_filter,
        dpi=cfg.figures.dpi,
    )

    from .feature_verification import write_condition_feature_set_audit

    write_condition_feature_set_audit(
        cond_dir=cond_dir,
        families=cfg.model_families,
        crop_detail=inputs.crop_detail,
        track_version=inputs.track_version,
    )

    complete_marker.write_text(
        f'{{"completed_at": "{datetime.now(timezone.utc).isoformat()}"}}\n',
        encoding="utf-8",
    )
    return {"status": "completed", "condition_dir": str(cond_dir)}


def finalize_suite_outputs(
    cfg: ThesisResultsConfig,
    *,
    suite_out: Path,
    n_bootstrap: int = 0,
) -> None:
    """Aggregate suite CSVs, feature audit, bootstrap CIs, and SUITE_METRICS.md."""
    from .bootstrap_metrics import attach_bootstrap_columns
    from .feature_verification import write_suite_feature_set_audit
    from .model_comparison import aggregate_suite_per_model_results
    from .report import write_suite_metrics_summary

    suite_out = Path(suite_out)
    aggregate_suite_per_model_results(suite_out)
    write_suite_feature_set_audit(suite_out)

    pooled_path = suite_out / "per_model_results_all_conditions.csv"
    suite_df = pd.read_csv(pooled_path) if pooled_path.is_file() else pd.DataFrame()
    if not suite_df.empty and n_bootstrap > 0:
        suite_df = attach_bootstrap_columns(
            suite_df,
            n_bootstrap=n_bootstrap,
            seed=cfg.model.seed,
        )
        suite_df.to_csv(pooled_path, index=False)
    if not suite_df.empty:
        write_suite_metrics_summary(suite_out=suite_out, pooled_df=suite_df)

    from .aggregate_accuracy_report import run_aggregate_accuracy_report

    run_aggregate_accuracy_report(
        suite_out,
        experiment_root=suite_out.parent if suite_out.name == "suite" else None,
        n_bootstrap=max(int(n_bootstrap), 1000) if n_bootstrap > 0 else 1000,
        seed=cfg.model.seed,
    )


def run_suite(
    cfg: ThesisResultsConfig,
    *,
    out: Path,
    experiment_root: Optional[Path] = None,
    suite_config_source: Optional[Path] = None,
    dry_run: bool = False,
    only_crop_detail: Optional[str] = None,
    only_track_version: Optional[str] = None,
    only_model_families: Optional[Sequence[str]] = None,
    reuse: bool = False,
    overwrite: bool = False,
    max_combinations: Optional[int] = None,
    n_bootstrap: int = 0,
    force_rebuild_upstream: bool = False,
) -> None:
    suite_out = Path(out)
    suite_out.mkdir(parents=True, exist_ok=True)
    write_resolved_config(cfg, suite_out / "config_resolved.yaml")
    run_manifest_path = suite_out / "run_manifest.csv"
    skipped_path = suite_out / "skipped_inference_jobs.csv"

    jobs = plan_jobs(cfg, max_combinations=max_combinations)
    crop_details = list(cfg.resolved_crop_roots().keys())
    track_versions = list(cfg.data.track_versions.keys())
    if only_crop_detail:
        crop_details = [only_crop_detail]
    if only_track_version:
        track_versions = [only_track_version]

    if dry_run:
        print(f"Planned {len(jobs)} training jobs (combinatorial splits included).")
        for cd in crop_details:
            for tv in track_versions:
                print(f"  condition: crop_{cd} / tracks_{tv}")
        for job in jobs:
            if job.crop_detail in crop_details and job.track_version in track_versions:
                print(f"  job: {job.job_id}")
        return

    movie_paths = None
    experiment_root = Path(experiment_root) if experiment_root else suite_out.parent
    if suite_config_source and experiment_root:
        from .discovery import movie_paths_from_config

        movie_paths = movie_paths_from_config(cfg)
        manifest = resolve_manifest(
            cfg=cfg,
            job_id="local",
            scratch_root=experiment_root,
            experiment_root=experiment_root,
            suite_config_path=suite_config_source,
            only_crop_detail=only_crop_detail,
            only_track_version=only_track_version,
        )
        write_experiment_provenance(
            experiment_root=experiment_root,
            cfg=cfg,
            inputs_manifest=manifest.conditions,
            suite_config_source=suite_config_source,
            movie_paths=movie_paths,
        )
        write_reproduce_script(experiment_root)

    summaries: List[str] = []
    all_skipped: List[pd.DataFrame] = []

    for crop_detail in crop_details:
        for track_version in track_versions:
            inputs = discover_condition_inputs(
                cfg,
                crop_detail=crop_detail,
                track_version=track_version,
                features_build_dir=experiment_root / "inputs" / "built_features" if experiment_root else None,
                force_rebuild_upstream=force_rebuild_upstream,
            )
            if inputs is None:
                row = {
                    "crop_detail": crop_detail,
                    "track_version": track_version,
                    "reason": "missing_inputs",
                    "model": cfg.model.model,
                    "feature_set": cfg.model.feature_set,
                    "candidate_filter": cfg.model.candidate_filter,
                }
                pd.DataFrame([row]).to_csv(skipped_path, mode="a", header=not skipped_path.is_file(), index=False)
                continue
            if cfg.stage_inputs != "none" and experiment_root:
                inputs = stage_condition_inputs(
                    inputs,
                    experiment_root / "inputs" / "staged",
                    cfg.stage_inputs,
                )
            result = run_condition(
                cfg,
                inputs,
                suite_out=suite_out,
                max_combinations=max_combinations,
                only_model_families=only_model_families,
                reuse=reuse,
                overwrite=overwrite,
                movie_paths=movie_paths,
                run_manifest_path=run_manifest_path,
            )
            summaries.append(f"- {crop_detail} / {track_version}: {result.get('status')}")
            inf_skip = _condition_dir(suite_out, crop_detail, track_version) / "inference" / "skipped_inference_jobs.csv"
            if inf_skip.is_file():
                all_skipped.append(pd.read_csv(inf_skip))

    if all_skipped:
        pd.concat(all_skipped, ignore_index=True).to_csv(skipped_path, index=False)

    finalize_suite_outputs(cfg, suite_out=suite_out, n_bootstrap=n_bootstrap)

    if experiment_root:
        write_suite_report(experiment_root, summaries)


def refresh_model_lineage_trees(
    cfg: ThesisResultsConfig,
    *,
    suite_out: Path,
    experiment_root: Path,
    only_crop_detail: Optional[str] = None,
    only_track_version: Optional[str] = None,
) -> None:
    """Regenerate per-model lineage tree figures from saved inference."""
    from .lineage_tree import build_lineage_context, write_model_lineage_tree_figures

    suite_out = Path(suite_out)
    crop_details = list(cfg.resolved_crop_roots().keys())
    track_versions = list(cfg.data.track_versions.keys())
    if only_crop_detail:
        crop_details = [only_crop_detail]
    if only_track_version:
        track_versions = [only_track_version]

    for crop_detail in crop_details:
        for track_version in track_versions:
            cond_dir = _condition_dir(suite_out, crop_detail, track_version)
            if not cond_dir.is_dir():
                continue
            inputs = _discover_staged_condition_inputs(
                cfg,
                crop_detail=crop_detail,
                track_version=track_version,
                experiment_root=experiment_root,
            )
            if inputs is None or not inputs.candidates_csv.is_file():
                logger.warning(
                    "Skipping lineage tree refresh for %s / %s: no candidates",
                    crop_detail,
                    track_version,
                )
                continue
            try:
                lineage_context = build_lineage_context(
                    candidates_csv=inputs.candidates_csv,
                    geometry_inputs=inputs,
                    crop_run_root=_suite_crop_run_root(cfg),
                    daughter_inference=cfg.model.daughter_inference,
                )
            except Exception as exc:
                logger.warning(
                    "Skipping lineage tree refresh for %s / %s: %s",
                    crop_detail,
                    track_version,
                    exc,
                )
                continue
            for family in cfg.model_families:
                model_dir = _model_dir(cond_dir, family.id)
                pred_csv = model_dir / "inference" / "heldout_bundle_predictions.csv"
                if not pred_csv.is_file() or pred_csv.stat().st_size == 0:
                    continue
                candidate_pred = pd.read_csv(pred_csv, low_memory=False)
                try:
                    write_model_lineage_tree_figures(
                        figures_dir=model_dir / "figures",
                        candidate_pred=candidate_pred,
                        lineage_context=lineage_context,
                        crop_detail=crop_detail,
                        track_version=track_version,
                        model_family=family.id,
                        model_label=family.label,
                        movies=cfg.data.movies,
                        frame_interval_min=cfg.data.frame_interval_min,
                        dpi=cfg.figures.dpi,
                    )
                except Exception as exc:
                    logger.warning(
                        "Lineage tree refresh failed for %s / %s / %s: %s",
                        crop_detail,
                        track_version,
                        family.id,
                        exc,
                    )
    logger.info("Refreshed per-model lineage trees under %s", suite_out)


def refresh_event_panels(
    cfg: ThesisResultsConfig,
    *,
    suite_out: Path,
    only_crop_detail: Optional[str] = None,
    only_track_version: Optional[str] = None,
) -> None:
    """Render before/during/after event panel PNGs from saved inference tables."""
    from . import panels
    from .discovery import discover_condition_inputs, movie_paths_from_config

    suite_out = Path(suite_out)
    movie_paths = movie_paths_from_config(cfg)
    crop_details = list(cfg.resolved_crop_roots().keys())
    track_versions = list(cfg.data.track_versions.keys())
    if only_crop_detail:
        crop_details = [only_crop_detail]
    if only_track_version:
        track_versions = [only_track_version]

    for crop_detail in crop_details:
        for track_version in track_versions:
            cond_dir = _condition_dir(suite_out, crop_detail, track_version)
            if not cond_dir.is_dir():
                continue
            inputs = discover_condition_inputs(cfg, crop_detail=crop_detail, track_version=track_version)
            if inputs is None:
                logger.warning("Skipping panels for %s / %s: no condition inputs", crop_detail, track_version)
                continue
            for family in cfg.model_families:
                model_dir = _model_dir(cond_dir, family.id)
                inference_dir = model_dir / "inference"
                panels_dir = model_dir / "panels" / "before_during_after"
                event_path = inference_dir / "heldout_bundle_event_predictions.csv"
                if not event_path.is_file():
                    continue
                event_pred = pd.read_csv(event_path)
                panels.make_before_during_after_event_panels(
                    None,
                    None,
                    None,
                    event_pred,
                    panels_dir,
                    offsets=cfg.figures.before_during_after_offsets,
                    movie_paths=movie_paths,
                    n_examples=cfg.figures.event_panel_examples_per_condition,
                    dpi=cfg.figures.dpi,
                    cfg=cfg,
                    condition=inputs,
                )
                panels.write_panel_montages_placeholder(model_dir / "panels")
    logger.info("Refreshed event panels under %s", suite_out)


def refresh_suite_reports(
    cfg: ThesisResultsConfig,
    *,
    suite_out: Path,
    only_crop_detail: Optional[str] = None,
    only_track_version: Optional[str] = None,
    n_bootstrap: int = 0,
    refresh_panels: bool = True,
) -> None:
    """Regenerate markdown reports from existing metrics (no retrain/inference)."""
    from .lineage_tree import model_lineage_figure_paths
    from .model_comparison import aggregate_suite_per_model_results, write_per_model_results
    from .report import write_condition_report

    suite_out = Path(suite_out)
    experiment_root = suite_out.parent
    crop_details = list(cfg.resolved_crop_roots().keys())
    track_versions = list(cfg.data.track_versions.keys())
    if only_crop_detail:
        crop_details = [only_crop_detail]
    if only_track_version:
        track_versions = [only_track_version]

    refresh_model_lineage_trees(
        cfg,
        suite_out=suite_out,
        experiment_root=experiment_root,
        only_crop_detail=only_crop_detail,
        only_track_version=only_track_version,
    )

    for crop_detail in crop_details:
        for track_version in track_versions:
            cond_dir = _condition_dir(suite_out, crop_detail, track_version)
            if not cond_dir.is_dir():
                continue
            write_per_model_results(
                cond_dir=cond_dir,
                families=cfg.model_families,
                crop_detail=crop_detail,
                track_version=track_version,
                candidate_filter=cfg.model.candidate_filter,
                dpi=cfg.figures.dpi,
            )
            for family in cfg.model_families:
                model_dir = _model_dir(cond_dir, family.id)
                metrics_dir = model_dir / "metrics"
                report_dir = model_dir / "report"
                if not metrics_dir.is_dir():
                    continue
                acc_path = metrics_dir / "per_movie_accuracy.csv"
                acc = pd.read_csv(acc_path) if acc_path.is_file() else pd.DataFrame()
                skipped_path = model_dir / "inference" / "skipped_inference_jobs.csv"
                skipped = pd.read_csv(skipped_path) if skipped_path.is_file() else pd.DataFrame()
                lineage_figure_paths = model_lineage_figure_paths(model_dir, cfg.data.movies)
                write_condition_report(
                    report_dir=report_dir,
                    crop_detail=crop_detail,
                    track_version=track_version,
                    model_family=family.id,
                    model_label=family.label,
                    acc=acc,
                    skipped_jobs=skipped,
                    metrics_dir=metrics_dir,
                    figure_paths=[
                        str(model_dir / "figures" / "representative_15_cell_raster.png"),
                        str(model_dir / "figures" / "training_curve_accuracy_vs_training_data.png"),
                        *lineage_figure_paths,
                    ],
                )
    aggregate_suite_per_model_results(suite_out)
    from .feature_verification import write_suite_feature_set_audit

    write_suite_feature_set_audit(suite_out)
    if refresh_panels:
        refresh_event_panels(
            cfg,
            suite_out=suite_out,
            only_crop_detail=only_crop_detail,
            only_track_version=only_track_version,
        )
    finalize_suite_outputs(cfg, suite_out=suite_out, n_bootstrap=n_bootstrap)
    logger.info("Refreshed thesis_results reports under %s", suite_out)


def refresh_interval_metrics(
    cfg: ThesisResultsConfig,
    *,
    suite_out: Path,
    only_crop_detail: Optional[str] = None,
    only_track_version: Optional[str] = None,
) -> None:
    """Recompute budding interval metrics from saved inference + bud region spans."""
    from .model_comparison import write_per_model_results
    from .report import write_condition_report

    suite_out = Path(suite_out)
    crop_details = list(cfg.resolved_crop_roots().keys())
    track_versions = list(cfg.data.track_versions.keys())
    if only_crop_detail:
        crop_details = [only_crop_detail]
    if only_track_version:
        track_versions = [only_track_version]

    for crop_detail in crop_details:
        for track_version in track_versions:
            cond_dir = _condition_dir(suite_out, crop_detail, track_version)
            if not cond_dir.is_dir():
                continue
            inputs = _discover_staged_condition_inputs(
                cfg,
                crop_detail=crop_detail,
                track_version=track_version,
                experiment_root=suite_out.parent,
            )
            if inputs is None:
                logger.warning("Skipping intervals for missing inputs: %s / %s", crop_detail, track_version)
                continue
            bud_event_spans = load_condition_bud_event_spans(cfg, inputs)
            if bud_event_spans is None:
                logger.warning(
                    "No bud event spans for %s / %s; end-to-begin intervals will stay empty",
                    crop_detail,
                    track_version,
                )
            for family in cfg.model_families:
                model_dir = _model_dir(cond_dir, family.id)
                inference_dir = model_dir / "inference"
                metrics_dir = model_dir / "metrics"
                if not _inference_complete(inference_dir):
                    logger.warning("Skipping intervals (no inference): %s", model_dir)
                    continue
                _, event_pred = _load_inference_tables(inference_dir)
                write_interval_metrics(
                    event_pred=event_pred,
                    out_dir=metrics_dir,
                    frame_interval_min=cfg.data.frame_interval_min,
                    crop_detail=crop_detail,
                    track_version=track_version,
                    model=family.id,
                    feature_set=family.effective_feature_set(),
                    candidate_filter=cfg.model.candidate_filter,
                    bud_event_spans=bud_event_spans,
                )
                acc_path = metrics_dir / "per_movie_accuracy.csv"
                acc = pd.read_csv(acc_path) if acc_path.is_file() else pd.DataFrame()
                skipped_path = inference_dir / "skipped_inference_jobs.csv"
                skipped = pd.read_csv(skipped_path) if skipped_path.is_file() else pd.DataFrame()
                write_condition_report(
                    report_dir=model_dir / "report",
                    crop_detail=crop_detail,
                    track_version=track_version,
                    model_family=family.id,
                    model_label=family.label,
                    acc=acc,
                    skipped_jobs=skipped,
                    metrics_dir=metrics_dir,
                    figure_paths=[
                        str(model_dir / "figures" / "representative_15_cell_raster.png"),
                        str(model_dir / "figures" / "training_curve_accuracy_vs_training_data.png"),
                    ],
                )
                logger.info("Refreshed budding intervals for %s / %s / %s", crop_detail, track_version, family.id)
            write_per_model_results(
                cond_dir=cond_dir,
                families=cfg.model_families,
                crop_detail=crop_detail,
                track_version=track_version,
                candidate_filter=cfg.model.candidate_filter,
                dpi=cfg.figures.dpi,
            )
    from .model_comparison import aggregate_suite_per_model_results

    aggregate_suite_per_model_results(suite_out)
    finalize_suite_outputs(cfg, suite_out=suite_out, n_bootstrap=0)
    logger.info("Refreshed budding interval metrics under %s", suite_out)
