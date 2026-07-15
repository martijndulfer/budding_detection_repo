#!/usr/bin/env python3
"""
Research inference for crop_detail_threshold mother assignment.

Modes:
  existing-features (implemented): score precomputed candidate features + region CSVs.
  eval-dir (convenience): resolve inputs from crop_run_root/eval_mov* layout.
  full-pipeline (planned): --movie-tif → segmentation → budding → features (not yet).
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import yaml

from pipeline.experiments.crop_detail_threshold.research_inference.io import (
    RunWarnings,
    load_existing_features_inputs,
    resolve_eval_dir_inputs,
)
from pipeline.experiments.crop_detail_threshold.research_inference.budding_track_analysis import (
    analyze_frequent_budding_tracks,
    analyze_longest_budding_tracks,
)
from pipeline.experiments.crop_detail_threshold.research_inference.error_analysis import (
    analyze_error_distribution,
    format_error_analysis_report,
)
from pipeline.experiments.crop_detail_threshold.research_inference.metrics import (
    INTER_BUD_COL_BIRTH_TO_BIRTH_H,
    INTER_BUD_COL_END_TO_BEGIN_H,
    LITERATURE_INTER_BUD_MAX_MIN,
    LITERATURE_INTER_BUD_MIN_MIN,
    TIER_ORDER,
    add_event_margins_label_free,
    bud_event_span_table,
    build_event_summary,
    compute_all_inter_budding_intervals,
    compute_cell_level_metrics,
    compute_cell_track_summary,
    compute_confidence_stratified_metrics,
    compute_movie_level_metrics,
    infer_daughter_cell_ids,
    inter_budding_interval_outliers,
    summarize_inter_budding_interval_distributions,
)
from pipeline.experiments.crop_detail_threshold.research_inference.models import (
    DEFAULT_MOTHER_MODEL,
    MOTHER_MODELS,
    build_research_ranker,
)
from pipeline.experiments.crop_detail_threshold.research_inference.plots import write_all_plots
from pipeline.experiments.crop_detail_threshold.research_inference.budfinder_plots import (
    write_budfinder_plots,
)
from pipeline.experiments.crop_detail_threshold.research_inference.validation import (
    format_validation_table,
    run_validation_if_available,
)
from pipeline.experiments.crop_detail_threshold.run_lineage_infer import _preflight_feature_table
from pipeline.experiments.crop_detail_threshold.run_pseudo_label_lomo import (
    THRESHOLD_QUANTILES,
    _fold_margin_threshold,
)
from pipeline.paths import expand_path

logger = logging.getLogger(__name__)

DEFAULT_FRAME_INTERVAL_MIN = 5.0
DEFAULT_CONFIDENCE_TIERS = ("all", "Q50", "Q75", "Q90")

MANUAL_LABEL_COLUMNS = (
    "is_manual_mother",
    "is_hidden_manual_mother",
    "event_has_manual",
    "event_has_hidden_manual",
    "manual_mother_cell_id",
    "manual_in_initial_candidates",
    "candidate_was_force_included_manual",
)


def _strip_manual_labels(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in MANUAL_LABEL_COLUMNS if c in df.columns])


def _load_candidates_for_movie(
    *,
    eval_dir: Path,
    config_dir: Path,
    delta_pattern: str,
    movie: str,
) -> pd.DataFrame:
    lineage_dir = eval_dir / "lineages"
    unlabelled = lineage_dir / "interpretable_candidates_unlabelled.csv"
    if unlabelled.exists():
        return pd.read_csv(unlabelled, low_memory=False)
    cfg_path = config_dir / f"pipeline_config_{delta_pattern}_{movie}.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config for feature build: {cfg_path}")
    tmp_cfg = eval_dir / "research_infer_config.yaml"
    cfg = dict(yaml.safe_load(cfg_path.read_text(encoding="utf-8")))
    cfg["mode"] = "inference"
    tmp_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    _preflight_feature_table(infer_config_path=tmp_cfg, eval_dir=eval_dir, movie_stem=movie)
    return pd.read_csv(unlabelled, low_memory=False)


def _compute_margin_thresholds(
    ranked: pd.DataFrame,
    active_tiers: Sequence[str],
) -> dict[str, float]:
    ev = add_event_margins_label_free(ranked)
    if "margin_top1_top2" not in ev.columns:
        ev["margin_top1_top2"] = ev["margin"]
    thresholds: dict[str, float] = {}
    for tier in active_tiers:
        if tier == "all":
            continue
        q = THRESHOLD_QUANTILES.get(tier)
        if q is not None:
            thresholds[tier] = float(_fold_margin_threshold(ev, q))
    return thresholds


def _output_files_written(out: Path) -> list[str]:
    return sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())


def run_research_inference_core(
    *,
    candidates: pd.DataFrame,
    cell_regions: pd.DataFrame,
    bud_regions: pd.DataFrame,
    out: Path,
    mother_model: str = DEFAULT_MOTHER_MODEL,
    bundle_path: Path | None = None,
    bundle_root: Path | None = None,
    bundle_name: str | None = None,
    confidence_tiers: Sequence[str] = DEFAULT_CONFIDENCE_TIERS,
    frame_interval_min: float = DEFAULT_FRAME_INTERVAL_MIN,
    labelled_csv: Path | None = None,
    input_files: dict[str, str] | None = None,
    warnings: RunWarnings | None = None,
    seed: int = 7,
    expected_movies: Sequence[str] | None = None,
) -> Path:
    warnings = warnings or RunWarnings()
    out.mkdir(parents=True, exist_ok=True)
    active_tiers = [t for t in confidence_tiers if t in TIER_ORDER]
    if not active_tiers:
        active_tiers = list(DEFAULT_CONFIDENCE_TIERS)

    candidates = _strip_manual_labels(candidates)
    ranker = build_research_ranker(
        mother_model,
        candidates,
        bundle_path=bundle_path,
        bundle_root=bundle_root,
        bundle_name=bundle_name,
        expected_movies=expected_movies,
        seed=seed,
    )
    if ranker.training_source == "on_the_fly_pseudo":
        meta = ranker.training_metadata
        movies = meta.get("training_movies", [])
        warnings.warn(
            "pseudo_extra_trees_q50: no pretrained bundle found; "
            f"trained on-the-fly on pooled data from {meta.get('n_training_movies', len(movies))} "
            f"movies {movies} ({meta.get('n_pseudo_events', '?')} Q50 pseudo events, no manual labels)."
        )
    elif ranker.training_source == "bundle" and mother_model == "pseudo_extra_trees_q50":
        warnings.warn(f"pseudo_extra_trees_q50: using pretrained bundle at {ranker.bundle_path}")

    ranked = ranker.score(candidates)
    ranked = _strip_manual_labels(ranked)
    ranked["model_regime"] = mother_model

    thresholds = ranker.margin_thresholds or _compute_margin_thresholds(ranked, active_tiers)

    cell_tracks = compute_cell_track_summary(cell_regions, frame_interval_min=frame_interval_min)
    bud_event_spans = bud_event_span_table(bud_regions)
    margins = add_event_margins_label_free(ranked)
    daughter_lookup = infer_daughter_cell_ids(margins, cell_regions)
    if daughter_lookup.empty and "daughter_cell_id" not in candidates.columns:
        warnings.warn("daughter_cell_id could not be inferred; continuing without daughter IDs.")
    elif "daughter_cell_id" in candidates.columns:
        from_candidates = (
            candidates.groupby(["movie", "event_id"], as_index=False)["daughter_cell_id"]
            .first()
            .dropna(subset=["daughter_cell_id"])
        )
        if not from_candidates.empty:
            daughter_lookup = (
                from_candidates
                if daughter_lookup.empty
                else daughter_lookup.merge(from_candidates, on=["movie", "event_id"], how="outer")
            )

    event_summary = build_event_summary(
        ranked,
        margin_thresholds=thresholds,
        daughter_lookup=daughter_lookup,
        active_tiers=[t for t in active_tiers if t != "all"],
    )
    if event_summary.empty:
        warnings.warn("No events scored.")
    elif event_summary["t_birth"].isna().all():
        warnings.warn("t_birth missing for all events; inter-budding intervals skipped.")

    ma_dir = out / "mother_assignment"
    bio_dir = out / "biological_metrics"
    plots_dir = out / "plots"
    ma_dir.mkdir(parents=True, exist_ok=True)
    bio_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    ranked.to_csv(ma_dir / "mother_assignment_candidates.csv", index=False)
    event_summary.to_csv(ma_dir / "mother_assignment_event_summary.csv", index=False)

    from pipeline.experiments.crop_detail_threshold.model_diagnostics import build_confidence_calibration

    ev_margins = add_event_margins_label_free(ranked)
    ev_margins = ev_margins.rename(columns={"margin": "margin_top1_top2"})
    if "top1_correct" not in ev_margins.columns:
        ev_margins["top1_correct"] = float("nan")
    cal = build_confidence_calibration(ev_margins)
    cal.to_csv(ma_dir / "mother_assignment_confidence_summary.csv", index=False)

    movie_metrics: list[dict[str, Any]] = []
    validation_results: list[dict[str, Any]] = []
    for movie in sorted(candidates["movie"].unique()):
        sub_bud = bud_regions[bud_regions["movie"] == movie] if not bud_regions.empty else bud_regions
        sub_ev = event_summary[event_summary["movie"] == movie]
        sub_tracks = cell_tracks[cell_tracks["movie"] == movie]
        movie_metrics.append(
            compute_movie_level_metrics(
                movie=str(movie),
                budding_events=sub_bud,
                event_summary=sub_ev,
                cell_tracks=sub_tracks,
                frame_interval_min=frame_interval_min,
                active_tiers=active_tiers,
                bud_event_spans=bud_event_spans,
            )
        )
        val = run_validation_if_available(
            ranked[ranked["movie"] == movie],
            labelled_csv=labelled_csv,
            model_key=mother_model,
        )
        val["model_key"] = mother_model
        val["movie"] = str(movie)
        validation_results.append(val)

    pd.DataFrame(movie_metrics).to_csv(bio_dir / "movie_level_metrics.csv", index=False)
    cell_level = compute_cell_level_metrics(
        event_summary,
        cell_tracks,
        frame_interval_min=frame_interval_min,
        active_tiers=active_tiers,
        bud_event_spans=bud_event_spans,
    )
    cell_level.to_csv(bio_dir / "cell_level_metrics.csv", index=False)
    event_summary.to_csv(bio_dir / "budding_event_metrics.csv", index=False)
    intervals = compute_all_inter_budding_intervals(
        event_summary,
        frame_interval_min=frame_interval_min,
        active_tiers=active_tiers,
        bud_event_spans=bud_event_spans,
    )
    intervals.to_csv(bio_dir / "inter_budding_intervals.csv", index=False)
    interval_summary = summarize_inter_budding_interval_distributions(
        intervals.loc[intervals.get("confidence_tier", "all") == "all"]
        if "confidence_tier" in intervals.columns
        else intervals
    )
    (bio_dir / "inter_budding_interval_summary.json").write_text(
        json.dumps(interval_summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    for col, label in (
        (INTER_BUD_COL_BIRTH_TO_BIRTH_H, "birth_to_birth"),
        (INTER_BUD_COL_END_TO_BEGIN_H, "end_to_begin"),
    ):
        if col in intervals.columns:
            outliers = inter_budding_interval_outliers(intervals, interval_col=col)
            if not outliers.empty:
                outliers.to_csv(bio_dir / f"inter_budding_outliers_{label}.csv", index=False)
    strat = compute_confidence_stratified_metrics(
        event_summary,
        cell_tracks,
        frame_interval_min=frame_interval_min,
        active_tiers=active_tiers,
        bud_event_spans=bud_event_spans,
    )
    strat.to_csv(bio_dir / "confidence_stratified_metrics.csv", index=False)

    longest_summary, longest_intervals = analyze_longest_budding_tracks(
        cell_level,
        event_summary,
        frame_interval_min=frame_interval_min,
        top_n=15,
        bud_event_spans=bud_event_spans,
    )
    frequent_summary, frequent_intervals = analyze_frequent_budding_tracks(
        cell_level,
        event_summary,
        frame_interval_min=frame_interval_min,
        min_buds=4,
        bud_event_spans=bud_event_spans,
    )
    if not longest_summary.empty:
        longest_summary.to_csv(bio_dir / "longest_tracks_interval_summary.csv", index=False)
    if not longest_intervals.empty:
        longest_intervals.to_csv(bio_dir / "longest_tracks_inter_budding_intervals.csv", index=False)
    if not frequent_summary.empty:
        frequent_summary.to_csv(bio_dir / "frequent_budding_tracks_interval_summary.csv", index=False)
    if not frequent_intervals.empty:
        frequent_intervals.to_csv(bio_dir / "frequent_budding_tracks_inter_budding_intervals.csv", index=False)

    validation_dir = out / "validation_metrics"
    validation_dir.mkdir(parents=True, exist_ok=True)
    error_result: dict[str, Any] = {"available": False}
    if labelled_csv is not None and labelled_csv.exists():
        frequent_keys = (
            set(zip(frequent_summary["movie"], frequent_summary["cell_id"]))
            if not frequent_summary.empty
            else set()
        )
        longest_keys = (
            set(zip(longest_summary["movie"], longest_summary["cell_id"]))
            if not longest_summary.empty
            else set()
        )
        error_result = analyze_error_distribution(
            ranked,
            labelled_csv=labelled_csv,
            cell_tracks=cell_level,
            events=event_summary,
            frequent_track_keys=frequent_keys,
            longest_track_keys=longest_keys,
            frequent_intervals=frequent_intervals,
            frame_interval_min=frame_interval_min,
        )
        if error_result.get("available"):
            error_result["event_error_analysis"].to_csv(
                validation_dir / "event_error_analysis.csv", index=False
            )
            error_result["by_tier"].to_csv(validation_dir / "error_distribution_by_tier.csv", index=False)
            error_result["by_movie"].to_csv(validation_dir / "error_distribution_by_movie.csv", index=False)
            error_result["by_mother_buds"].to_csv(
                validation_dir / "error_distribution_by_mother_buds.csv", index=False
            )
            error_result["by_cohort"].to_csv(
                validation_dir / "error_distribution_by_budding_cohort.csv", index=False
            )
            error_result["mechanism_summary"].to_csv(
                validation_dir / "error_mechanism_summary.csv", index=False
            )
            error_result["interval_comparison"].to_csv(
                validation_dir / "error_interval_comparison.csv", index=False
            )
            if not error_result["under_recovered_tracks"].empty:
                error_result["under_recovered_tracks"].to_csv(
                    validation_dir / "under_recovered_tracks.csv", index=False
                )
            (validation_dir / "error_significance.json").write_text(
                json.dumps(error_result.get("significance", {}), indent=2, default=str),
                encoding="utf-8",
            )

    plot_events = event_summary.rename(
        columns={
            "margin": "mother_assignment_margin",
            "confidence_tier": "mother_assignment_confidence_tier",
        }
    )
    write_all_plots(out_dir=plots_dir, event_summary=plot_events, cell_tracks=cell_tracks, intervals=intervals)

    budfinder_summary: dict[str, Any] | None = None
    if labelled_csv is not None and labelled_csv.exists() and not event_summary.empty:
        model_label = MOTHER_MODELS[mother_model].label if mother_model in MOTHER_MODELS else mother_model
        budfinder_summary = write_budfinder_plots(
            out_dir=out,
            labelled_csv=labelled_csv,
            event_summary_by_model={model_label: event_summary},
            all_events=event_summary,
            min_cells=15,
            frame_tolerance=1,
            tier="all",
        )

    report_lines = [
        "# Research inference report",
        "",
        "## Inputs",
        *(f"- {k}: `{v}`" for k, v in (input_files or {}).items()),
        "",
        f"- Model: **{MOTHER_MODELS[mother_model].label if mother_model in MOTHER_MODELS else mother_model}** (`{mother_model}`)",
        f"- Events scored: {len(event_summary)}",
        f"- Cell tracks: {len(cell_tracks)}",
        f"- Unique cells: {int(cell_tracks['cell_id'].nunique()) if not cell_tracks.empty else 0}",
        "",
        "## Inter-budding intervals",
        f"- Literature budding cycle: **{LITERATURE_INTER_BUD_MIN_MIN:.0f}–{LITERATURE_INTER_BUD_MAX_MIN:.0f} min** "
        f"({LITERATURE_INTER_BUD_MIN_MIN / 60:.2f}–{LITERATURE_INTER_BUD_MAX_MIN / 60:.2f} h)",
    ]
    if interval_summary.get("birth_to_birth"):
        bb = interval_summary["birth_to_birth"]
        report_lines.append(
            f"- Birth→birth: median **{bb.get('median_h', float('nan')):.2f} h**, "
            f"mean **{bb.get('mean_h', float('nan')):.2f} h** "
            f"(mean excl. >{LITERATURE_INTER_BUD_MAX_MIN:.0f} min: "
            f"**{bb.get('mean_h_excluding_above_literature_max', float('nan')):.2f} h**); "
            f"{100 * bb.get('frac_above_literature_max', 0):.1f}% above literature max"
        )
    if interval_summary.get("end_to_begin"):
        eb = interval_summary["end_to_begin"]
        report_lines.append(
            f"- End→begin gap: median **{eb.get('median_h', float('nan')):.2f} h**, "
            f"mean **{eb.get('mean_h', float('nan')):.2f} h** "
            f"(mean excl. >{LITERATURE_INTER_BUD_MAX_MIN:.0f} min: "
            f"**{eb.get('mean_h_excluding_above_literature_max', float('nan')):.2f} h**); "
            f"{100 * eb.get('frac_above_literature_max', 0):.1f}% above literature max"
        )
    report_lines.extend(
        [
            "",
            "## Confidence-stratified biological summary",
            strat.to_string(index=False) if not strat.empty else "_No events._",
            "",
        ]
    )
    if not longest_summary.empty:
        report_lines.extend(
            [
                "## Longest budding tracks (inter-budding intervals)",
                longest_summary[
                    [
                        "movie",
                        "cell_id",
                        "track_duration_h",
                        "n_buds_all",
                        "n_intervals_all",
                        "mean_interval_h",
                        "median_interval_h",
                    ]
                ].head(15).to_string(index=False),
                "",
            ]
        )
    if not frequent_summary.empty:
        report_lines.extend(
            [
                "## Frequent budding tracks (≥4 buds, inter-budding intervals)",
                frequent_summary[
                    [
                        "movie",
                        "cell_id",
                        "n_buds_all",
                        "buds_per_hour",
                        "mean_interval_h",
                        "median_interval_h",
                    ]
                ].head(20).to_string(index=False),
                "",
            ]
        )
    if warnings.messages:
        report_lines.extend(["## Warnings", *[f"- {w}" for w in warnings.messages], ""])
    if any(v.get("validation_available") for v in validation_results):
        report_lines.extend(
            ["## Validation (labels not used for scoring)", format_validation_table(validation_results), ""]
        )
    if error_result.get("available"):
        report_lines.extend(
            [
                "## Error distribution vs budding tracks",
                format_error_analysis_report(error_result),
                "",
            ]
        )
    if budfinder_summary is not None:
        report_lines.extend(
            [
                "## BudFinder-style budding validation",
                f"- Representative mothers in raster: {budfinder_summary['n_representative_mothers']}",
                f"- Frame tolerance: ±{budfinder_summary['frame_tolerance']}",
                "",
            ]
        )
        for model_name, stats in budfinder_summary.get("models", {}).items():
            report_lines.extend(
                [
                    f"### {model_name}",
                    f"- Exact: {stats['pct_exact']:.1f}% | Late: {stats['pct_late']:.1f}% | "
                    f"Early: {stats['pct_early']:.1f}% | Unmatched GT: {stats['pct_unmatched_gt']:.1f}%",
                    f"- F1: {stats['f1']:.3f} (P={stats['precision']:.3f}, R={stats['recall']:.3f})",
                    "",
                ]
            )
        nb = budfinder_summary.get("naive_baseline", {})
        report_lines.extend(
            [
                "### Naive baseline",
                f"- F1: {nb.get('f1', float('nan')):.3f}",
                "",
                "See `budfinder_validation/` for raster, F1 bar, and lifespan scatter plots.",
                "",
            ]
        )
    report_lines.extend(["## Output files", *[f"- `{f}`" for f in _output_files_written(out)]])
    (out / "REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")

    manifest = {
        "mode": "existing-features",
        "mother_model": mother_model,
        "mother_model_label": MOTHER_MODELS[mother_model].label if mother_model in MOTHER_MODELS else mother_model,
        "bundle_path": ranker.bundle_path,
        "training_source": ranker.training_source,
        "training_metadata": ranker.training_metadata,
        "expected_movies": list(expected_movies) if expected_movies else None,
        "input_files": input_files or {},
        "confidence_tiers": active_tiers,
        "margin_thresholds": thresholds,
        "n_events": int(len(event_summary)),
        "n_cells": int(cell_tracks["cell_id"].nunique()) if not cell_tracks.empty else 0,
        "n_tracks": int(len(cell_tracks)),
        "warnings": warnings.messages,
        "validation": validation_results,
        "budding_track_analysis": {
            "n_longest_budding_tracks": int(len(longest_summary)),
            "n_frequent_budding_tracks": int(len(frequent_summary)),
        },
        "error_analysis": {
            "available": error_result.get("available", False),
            "n_errors": error_result.get("n_errors"),
            "significance": error_result.get("significance"),
        }
        if error_result.get("available")
        else {"available": False},
        "budfinder_validation": budfinder_summary,
        "output_files": _output_files_written(out),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    logger.info("Research inference complete: %s", out)
    return out


def run_existing_features_mode(
    *,
    candidate_features: Path,
    cell_regions: Path,
    bud_regions: Path,
    out: Path,
    bud_masks: Path | None = None,
    cell_masks: Path | None = None,
    mother_model: str = DEFAULT_MOTHER_MODEL,
    bundle_path: Path | None = None,
    bundle_root: Path | None = None,
    confidence_tiers: Sequence[str] = DEFAULT_CONFIDENCE_TIERS,
    frame_interval_min: float = DEFAULT_FRAME_INTERVAL_MIN,
    movie_name: str | None = None,
    labelled_csv: Path | None = None,
    seed: int = 7,
    expected_movies: Sequence[str] | None = None,
) -> Path:
    candidates, cells, buds, warnings = load_existing_features_inputs(
        candidate_features=candidate_features,
        cell_regions=cell_regions,
        bud_regions=bud_regions,
        movie_name=movie_name,
    )
    if bud_masks and not bud_masks.exists():
        warnings.warn(f"bud-masks not found: {bud_masks}")
    if cell_masks and not cell_masks.exists():
        warnings.warn(f"cell-masks not found: {cell_masks}")
    return run_research_inference_core(
        candidates=candidates,
        cell_regions=cells,
        bud_regions=buds,
        out=out,
        mother_model=mother_model,
        bundle_path=bundle_path,
        bundle_root=bundle_root,
        confidence_tiers=confidence_tiers,
        frame_interval_min=frame_interval_min,
        labelled_csv=labelled_csv,
        input_files={
            "candidate_features": str(candidate_features),
            "cell_regions": str(cell_regions),
            "bud_regions": str(bud_regions),
            "bud_masks": str(bud_masks) if bud_masks else None,
            "cell_masks": str(cell_masks) if cell_masks else None,
        },
        warnings=warnings,
        seed=seed,
        expected_movies=expected_movies,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--movie-tif", type=Path, help="Full pipeline mode (not yet implemented)")
    mode.add_argument(
        "--candidate-features",
        type=Path,
        help="Existing-features mode: interpretable candidate feature CSV",
    )

    p.add_argument("--cell-regions", type=Path, help="Cell regions/tracks CSV")
    p.add_argument("--cell-masks", type=Path, help="Optional cell masks NPZ")
    p.add_argument("--bud-regions", type=Path, help="Bud regions/events CSV")
    p.add_argument("--bud-masks", type=Path, help="Optional bud masks NPZ")
    p.add_argument("--out", type=Path, required=True)

    p.add_argument("--crop-run-root", type=Path, help="Eval-dir convenience: crop detail run root")
    p.add_argument("--approach", default="crop_otsu")
    p.add_argument("--config-dir", type=Path, default=Path("configs"))
    p.add_argument("--delta-pattern", default="delta_1")
    p.add_argument("--movies", nargs="+", default=None)
    p.add_argument("--n-movies", type=int, default=None)

    p.add_argument("--mother-model", default=DEFAULT_MOTHER_MODEL, choices=sorted(MOTHER_MODELS))
    p.add_argument("--bundle-path", type=Path, default=None)
    p.add_argument("--bundle-root", type=Path, default=None)
    p.add_argument("--bundle-name", type=str, default=None)
    p.add_argument("--confidence-tiers", nargs="+", default=list(DEFAULT_CONFIDENCE_TIERS))
    p.add_argument("--frame-interval-min", type=float, default=DEFAULT_FRAME_INTERVAL_MIN)
    p.add_argument("--movie-name", type=str, default=None)
    p.add_argument("--labelled-csv", type=Path, default=None, help="Validation only; never used for scoring")
    p.add_argument("--skip-validation", action="store_true")
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args(argv)


def _resolve_expected_movies(args: argparse.Namespace) -> list[str] | None:
    if args.movies:
        return list(args.movies)
    if args.n_movies:
        return [f"mov{i}" for i in range(1, args.n_movies + 1)]
    return None


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.movie_tif is not None:
        raise NotImplementedError(
            "Full pipeline mode (--movie-tif) is not implemented yet. "
            "Use existing-features mode with --candidate-features, --cell-regions, --bud-regions."
        )

    labelled_csv = None if args.skip_validation else args.labelled_csv
    expected_movies = _resolve_expected_movies(args)

    if args.candidate_features is not None:
        if args.cell_regions is None or args.bud_regions is None:
            raise SystemExit("existing-features mode requires --cell-regions and --bud-regions")
        run_existing_features_mode(
            candidate_features=args.candidate_features,
            cell_regions=args.cell_regions,
            bud_regions=args.bud_regions,
            out=args.out,
            bud_masks=args.bud_masks,
            cell_masks=args.cell_masks,
            mother_model=args.mother_model,
            bundle_path=args.bundle_path,
            bundle_root=args.bundle_root,
            confidence_tiers=args.confidence_tiers,
            frame_interval_min=args.frame_interval_min,
            movie_name=args.movie_name,
            labelled_csv=labelled_csv,
            seed=args.seed,
            expected_movies=expected_movies,
        )
        return 0

    if args.crop_run_root is None:
        raise SystemExit(
            "Provide existing-features inputs (--candidate-features, --cell-regions, --bud-regions) "
            "or eval-dir convenience (--crop-run-root)."
        )

    if args.movies:
        movies = list(args.movies)
    elif args.n_movies:
        movies = [f"mov{i}" for i in range(1, args.n_movies + 1)]
    else:
        movies = [f"mov{i}" for i in range(1, 7)]

    if expected_movies is None:
        expected_movies = movies

    candidates, cells, buds, warnings = resolve_eval_dir_inputs(
        crop_run_root=Path(expand_path(str(args.crop_run_root))),
        approach=args.approach,
        movies=movies,
        config_dir=args.config_dir,
        delta_pattern=args.delta_pattern,
        load_candidates_fn=_load_candidates_for_movie,
        strip_manual_fn=_strip_manual_labels,
    )
    run_research_inference_core(
        candidates=candidates,
        cell_regions=cells,
        bud_regions=buds,
        out=args.out,
        mother_model=args.mother_model,
        bundle_path=args.bundle_path,
        bundle_root=args.bundle_root,
        bundle_name=args.bundle_name,
        confidence_tiers=args.confidence_tiers,
        frame_interval_min=args.frame_interval_min,
        labelled_csv=labelled_csv,
        input_files={
            "crop_run_root": str(args.crop_run_root),
            "approach": args.approach,
            "movies": ",".join(movies),
        },
        warnings=warnings,
        seed=args.seed,
        expected_movies=movies,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
