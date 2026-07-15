#!/usr/bin/env python3
"""
Phase 2: unified mother-assignment model training, evaluation, and bundling.

Trains and evaluates equal-energy, supervised, pseudo-label, and hybrid models
with LOMO / ladder / pooled schemes. Produces reusable bundles, metrics, plots,
and a consolidated REPORT.md.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from pipeline.experiments.crop_detail_threshold.model_bundle_io import save_bundle_artifacts
from pipeline.experiments.crop_detail_threshold.model_diagnostics import (
    evaluate_bundle_predictions,
    summarize_event_metrics,
)
from pipeline.experiments.crop_detail_threshold.model_training_lomo import (
    run_hybrid_fold_with_bundle,
    run_pseudo_fold_with_bundle,
)
from pipeline.experiments.crop_detail_threshold.model_training_report import (
    build_phase2_report,
    default_interpretation,
    plot_confidence_coverage_accuracy,
    plot_model_top1_comparison,
    plot_pseudo_precision_vs_coverage,
    plot_pseudo_top1_vs_threshold,
    write_all_phase2_tex_tables,
)
from pipeline.experiments.crop_detail_threshold.model_training_schemes import (
    COMPARISON_PAIRS,
    DEFAULT_HYBRID_SETTINGS,
    HybridTrainingSetting,
    filter_hybrid_specs,
    filter_pseudo_specs,
    hybrid_specs_from_settings,
    pseudo_experiment_specs,
    resolve_model_groups,
    resolve_training_schemes,
    smoke_config,
)
from pipeline.experiments.crop_detail_threshold.plot_training_size_generalization import (
    plot_training_size_generalization,
)
from pipeline.experiments.crop_detail_threshold.run_hybrid_pseudo_label_lomo import (
    _train_extra_trees_hybrid,
    _build_hybrid_train_df,
)
from pipeline.experiments.crop_detail_threshold.run_nonlinear_diagnostics import (
    compute_permutation_importance_lomo,
)
from pipeline.experiments.crop_detail_threshold.run_pseudo_label_lomo import (
    THRESHOLD_QUANTILES,
)
from pipeline.experiments.crop_detail_threshold.run_pseudo_reliability_diagnostics import (
    _margin_bins,
    _compare_with_disagreement,
)
from pipeline.experiments.crop_detail_threshold.train_standard_model_bundles import (
    TrainingContext,
    run_training,
    train_model,
    score_with_ranker,
)
from pipeline.experiments.crop_detail_threshold.training_validation import (
    ValidationResult,
    assert_no_test_leakage,
    run_validation_suite,
)
from pipeline.lineages.mother_assignment.models.data import (
    events_with_manual_present,
    load_candidate_table,
)

from pipeline.lineages.mother_assignment.models.feature_sets import get_feature_set

logger = logging.getLogger(__name__)


@dataclass
class Phase2Config:
    labelled_csv: Path
    out_root: Path
    approach: str = "crop_otsu"
    movies: list[str] = field(default_factory=list)
    model_groups: set[str] = field(default_factory=set)
    training_schemes: set[str] = field(default_factory=lambda: {"lomo"})
    feature_set: str = "ee_teacher_curated6"
    normalized_feature_set: str = "ee_teacher_curated6_normalized"
    pseudo_thresholds: tuple[str, ...] = ("Q50", "Q75", "Q90")
    pseudo_modes: tuple[str, ...] = ("hard", "soft")
    hybrid_settings: tuple[HybridTrainingSetting, ...] = DEFAULT_HYBRID_SETTINGS
    seed: int = 7
    overwrite: bool = False
    max_slurm_table_rows: int = 30
    smoke_test: bool = False
    permutation_importance: bool = False
    permutation_repeats: int = 10


def _save_lomo_bundle(
    bundle_dir: Path,
    *,
    ranker: Any,
    feature_cols: list[str],
    manifest: dict[str, Any],
    pred: pd.DataFrame,
    model_type: str,
) -> None:
    diag = evaluate_bundle_predictions(pred)
    save_bundle_artifacts(
        bundle_dir,
        ranker=ranker,
        feature_columns=feature_cols,
        manifest=manifest,
        diagnostics=diag,
        model_type=model_type,
    )


def run_lomo_phase(
    cfg: Phase2Config,
    labelled: pd.DataFrame,
    *,
    out_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """LOMO training and evaluation across all selected model regimes."""
    movies = cfg.movies or sorted(labelled["movie"].astype(str).unique())
    teacher_feature_cols = list(get_feature_set(cfg.feature_set, labelled.columns))
    pairwise_feature_cols = teacher_feature_cols

    pseudo_specs = filter_pseudo_specs(
        pseudo_experiment_specs(
            thresholds=cfg.pseudo_thresholds,
            include_extra_trees="pseudo_extra_trees" in cfg.model_groups,
            include_pairwise="pseudo_pairwise" in cfg.model_groups,
            modes=cfg.pseudo_modes,
            include_supervised=bool(
                cfg.model_groups & {"supervised_extra_trees", "supervised_pairwise"}
            ),
        ),
        cfg.model_groups,
    )
    hybrid_specs = filter_hybrid_specs(
        hybrid_specs_from_settings(
            cfg.hybrid_settings,
            include_baselines=bool(
                cfg.model_groups
                & {"equal_energy_teacher", "supervised_extra_trees", "pseudo_extra_trees", "hybrid_extra_trees"}
            ),
        ),
        cfg.model_groups,
    )

    pseudo_ids = {s.experiment_id for s in pseudo_specs}
    hybrid_only = [s for s in hybrid_specs if s.experiment_id not in pseudo_ids]

    all_preds: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    bundles_root = out_root / "bundles"

    for test_movie in movies:
        train_df = labelled[labelled["movie"].astype(str) != test_movie].copy()
        test_df = labelled[labelled["movie"].astype(str) == test_movie].copy()
        if train_df["is_manual_mother"].nunique() < 2 or test_df.empty:
            continue
        assert_no_test_leakage(train_df, test_df, test_movie)
        logger.info("LOMO fold held-out=%s", test_movie)

        for spec in pseudo_specs:
            try:
                pred, summary = run_pseudo_fold_with_bundle(
                    spec,
                    train_df=train_df,
                    test_df=test_df,
                    pairwise_feature_cols=pairwise_feature_cols,
                    seed=cfg.seed,
                    bundles_root=bundles_root,
                    labelled_csv=str(cfg.labelled_csv),
                    approach=cfg.approach,
                    extra_trees_feature_set=cfg.normalized_feature_set,
                    teacher_feature_cols=teacher_feature_cols,
                    save_bundle=True,
                )
            except (ValueError, AssertionError) as exc:
                logger.warning("Skip %s %s: %s", spec.experiment_id, test_movie, exc)
                continue
            all_preds.append(pred)
            fold_rows.append(summary)

        for spec in hybrid_only:
            try:
                pred, summary = run_hybrid_fold_with_bundle(
                    spec,
                    train_df=train_df,
                    test_df=test_df,
                    pairwise_feature_cols=pairwise_feature_cols,
                    seed=cfg.seed,
                    bundles_root=bundles_root,
                    labelled_csv=str(cfg.labelled_csv),
                    approach=cfg.approach,
                    extra_trees_feature_set=cfg.normalized_feature_set,
                    save_bundle=True,
                )
            except (ValueError, AssertionError) as exc:
                logger.warning("Skip %s %s: %s", spec.experiment_id, test_movie, exc)
                continue
            all_preds.append(pred)
            fold_rows.append(summary)

    pred_all = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    fold_df = pd.DataFrame(fold_rows)
    pred_all.to_csv(out_root / "predictions" / "lomo_predictions.csv", index=False)
    fold_df.to_csv(out_root / "metrics" / "lomo_fold_summary.csv", index=False)
    return pred_all, fold_df


def run_ladder_phase(cfg: Phase2Config, *, work_dir: Path) -> Path | None:
    if "ladder" not in cfg.training_schemes:
        return None
    work_dir.mkdir(parents=True, exist_ok=True)
    ctx = TrainingContext(
        labelled_csv=cfg.labelled_csv,
        out_root=work_dir,
        approach=cfg.approach,
        movies=cfg.movies,
        models=["pairwise_logreg", "extra_trees"],
        pairwise_feature_set=cfg.feature_set,
        extra_trees_feature_set=cfg.normalized_feature_set,
        seed=cfg.seed,
        overwrite=cfg.overwrite,
        min_train_movies=1,
        max_train_movies=min(5, len(cfg.movies) - 1),
    )
    run_training(ctx, schemes={"ladder"})
    if ctx.ladder_aggregated is not None and not ctx.ladder_aggregated.empty:
        ctx.ladder_aggregated.to_csv(cfg.out_root / "metrics" / "training_size_generalization.csv", index=False)
    ladder_preds = [r["predictions"] for r in ctx.bundle_records if r["training_scheme"] == "ladder"]
    if ladder_preds:
        pd.concat(ladder_preds, ignore_index=True).to_csv(
            cfg.out_root / "predictions" / "ladder_predictions.csv", index=False
        )
    try:
        plot_training_size_generalization(
            ladder_aggregated=ctx.ladder_aggregated,
            out_dir=cfg.out_root / "plots",
        )
    except ValueError as exc:
        logger.warning("Ladder plot skipped: %s", exc)
    return work_dir


def run_pooled_phase(cfg: Phase2Config, labelled: pd.DataFrame) -> None:
    if "pooled" not in cfg.training_schemes:
        return
    prod = cfg.out_root / "bundles" / "production"
    prod.mkdir(parents=True, exist_ok=True)
    teacher_feature_cols = list(get_feature_set(cfg.feature_set, labelled.columns))
    pairwise_feature_cols = teacher_feature_cols
    pooled_preds: list[pd.DataFrame] = []

    if "supervised_extra_trees" in cfg.model_groups:
        ranker, cols, _ = train_model(
            labelled,
            model_type="extra_trees",
            feature_set_name=cfg.normalized_feature_set,
            feature_cols=pairwise_feature_cols,
            seed=cfg.seed,
        )
        pred = score_with_ranker(labelled, ranker, cols, model_type="extra_trees")
        pred["experiment_id"] = "supervised_extra_trees"
        pooled_preds.append(pred)
        manifest = {
            "model_name": "supervised_extra_trees",
            "training_regime": "pooled",
            "feature_set": cfg.normalized_feature_set,
            "train_movies": cfg.movies,
            "validation_movies": cfg.movies,
            "validation_type": "in_sample_all_movies",
            "seed": cfg.seed,
            "labelled_csv": str(cfg.labelled_csv),
        }
        _save_lomo_bundle(
            prod / "supervised_extra_trees",
            ranker=ranker,
            feature_cols=cols,
            manifest=manifest,
            pred=pred,
            model_type="extra_trees",
        )

    if cfg.model_groups & {"hybrid_extra_trees", "all"}:
        from pipeline.experiments.crop_detail_threshold.run_pseudo_label_lomo import (
            _apply_pseudo_labels,
            _event_table_from_predictions,
            _fold_margin_threshold,
            _pseudo_selection,
            _score_equal_energy,
        )

        setting = next((s for s in cfg.hybrid_settings if s.threshold == "Q75" and s.pseudo_weight == 0.5), None)
        if setting:
            teacher = _score_equal_energy(labelled, teacher_feature_cols)
            events = _event_table_from_predictions(teacher)
            thr = _fold_margin_threshold(events, THRESHOLD_QUANTILES["Q75"])
            selected, _ = _pseudo_selection(events, threshold_value=thr)
            hybrid_train = _build_hybrid_train_df(labelled, selected, pseudo_weight=setting.pseudo_weight)
            ranker = _train_extra_trees_hybrid(
                hybrid_train,
                feature_set_name=cfg.normalized_feature_set,
                seed=cfg.seed,
            )
            pred = score_with_ranker(labelled, ranker, list(ranker.feature_cols), model_type="extra_trees")
            eid = setting.experiment_id
            pred["experiment_id"] = eid
            pooled_preds.append(pred)
            manifest = {
                "model_name": eid,
                "training_regime": "pooled",
                "feature_set": cfg.normalized_feature_set,
                "pseudo_threshold": "Q75",
                "pseudo_weight": setting.pseudo_weight,
                "train_movies": cfg.movies,
                "validation_type": "in_sample_all_movies",
                "seed": cfg.seed,
                "labelled_csv": str(cfg.labelled_csv),
            }
            _save_lomo_bundle(
                prod / eid,
                ranker=ranker,
                feature_cols=list(ranker.feature_cols),
                manifest=manifest,
                pred=pred,
                model_type="extra_trees",
            )

    if pooled_preds:
        pd.concat(pooled_preds, ignore_index=True).to_csv(
            cfg.out_root / "predictions" / "pooled_predictions.csv", index=False
        )


def aggregate_lomo_metrics(
    pred_all: pd.DataFrame,
    fold_df: pd.DataFrame,
    *,
    out_root: Path,
) -> dict[str, pd.DataFrame]:
    metrics_dir = out_root / "metrics"
    if pred_all.empty:
        return {}

    pred_all = pred_all.copy()
    pred_all["model_regime"] = pred_all.get("experiment_id", pred_all.get("model_name", "")).astype(str)

    overall_rows: list[dict[str, Any]] = []
    per_movie_rows: list[dict[str, Any]] = []
    track_frames: list[pd.DataFrame] = []
    cal_frames: list[pd.DataFrame] = []
    margin_bin_frames: list[pd.DataFrame] = []
    comparison_frames: list[pd.DataFrame] = []

    for model, sub in pred_all.groupby("model_regime"):
        em = dict(summarize_event_metrics(sub))
        em["model_regime"] = model
        overall_rows.append(em)
        for movie, g in sub.groupby("movie"):
            row = dict(summarize_event_metrics(g))
            row["movie"] = movie
            row["model_regime"] = model
            per_movie_rows.append(row)
        diag = evaluate_bundle_predictions(sub)
        tr = diag.per_track_reliability.copy()
        if not tr.empty:
            tr["model_regime"] = model
            track_frames.append(tr)
        cal = diag.confidence_calibration.copy()
        if not cal.empty:
            cal["model_regime"] = model
            cal_frames.append(cal)
        ev = diag.events_with_margins
        if not ev.empty:
            mb = _margin_bins(ev.assign(model_regime=model))
            if not mb.empty:
                mb["model_regime"] = model
                margin_bin_frames.append(mb)

    overall = pd.DataFrame(overall_rows)
    per_movie = pd.DataFrame(per_movie_rows) if per_movie_rows else pd.DataFrame()
    track_all = pd.concat(track_frames, ignore_index=True) if track_frames else pd.DataFrame()
    cal_all = pd.concat(cal_frames, ignore_index=True) if cal_frames else pd.DataFrame()
    margin_bins = pd.concat(margin_bin_frames, ignore_index=True) if margin_bin_frames else pd.DataFrame()

    overall.to_csv(metrics_dir / "overall_metrics.csv", index=False)
    per_movie.to_csv(metrics_dir / "per_movie_metrics.csv", index=False)
    track_all.to_csv(metrics_dir / "per_track_reliability.csv", index=False)

    if not track_all.empty:
        summary = (
            track_all.groupby("model_regime")
            .apply(
                lambda g: pd.Series(
                    {
                        "n_false_attractor": int((g["track_error_type"] == "false_attractor").sum()),
                        "n_under_recovered": int(
                            (g["track_error_type"] == "under_recovered_true_mother").sum()
                        ),
                        "n_high_confidence_repeated_mother": int(
                            (g.get("combined_track_class", pd.Series(dtype=str)) == "high_confidence_repeated_mother").sum()
                        ),
                    }
                )
            )
            .reset_index()
        )
        summary.to_csv(metrics_dir / "track_reliability_summary.csv", index=False)
        fa = track_all[track_all["track_error_type"] == "false_attractor"]
        ur = track_all[track_all["track_error_type"] == "under_recovered_true_mother"]
        fa.to_csv(metrics_dir / "false_attractors.csv", index=False)
        ur.to_csv(metrics_dir / "under_recovered_tracks.csv", index=False)
    else:
        summary = pd.DataFrame()

    cal_all.to_csv(metrics_dir / "confidence_calibration.csv", index=False)
    margin_bins.to_csv(metrics_dir / "margin_bins.csv", index=False)

    pseudo_quality = pd.DataFrame()
    if not fold_df.empty and "pseudo_coverage" in fold_df.columns:
        pseudo_quality = (
            fold_df.dropna(subset=["threshold"])
            .groupby(["experiment_id", "threshold"], as_index=False)
            .agg(
                train_event_coverage=("pseudo_coverage", "mean"),
                pseudo_label_precision_against_manual=("pseudo_precision", "mean"),
                mean_teacher_margin=("margin_threshold", "mean"),
                n_pseudo_events=("n_pseudo_events", "sum"),
            )
            .rename(columns={"experiment_id": "model_regime"})
        )
        pseudo_quality.to_csv(metrics_dir / "pseudo_label_quality.csv", index=False)

    pseudo_summary = overall[overall["model_regime"].str.startswith("pseudo_")] if not overall.empty else pd.DataFrame()
    hybrid_summary = overall[overall["model_regime"].str.startswith("hybrid_")] if not overall.empty else pd.DataFrame()
    if not pseudo_summary.empty:
        pseudo_summary.to_csv(metrics_dir / "pseudo_training_summary.csv", index=False)
    if not hybrid_summary.empty:
        hybrid_summary.to_csv(metrics_dir / "hybrid_training_summary.csv", index=False)

    for a, b, label in COMPARISON_PAIRS:
        pa = pred_all[pred_all["model_regime"] == a]
        pb = pred_all[pred_all["model_regime"] == b]
        if pa.empty or pb.empty:
            continue
        row = _compare_with_disagreement(pa, pb, model_a=a, model_b=b, comparison_name=label)
        comparison_frames.append(row)
    comparisons = pd.DataFrame(comparison_frames) if comparison_frames else pd.DataFrame()
    comparisons.to_csv(metrics_dir / "model_disagreement_summary.csv", index=False)

    return {
        "overall": overall,
        "per_movie": per_movie,
        "track_summary": summary,
        "calibration": cal_all,
        "pseudo_quality": pseudo_quality,
        "pseudo_summary": pseudo_summary,
        "hybrid_summary": hybrid_summary,
        "comparisons": comparisons,
        "track_all": track_all,
    }


def run_phase2_training(cfg: Phase2Config) -> Path:
    if cfg.out_root.exists() and not cfg.overwrite:
        raise FileExistsError(f"Output exists: {cfg.out_root} (use --overwrite)")
    for sub in ("bundles", "predictions", "metrics", "plots", "tables_tex"):
        (cfg.out_root / sub).mkdir(parents=True, exist_ok=True)

    labelled = events_with_manual_present(load_candidate_table(cfg.labelled_csv))
    if not cfg.movies:
        cfg.movies = sorted(labelled["movie"].astype(str).unique())

    pred_all = pd.DataFrame()
    fold_df = pd.DataFrame()
    if "lomo" in cfg.training_schemes:
        pred_all, fold_df = run_lomo_phase(cfg, labelled, out_root=cfg.out_root)

    ladder_work = cfg.out_root / "_work_ladder"
    if "ladder" in cfg.training_schemes:
        run_ladder_phase(cfg, work_dir=ladder_work)

    if "pooled" in cfg.training_schemes:
        run_pooled_phase(cfg, labelled)

    metrics = aggregate_lomo_metrics(pred_all, fold_df, out_root=cfg.out_root)

    validation = ValidationResult(passed=True)
    if "lomo" in cfg.training_schemes:
        validation = run_validation_suite(
            pred_all=pred_all,
            fold_df=fold_df,
            labelled=labelled,
            movies=cfg.movies,
        )
        (cfg.out_root / "metrics" / "validation_results.json").write_text(
            json.dumps({"passed": validation.passed, "checks": validation.checks}, indent=2),
            encoding="utf-8",
        )
        if not validation.passed:
            failed = [c for c in validation.checks if not c["passed"]]
            logger.warning("Validation suite: %d failed checks", len(failed))
            for check in failed[:10]:
                logger.warning("  %s: %s", check["check"], check.get("detail", ""))

    if cfg.permutation_importance:
        perm_by_fold, perm_summary = compute_permutation_importance_lomo(
            labelled,
            normalized_feature_set=cfg.normalized_feature_set,
            seed=cfg.seed,
            n_repeats=cfg.permutation_repeats,
        )
        perm_by_fold.to_csv(cfg.out_root / "metrics" / "permutation_importance_by_fold.csv", index=False)
        perm_summary.to_csv(cfg.out_root / "metrics" / "feature_importance.csv", index=False)

    plots_dir = cfg.out_root / "plots"
    overall = metrics.get("overall", pd.DataFrame())
    if not overall.empty:
        plot_model_top1_comparison(overall, plots_dir / "model_top1_comparison.png")
    if not fold_df.empty:
        plot_pseudo_top1_vs_threshold(fold_df, plots_dir / "pseudo_top1_vs_threshold.png")
    pq = metrics.get("pseudo_quality", pd.DataFrame())
    if not pq.empty:
        plot_pseudo_precision_vs_coverage(pq, plots_dir / "pseudo_precision_vs_coverage.png")
    cal = metrics.get("calibration", pd.DataFrame())
    if not cal.empty:
        plot_confidence_coverage_accuracy(cal, plots_dir / "confidence_coverage_accuracy.png")

    ladder_summary = None
    ladder_path = cfg.out_root / "metrics" / "training_size_generalization.csv"
    if ladder_path.exists():
        ladder_summary = pd.read_csv(ladder_path)

    header = {
        "labelled_csv": str(cfg.labelled_csv),
        "approach": cfg.approach,
        "movies": cfg.movies,
        "model_groups": sorted(cfg.model_groups),
        "training_schemes": sorted(cfg.training_schemes),
        "feature_set": cfg.feature_set,
        "normalized_feature_set": cfg.normalized_feature_set,
        "seed": cfg.seed,
        "smoke_test": cfg.smoke_test,
    }
    interpretation = default_interpretation(overall)
    output_files = {p.name: str(p) for p in cfg.out_root.rglob("*") if p.is_file()}

    report = build_phase2_report(
        header=header,
        overall_metrics=overall,
        pseudo_quality=metrics.get("pseudo_quality", pd.DataFrame()),
        pseudo_summary=metrics.get("pseudo_summary", pd.DataFrame()),
        hybrid_summary=metrics.get("hybrid_summary", pd.DataFrame()),
        track_summary=metrics.get("track_summary", pd.DataFrame()),
        calibration=metrics.get("calibration", pd.DataFrame()),
        ladder_summary=ladder_summary,
        comparisons=metrics.get("comparisons", pd.DataFrame()),
        interpretation=interpretation,
        output_files=output_files,
    )
    (cfg.out_root / "REPORT.md").write_text(report, encoding="utf-8")

    write_all_phase2_tex_tables(
        out_dir=cfg.out_root / "tables_tex",
        header=header,
        overall_metrics=overall,
        per_movie_metrics=metrics.get("per_movie", pd.DataFrame()),
        pseudo_quality=metrics.get("pseudo_quality", pd.DataFrame()),
        pseudo_summary=metrics.get("pseudo_summary", pd.DataFrame()),
        hybrid_summary=metrics.get("hybrid_summary", pd.DataFrame()),
        track_summary=metrics.get("track_summary", pd.DataFrame()),
        calibration=metrics.get("calibration", pd.DataFrame()),
        comparisons=metrics.get("comparisons", pd.DataFrame()),
        ladder_summary=ladder_summary,
    )

    manifest = {
        "phase": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "header": header,
        "n_lomo_predictions": int(len(pred_all)),
        "validation_passed": validation.passed,
        "output_files": output_files,
    }
    (cfg.out_root / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    print(report[: min(8000, len(report))])
    logger.info("Phase 2 training complete: %s", cfg.out_root)
    return cfg.out_root


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labelled-csv", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--approach", default="crop_otsu")
    p.add_argument("--movies", nargs="+", default=None)
    p.add_argument("--models", nargs="+", default=["all"])
    p.add_argument("--training-scheme", default="all", choices=["lomo", "ladder", "pooled", "all"])
    p.add_argument("--feature-set", default="ee_teacher_curated6")
    p.add_argument("--normalized-feature-set", default="ee_teacher_curated6_normalized")
    p.add_argument("--pseudo-thresholds", nargs="+", default=["Q50", "Q75", "Q90"])
    p.add_argument("--pseudo-modes", nargs="+", default=["hard", "soft"])
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--max-slurm-table-rows", type=int, default=30)
    p.add_argument("--permutation-importance", action="store_true")
    p.add_argument("--permutation-repeats", type=int, default=10)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.smoke_test:
        sc = smoke_config()
        cfg = Phase2Config(
            labelled_csv=args.labelled_csv,
            out_root=args.out_root,
            approach=args.approach,
            movies=list(sc["movies"]),  # type: ignore[arg-type]
            model_groups=set(sc["model_groups"]),  # type: ignore[arg-type]
            training_schemes=set(sc["training_schemes"]),  # type: ignore[arg-type]
            pseudo_thresholds=tuple(sc["pseudo_thresholds"]),  # type: ignore[arg-type]
            pseudo_modes=tuple(sc["pseudo_modes"]),  # type: ignore[arg-type]
            hybrid_settings=tuple(sc["hybrid_settings"]),  # type: ignore[arg-type]
            seed=args.seed,
            overwrite=args.overwrite,
            smoke_test=True,
            permutation_importance=args.permutation_importance,
            permutation_repeats=args.permutation_repeats,
        )
    else:
        cfg = Phase2Config(
            labelled_csv=args.labelled_csv,
            out_root=args.out_root,
            approach=args.approach,
            movies=list(args.movies) if args.movies else [],
            model_groups=resolve_model_groups(args.models),
            training_schemes=resolve_training_schemes(args.training_scheme),
            feature_set=args.feature_set,
            normalized_feature_set=args.normalized_feature_set,
            pseudo_thresholds=tuple(args.pseudo_thresholds),
            pseudo_modes=tuple(args.pseudo_modes),
            seed=args.seed,
            overwrite=args.overwrite,
            max_slurm_table_rows=args.max_slurm_table_rows,
            permutation_importance=args.permutation_importance,
            permutation_repeats=args.permutation_repeats,
        )

    run_phase2_training(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
