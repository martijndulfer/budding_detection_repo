"""CLI for thesis results suite.

Evaluates crop_detail × track_version × model_family grids under LOMO held-out
inference. Canonical run: ``experiment_30039765``. Headline condition:
``crop_percentile`` / merged / ``pseudo_extra_trees_q50``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_thesis_config
from .suite import (
    plan_jobs,
    refresh_e2e_metrics,
    refresh_event_panels,
    refresh_interval_metrics,
    refresh_suite_reports,
    run_suite,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Thesis-grade mother-assignment results suite")
    parser.add_argument("--config", type=Path, required=True, help="YAML suite config")
    parser.add_argument("--out", type=Path, required=True, help="Suite output directory")
    parser.add_argument(
        "--experiment-root",
        type=Path,
        default=None,
        help="Top-level scratch experiment dir (provenance + reproduce.sh)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned jobs only")
    parser.add_argument("--only-crop-detail", default=None)
    parser.add_argument("--only-track-version", default=None)
    parser.add_argument(
        "--only-model-family",
        default=None,
        help="Train/score only these model family ids (comma-separated); existing families are untouched",
    )
    parser.add_argument("--reuse", action="store_true", help="Skip complete condition outputs")
    parser.add_argument("--overwrite", action="store_true", help="Force recomputation")
    parser.add_argument(
        "--refresh-e2e-only",
        action="store_true",
        help="Recompute budding recall, e2e, Hungarian, and cell-track metrics from saved inference",
    )
    parser.add_argument(
        "--refresh-intervals-only",
        action="store_true",
        help="Recompute budding interval metrics (end-to-begin) from saved inference",
    )
    parser.add_argument(
        "--refresh-aggregate-only",
        action="store_true",
        help="Recompute pooled/per-movie accuracy aggregates with bootstrap CIs",
    )
    parser.add_argument(
        "--refresh-reports-only",
        action="store_true",
        help="Regenerate markdown reports, panels, SUITE_METRICS from existing metrics",
    )
    parser.add_argument(
        "--refresh-panels-only",
        action="store_true",
        help="Render before/during/after event panel PNGs from saved inference",
    )
    parser.add_argument("--max-combinations", type=int, default=None, help="Smoke-test cap")
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="Bootstrap resamples for top-1 CI (0 disables)",
    )
    parser.add_argument(
        "--rebuild-upstream",
        action="store_true",
        help="Force crop-detail eval tree + candidate rebuild before training",
    )
    parser.add_argument(
        "--build-candidates-if-missing",
        action="store_true",
        help="Build labelled candidates when CSVs are absent (also set in YAML)",
    )
    parser.add_argument(
        "--no-auto-build-upstream",
        action="store_true",
        help="Disable automatic upstream rebuild when symlinks/candidates are missing",
    )
    parser.add_argument(
        "--no-rebuild-candidates-if-deriv-missing",
        action="store_true",
        help="Do not rebuild candidate CSVs when derivative feature columns are missing",
    )
    return parser


def _apply_cli_config_overrides(cfg, args) -> object:
    from dataclasses import replace

    data = cfg.data
    if args.build_candidates_if_missing:
        data = replace(data, build_candidates_if_missing=True)
    if args.no_auto_build_upstream:
        data = replace(data, auto_build_upstream_if_missing=False)
    if args.no_rebuild_candidates_if_deriv_missing:
        data = replace(data, rebuild_candidates_if_deriv_missing=False)
    return replace(cfg, data=data)


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = _apply_cli_config_overrides(load_thesis_config(args.config), args)
    n_bootstrap = int(args.n_bootstrap or 0)

    if args.dry_run:
        jobs = plan_jobs(cfg, max_combinations=args.max_combinations)
        print(f"Config: {args.config}")
        print(f"Output: {args.out}")
        print(f"Jobs: {len(jobs)}")
        for job in jobs:
            print(f"  {job.job_id}")
        return
    if args.refresh_e2e_only:
        refresh_e2e_metrics(
            cfg,
            suite_out=args.out,
            only_crop_detail=args.only_crop_detail,
            only_track_version=args.only_track_version,
        )
        return
    if args.refresh_intervals_only:
        refresh_interval_metrics(
            cfg,
            suite_out=args.out,
            only_crop_detail=args.only_crop_detail,
            only_track_version=args.only_track_version,
        )
        return
    if args.refresh_panels_only:
        refresh_event_panels(
            cfg,
            suite_out=args.out,
            only_crop_detail=args.only_crop_detail,
            only_track_version=args.only_track_version,
        )
        return
    if args.refresh_aggregate_only:
        from .aggregate_accuracy_report import run_aggregate_accuracy_report

        run_aggregate_accuracy_report(
            args.out,
            experiment_root=args.experiment_root,
            n_bootstrap=max(n_bootstrap, 1000) if n_bootstrap > 0 else 1000,
            seed=cfg.model.seed,
        )
        return
    if args.refresh_reports_only:
        refresh_suite_reports(
            cfg,
            suite_out=args.out,
            only_crop_detail=args.only_crop_detail,
            only_track_version=args.only_track_version,
            n_bootstrap=n_bootstrap,
            refresh_panels=True,
        )
        return
    only_model_families = None
    if args.only_model_family:
        only_model_families = [s.strip() for s in str(args.only_model_family).split(",") if s.strip()]

    run_suite(
        cfg,
        out=args.out,
        experiment_root=args.experiment_root,
        suite_config_source=args.config,
        dry_run=False,
        only_crop_detail=args.only_crop_detail,
        only_track_version=args.only_track_version,
        only_model_families=only_model_families,
        reuse=args.reuse,
        overwrite=args.overwrite,
        max_combinations=args.max_combinations,
        n_bootstrap=n_bootstrap,
        force_rebuild_upstream=bool(args.rebuild_upstream),
    )


if __name__ == "__main__":
    main()
