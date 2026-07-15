#!/usr/bin/env python3
"""
Pre-implementation test matrix for boundary-band candidate generation.

Phases:
  1. LOMO on baseline + local_mean (boundary-band, thesis_final_13)
  2. Hyperparameter sweep on baseline (band width × max_candidates, inference-only)
  3. End-to-end Steps 6-8 on mov2 baseline with boundary-band wired into lineage infer
  4. Audit mother-missing and unmatched anchor failures
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from pipeline.experiments.crop_detail_threshold.audit_boundary_band_anchors import (
    audit_anchor_failures,
)
from pipeline.experiments.crop_detail_threshold.run_boundary_band_experiment import (
    DEFAULT_BOUNDARY_BAND_OVERRIDES,
    DEFAULT_BUNDLE,
    DEFAULT_FEATURE_SET,
    DEFAULT_MODEL,
    run_all as run_boundary_band_all,
)
from pipeline.experiments.crop_detail_threshold.run_lineage_infer import (
    run_lineage_infer_for_movie,
)
from pipeline.experiments.crop_detail_threshold.run_lomo import (
    DEFAULT_MOVIES,
    _movie_config_path,
)
from pipeline.paths import expand_path

logger = logging.getLogger(__name__)

BOUNDARY_BAND_LINEAGE_OVERRIDES = {
    "candidate_generation_mode": "boundary_band",
    "mother_candidate_band_scale_from_bud_equivalent_radius": True,
    "mother_candidate_band_width_radii": 1.0,
    "max_final_candidates": 8,
}

DEFAULT_BAND_WIDTHS = [0.5, 1.0, 1.5, 2.0]
DEFAULT_MAX_CANDIDATES = [4, 6, 8]


def _load_nn_lomo_baseline(path: Path) -> dict[str, float]:
    if not path.is_file():
        return {}
    df = pd.read_csv(path)
    out: dict[str, float] = {}
    for _, row in df.iterrows():
        approach = str(row.get("approach", ""))
        if "lomo_macro_top1" in row:
            out[approach] = float(row["lomo_macro_top1"])
    return out


def phase1_lomo(
    *,
    out_root: Path,
    crop_run_root: Path,
    production_experiment_dir: Path,
    bundle_path: Path,
    config_dir: Path,
    delta_pattern: str,
    movies: list[str],
    band_width_radii: float,
    max_candidates: int,
    seed: int,
    max_iter: int,
    tune_c: bool,
) -> list[dict[str, Any]]:
    """LOMO pairwise_logreg on baseline + local_mean."""
    phase_dir = out_root / "phase1_lomo"
    overrides = dict(DEFAULT_BOUNDARY_BAND_OVERRIDES)
    overrides["mother_candidate_band_width_radii"] = float(band_width_radii)
    overrides["max_candidates"] = int(max_candidates)

    logger.info("Phase 1: LOMO baseline + local_mean")
    return run_boundary_band_all(
        crop_run_root=crop_run_root,
        production_experiment_dir=production_experiment_dir,
        config_dir=config_dir,
        delta_pattern=delta_pattern,
        movies=movies,
        approaches=["baseline", "local_mean"],
        out_root=phase_dir,
        bundle_path=bundle_path,
        candidate_generation_overrides=overrides,
        feature_set=DEFAULT_FEATURE_SET,
        model_name=DEFAULT_MODEL,
        seed=seed,
        max_iter=max_iter,
        tune_c=tune_c,
        inference_only=False,
        rescore_from_existing=None,
    )


def phase2_sweep(
    *,
    out_root: Path,
    crop_run_root: Path,
    production_experiment_dir: Path,
    bundle_path: Path,
    config_dir: Path,
    delta_pattern: str,
    movies: list[str],
    band_widths: list[float],
    max_candidates_list: list[int],
    seed: int,
) -> pd.DataFrame:
    """Bundle eval + recall sweep on baseline only."""
    phase_dir = out_root / "phase2_sweep"
    rows: list[dict[str, Any]] = []

    for width in band_widths:
        for max_c in max_candidates_list:
            tag = f"w{width:g}_c{max_c}"
            sweep_out = phase_dir / tag
            overrides = dict(DEFAULT_BOUNDARY_BAND_OVERRIDES)
            overrides["mother_candidate_band_width_radii"] = float(width)
            overrides["max_candidates"] = int(max_c)

            logger.info("Phase 2 sweep: %s", tag)
            result_rows = run_boundary_band_all(
                crop_run_root=crop_run_root,
                production_experiment_dir=production_experiment_dir,
                config_dir=config_dir,
                delta_pattern=delta_pattern,
                movies=movies,
                approaches=["baseline"],
                out_root=sweep_out,
                bundle_path=bundle_path,
                candidate_generation_overrides=overrides,
                feature_set=DEFAULT_FEATURE_SET,
                model_name=DEFAULT_MODEL,
                seed=seed,
                max_iter=100_000,
                tune_c=True,
                inference_only=True,
                rescore_from_existing=None,
            )
            if not result_rows:
                continue
            row = dict(result_rows[0])
            row["band_width_radii"] = float(width)
            row["max_candidates"] = int(max_c)
            row["sweep_tag"] = tag
            rows.append(row)

    sweep_df = pd.DataFrame(rows)
    if not sweep_df.empty:
        sort_cols = ["candidate_recall_anchor_shortlist", "bundle_macro_top1"]
        present = [c for c in sort_cols if c in sweep_df.columns]
        if present:
            sweep_df = sweep_df.sort_values(present, ascending=[False, False])
    sweep_df.to_csv(phase_dir / "sweep_comparison.csv", index=False)
    (phase_dir / "sweep_comparison.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    logger.info("Wrote %s", phase_dir / "sweep_comparison.csv")
    return sweep_df


def phase3_e2e_mov2(
    *,
    out_root: Path,
    crop_run_root: Path,
    production_experiment_dir: Path,
    bundle_path: Path,
    config_dir: Path,
    delta_pattern: str,
    movie: str,
    band_width_radii: float,
    max_candidates: int,
) -> dict[str, Any]:
    """Run Steps 6-8 on one movie with boundary-band candidate generation."""
    phase_dir = out_root / "phase3_e2e"
    phase_dir.mkdir(parents=True, exist_ok=True)

    movie_config_path = _movie_config_path(Path(config_dir), delta_pattern, movie)
    infer_config_dir = phase_dir / "infer_configs"
    infer_config_dir.mkdir(parents=True, exist_ok=True)

    overrides = dict(BOUNDARY_BAND_LINEAGE_OVERRIDES)
    overrides["mother_candidate_band_width_radii"] = float(band_width_radii)
    overrides["max_final_candidates"] = int(max_candidates)
    exp_overrides = {
        "mode": "boundary_band",
        "mother_candidate_band_scale_from_bud_equivalent_radius": True,
        "mother_candidate_band_width_radii": float(band_width_radii),
        "max_candidates": int(max_candidates),
    }

    logger.info("Phase 3: E2E Steps 6-8 %s baseline boundary-band", movie)
    row = run_lineage_infer_for_movie(
        run_name="baseline",
        movie=movie,
        movie_config_path=movie_config_path,
        crop_run_root=crop_run_root,
        production_experiment_dir=production_experiment_dir,
        model_bundle_path=bundle_path,
        infer_config_dir=infer_config_dir,
        feature_set=DEFAULT_FEATURE_SET,
        refresh_frozen=True,
        skip_visualization=True,
        candidate_generation_overrides=overrides,
        force_rerun=True,
    )
    row["candidate_generation_exp_overrides"] = exp_overrides
    (phase_dir / f"e2e_{movie}_summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def phase4_audit(
    *,
    out_root: Path,
    features_dir: Path,
) -> dict[str, Any]:
    """Audit mother-missing and unmatched anchors from labelled feature build."""
    phase_dir = out_root / "phase4_audit"
    phase_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Phase 4: anchor failure audit from %s", features_dir)
    report = audit_anchor_failures(features_dir)
    (phase_dir / "anchor_failure_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if report.get("mother_missing_rows"):
        pd.DataFrame(report["mother_missing_rows"]).to_csv(
            phase_dir / "mother_missing_all.csv", index=False
        )
    if report.get("unmatched_rows"):
        pd.DataFrame(report["unmatched_rows"]).to_csv(
            phase_dir / "unmatched_anchors_all.csv", index=False
        )
    summary_df = pd.DataFrame(report.get("per_movie", []))
    if not summary_df.empty:
        summary_df.to_csv(phase_dir / "per_movie_summary.csv", index=False)
    logger.info("Wrote %s", phase_dir / "anchor_failure_audit.json")
    return report


def write_preflight_summary(
    *,
    out_root: Path,
    lomo_rows: list[dict[str, Any]],
    sweep_df: pd.DataFrame,
    e2e_row: dict[str, Any],
    audit_report: dict[str, Any],
    nn_lomo_path: Path | None,
) -> Path:
    """Combine phase outputs into one go/no-go summary."""
    nn_lomo = _load_nn_lomo_baseline(nn_lomo_path) if nn_lomo_path else {}

    lomo_df = pd.DataFrame(lomo_rows) if lomo_rows else pd.DataFrame()
    best_sweep = None
    if not sweep_df.empty:
        best_sweep = sweep_df.iloc[0].to_dict()

    summary: dict[str, Any] = {
        "out_root": str(out_root),
        "phase1_lomo": lomo_rows,
        "phase2_best_sweep": best_sweep,
        "phase2_sweep_table": sweep_df.to_dict(orient="records") if not sweep_df.empty else [],
        "phase3_e2e": e2e_row,
        "phase4_audit_totals": audit_report.get("totals", {}),
        "nearest_neighbour_lomo_reference": nn_lomo,
        "go_criteria": {
            "lomo_beats_nn_baseline": None,
            "anchor_recall_baseline_ge_0_98": None,
            "e2e_anchor_recall_ok": None,
        },
    }

    if not lomo_df.empty and "baseline" in nn_lomo:
        baseline_lomo = float(
            lomo_df.loc[lomo_df["approach"] == "baseline", "lomo_macro_top1"].iloc[0]
        )
        summary["go_criteria"]["lomo_beats_nn_baseline"] = bool(
            baseline_lomo >= float(nn_lomo["baseline"])
        )
        summary["go_criteria"]["baseline_lomo_macro_top1"] = baseline_lomo
        summary["go_criteria"]["nn_baseline_lomo_macro_top1"] = float(nn_lomo["baseline"])

    if not lomo_df.empty and "candidate_recall_anchor_shortlist" in lomo_df.columns:
        bl_recall = float(
            lomo_df.loc[lomo_df["approach"] == "baseline", "candidate_recall_anchor_shortlist"].iloc[0]
        )
        summary["go_criteria"]["anchor_recall_baseline_ge_0_98"] = bool(bl_recall >= 0.98)
        summary["go_criteria"]["baseline_anchor_recall"] = bl_recall

    anchor_re = e2e_row.get("candidate_recall_anchor_shortlist")
    if anchor_re is not None:
        summary["go_criteria"]["e2e_anchor_recall_ok"] = bool(float(anchor_re) >= 0.95)

    out_path = out_root / "preflight_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Boundary-band preflight summary",
        "",
        "## Phase 1 — LOMO (baseline + local_mean)",
    ]
    if not lomo_df.empty:
        cols = [
            c
            for c in [
                "approach",
                "candidate_recall_anchor_shortlist",
                "mean_candidates_per_event",
                "bundle_macro_top1",
                "lomo_macro_top1",
            ]
            if c in lomo_df.columns
        ]
        lines.append("```")
        lines.append(lomo_df[cols].to_string(index=False))
        lines.append("```")
    else:
        lines.append("_no LOMO results_")

    lines.extend(["", "## Phase 2 — best sweep (baseline)"])
    if best_sweep:
        lines.append(
            f"- tag `{best_sweep.get('sweep_tag')}`: "
            f"recall={best_sweep.get('candidate_recall_anchor_shortlist'):.3f}, "
            f"bundle_top1={best_sweep.get('bundle_macro_top1'):.3f}, "
            f"mean_cands={best_sweep.get('mean_candidates_per_event'):.2f}"
        )
    else:
        lines.append("_no sweep results_")

    lines.extend(["", "## Phase 3 — E2E mov2"])
    lines.append(
        f"- anchor_recall={e2e_row.get('candidate_recall_anchor_shortlist')}, "
        f"acc_ranker_eval={e2e_row.get('accuracy_ranker_evaluable_events')}, "
        f"acc_all={e2e_row.get('mother_acc_all')}"
    )

    lines.extend(["", "## Phase 4 — audit totals"])
    totals = audit_report.get("totals", {})
    lines.append(
        f"- bud_matched={totals.get('n_bud_matched')}, "
        f"mother_missing={totals.get('n_mother_missing')}, "
        f"unmatched={totals.get('n_unmatched')}"
    )

    lines.extend(["", "## Go criteria"])
    for key, val in summary["go_criteria"].items():
        lines.append(f"- {key}: {val}")

    (out_root / "preflight_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote %s", out_path)
    return out_path


def run_preflight(
    *,
    out_root: Path,
    crop_run_root: Path,
    production_experiment_dir: Path,
    bundle_path: Path,
    config_dir: Path,
    delta_pattern: str,
    movies: list[str],
    e2e_movie: str,
    band_width_radii: float,
    max_candidates: int,
    band_widths: list[float],
    max_candidates_list: list[int],
    nn_lomo_reference: Path | None,
    skip_phases: set[str],
    seed: int,
    max_iter: int,
    tune_c: bool,
) -> dict[str, Any]:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    meta = {
        "experiment": "boundary_band_preflight",
        "out_root": str(out_root),
        "crop_run_root": str(crop_run_root),
        "bundle_path": str(bundle_path),
        "band_width_radii_default": band_width_radii,
        "max_candidates_default": max_candidates,
        "band_widths_sweep": band_widths,
        "max_candidates_sweep": max_candidates_list,
        "movies": movies,
        "e2e_movie": e2e_movie,
        "skip_phases": sorted(skip_phases),
    }
    (out_root / "preflight_config.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")

    lomo_rows: list[dict[str, Any]] = []
    sweep_df = pd.DataFrame()
    e2e_row: dict[str, Any] = {}
    audit_report: dict[str, Any] = {}

    if "1" not in skip_phases:
        lomo_rows = phase1_lomo(
            out_root=out_root,
            crop_run_root=crop_run_root,
            production_experiment_dir=production_experiment_dir,
            bundle_path=bundle_path,
            config_dir=config_dir,
            delta_pattern=delta_pattern,
            movies=movies,
            band_width_radii=band_width_radii,
            max_candidates=max_candidates,
            seed=seed,
            max_iter=max_iter,
            tune_c=tune_c,
        )

    if "2" not in skip_phases:
        sweep_df = phase2_sweep(
            out_root=out_root,
            crop_run_root=crop_run_root,
            production_experiment_dir=production_experiment_dir,
            bundle_path=bundle_path,
            config_dir=config_dir,
            delta_pattern=delta_pattern,
            movies=movies,
            band_widths=band_widths,
            max_candidates_list=max_candidates_list,
            seed=seed,
        )

    if "3" not in skip_phases:
        e2e_row = phase3_e2e_mov2(
            out_root=out_root,
            crop_run_root=crop_run_root,
            production_experiment_dir=production_experiment_dir,
            bundle_path=bundle_path,
            config_dir=config_dir,
            delta_pattern=delta_pattern,
            movie=e2e_movie,
            band_width_radii=band_width_radii,
            max_candidates=max_candidates,
        )

    if "4" not in skip_phases:
        features_dir = out_root / "phase1_lomo" / "baseline" / "features"
        if not features_dir.is_dir():
            features_dir = out_root / "phase2_sweep" / f"w{band_width_radii:g}_c{max_candidates}" / "baseline" / "features"
        audit_report = phase4_audit(out_root=out_root, features_dir=features_dir)

    summary_path = write_preflight_summary(
        out_root=out_root,
        lomo_rows=lomo_rows,
        sweep_df=sweep_df,
        e2e_row=e2e_row,
        audit_report=audit_report,
        nn_lomo_path=nn_lomo_reference,
    )
    return {"summary_path": str(summary_path), "out_root": str(out_root)}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Boundary-band pre-implementation test matrix",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--crop-run-root", type=str, required=True)
    parser.add_argument(
        "--production-experiment-dir",
        type=str,
        default="/scratch/$USER/runtime_data/yeast/experiments/delta_1_27206857",
    )
    parser.add_argument("--bundle-path", type=str, default=DEFAULT_BUNDLE)
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--delta-pattern", type=str, default="delta_1")
    parser.add_argument("--movies", nargs="+", default=DEFAULT_MOVIES)
    parser.add_argument("--e2e-movie", type=str, default="mov2")
    parser.add_argument("--band-width-radii", type=float, default=1.0)
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument("--band-widths", nargs="+", type=float, default=DEFAULT_BAND_WIDTHS)
    parser.add_argument("--max-candidates-sweep", nargs="+", type=int, default=DEFAULT_MAX_CANDIDATES)
    parser.add_argument(
        "--nn-lomo-reference",
        type=str,
        default="/scratch/$USER/runtime_data/yeast/crop_detail_threshold/lomo_thesis13_29511456/lomo_comparison.csv",
    )
    parser.add_argument(
        "--skip-phases",
        nargs="*",
        default=[],
        help="Phase numbers to skip, e.g. --skip-phases 2 3",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-iter", type=int, default=100_000)
    parser.add_argument("--no-tune-c", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )
    result = run_preflight(
        out_root=Path(expand_path(args.out)),
        crop_run_root=Path(expand_path(args.crop_run_root)),
        production_experiment_dir=Path(expand_path(args.production_experiment_dir)),
        bundle_path=Path(expand_path(args.bundle_path)),
        config_dir=Path(args.config_dir),
        delta_pattern=args.delta_pattern,
        movies=list(args.movies),
        e2e_movie=str(args.e2e_movie),
        band_width_radii=float(args.band_width_radii),
        max_candidates=int(args.max_candidates),
        band_widths=[float(x) for x in args.band_widths],
        max_candidates_list=[int(x) for x in args.max_candidates_sweep],
        nn_lomo_reference=Path(expand_path(args.nn_lomo_reference))
        if args.nn_lomo_reference
        else None,
        skip_phases=set(str(x) for x in args.skip_phases),
        seed=int(args.seed),
        max_iter=int(args.max_iter),
        tune_c=not args.no_tune_c,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
