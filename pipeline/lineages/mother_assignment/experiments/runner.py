"""Orchestrate multi-stage mother-assignment validation experiment matrix runs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import pandas as pd

from .config import ValidationConfig, load_validation_config
from .splits import complement_split, predefined_minimal_training_sets
from .stats import (
    bootstrap_topk_ci,
    mcnemar_exact_p_value,
    mcnemar_table,
    paired_bootstrap_difference_ci,
    permutation_paired_accuracy_test,
)
from pipeline.step_cache import step_cache_is_valid




def _repo_root() -> Path:
    """Return repository root inferred from this module location."""
    return Path(__file__).resolve().parents[4]


def _lineage_experiments_dir() -> Path:
    """Return directory containing standalone lineage experiment scripts."""
    return _repo_root() / "scripts" / "lineage_experiments"


def _experiment_script(name: str) -> Path:
    """Resolve a named experiment script path under ``scripts/lineage_experiments``."""
    return _lineage_experiments_dir() / name


def _subprocess_env() -> dict[str, str]:
    """Build subprocess env with ``pipeline/lineages`` prepended to ``PYTHONPATH``."""
    env = os.environ.copy()
    lineages_path = _repo_root() / "pipeline" / "lineages"
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{lineages_path}{os.pathsep}{prev}" if prev else str(lineages_path)
    )
    return env


def ensure_dir(path: Path) -> None:
    """Create a directory recursively when missing."""
    path.mkdir(parents=True, exist_ok=True)


def run_cmd(cmd: Sequence[str], *, dry_run: bool = False) -> None:
    """Print and execute a subprocess command in repository root."""
    print("\n$ " + " ".join(str(c) for c in cmd))
    if dry_run:
        return
    subprocess.run(
        [str(c) for c in cmd],
        check=True,
        cwd=str(_repo_root()),
        env=_subprocess_env(),
    )


def python_cmd() -> str:
    """Return current Python interpreter path for child commands."""
    return sys.executable


def run_model_train(
    *,
    candidates: Path,
    model: str,
    feature_set: str,
    candidate_filter: str,
    out: Path,
    dry_run: bool = False,
) -> None:
    """Run LOMO model-training script for one model/feature/filter combination."""
    cmd = [
        python_cmd(),
        "-m",
        "mother_assignment.models.train",
        "--candidates",
        str(candidates),
        "--model",
        model,
        "--feature-set",
        feature_set,
        "--candidate-filter",
        candidate_filter,
        "--out",
        str(out),
    ]
    run_cmd(cmd, dry_run=dry_run)


def run_combinatorial_holdout(
    *,
    candidates: Path,
    model: str,
    feature_set: str,
    candidate_filter: str,
    out: Path,
    max_heldout: int,
    dry_run: bool = False,
) -> None:
    """Run combinatorial holdout analysis for one configuration."""
    cmd = [
        python_cmd(),
        str(_experiment_script("analyze_heldout_movie_combinations.py")),
        "--candidates",
        str(candidates),
        "--model",
        model,
        "--feature-set",
        feature_set,
        "--candidate-filter",
        candidate_filter,
        "--max-heldout",
        str(max_heldout),
        "--out",
        str(out),
    ]
    run_cmd(cmd, dry_run=dry_run)


def run_end_to_end(
    *,
    base_config: Path,
    train_movies: Sequence[str],
    test_movies: Sequence[str],
    models: Sequence[str],
    feature_set: str,
    candidate_filter: str,
    out: Path,
    reuse_feature_tables: bool = False,
    reuse_models: bool = False,
    dry_run: bool = False,
) -> None:
    """Run end-to-end train/infer/eval experiment for one train/test split."""
    cmd = [
        python_cmd(),
        str(_experiment_script("end_to_end_train_infer_eval.py")),
        "--config",
        str(base_config),
        "--train-movies",
        *list(train_movies),
        "--test-movies",
        *list(test_movies),
        "--models",
        *list(models),
        "--feature-set",
        feature_set,
        "--candidate-filter",
        candidate_filter,
        "--out",
        str(out),
    ]
    if reuse_feature_tables:
        cmd.append("--reuse-feature-tables")
    if reuse_models:
        cmd.append("--reuse-models")
    run_cmd(cmd, dry_run=dry_run)


def collect_model_summaries(root: Path) -> pd.DataFrame:
    """Collect available summary CSVs from matrix output directories."""
    rows = []
    for path in root.rglob("lomo_summary.csv"):
        try:
            df = pd.read_csv(path)
            df["source_file"] = str(path)
            rows.append(df)
        except Exception as exc:
            print(f"Could not read {path}: {exc}")
    for path in root.rglob("end_to_end_summary.csv"):
        try:
            df = pd.read_csv(path)
            df["source_file"] = str(path)
            rows.append(df)
        except Exception as exc:
            print(f"Could not read {path}: {exc}")
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run_01_lomo(cfg: ValidationConfig, *, dry_run: bool = False) -> None:
    """Stage 01: run leave-one-movie-out evaluations over model matrix."""
    base = cfg.output_root / "01_lomo"
    ensure_dir(base)
    for feature_set in cfg.feature_sets:
        for model in cfg.models:
            for filt in cfg.candidate_filters:
                out = base / f"{model}__{feature_set}__{filt}"
                run_model_train(
                    candidates=cfg.candidates_v3,
                    model=model,
                    feature_set=feature_set,
                    candidate_filter=filt,
                    out=out,
                    dry_run=dry_run,
                )


def run_02_combinatorial_holdout(cfg: ValidationConfig, *, dry_run: bool = False) -> None:
    """Stage 02: run held-out movie-combination sensitivity evaluations."""
    base = cfg.output_root / "02_combinatorial_holdout"
    ensure_dir(base)
    for model in cfg.models:
        out = base / f"{model}__{cfg.final_feature_set}__{cfg.final_candidate_filter}"
        run_combinatorial_holdout(
            candidates=cfg.candidates_v3,
            model=model,
            feature_set=cfg.final_feature_set,
            candidate_filter=cfg.final_candidate_filter,
            max_heldout=cfg.max_heldout,
            out=out,
            dry_run=dry_run,
        )


def run_03_end_to_end(cfg: ValidationConfig, *, dry_run: bool = False, reuse: bool = False) -> None:
    """Stage 03: run train/infer/eval with configured or default movie splits."""
    base = cfg.output_root / "03_end_to_end"
    ensure_dir(base)
    splits = dict(cfg.end_to_end_splits)
    if not splits and cfg.train_movies and cfg.test_movies:
        splits = {"main": {"train": cfg.train_movies, "test": cfg.test_movies}}
    if not splits:
        # Default complementary split from your current best setup.
        splits = {
            "train_mov136_test_mov245": {
                "train": ["mov1", "mov3", "mov6"],
                "test": ["mov2", "mov4", "mov5"],
            },
            "train_mov245_test_mov136": {
                "train": ["mov2", "mov4", "mov5"],
                "test": ["mov1", "mov3", "mov6"],
            },
        }
    for name, split in splits.items():
        out = base / name

        # Reuse should only be requested if this specific matrix output directory
        # already contains cached feature tables. Otherwise build them once.
        required_cache = [
            out / "train_labelled_candidates.csv",
            out / "test_unlabelled_candidates.csv",
            out / "test_hidden_labels.csv",
        ]
        run_cache_cfg = out / "end_to_end_run_config.yaml"
        run_cache_payload = {
            "config_path": str(cfg.base_config.resolve()),
            "train_movies": list(split["train"]),
            "test_movies": list(split["test"]),
            "models": list(cfg.models),
            "feature_set": cfg.final_feature_set,
            "candidate_filter": cfg.final_candidate_filter,
        }
        reuse_here = bool(
            reuse
            and step_cache_is_valid(
                outputs=required_cache,
                config_path=run_cache_cfg,
                current_payload=run_cache_payload,
            )
        )

        if reuse and not reuse_here:
            missing = [str(p) for p in [*required_cache, run_cache_cfg] if not p.exists()]
            print(
                f"[reuse requested] No complete cache for split {name}; "
                f"or run config mismatch; building feature tables/models once. Missing: {missing}"
            )

        run_end_to_end(
            base_config=cfg.base_config,
            train_movies=split["train"],
            test_movies=split["test"],
            models=cfg.models,
            feature_set=cfg.final_feature_set,
            candidate_filter=cfg.final_candidate_filter,
            out=out,
            reuse_feature_tables=reuse_here,
            reuse_models=reuse_here,
            dry_run=dry_run,
        )


def run_05_candidate_sparsity(cfg: ValidationConfig, *, dry_run: bool) -> None:
    """Feature-input degradation robustness.

    This stage does not remove candidate rows. It keeps candidate generation fixed
    and degrades feature values to simulate lower-quality extraction.
    """
    base = cfg.output_root / "05_input_degradation"
    ensure_dir(base)

    cmd = [
        python_cmd(),
        "-m",
        "mother_assignment.experiments.input_degradation",
        "--candidates",
        str(cfg.candidates_v3),
        "--models",
        *list(cfg.models),
        "--feature-set",
        cfg.final_feature_set,
        "--candidate-filter",
        cfg.final_candidate_filter,
        "--out",
        str(base),
    ]

    if getattr(cfg, "input_degradations", None):
        cmd.extend(["--degradations", *list(cfg.input_degradations)])

    run_cmd(cmd, dry_run=dry_run)

def run_07_statistical_tests(cfg: ValidationConfig) -> None:
    """Run post-hoc statistical tests on existing prediction tables.

    This expects predictions from 01_lomo or 03_end_to_end. It searches for
    prediction files and writes descriptive bootstrap/McNemar outputs where
    pairs can be identified.
    """
    out = cfg.output_root / "07_statistical_tests"
    ensure_dir(out)

    prediction_files = list(cfg.output_root.rglob("lomo_predictions.csv")) + list(
        cfg.output_root.rglob("test_predictions_evaluated.csv")
    )
    rows = []
    for p in prediction_files:
        try:
            pred = pd.read_csv(p)
            label = str(p.parent.relative_to(cfg.output_root))
            for k in [1, 2, 3]:
                ci = bootstrap_topk_ci(pred, k=k, n_bootstrap=cfg.n_bootstrap, seed=cfg.random_seed)
                rows.append({"source": label, "k": k, **ci})
        except Exception as exc:
            print(f"Skipping {p}: {exc}")
    pd.DataFrame(rows).to_csv(out / "bootstrap_topk_confidence_intervals.csv", index=False)

    # Pairwise comparisons among end-to-end model outputs within each split.
    pair_rows = []
    for split_dir in (cfg.output_root / "03_end_to_end").glob("*"):
        if not split_dir.is_dir():
            continue
        model_preds = {}
        for model_dir in split_dir.iterdir():
            pred_path = model_dir / "test_predictions_evaluated.csv"
            if pred_path.exists():
                model_preds[model_dir.name] = pd.read_csv(pred_path)
        models = sorted(model_preds)
        for i, a in enumerate(models):
            for b in models[i + 1 :]:
                for k in [1, 2, 3]:
                    boot = paired_bootstrap_difference_ci(
                        model_preds[a],
                        model_preds[b],
                        k=k,
                        n_bootstrap=cfg.n_bootstrap,
                        seed=cfg.random_seed,
                    )
                    tab = mcnemar_table(model_preds[a], model_preds[b], k=k)
                    perm = permutation_paired_accuracy_test(
                        model_preds[a],
                        model_preds[b],
                        k=k,
                        n_permutations=cfg.n_bootstrap,
                        seed=cfg.random_seed,
                    )
                    pair_rows.append(
                        {
                            "split": split_dir.name,
                            "model_a": a,
                            "model_b": b,
                            "k": k,
                            "paired_bootstrap_delta_a_minus_b": boot["delta"],
                            "paired_bootstrap_ci_low": boot["ci_low"],
                            "paired_bootstrap_ci_high": boot["ci_high"],
                            "paired_bootstrap_p_two_sided": boot["p_two_sided"],
                            "permutation_delta_a_minus_b": perm["delta"],
                            "permutation_p_two_sided": perm["p_two_sided"],
                            "mcnemar_p_exact": mcnemar_exact_p_value(tab),
                            **{f"mcnemar_{kk}": vv for kk, vv in tab.items()},
                        }
                    )
    pd.DataFrame(pair_rows).to_csv(out / "paired_model_comparisons.csv", index=False)


def run_08_error_audit(cfg: ValidationConfig) -> None:
    """Collect compact top-1 error cases from end-to-end evaluated predictions.

    Only labelled/evaluable events are audited. This avoids counting unlabelled
    raw bud events as wrong predictions.
    """
    out = cfg.output_root / "08_error_audit"
    ensure_dir(out)

    compact_rows = []
    detail_rows = []

    for p in cfg.output_root.rglob("test_predictions_evaluated.csv"):
        try:
            pred = pd.read_csv(p)
        except Exception as exc:
            print(f"Skipping {p}: {exc}")
            continue

        source = str(p.parent.relative_to(cfg.output_root))
        split = p.parent.parent.name
        model = p.parent.name

        if "pred_rank" not in pred.columns:
            print(f"Skipping {p}: missing pred_rank")
            continue

        # Prefer hidden evaluation labels from end-to-end inference.
        if "is_hidden_manual_mother" in pred.columns:
            label_col = "is_hidden_manual_mother"
            event_has_label_col = "event_has_hidden_manual"
        elif "is_manual_mother" in pred.columns:
            label_col = "is_manual_mother"
            event_has_label_col = "event_has_manual"
        else:
            print(f"Skipping {p}: no manual label column")
            continue

        pred[label_col] = pd.to_numeric(pred[label_col], errors="coerce").fillna(0).astype(int)

        if event_has_label_col in pred.columns:
            pred[event_has_label_col] = (
                pd.to_numeric(pred[event_has_label_col], errors="coerce")
                .fillna(0)
                .astype(int)
            )
            pred_eval = pred[pred[event_has_label_col] == 1].copy()
        else:
            # Fallback: keep only events where exactly one manual row exists.
            manual_counts = (
                pred.groupby(["movie", "event_id"])[label_col]
                .sum()
                .reset_index(name="_manual_count")
            )
            valid_events = manual_counts[manual_counts["_manual_count"] == 1][["movie", "event_id"]]
            pred_eval = pred.merge(valid_events, on=["movie", "event_id"], how="inner")

        if pred_eval.empty:
            print(f"Skipping {p}: no labelled/evaluable events")
            continue

        # One top-1 row per event.
        top1 = pred_eval[pred_eval["pred_rank"] == 1].copy()
        wrong_top1 = top1[top1[label_col] == 0].copy()

        if wrong_top1.empty:
            continue

        # Manual row per event, including its rank and score.
        manual = pred_eval[pred_eval[label_col] == 1].copy()

        manual_cols = ["movie", "event_id"]
        if "candidate_cell_id" in manual.columns:
            manual_cols.append("candidate_cell_id")
        if "pred_rank" in manual.columns:
            manual_cols.append("pred_rank")
        if "model_score" in manual.columns:
            manual_cols.append("model_score")

        manual_small = manual[manual_cols].copy()
        rename = {}
        if "candidate_cell_id" in manual_small.columns:
            rename["candidate_cell_id"] = "manual_mother_cell_id"
        if "pred_rank" in manual_small.columns:
            rename["pred_rank"] = "manual_rank"
        if "model_score" in manual_small.columns:
            rename["model_score"] = "manual_score"
        manual_small = manual_small.rename(columns=rename)

        wrong_cols = ["movie", "event_id"]
        if "candidate_cell_id" in wrong_top1.columns:
            wrong_cols.append("candidate_cell_id")
        if "model_score" in wrong_top1.columns:
            wrong_cols.append("model_score")

        wrong_small = wrong_top1[wrong_cols].copy()
        rename = {}
        if "candidate_cell_id" in wrong_small.columns:
            rename["candidate_cell_id"] = "predicted_mother_cell_id"
        if "model_score" in wrong_small.columns:
            rename["model_score"] = "predicted_score"
        wrong_small = wrong_small.rename(columns=rename)

        compact = wrong_small.merge(manual_small, on=["movie", "event_id"], how="left")
        compact["source"] = source
        compact["split"] = split
        compact["model"] = model

        if "predicted_score" in compact.columns and "manual_score" in compact.columns:
            compact["score_margin_pred_minus_manual"] = (
                compact["predicted_score"] - compact["manual_score"]
            )

        # Optional useful columns if present in original top1 row.
        for extra in [
            "event_margin",
            "top1_minus_top2_margin",
            "candidate_filter",
            "feature_set",
        ]:
            if extra in wrong_top1.columns and extra not in compact.columns:
                extra_small = wrong_top1[["movie", "event_id", extra]].copy()
                compact = compact.merge(extra_small, on=["movie", "event_id"], how="left")

        compact_rows.append(compact)

        detail = pred_eval.merge(
            compact[["movie", "event_id"]].drop_duplicates(),
            on=["movie", "event_id"],
            how="inner",
        ).copy()
        detail["source"] = source
        detail["split"] = split
        detail["model"] = model
        detail_rows.append(detail)

    if compact_rows:
        compact_df = pd.concat(compact_rows, ignore_index=True)

        preferred = [
            "source",
            "split",
            "model",
            "movie",
            "event_id",
            "predicted_mother_cell_id",
            "manual_mother_cell_id",
            "manual_rank",
            "predicted_score",
            "manual_score",
            "score_margin_pred_minus_manual",
        ]
        cols = [c for c in preferred if c in compact_df.columns] + [
            c for c in compact_df.columns if c not in preferred
        ]
        compact_df = compact_df[cols]

        compact_df.to_csv(out / "top1_wrong_events_compact.csv", index=False)

        summary = (
            compact_df.groupby(["split", "model", "movie"], as_index=False)
            .size()
            .rename(columns={"size": "n_top1_wrong_events"})
            .sort_values(["split", "model", "movie"])
        )
        summary.to_csv(out / "top1_wrong_event_summary.csv", index=False)

        print(f"Wrote: {out / 'top1_wrong_events_compact.csv'}")
        print(f"Wrote: {out / 'top1_wrong_event_summary.csv'}")
    else:
        pd.DataFrame().to_csv(out / "top1_wrong_events_compact.csv", index=False)
        pd.DataFrame().to_csv(out / "top1_wrong_event_summary.csv", index=False)

    if detail_rows:
        detail_df = pd.concat(detail_rows, ignore_index=True)
        detail_df.to_csv(out / "top1_wrong_events_all_candidates.csv", index=False)
        print(f"Wrote: {out / 'top1_wrong_events_all_candidates.csv'}")
    else:
        pd.DataFrame().to_csv(out / "top1_wrong_events_all_candidates.csv", index=False)

def run_matrix(cfg: ValidationConfig, stages: Sequence[str], *, dry_run: bool = False, reuse: bool = False) -> None:
    """Run selected matrix stages and persist aggregated summary artifacts."""
    ensure_dir(cfg.output_root)
    (cfg.output_root / "validation_config_resolved.json").write_text(
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in cfg.__dict__.items()}, indent=2),
        encoding="utf-8",
    )

    if "01_lomo" in stages or "all" in stages:
        run_01_lomo(cfg, dry_run=dry_run)
    if "02_combinatorial_holdout" in stages or "all" in stages:
        run_02_combinatorial_holdout(cfg, dry_run=dry_run)
    if "03_end_to_end" in stages or "all" in stages:
        run_03_end_to_end(cfg, dry_run=dry_run, reuse=reuse)
    if "05_candidate_sparsity" in stages or "all" in stages:
        run_05_candidate_sparsity(cfg, dry_run=dry_run)
    if "07_statistical_tests" in stages or "all" in stages:
        if dry_run:
            print("[dry-run] Would run 07_statistical_tests")
        else:
            run_07_statistical_tests(cfg)
    if "08_error_audit" in stages or "all" in stages:
        if dry_run:
            print("[dry-run] Would run 08_error_audit")
        else:
            run_08_error_audit(cfg)

    summaries = collect_model_summaries(cfg.output_root)
    if not summaries.empty:
        summaries.to_csv(cfg.output_root / "collected_model_summaries.csv", index=False)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for matrix execution."""
    parser = argparse.ArgumentParser(description="Run stable v3 mother-assignment validation experiment matrix.")
    parser.add_argument("--matrix", required=True, type=Path, help="Validation matrix YAML")
    parser.add_argument(
        "--stage",
        nargs="+",
        default=["all"],
        help=(
            "Stages to run: all, 01_lomo, 02_combinatorial_holdout, "
            "03_end_to_end, 05_candidate_sparsity, 07_statistical_tests, 08_error_audit"
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    parser.add_argument("--reuse", action="store_true", help="Reuse feature tables/models for end-to-end runs")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for validation matrix orchestration."""
    args = parse_args()
    cfg = load_validation_config(args.matrix)
    run_matrix(cfg, args.stage, dry_run=args.dry_run, reuse=args.reuse)


if __name__ == "__main__":
    main()
