#!/usr/bin/env python3
"""Leave-one-movie-out sector-phase learning experiment.

Reads existing TAP bud tracks and TrackPy cell tracks from ``raw_movies`` in a
config JSON/YAML. Trains self-supervised phase classifiers on polar sectors
around TAP bud sites; ranks mother candidates by event-locked angular evidence.

Example
-------
python -m mother_assignment.neural_sector.run_lomo \
  --config pipeline/lineages/mother_assignment/neural_sector/sector_smoke_cpu_mov1_mov2.json \
  --out /scratch/$USER/runtime_data/yeast/neural_sector_smoke_cpu
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from .baselines import rank_candidates_by_angular_change
from .config import SectorExperimentConfig, load_sector_config, resolve_config_path
from .data import build_event_index
from .evaluate import evaluate_mother_ranking, evaluate_phase_classification
from .logging_utils import configure_logging, get_logger
from .train import (
    build_model,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
    set_seed,
    split_train_val,
    train_model,
)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def run_lomo(
    cfg: SectorExperimentConfig,
    out_dir: Path,
    *,
    movies: List[str] | None = None,
    skip_training: bool = False,
) -> None:
    log = get_logger("run_lomo")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(str(cfg.sector_get("device", "auto")))
    set_seed(int(cfg.seed))

    log.info("Building event index from pipeline artifacts...")
    all_records = build_event_index(cfg, movies=movies, include_manual_for_eval=True)
    if not all_records:
        raise RuntimeError("No budding events found in configured movies")

    n_labelled = sum(1 for r in all_records if r.manual_mother_cell_id is not None)
    log.info(
        "Indexed %d events across %d movie(s); %d with manual mother labels",
        len(all_records),
        len({r.movie for r in all_records}),
        n_labelled,
    )

    event_index = pd.DataFrame(
        [
            {
                "movie": r.movie,
                "event_id": r.event_id,
                "t_birth": r.t_birth,
                "n_frames": len(r.frames),
                "manual_mother_cell_id": r.manual_mother_cell_id,
                "event_has_manual": int(r.manual_mother_cell_id is not None),
            }
            for r in all_records
        ]
    )
    event_index.to_csv(out_dir / "event_index.csv", index=False)

    selected_movies = sorted({r.movie for r in all_records})
    min_train_events = int(cfg.sector_get("min_train_events", 8))
    cache: dict = {}

    log.info(
        "Sector config: n_theta=%d sector_width=%d channels=%s device=%s",
        cfg.sector_get("n_theta", 128),
        cfg.sector_get("sector_width_bins", 16),
        cfg.sector_get("input_channels"),
        device,
    )

    phase_rows: List[pd.DataFrame] = []
    phase_summaries: List[Dict[str, Any]] = []
    baseline_rows: List[pd.DataFrame] = []
    baseline_summaries: List[Dict[str, Any]] = []
    mother_rows: List[pd.DataFrame] = []
    mother_summaries: List[Dict[str, Any]] = []
    fold_histories: List[Dict[str, Any]] = []

    for test_movie in selected_movies:
        log.info("=== LOMO fold: held-out movie %s ===", test_movie)
        train_records = [r for r in all_records if r.movie != test_movie]
        test_records = [r for r in all_records if r.movie == test_movie]
        log.info(
            "Fold %s: train_events=%d test_events=%d",
            test_movie,
            len(train_records),
            len(test_records),
        )
        if len(train_records) < min_train_events:
            log.warning(
                "Skipping fold %s: only %d train events (min_train_events=%d)",
                test_movie,
                len(train_records),
                min_train_events,
            )
            continue

        fold_dir = out_dir / f"fold_{test_movie}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = fold_dir / "model.pt"

        model = build_model(cfg)
        if skip_training and ckpt_path.exists():
            log.info("Loading checkpoint %s", ckpt_path)
            model, payload = load_checkpoint(ckpt_path, device)
            history = payload.get("history", {})
        else:
            train_split, val_split = split_train_val(
                train_records,
                float(cfg.sector_get("val_fraction", 0.1)),
                seed=int(cfg.seed),
            )
            log.info(
                "Training fold %s: train=%d val=%d epochs=%d batch_size=%d",
                test_movie,
                len(train_split),
                len(val_split),
                int(cfg.sector_get("epochs", 15)),
                int(cfg.sector_get("batch_size", 32)),
            )
            history_obj = train_model(
                model,
                train_split,
                val_split,
                cfg,
                device=device,
                cache=cache,
            )
            save_checkpoint(ckpt_path, model=model, cfg=cfg, history=history_obj, test_movie=test_movie)
            log.info(
                "Saved checkpoint %s (best_epoch=%d checkpoint_mode=%s metric=%.6f)",
                ckpt_path,
                history_obj.best_epoch,
                history_obj.checkpoint_mode,
                history_obj.best_val_loss,
            )
            history = {
                "train_loss": history_obj.train_loss,
                "val_loss": history_obj.val_loss,
                "train_acc": history_obj.train_acc,
                "val_acc": history_obj.val_acc,
                "best_epoch": history_obj.best_epoch,
                "best_val_loss": history_obj.best_val_loss,
                "checkpoint_mode": history_obj.checkpoint_mode,
            }

        fold_histories.append({"test_movie": test_movie, **history})

        log.info("Evaluating phase classification on %d test events...", len(test_records))
        phase_df, phase_summary = evaluate_phase_classification(
            model,
            test_records,
            cfg,
            device=device,
            cache=cache,
        )
        phase_df["test_movie"] = test_movie
        phase_summary["test_movie"] = test_movie
        phase_rows.append(phase_df)
        phase_summaries.append(phase_summary)
        phase_df.to_csv(fold_dir / "phase_classification_predictions.csv", index=False)
        write_json(fold_dir / "phase_classification_summary.json", phase_summary)
        log.info(
            "Phase classification fold %s: frame_accuracy=%.3f",
            test_movie,
            phase_summary.get("frame_accuracy", float("nan")),
        )

        log.info("Evaluating angular-change baseline on %d test events...", len(test_records))
        base_df, base_summary = rank_candidates_by_angular_change(test_records, cfg, cache=cache)
        base_df["test_movie"] = test_movie
        base_summary["test_movie"] = test_movie
        baseline_rows.append(base_df)
        baseline_summaries.append(base_summary)
        base_df.to_csv(fold_dir / "baseline_angular_change_predictions.csv", index=False)
        write_json(fold_dir / "baseline_angular_change_summary.json", base_summary)
        log.info(
            "Angular baseline fold %s: top1=%.3f",
            test_movie,
            base_summary.get("top1_accuracy", float("nan")),
        )

        labelled_test = [r for r in test_records if r.manual_mother_cell_id is not None]
        if labelled_test:
            log.info("Evaluating neural mother ranking on %d labelled events...", len(labelled_test))
            mother_df, mother_summary = evaluate_mother_ranking(
                model,
                labelled_test,
                cfg,
                device=device,
                cache=cache,
            )
            mother_df["test_movie"] = test_movie
            mother_summary["test_movie"] = test_movie
            mother_rows.append(mother_df)
            mother_summaries.append(mother_summary)
            mother_df.to_csv(fold_dir / "mother_ranking_predictions.csv", index=False)
            write_json(fold_dir / "mother_ranking_summary.json", mother_summary)
            log.info(
                "Neural mother ranking fold %s: top1=%.3f top3=%.3f",
                test_movie,
                mother_summary.get("top1_accuracy", float("nan")),
                mother_summary.get("top3_accuracy", float("nan")),
            )
        else:
            log.info("No manual-labelled events in held-out movie %s; skipping mother eval", test_movie)

    if phase_rows:
        phase_all = pd.concat(phase_rows, ignore_index=True)
        phase_all.to_csv(out_dir / "lomo_phase_classification_predictions.csv", index=False)
        pd.DataFrame(phase_summaries).to_csv(out_dir / "lomo_phase_classification_summary.csv", index=False)
        write_json(
            out_dir / "lomo_phase_classification_overall.json",
            {"frame_accuracy": float(phase_all["correct"].mean()), "n_rows": int(len(phase_all))},
        )

    if baseline_rows:
        baseline_all = pd.concat(baseline_rows, ignore_index=True)
        baseline_all.to_csv(out_dir / "lomo_baseline_predictions.csv", index=False)
        pd.DataFrame(baseline_summaries).to_csv(out_dir / "lomo_baseline_summary.csv", index=False)

    if mother_rows:
        from .metrics import summarize_mother_attribution

        mother_all = pd.concat(mother_rows, ignore_index=True)
        mother_all.to_csv(out_dir / "lomo_mother_ranking_predictions.csv", index=False)
        pd.DataFrame(mother_summaries).to_csv(out_dir / "lomo_mother_ranking_summary.csv", index=False)
        overall_mother = summarize_mother_attribution(mother_all)
        overall_mother["test_movie"] = "ALL"
        write_json(out_dir / "lomo_mother_ranking_overall.json", overall_mother)

    write_json(
        out_dir / "run_metadata.json",
        {
            "movies": selected_movies,
            "n_events": int(len(all_records)),
            "n_labelled_events": int(event_index["event_has_manual"].sum()),
            "sector": cfg.sector,
            "device": str(device),
            "fold_histories": fold_histories,
        },
    )
    log.info("Wrote sector-phase LOMO results to %s", out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="JSON/YAML with raw_movies paths")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument(
        "--movies",
        nargs="*",
        default=None,
        help="Optional subset of movie keys from raw_movies",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Reuse existing fold checkpoints when present",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity",
    )
    args = parser.parse_args()

    configure_logging(getattr(logging, args.log_level))
    log = get_logger("run_lomo")
    log.info("Starting sector-phase LOMO experiment")
    log.info("Config: %s", args.config)
    log.info("Output: %s", args.out)
    if args.movies:
        log.info("Movies subset: %s", args.movies)

    config_path = resolve_config_path(args.config)
    cfg = load_sector_config(config_path)
    run_lomo(cfg, args.out, movies=args.movies, skip_training=args.skip_training)
    log.info("Done.")


if __name__ == "__main__":
    main()
