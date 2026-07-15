"""Apply sweep winner configs and postfilter to production eval directories."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml

from pipeline.config import load_yaml_config
from pipeline.experiments.bud_detection_sweep.config import deep_update
from pipeline.experiments.bud_detection_sweep.postfilter import apply_postfilter_to_regions
from pipeline.metrics import summarize_events

logger = logging.getLogger(__name__)

DEFAULT_SWEEP_ROOT = Path("/scratch/p324228/runtime_data/yeast/bud_detection_sweep/mov16_v1")
DEFAULT_TRACKPY_CONFIG = DEFAULT_SWEEP_ROOT / "phase_trackpy_mo/best_joint/best_config.json"
DEFAULT_POSTFILTER_JSON = DEFAULT_SWEEP_ROOT / "postfilter_joint/phase_postfilter/best_params.json"


def load_winner_sections(
    *,
    trackpy_config: str | Path,
    postfilter_json: str | Path | None = None,
) -> dict[str, Any]:
    """Load trackpy/preprocess winner JSON and optional postfilter params."""
    with Path(trackpy_config).open("r", encoding="utf-8") as handle:
        trackpy_cfg = json.load(handle)
    sections: dict[str, Any] = {}
    if trackpy_cfg.get("feature_preprocess"):
        sections["feature_preprocess"] = dict(trackpy_cfg["feature_preprocess"])
    if trackpy_cfg.get("annotation"):
        sections["annotation"] = dict(trackpy_cfg["annotation"])
    if postfilter_json:
        with Path(postfilter_json).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        sections["postfilter"] = dict(payload.get("postfilter", payload))
    return sections


def merge_winner_into_movie_config(
    movie_config: Mapping[str, Any],
    winner_sections: Mapping[str, Any],
) -> dict[str, Any]:
    """Overlay sweep winner preprocess/annotation onto a per-movie pipeline YAML dict."""
    merged = deep_update(movie_config, {})
    for section in ("feature_preprocess", "annotation"):
        if section in winner_sections:
            merged = deep_update(merged, {section: dict(winner_sections[section])})
    return merged


def build_winner_movie_configs(
    *,
    movie_config_paths: list[Path],
    trackpy_config: Path,
    out_dir: Path,
) -> list[Path]:
    """Write per-movie YAML configs with sweep winner preprocess + annotation."""
    winner_sections = load_winner_sections(trackpy_config=trackpy_config)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for src in movie_config_paths:
        movie_cfg = load_yaml_config(src)
        movie_cfg.pop("extends", None)
        merged = merge_winner_into_movie_config(movie_cfg, winner_sections)
        dst = out_dir / f"{src.stem}.winner.yaml"
        with dst.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(merged, handle, default_flow_style=False, sort_keys=False)
        written.append(dst)
    return written


def invalidate_eval_for_sweep_winner(
    eval_dir: str | Path,
    *,
    include_segmentation: bool = True,
    include_lineage_outputs: bool = True,
) -> dict[str, Any]:
    """
    Remove cached pipeline outputs so sweep-winner configs trigger a full refresh.

    By default clears budding (step 3–5), cell segmentation (step 4), and
    downstream lineage / Step 8 artifacts.
    """
    eval_dir = Path(eval_dir)
    removed: list[str] = []

    for name in ("budding_regions", "annotations"):
        path = eval_dir / name
        if path.exists():
            shutil.rmtree(path)
            removed.append(name)

    if include_segmentation:
        seg = eval_dir / "segmentation"
        if seg.exists():
            shutil.rmtree(seg)
            removed.append("segmentation")

    if include_lineage_outputs:
        for name in ("lineages", "visualizations"):
            path = eval_dir / name
            if path.exists():
                shutil.rmtree(path)
                removed.append(name)
        for path in sorted(eval_dir.glob("step8*")):
            if path.is_dir():
                shutil.rmtree(path)
                removed.append(path.name)

    summary = {"eval_dir": str(eval_dir), "removed": removed}
    if removed:
        logger.info("Invalidated %s: %s", eval_dir.name, ", ".join(removed))
    else:
        logger.info("Nothing to invalidate under %s", eval_dir)
    return summary


def apply_postfilter_to_eval_dir(
    eval_dir: str | Path,
    *,
    postfilter: Mapping[str, Any],
    base_annotation: Mapping[str, Any] | None = None,
    backup: bool = True,
) -> dict[str, Any]:
    """
    Apply postfilter thresholds to ``eval_dir/annotations/regions.csv``.

    Filters ``regions.csv`` to surviving ``event_id`` values and rewrites
    ``budding_annotations.csv`` so Steps 6–8 and LOMO see the same event set
    as the sweep evaluation.
    """
    eval_dir = Path(eval_dir)
    ann_dir = eval_dir / "annotations"
    regions_csv = ann_dir / "regions.csv"
    budding_csv = ann_dir / "budding_annotations.csv"
    if not regions_csv.exists():
        raise FileNotFoundError(f"Missing regions.csv: {regions_csv}")

    postfilter_params = dict(postfilter.get("postfilter", postfilter))
    regions = pd.read_csv(regions_csv)
    good_ids = apply_postfilter_to_regions(
        regions,
        base_annotation=base_annotation or {},
        postfilter=postfilter_params,
    )
    regions_filtered = regions[regions["event_id"].astype(int).isin(good_ids)].copy()

    if backup:
        pre_regions = ann_dir / "regions_pre_postfilter.csv"
        if not pre_regions.exists():
            shutil.copy2(regions_csv, pre_regions)
        if budding_csv.exists():
            pre_budding = ann_dir / "budding_annotations_pre_postfilter.csv"
            if not pre_budding.exists():
                shutil.copy2(budding_csv, pre_budding)

    regions_filtered.to_csv(regions_csv, index=False)
    if regions_filtered.empty:
        budding_df = pd.DataFrame(columns=["event_id"])
    else:
        budding_df = summarize_events(regions_filtered)
    budding_df.to_csv(budding_csv, index=False)

    summary = {
        "eval_dir": str(eval_dir),
        "n_regions_before": int(len(regions)),
        "n_events_before": int(regions["event_id"].astype(int).nunique()),
        "n_events_after": int(len(good_ids)),
        "n_regions_after": int(len(regions_filtered)),
        "postfilter": postfilter_params,
    }
    meta_path = ann_dir / "postfilter_applied.json"
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    logger.info(
        "Postfilter %s: events %d -> %d",
        eval_dir.name,
        summary["n_events_before"],
        summary["n_events_after"],
    )
    return summary


def resolve_eval_dirs_from_configs(config_paths: list[Path]) -> list[tuple[str, Path]]:
    """Return ``(movie_name, eval_dir)`` for each movie pipeline config."""
    import os

    out: list[tuple[str, Path]] = []
    for cfg_path in config_paths:
        cfg = load_yaml_config(cfg_path)
        input_data = cfg.get("input_data")
        experiment_dir = (cfg.get("tarrow") or {}).get("experiment_dir")
        if not input_data or not experiment_dir:
            raise ValueError(f"Missing input_data or tarrow.experiment_dir in {cfg_path}")
        input_stem = Path(str(input_data)).stem.replace(".", "_")
        movie_name = input_stem if input_stem.startswith("mov") else cfg_path.stem.split("_")[-1]
        eval_dir = Path(os.path.expanduser(os.path.expandvars(str(experiment_dir)))) / f"eval_{input_stem}"
        out.append((movie_name, eval_dir))
    return out


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse subcommands for winner-config generation and postfilter application."""
    parser = argparse.ArgumentParser(description="Apply sweep winner configs / postfilter")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build-configs", help="Write per-movie winner YAML configs")
    build.add_argument("--movie-config", action="append", required=True, dest="movie_configs")
    build.add_argument("--trackpy-config", type=str, default=str(DEFAULT_TRACKPY_CONFIG))
    build.add_argument("--out-dir", type=str, required=True)

    pf = sub.add_parser("apply-postfilter", help="Apply postfilter to eval dirs")
    pf.add_argument("--eval-dir", action="append", dest="eval_dirs")
    pf.add_argument("--movie-config", action="append", dest="movie_configs")
    pf.add_argument("--postfilter-json", type=str, default=str(DEFAULT_POSTFILTER_JSON))
    pf.add_argument("--trackpy-config", type=str, default=str(DEFAULT_TRACKPY_CONFIG))
    pf.add_argument("--no-backup", action="store_true")

    inv = sub.add_parser(
        "invalidate-budseg",
        help="Remove cached budding/segmentation (and optional lineage) outputs",
    )
    inv.add_argument("--eval-dir", action="append", dest="eval_dirs")
    inv.add_argument("--movie-config", action="append", dest="movie_configs")
    inv.add_argument(
        "--keep-segmentation",
        action="store_true",
        help="Only clear budding_regions + annotations (not segmentation/)",
    )
    inv.add_argument(
        "--keep-lineage",
        action="store_true",
        help="Do not clear lineages/, visualizations/, step8*/",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Dispatch winner helper subcommands and return POSIX-style exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)

    if args.command == "build-configs":
        written = build_winner_movie_configs(
            movie_config_paths=[Path(p) for p in args.movie_configs],
            trackpy_config=Path(args.trackpy_config),
            out_dir=Path(args.out_dir),
        )
        for path in written:
            print(path)
        return 0

    if args.command == "apply-postfilter":
        winner = load_winner_sections(
            trackpy_config=args.trackpy_config,
            postfilter_json=args.postfilter_json,
        )
        postfilter = winner.get("postfilter")
        if not postfilter:
            raise SystemExit("No postfilter section found in --postfilter-json")
        base_annotation = winner.get("annotation", {})

        targets: list[Path] = [Path(p) for p in (args.eval_dirs or [])]
        if args.movie_configs:
            for _movie, eval_dir in resolve_eval_dirs_from_configs([Path(p) for p in args.movie_configs]):
                targets.append(eval_dir)

        if not targets:
            raise SystemExit("Provide --eval-dir and/or --movie-config")

        for eval_dir in targets:
            apply_postfilter_to_eval_dir(
                eval_dir,
                postfilter=postfilter,
                base_annotation=base_annotation,
                backup=not args.no_backup,
            )
        return 0

    if args.command == "invalidate-budseg":
        targets: list[Path] = [Path(p) for p in (args.eval_dirs or [])]
        if args.movie_configs:
            for _movie, eval_dir in resolve_eval_dirs_from_configs([Path(p) for p in args.movie_configs]):
                targets.append(eval_dir)
        if not targets:
            raise SystemExit("Provide --eval-dir and/or --movie-config")

        for eval_dir in targets:
            invalidate_eval_for_sweep_winner(
                eval_dir,
                include_segmentation=not args.keep_segmentation,
                include_lineage_outputs=not args.keep_lineage,
            )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
