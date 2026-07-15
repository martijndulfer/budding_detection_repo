"""Cross-tab trackpy budding events by size group vs TP/FP labels."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from pipeline.bud_event_labels import export_pipeline_event_labels
from pipeline.experiments.bud_detection_sweep.apply_winner import resolve_eval_dirs_from_configs
from pipeline.validation_paths import resolve_manual_bud_events_csv

logger = logging.getLogger(__name__)

SIZE_GROUP_BINS = [
    ("small_lt50", lambda a: a < 50),
    ("mid_50_120", lambda a: (a >= 50) & (a < 120)),
    ("large_gte120", lambda a: a >= 120),
]
SPECIAL_FLAGS = [
    ("short_le2", lambda df: df["duration"] <= 2),
    ("small_short", lambda df: (df["mean_area"] < 50) & (df["duration"] <= 2)),
    ("large_gt200", lambda df: df["mean_area"] > 200),
    ("min_area_lt50", lambda df: df["min_area"] < 50),
]


def _production_eval_by_movie(movie_config_paths: Sequence[Path]) -> dict[str, Path]:
    return {name: path for name, path in resolve_eval_dirs_from_configs(list(movie_config_paths))}


def _size_group(mean_area: float) -> str:
    if mean_area < 50:
        return "small_lt50"
    if mean_area < 120:
        return "mid_50_120"
    return "large_gte120"


def build_labeled_event_table(
    *,
    trial_dir: Path,
    movie_config_paths: Sequence[Path],
    max_dist: float = 10.0,
    max_dt: float = 10.0,
) -> pd.DataFrame:
    prod_by_movie = _production_eval_by_movie(movie_config_paths)
    parts: list[pd.DataFrame] = []
    for movie, prod_eval in prod_by_movie.items():
        trial_movie_dir = trial_dir / movie
        pipeline_csv = trial_movie_dir / "annotations" / "budding_annotations.csv"
        regions_csv = trial_movie_dir / "annotations" / "regions.csv"
        if not pipeline_csv.is_file() or not regions_csv.is_file():
            logger.warning("Skipping %s: missing annotations", movie)
            continue
        manual_csv = resolve_manual_bud_events_csv(Path(prod_eval))
        if manual_csv is None or not manual_csv.is_file():
            raise FileNotFoundError(f"Manual buds CSV missing for {movie}: {prod_eval}")
        parts.append(
            export_pipeline_event_labels(
                manual_csv=manual_csv,
                pipeline_events_csv=pipeline_csv,
                regions_csv=regions_csv,
                movie=movie,
                max_dist=max_dist,
                max_dt=max_dt,
                production_eval_dir=prod_eval,
                trial_movie_dir=trial_movie_dir,
            )
        )
    if not parts:
        raise RuntimeError(f"No labeled events exported for {trial_dir}")
    df = pd.concat(parts, ignore_index=True)
    df["mean_area"] = pd.to_numeric(df["mean_area"], errors="coerce")
    df["min_area"] = pd.to_numeric(df["min_area"], errors="coerce")
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce")
    df["size_group"] = df["mean_area"].map(_size_group)
    return df


def cross_tab_summary(df: pd.DataFrame) -> dict[str, Any]:
    total = len(df)
    tp = int((df["label"] == "tp").sum())
    fp = int((df["label"] == "fp").sum())

    by_size = []
    for name, _ in SIZE_GROUP_BINS:
        g = df[df["size_group"] == name]
        if g.empty:
            continue
        n_tp = int((g["label"] == "tp").sum())
        n_fp = int((g["label"] == "fp").sum())
        by_size.append(
            {
                "size_group": name,
                "n": int(len(g)),
                "pct_of_all": float(len(g) / total),
                "tp": n_tp,
                "fp": n_fp,
                "precision": float(n_tp / len(g)) if len(g) else float("nan"),
                "fp_rate": float(n_fp / fp) if fp else float("nan"),
                "mean_area_median": float(g["mean_area"].median()),
                "duration_median": float(g["duration"].median()),
            }
        )

    by_flag = []
    for name, mask_fn in SPECIAL_FLAGS:
        g = df[mask_fn(df)]
        if g.empty:
            continue
        n_tp = int((g["label"] == "tp").sum())
        n_fp = int((g["label"] == "fp").sum())
        by_flag.append(
            {
                "flag": name,
                "n": int(len(g)),
                "tp": n_tp,
                "fp": n_fp,
                "precision": float(n_tp / len(g)),
                "pct_of_all_fp": float(n_fp / fp) if fp else float("nan"),
            }
        )

    by_movie = []
    for movie, g in df.groupby("movie", sort=True):
        n_tp = int((g["label"] == "tp").sum())
        n_fp = int((g["label"] == "fp").sum())
        small = g[g["size_group"] == "small_lt50"]
        by_movie.append(
            {
                "movie": movie,
                "n": int(len(g)),
                "tp": n_tp,
                "fp": n_fp,
                "precision": float(n_tp / len(g)) if len(g) else float("nan"),
                "small_n": int(len(small)),
                "small_fp": int((small["label"] == "fp").sum()),
                "small_precision": float((small["label"] == "tp").sum() / len(small)) if len(small) else float("nan"),
            }
        )

    return {
        "n_events": total,
        "tp": tp,
        "fp": fp,
        "precision": float(tp / total) if total else float("nan"),
        "by_size_group": by_size,
        "by_special_flag": by_flag,
        "by_movie": by_movie,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Size vs TP/FP cross-tab for a trackpy trial")
    parser.add_argument("--trial-dir", required=True)
    parser.add_argument("--movie-config", action="append", required=True, dest="movie_configs")
    parser.add_argument("--out-dir", default=None, help="Defaults to trial-dir")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_args(argv)
    trial_dir = Path(args.trial_dir)
    out_dir = Path(args.out_dir) if args.out_dir else trial_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    config_paths = [Path(p) for p in args.movie_configs]
    df = build_labeled_event_table(trial_dir=trial_dir, movie_config_paths=config_paths)
    summary = cross_tab_summary(df)

    events_csv = out_dir / "pipeline_event_labels_with_size.csv"
    summary_json = out_dir / "size_tp_fp_summary.json"
    df.to_csv(events_csv, index=False)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"\nWrote {events_csv}")
    print(f"Wrote {summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
