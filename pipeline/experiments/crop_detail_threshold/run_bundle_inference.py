"""
Run inference with standard crop-detail model bundles stored under per-movie folders.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import joblib
import pandas as pd

from pipeline.lineages.mother_assignment.models.data import load_candidate_table
from pipeline.lineages.mother_assignment.models.evaluate import score_and_rank
from pipeline.lineages.mother_assignment.pickle_compat import load_model_bundle

from pipeline.experiments.crop_detail_threshold.model_diagnostics import (
    evaluate_bundle_predictions,
    summarize_event_metrics,
)
from pipeline.experiments.crop_detail_threshold.train_standard_model_bundles import (
    score_with_ranker,
)

logger = logging.getLogger(__name__)


def discover_bundles(
    bundle_root: Path,
    movie: str,
    *,
    bundle_name: str | None = None,
    model_type: str | None = None,
) -> list[Path]:
    movie_dir = bundle_root / movie
    if not movie_dir.is_dir():
        raise FileNotFoundError(f"No bundle directory for movie {movie!r}: {movie_dir}")

    if bundle_name:
        candidate = movie_dir / bundle_name
        if not candidate.is_dir():
            raise FileNotFoundError(f"Bundle not found: {candidate}")
        return [candidate]

    bundles = sorted(p for p in movie_dir.iterdir() if p.is_dir())
    if model_type:
        filtered = []
        for b in bundles:
            manifest_path = b / "bundle_manifest.json"
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if str(manifest.get("model_type")) == model_type:
                    filtered.append(b)
        bundles = filtered
    return bundles


def load_bundle_ranker(bundle_dir: Path) -> tuple[Any, list[str], dict[str, Any]]:
    manifest_path = bundle_dir / "bundle_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    legacy = bundle_dir / "model_bundle.joblib"
    if legacy.exists():
        bundle = load_model_bundle(legacy)
        ranker = bundle["ranker"]
        feature_cols = list(bundle.get("feature_columns", []))
        return ranker, feature_cols, manifest

    ranker = joblib.load(bundle_dir / "sklearn_pipeline.joblib")
    feature_cols = json.loads((bundle_dir / "feature_columns.json").read_text(encoding="utf-8"))
    return ranker, feature_cols, manifest


def run_inference(
    *,
    candidate_features: Path,
    movie: str,
    bundle_root: Path,
    out: Path,
    bundle_name: str | None = None,
    model_type: str | None = None,
) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    df = load_candidate_table(candidate_features)
    df = df[df["movie"].astype(str) == str(movie)].copy()
    if df.empty:
        raise ValueError(f"No candidate rows for movie={movie!r}")

    bundles = discover_bundles(bundle_root, movie, bundle_name=bundle_name, model_type=model_type)
    if not bundles:
        raise FileNotFoundError(f"No bundles found under {bundle_root / movie}")

    summary_rows: list[dict[str, Any]] = []
    for bundle_dir in bundles:
        ranker, feature_cols, manifest = load_bundle_ranker(bundle_dir)
        mtype = str(manifest.get("model_type", model_type or "unknown"))
        pred = score_with_ranker(df, ranker, feature_cols, model_type=mtype)
        pred_path = out / f"predictions_{bundle_dir.name}.csv"
        pred.to_csv(pred_path, index=False)

        metrics = summarize_event_metrics(pred)
        metrics_row = {
            "bundle_name": bundle_dir.name,
            "bundle_dir": str(bundle_dir),
            "model_type": mtype,
            "movie": movie,
            "predictions_csv": str(pred_path),
            **metrics,
        }
        if df["event_has_manual"].astype(int).sum() > 0:
            diag = evaluate_bundle_predictions(pred)
            diag.per_track_reliability.to_csv(
                out / f"per_track_{bundle_dir.name}.csv",
                index=False,
            )
        summary_rows.append(metrics_row)
        logger.info(
            "Bundle %s top1=%.4f (%d events)",
            bundle_dir.name,
            metrics.get("top1_accuracy", float("nan")),
            metrics.get("n_events", 0),
        )

    summary = pd.DataFrame(summary_rows)
    summary_path = out / "inference_metrics_summary.csv"
    summary.to_csv(summary_path, index=False)
    print("\n=== Inference metrics summary ===")
    print(summary.to_string(index=False))
    print(f"\nWrote {summary_path}")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate-features", type=Path, required=True)
    p.add_argument("--movie", required=True)
    p.add_argument("--bundle-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bundle-name", default=None)
    p.add_argument("--model", dest="model_type", default=None, choices=["pairwise_logreg", "extra_trees"])
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_inference(
        candidate_features=args.candidate_features,
        movie=args.movie,
        bundle_root=args.bundle_root,
        out=args.out,
        bundle_name=args.bundle_name,
        model_type=args.model_type,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
