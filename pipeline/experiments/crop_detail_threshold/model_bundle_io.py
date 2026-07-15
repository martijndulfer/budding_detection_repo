"""Save and publish standard mother-assignment model bundles."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .model_diagnostics import BundleDiagnostics


def _git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def save_bundle_artifacts(
    bundle_dir: Path,
    *,
    ranker: Any,
    feature_columns: list[str],
    manifest: dict[str, Any],
    diagnostics: BundleDiagnostics,
    model_type: str,
) -> Path:
    """Write all bundle artifacts into ``bundle_dir`` and return canonical path."""
    bundle_dir.mkdir(parents=True, exist_ok=True)

    legacy_bundle = {
        "ranker": ranker,
        "model": model_type,
        "feature_set": manifest.get("feature_set"),
        "feature_columns": feature_columns,
        "candidate_filter": "none",
        "seed": manifest.get("seed"),
    }
    if model_type == "extra_trees":
        legacy_bundle["normalized_feature_set"] = manifest.get("feature_set")

    joblib.dump(legacy_bundle, bundle_dir / "model_bundle.joblib")
    joblib.dump(ranker, bundle_dir / "sklearn_pipeline.joblib")

    if hasattr(ranker, "preprocessor") and ranker.preprocessor is not None:
        joblib.dump(ranker.preprocessor, bundle_dir / "preprocessor.joblib")
    if hasattr(ranker, "classifier"):
        joblib.dump(ranker.classifier, bundle_dir / "model.joblib")
    elif hasattr(ranker, "model"):
        joblib.dump(ranker.model, bundle_dir / "model.joblib")
    elif hasattr(ranker, "lr"):
        joblib.dump(ranker.lr, bundle_dir / "model.joblib")

    _write_json(bundle_dir / "feature_columns.json", feature_columns)
    manifest = dict(manifest)
    manifest["metrics"] = diagnostics.event_metrics
    manifest["created_at"] = datetime.now(timezone.utc).isoformat()
    manifest["git_commit"] = _git_commit()
    _write_json(bundle_dir / "bundle_manifest.json", manifest)

    diagnostics.predictions.to_csv(bundle_dir / "validation_predictions.csv", index=False)
    _write_json(bundle_dir / "validation_metrics.json", diagnostics.event_metrics)
    pd.DataFrame([diagnostics.event_metrics]).to_csv(bundle_dir / "validation_metrics.csv", index=False)
    diagnostics.per_movie_metrics.to_csv(bundle_dir / "per_movie_metrics.csv", index=False)
    diagnostics.per_track_reliability.to_csv(
        bundle_dir / "per_track_assignment_reliability.csv",
        index=False,
    )
    diagnostics.confidence_calibration.to_csv(bundle_dir / "confidence_calibration.csv", index=False)
    diagnostics.margin_calibration.to_csv(bundle_dir / "margin_calibration.csv", index=False)
    diagnostics.false_attractor_tracks.to_csv(bundle_dir / "false_attractor_tracks.csv", index=False)
    diagnostics.under_recovered_tracks.to_csv(bundle_dir / "under_recovered_tracks.csv", index=False)
    if diagnostics.feature_importance is not None and not diagnostics.feature_importance.empty:
        diagnostics.feature_importance.to_csv(bundle_dir / "feature_importance.csv", index=False)

    return bundle_dir


def publish_bundle_to_movies(
    canonical_dir: Path,
    *,
    out_root: Path,
    bundle_name: str,
    target_movies: list[str],
    overwrite: bool,
) -> list[dict[str, str]]:
    """Publish bundle under each target movie folder via symlink (fallback copy)."""
    rows: list[dict[str, str]] = []
    for movie in target_movies:
        dest_parent = out_root / movie / bundle_name
        if dest_parent.exists():
            if not overwrite:
                rows.append(
                    {
                        "movie": movie,
                        "bundle_name": bundle_name,
                        "bundle_dir": str(dest_parent),
                        "publish_mode": "skipped_existing",
                    }
                )
                continue
            if dest_parent.is_symlink() or dest_parent.is_file():
                dest_parent.unlink()
            else:
                shutil.rmtree(dest_parent)

        dest_parent.parent.mkdir(parents=True, exist_ok=True)
        mode = "symlink"
        try:
            os.symlink(canonical_dir.resolve(), dest_parent, target_is_directory=True)
        except OSError:
            shutil.copytree(canonical_dir, dest_parent)
            mode = "copy"
        rows.append(
            {
                "movie": movie,
                "bundle_name": bundle_name,
                "bundle_dir": str(dest_parent),
                "canonical_dir": str(canonical_dir),
                "publish_mode": mode,
            }
        )
    return rows


def make_bundle_name(
    *,
    model_type: str,
    training_scheme: str,
    train_movies: list[str],
    validation_type: str,
) -> str:
    train_tag = "_".join(sorted(train_movies)) if train_movies else "none"
    return f"{model_type}_{training_scheme}_{validation_type}_train_{train_tag}"


def append_index_rows(
    index_rows: list[dict[str, Any]],
    *,
    bundle_name: str,
    canonical_dir: Path,
    manifest: dict[str, Any],
    publish_rows: list[dict[str, str]],
) -> None:
    for pub in publish_rows:
        index_rows.append(
            {
                "bundle_name": bundle_name,
                "movie": pub["movie"],
                "bundle_dir": pub["bundle_dir"],
                "canonical_dir": str(canonical_dir),
                "model_type": manifest.get("model_type"),
                "feature_set": manifest.get("feature_set"),
                "training_scheme": manifest.get("training_scheme"),
                "validation_type": manifest.get("validation_type"),
                "train_movies": ",".join(manifest.get("train_movies", [])),
                "validation_movies": ",".join(manifest.get("validation_movies", [])),
                "train_movie_count": len(manifest.get("train_movies", [])),
                "top1_accuracy": manifest.get("metrics", {}).get("top1_accuracy"),
                "top2_accuracy": manifest.get("metrics", {}).get("top2_accuracy"),
                "top3_accuracy": manifest.get("metrics", {}).get("top3_accuracy"),
                "publish_mode": pub.get("publish_mode"),
            }
        )
