"""Held-out bundle inference with strict no-leakage validation."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from mother_assignment.models.data import load_candidate_table

from .candidate_loading import load_suite_candidate_table
from mother_assignment.models.evaluate import score_and_rank
from mother_assignment.validation.track_metrics import add_event_margins

logger = logging.getLogger(__name__)

AGGREGATION_DEFAULT = "mean_model_score_rerank"
AGGREGATION_LOMO_SINGLE_BUNDLE = "lomo_holdout_k_single_bundle"


def bundle_matches_holdout_k(bundle_id: str, holdout_k: int) -> bool:
    """True when bundle_id is a combinatorial split holding out exactly holdout_k movies."""
    prefix = f"holdout_{int(holdout_k)}__"
    return str(bundle_id).startswith(prefix)


def filter_bundles_by_holdout_k(
    bundles: Sequence[BundleRecord],
    holdout_k: int | None,
) -> List[BundleRecord]:
    if holdout_k is None:
        return list(bundles)
    return [b for b in bundles if bundle_matches_holdout_k(b.bundle_id, holdout_k)]


def micro_pooled_accuracy(candidate_pred: pd.DataFrame) -> tuple[float, int]:
    """Event-level micro top-1 on manually labelled events."""
    if candidate_pred.empty or "event_has_manual" not in candidate_pred.columns:
        return float("nan"), 0
    labelled = candidate_pred[candidate_pred["event_has_manual"] == 1]
    top1 = labelled[labelled["pred_rank"] == 1]
    if top1.empty or "is_manual_mother" not in top1.columns:
        return float("nan"), 0
    n_events = int(top1.groupby(["movie", "event_id"]).ngroups)
    acc = float(top1["is_manual_mother"].mean())
    return acc, n_events


@dataclass
class BundleRecord:
    bundle_id: str
    path: Path
    metadata: Dict[str, Any]


def load_bundle_metadata(bundle_dir: Path) -> Dict[str, Any]:
    meta_path = bundle_dir / "model_metadata.json"
    if not meta_path.is_file():
        payload = joblib.load(bundle_dir / "model_bundle.joblib")
        if isinstance(payload, dict) and "metadata" in payload:
            return dict(payload["metadata"])
        raise FileNotFoundError(f"Missing model_metadata.json in {bundle_dir}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def validate_bundle_for_movie(
    metadata: Dict[str, Any],
    *,
    target_movie: str,
    crop_detail: str,
    track_version: str,
    feature_set: str,
    candidate_filter: str,
    model_family: str,
) -> Tuple[bool, str]:
    if not metadata:
        return False, "empty_metadata"
    if not metadata.get("inference_allowed", True):
        return False, "inference_not_allowed"
    train_movies = metadata.get("train_movies") or []
    if target_movie in train_movies:
        return False, f"movie_in_train_movies:{target_movie}"
    if metadata.get("crop_detail") != crop_detail:
        return False, f"crop_detail_mismatch:{metadata.get('crop_detail')}"
    if metadata.get("track_version") != track_version:
        return False, f"track_version_mismatch:{metadata.get('track_version')}"
    if metadata.get("model_family") != model_family:
        return False, f"model_family_mismatch:{metadata.get('model_family')}"
    if metadata.get("feature_set") != feature_set:
        return False, f"feature_set_mismatch:{metadata.get('feature_set')}"
    if metadata.get("candidate_filter") != candidate_filter:
        return False, f"candidate_filter_mismatch:{metadata.get('candidate_filter')}"
    test_movies = metadata.get("test_movies") or []
    if test_movies and target_movie not in test_movies:
        return False, f"movie_not_in_test_movies:{target_movie}"
    return True, "ok"


def discover_heldout_bundles(bundles_root: Path) -> List[BundleRecord]:
    records: List[BundleRecord] = []
    if not bundles_root.is_dir():
        return records
    for bundle_dir in sorted(bundles_root.iterdir()):
        if not bundle_dir.is_dir():
            continue
        bundle_path = bundle_dir / "model_bundle.joblib"
        if not bundle_path.is_file():
            continue
        try:
            meta = load_bundle_metadata(bundle_dir)
        except Exception as exc:
            logger.warning("Could not load metadata for %s: %s", bundle_dir, exc)
            continue
        records.append(
            BundleRecord(
                bundle_id=bundle_dir.name,
                path=bundle_dir,
                metadata=meta,
            )
        )
    return records


def score_movie_with_bundle(
    *,
    bundle: BundleRecord,
    candidates_df: pd.DataFrame,
    movie: str,
    feature_set: str | None = None,
) -> Optional[pd.DataFrame]:
    movie_df = candidates_df[candidates_df["movie"] == movie].copy()
    if movie_df.empty:
        return None
    payload = joblib.load(bundle.path / "model_bundle.joblib")
    meta = bundle.metadata
    model_kind = meta.get("model_kind", "supervised")
    model_type = meta.get("model_type", payload.get("model", "pairwise_logreg"))

    if model_kind == "label_free":
        from pipeline.experiments.crop_detail_threshold.run_pseudo_label_lomo import (
            _score_equal_energy,
        )
        from pipeline.lineages.mother_assignment.models.feature_sets import get_feature_set

        fs_name = feature_set or meta.get("feature_set")
        if not fs_name:
            raise ValueError("label_free scoring requires feature_set on bundle or caller")
        feature_cols = list(get_feature_set(fs_name, movie_df.columns))
        scored = _score_equal_energy(movie_df, feature_cols)
    else:
        ranker = payload["ranker"]
        feature_cols = payload.get("feature_columns") or payload.get("feature_cols")
        if model_type == "extra_trees":
            from pipeline.experiments.crop_detail_threshold.train_standard_model_bundles import (
                score_with_ranker,
            )

            scored = score_with_ranker(movie_df, ranker, feature_cols, model_type="extra_trees")
        else:
            scored = score_and_rank(movie_df, ranker, feature_cols)

    scored["bundle_id"] = bundle.bundle_id
    scored["split_id"] = bundle.metadata.get("split_id")
    return scored


def aggregate_heldout_predictions(
    scored_parts: List[pd.DataFrame],
) -> pd.DataFrame:
    """Default: mean model_score across bundles, then rerank within event."""
    if not scored_parts:
        return pd.DataFrame()
    combined = pd.concat(scored_parts, ignore_index=True)
    keys = ["movie", "event_id", "candidate_cell_id"]
    agg = (
        combined.groupby(keys, as_index=False)
        .agg(
            model_score=("model_score", "mean"),
            n_bundles_used=("bundle_id", "nunique"),
            bundle_ids_used=("bundle_id", lambda s: "+".join(sorted(set(s.astype(str))))),
        )
    )
    agg = agg.sort_values(
        ["movie", "event_id", "model_score"],
        ascending=[True, True, False],
    )
    agg["pred_rank"] = agg.groupby(["movie", "event_id"]).cumcount() + 1
    if "is_manual_mother" in combined.columns:
        manual = combined.drop_duplicates(subset=keys)[
            keys + [c for c in combined.columns if c not in keys and c != "model_score"]
        ]
        drop_cols = {"bundle_id", "split_id", "pred_rank"}
        manual = manual.drop(columns=[c for c in drop_cols if c in manual.columns], errors="ignore")
        agg = agg.merge(manual, on=keys, how="left", suffixes=("", "_dup"))
    return agg


def build_event_predictions(candidate_pred: pd.DataFrame) -> pd.DataFrame:
    if candidate_pred.empty:
        return pd.DataFrame()
    events = add_event_margins(candidate_pred)
    if events.empty:
        return pd.DataFrame()
    events = events.rename(
        columns={
            "top1_score": "model_score_top1",
            "margin_top1_top2": "top1_minus_top2_margin",
        }
    )
    top1 = candidate_pred[candidate_pred["pred_rank"] == 1][
        ["movie", "event_id", "model_score", "bundle_ids_used", "n_bundles_used"]
    ].rename(columns={"model_score": "model_score_top1_check"})
    events = events.merge(top1, on=["movie", "event_id"], how="left")
    if "t_birth" in candidate_pred.columns:
        birth = candidate_pred.drop_duplicates(["movie", "event_id"])[["movie", "event_id", "t_birth"]]
        events = events.merge(birth, on=["movie", "event_id"], how="left")
    events["predicted_mother_cell_id"] = events["top1_candidate_cell_id"]
    events["confidence_bin"] = pd.cut(
        events["top1_minus_top2_margin"].astype(float),
        bins=[-np.inf, 0.5, 1.5, 2.5, np.inf],
        labels=["low", "medium", "high", "very_high"],
    )
    return events


def run_heldout_inference(
    *,
    bundles_root: Path,
    candidates_csv: Path,
    movies: Sequence[str],
    crop_detail: str,
    track_version: str,
    feature_set: str,
    candidate_filter: str,
    model_family: str,
    out_dir: Path,
    primary_holdout_k: int | None = 1,
    suite_feature_sets: Sequence[str] | None = None,
    geometry_inputs: Any | None = None,
    crop_run_root: Path | str | None = None,
    daughter_inference: str | None = None,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feature_sets = tuple(suite_feature_sets or (feature_set,))
    candidates = load_suite_candidate_table(
        candidates_csv,
        candidate_filter=candidate_filter,
        feature_sets=feature_sets,
        geometry_inputs=geometry_inputs,
        crop_run_root=crop_run_root,
        crop_detail=crop_detail,
        daughter_inference=daughter_inference,
    )
    all_bundles = discover_heldout_bundles(bundles_root)
    bundles = filter_bundles_by_holdout_k(all_bundles, primary_holdout_k)
    if primary_holdout_k is not None and not bundles:
        logger.warning(
            "No bundles matching holdout_k=%s under %s (%d total bundles)",
            primary_holdout_k,
            bundles_root,
            len(all_bundles),
        )
    aggregation = (
        AGGREGATION_LOMO_SINGLE_BUNDLE
        if primary_holdout_k == 1
        else AGGREGATION_DEFAULT
    )
    skipped_rows: List[Dict[str, Any]] = []
    manifest_rows: List[Dict[str, Any]] = []
    all_scored: List[pd.DataFrame] = []

    for movie in movies:
        for bundle in bundles:
            ok, reason = validate_bundle_for_movie(
                bundle.metadata,
                target_movie=movie,
                crop_detail=crop_detail,
                track_version=track_version,
                feature_set=feature_set,
                candidate_filter=candidate_filter,
                model_family=model_family,
            )
            manifest_rows.append(
                {
                    "movie": movie,
                    "bundle_id": bundle.bundle_id,
                    "valid": ok,
                    "reason": reason,
                    "crop_detail": crop_detail,
                    "track_version": track_version,
                    "model_family": model_family,
                }
            )
            if not ok:
                skipped_rows.append(
                    {
                        "movie": movie,
                        "bundle_id": bundle.bundle_id,
                        "reason": reason,
                        "crop_detail": crop_detail,
                        "track_version": track_version,
                        "model_family": model_family,
                        "feature_set": feature_set,
                        "candidate_filter": candidate_filter,
                    }
                )
                continue
            scored = score_movie_with_bundle(
                bundle=bundle,
                candidates_df=candidates,
                movie=movie,
                feature_set=feature_set,
            )
            if scored is not None:
                all_scored.append(scored)

    candidate_pred = aggregate_heldout_predictions(all_scored)
    if not candidate_pred.empty:
        candidate_pred["model_family"] = model_family
        candidate_pred["model"] = model_family
        candidate_pred["feature_set"] = feature_set
        candidate_pred["candidate_filter"] = candidate_filter
        candidate_pred["crop_detail"] = crop_detail
        candidate_pred["track_version"] = track_version
        candidate_pred["aggregation"] = aggregation
        candidate_pred["primary_holdout_k"] = primary_holdout_k

    event_pred = build_event_predictions(candidate_pred)

    candidate_pred.to_csv(out_dir / "heldout_bundle_predictions.csv", index=False)
    event_pred.to_csv(out_dir / "heldout_bundle_event_predictions.csv", index=False)
    pd.DataFrame(manifest_rows).to_csv(out_dir / "inference_bundle_manifest.csv", index=False)
    pd.DataFrame(skipped_rows).to_csv(out_dir / "skipped_inference_jobs.csv", index=False)

    movie_summary_rows = []
    if candidate_pred.empty or "movie" not in candidate_pred.columns:
        movie_summary = pd.DataFrame(movie_summary_rows)
        movie_summary.to_csv(out_dir / "heldout_bundle_movie_summary.csv", index=False)
        return {
            "n_bundles": len(bundles),
            "n_bundles_total": len(all_bundles),
            "n_scored_parts": len(all_scored),
            "n_skipped": len(skipped_rows),
            "predictions": candidate_pred,
            "events": event_pred,
            "aggregation": aggregation,
            "primary_holdout_k": primary_holdout_k,
        }

    for movie, g in candidate_pred.groupby("movie", sort=True):
        ev = g[g["event_has_manual"] == 1] if "event_has_manual" in g.columns else g
        top1 = ev[ev["pred_rank"] == 1]
        acc = float(top1["is_manual_mother"].mean()) if not top1.empty and "is_manual_mother" in top1.columns else float("nan")
        movie_summary_rows.append(
            {
                "movie": movie,
                "top1_accuracy": acc,
                "n_events": int(ev.groupby("event_id").ngroups) if not ev.empty else 0,
                "crop_detail": crop_detail,
                "track_version": track_version,
                "model_family": model_family,
                "feature_set": feature_set,
                "candidate_filter": candidate_filter,
            }
        )
    movie_summary = pd.DataFrame(movie_summary_rows)
    movie_summary.to_csv(out_dir / "heldout_bundle_movie_summary.csv", index=False)
    if not movie_summary.empty:
        micro_top1, micro_n = micro_pooled_accuracy(candidate_pred)
        pooled = {
            "movie": "ALL",
            "top1_accuracy": micro_top1,
            "n_events": micro_n,
            "crop_detail": crop_detail,
            "track_version": track_version,
            "model_family": model_family,
            "feature_set": feature_set,
            "candidate_filter": candidate_filter,
            "aggregation": aggregation,
            "primary_holdout_k": primary_holdout_k,
            "n_bundles_used": len(bundles),
        }
        pd.DataFrame([pooled]).to_csv(out_dir / "heldout_bundle_pooled_summary.csv", index=False)

    return {
        "n_bundles": len(bundles),
        "n_bundles_total": len(all_bundles),
        "n_scored_parts": len(all_scored),
        "n_skipped": len(skipped_rows),
        "predictions": candidate_pred,
        "events": event_pred,
        "primary_holdout_k": primary_holdout_k,
        "aggregation": aggregation,
    }


def run_production_bundle_inference(
    *,
    bundle_dir: Path,
    candidates_csv: Path,
    movies: Sequence[str],
    crop_detail: str,
    track_version: str,
    feature_set: str,
    candidate_filter: str,
    model_family: str,
    out_dir: Path,
    geometry_inputs: Any | None = None,
    crop_run_root: Path | str | None = None,
    daughter_inference: str | None = None,
) -> Dict[str, Any]:
    """Score all movies with a full-dataset production bundle (in-sample on labelled events)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = bundle_dir / "model_bundle.joblib"
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Missing production bundle: {bundle_path}")
    meta = load_bundle_metadata(bundle_dir)
    bundle = BundleRecord(bundle_id="full_all_detected", path=bundle_dir, metadata=meta)
    candidates = load_suite_candidate_table(
        candidates_csv,
        candidate_filter=candidate_filter,
        feature_sets=(feature_set,),
        geometry_inputs=geometry_inputs,
        crop_run_root=crop_run_root,
        crop_detail=crop_detail,
        daughter_inference=daughter_inference,
    )
    all_scored: List[pd.DataFrame] = []
    for movie in movies:
        scored = score_movie_with_bundle(
            bundle=bundle,
            candidates_df=candidates,
            movie=movie,
            feature_set=feature_set,
        )
        if scored is not None:
            all_scored.append(scored)

    if not all_scored:
        candidate_pred = pd.DataFrame()
    else:
        candidate_pred = pd.concat(all_scored, ignore_index=True)
        candidate_pred = candidate_pred.sort_values(
            ["movie", "event_id", "model_score"],
            ascending=[True, True, False],
        )
        candidate_pred["pred_rank"] = candidate_pred.groupby(["movie", "event_id"]).cumcount() + 1
        candidate_pred["model_family"] = model_family
        candidate_pred["model"] = model_family
        candidate_pred["feature_set"] = feature_set
        candidate_pred["candidate_filter"] = candidate_filter
        candidate_pred["crop_detail"] = crop_detail
        candidate_pred["track_version"] = track_version
        candidate_pred["aggregation"] = "full_all_detected_in_sample"
        candidate_pred["n_bundles_used"] = 1
        candidate_pred["bundle_ids_used"] = bundle.bundle_id

    event_pred = build_event_predictions(candidate_pred)
    candidate_pred.to_csv(out_dir / "production_bundle_predictions.csv", index=False)
    event_pred.to_csv(out_dir / "production_bundle_event_predictions.csv", index=False)

    micro_top1, micro_n = micro_pooled_accuracy(candidate_pred)
    summary = {
        "movie": "ALL",
        "top1_accuracy": micro_top1,
        "n_events": micro_n,
        "crop_detail": crop_detail,
        "track_version": track_version,
        "model_family": model_family,
        "feature_set": feature_set,
        "candidate_filter": candidate_filter,
        "training_regime": meta.get("training_regime", "full_all_detected"),
        "validation_type": "in_sample_all_movies",
        "inference_allowed": meta.get("inference_allowed", False),
        "pseudo_threshold": meta.get("pseudo_threshold"),
    }
    pd.DataFrame([summary]).to_csv(out_dir / "production_bundle_pooled_summary.csv", index=False)
    return {
        "predictions": candidate_pred,
        "events": event_pred,
        "summary": summary,
    }
