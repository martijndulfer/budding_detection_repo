"""Verify normalized feature-set policy is used consistently across model artifacts."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence

import joblib
import pandas as pd

from mother_assignment.models.feature_sets import get_feature_set

from .model_families import ModelFamilySpec

logger = logging.getLogger(__name__)


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _bundle_feature_columns(bundle_dir: Path) -> List[str]:
    joblib_path = bundle_dir / "model_bundle.joblib"
    if not joblib_path.is_file():
        return []
    try:
        payload = joblib.load(joblib_path)
    except Exception:
        return []
    if isinstance(payload, dict):
        cols = payload.get("feature_columns") or payload.get("feature_cols")
        if cols:
            return [str(c) for c in cols]
        ranker = payload.get("ranker")
        if ranker is not None and hasattr(ranker, "feature_cols"):
            return [str(c) for c in list(ranker.feature_cols)]
    return []


def audit_model_family_feature_sets(
    *,
    model_dir: Path,
    family: ModelFamilySpec,
    crop_detail: str,
    track_version: str,
) -> List[Dict[str, Any]]:
    """Return one audit row per checked artifact (combinatorial, full, inference)."""
    expected = family.normalized_feature_set
    expected_cols = list(get_feature_set(family.feature_set))
    rows: List[Dict[str, Any]] = []

    def add_row(
        artifact: str,
        path: Path,
        *,
        feature_set: str | None,
        feature_columns: Sequence[str] | None = None,
        ok: bool | None = None,
        note: str = "",
    ) -> None:
        if ok is None:
            ok = feature_set == expected
            if ok and feature_columns:
                ok = list(feature_columns) == expected_cols
                if not ok:
                    note = (
                        note
                        + ("; " if note else "")
                        + f"expected {len(expected_cols)} cols {expected_cols}, got {list(feature_columns)}"
                    )
        rows.append(
            {
                "model_family": family.id,
                "model_kind": family.kind,
                "crop_detail": crop_detail,
                "track_version": track_version,
                "artifact": artifact,
                "path": str(path),
                "expected_feature_set": expected,
                "expected_n_feature_columns": len(expected_cols),
                "feature_set": feature_set,
                "n_feature_columns": len(feature_columns) if feature_columns else None,
                "feature_columns": ",".join(feature_columns) if feature_columns else "",
                "ok": bool(ok),
                "note": note,
            }
        )

    comb_bundle = (
        model_dir
        / "training"
        / "combinatorial_holdout_all_detected"
        / "bundles_by_split"
        / "holdout_1__mov1"
    )
    if comb_bundle.is_dir():
        meta = _read_json(comb_bundle / "model_metadata.json")
        cols = _bundle_feature_columns(comb_bundle)
        add_row(
            "combinatorial_holdout_1_mov1",
            comb_bundle,
            feature_set=str(meta.get("feature_set")) if meta.get("feature_set") else None,
            feature_columns=cols,
            note="LOMO bundle sample",
        )

    full_bundle = model_dir / "training" / "full_all_detected" / "bundles"
    if full_bundle.is_dir():
        meta = _read_json(model_dir / "training" / "full_all_detected" / "model_metadata.json")
        cols = _bundle_feature_columns(full_bundle)
        add_row(
            "full_all_detected",
            full_bundle,
            feature_set=str(meta.get("feature_set")) if meta.get("feature_set") else None,
            feature_columns=cols,
            note="production bundle",
        )

    infer_summary = model_dir / "inference" / "heldout_bundle_pooled_summary.csv"
    if infer_summary.is_file():
        try:
            summary = pd.read_csv(infer_summary)
            fs = str(summary["feature_set"].iloc[0]) if "feature_set" in summary.columns else None
            add_row("inference_heldout_lomo", infer_summary, feature_set=fs)
        except Exception as exc:
            add_row("inference_heldout_lomo", infer_summary, feature_set=None, ok=False, note=str(exc))

    prod_summary = model_dir / "inference" / "production" / "production_bundle_pooled_summary.csv"
    if prod_summary.is_file():
        try:
            summary = pd.read_csv(prod_summary)
            fs = str(summary["feature_set"].iloc[0]) if "feature_set" in summary.columns else None
            add_row("inference_production", prod_summary, feature_set=fs)
        except Exception as exc:
            add_row("inference_production", prod_summary, feature_set=None, ok=False, note=str(exc))

    return rows


def write_condition_feature_set_audit(
    *,
    cond_dir: Path,
    families: Sequence[ModelFamilySpec],
    crop_detail: str,
    track_version: str,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for family in families:
        model_dir = cond_dir / "models" / family.id
        if not model_dir.is_dir():
            continue
        rows.extend(
            audit_model_family_feature_sets(
                model_dir=model_dir,
                family=family,
                crop_detail=crop_detail,
                track_version=track_version,
            )
        )
    out = pd.DataFrame(rows)
    metrics_dir = cond_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(metrics_dir / "feature_set_audit.csv", index=False)
    failed = out.loc[~out["ok"]] if not out.empty and "ok" in out.columns else pd.DataFrame()
    if not failed.empty:
        logger.warning(
            "Feature-set audit: %d artifact(s) failed policy check under %s",
            len(failed),
            cond_dir,
        )
        for _, row in failed.iterrows():
            logger.warning(
                "  %s %s: feature_set=%r (%s)",
                row.get("model_family"),
                row.get("artifact"),
                row.get("feature_set"),
                row.get("note"),
            )
    return out


def write_suite_feature_set_audit(suite_out: Path) -> pd.DataFrame:
    parts: List[pd.DataFrame] = []
    for path in suite_out.rglob("metrics/feature_set_audit.csv"):
        try:
            parts.append(pd.read_csv(path))
        except Exception as exc:
            logger.warning("Skip %s: %s", path, exc)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(suite_out / "feature_set_audit_all_conditions.csv", index=False)
    return out
