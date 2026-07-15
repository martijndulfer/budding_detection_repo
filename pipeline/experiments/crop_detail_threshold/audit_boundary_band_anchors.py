"""Audit mother-missing and unmatched anchor failures from centroid labelling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def _read_optional_csv(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def audit_anchor_failures(features_dir: str | Path) -> dict[str, Any]:
    """
  Collect mother-missing and unmatched-anchor rows from centroid labelling diagnostics.

  Expects ``features_dir/centroid_anchor_labelling/`` with per-movie CSVs or a
  ``batch_summary.json`` from ``apply_centroid_labels_across_movies``.
    """
    features_dir = Path(features_dir)
    diag = features_dir / "centroid_anchor_labelling"
    if not diag.is_dir():
        raise FileNotFoundError(f"Missing centroid_anchor_labelling dir: {diag}")

    batch_path = diag / "batch_summary.json"
    per_movie: list[dict[str, Any]] = []
    mother_missing_rows: list[dict[str, Any]] = []
    unmatched_rows: list[dict[str, Any]] = []

    if batch_path.is_file():
        batch = json.loads(batch_path.read_text(encoding="utf-8"))
        for movie, summary in (batch.get("movies") or {}).items():
            per_movie.append(
                {
                    "movie": movie,
                    "n_anchors_input": int(summary.get("n_anchors_input", 0)),
                    "n_bud_matches": int(summary.get("n_bud_matches", 0)),
                    "n_mother_labels_accepted": int(summary.get("n_mother_labels_accepted", 0)),
                    "n_mother_missing_from_candidates": int(
                        summary.get("n_mother_missing_from_candidates", 0)
                    ),
                    "n_unmatched_anchors": int(summary.get("n_unmatched_anchors", 0)),
                    "candidate_recall_anchor_shortlist": (
                        (summary.get("candidate_recall") or {}).get(
                            "candidate_recall_anchor_shortlist"
                        )
                    ),
                }
            )

    for missing_csv in sorted(diag.glob("*_mother_missing_from_candidates.csv")):
        df = _read_optional_csv(missing_csv)
        if df.empty:
            continue
        movie = missing_csv.name.split("_")[0]
        for _, row in df.iterrows():
            rec = {str(k): row[k] for k in row.index}
            rec["source_movie"] = movie
            rec["source_csv"] = str(missing_csv)
            mother_missing_rows.append(rec)

    for unmatched_csv in sorted(diag.glob("*_unmatched_anchors.csv")):
        df = _read_optional_csv(unmatched_csv)
        if df.empty:
            continue
        movie = unmatched_csv.name.split("_")[0]
        for _, row in df.iterrows():
            rec = {str(k): row[k] for k in row.index}
            rec["source_movie"] = movie
            rec["source_csv"] = str(unmatched_csv)
            unmatched_rows.append(rec)

    totals = {
        "n_bud_matched": int(sum(m.get("n_bud_matches", 0) for m in per_movie)),
        "n_mother_labels_accepted": int(
            sum(m.get("n_mother_labels_accepted", 0) for m in per_movie)
        ),
        "n_mother_missing": int(
            sum(m.get("n_mother_missing_from_candidates", 0) for m in per_movie)
        ),
        "n_unmatched": int(sum(m.get("n_unmatched_anchors", 0) for m in per_movie)),
    }
    evaluable = totals["n_mother_labels_accepted"] + totals["n_mother_missing"]
    totals["candidate_recall_anchor_matched"] = (
        totals["n_mother_labels_accepted"] / evaluable if evaluable else None
    )

    return {
        "features_dir": str(features_dir),
        "diagnostics_dir": str(diag),
        "per_movie": per_movie,
        "totals": totals,
        "mother_missing_rows": mother_missing_rows,
        "unmatched_rows": unmatched_rows,
        "n_mother_missing_events": len(mother_missing_rows),
        "n_unmatched_anchors": len(unmatched_rows),
    }
