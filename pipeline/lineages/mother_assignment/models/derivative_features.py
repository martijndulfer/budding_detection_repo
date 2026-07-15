"""Backward-compatible merge of derivative columns for legacy candidate CSVs.

New pipeline runs compute derivative features inline in ``interpretable_v2``
and write them to ``interpretable_candidates.csv``. This helper only fills
missing deriv columns when loading older tables.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import pandas as pd

from .feature_sets import FEATURE_SETS, get_feature_set

DERIV_COUPLING_FEATURE_COLUMNS = tuple(FEATURE_SETS["derivative_coupling_all"])

_MERGE_KEYS = ["movie", "event_id", "candidate_cell_id"]


def _default_deriv_csv() -> Path | None:
    env = os.environ.get("BUDDING_DERIV_FEATURES_CSV")
    if env:
        path = Path(os.path.expanduser(os.path.expandvars(env)))
        if path.is_file():
            return path
    repo = Path(__file__).resolve().parents[4]
    candidate = repo / "figures/derivative_coupling_temporal/derivative_coupling_temporal_features_raw.csv"
    return candidate if candidate.is_file() else None


def feature_sets_need_derivatives(*feature_set_names: str | None) -> bool:
    deriv = set(DERIV_COUPLING_FEATURE_COLUMNS)
    for name in feature_set_names:
        if not name:
            continue
        cols = FEATURE_SETS.get(str(name), [])
        if any(c in deriv for c in cols):
            return True
    return False


def candidates_missing_derivatives(
    candidates: Path | pd.DataFrame,
    *feature_set_names: str | None,
) -> bool:
    """True when a feature set needs deriv columns that are absent from the table."""
    if not feature_sets_need_derivatives(*feature_set_names):
        return False
    if isinstance(candidates, Path):
        path = Path(candidates)
        if not path.is_file():
            return True
        header = pd.read_csv(path, nrows=0)
        available = header.columns
    else:
        available = candidates.columns
    deriv_cols = set(DERIV_COUPLING_FEATURE_COLUMNS)
    required: set[str] = set()
    for name in feature_set_names:
        if not name:
            continue
        try:
            required.update(get_feature_set(str(name), available_columns=None))
        except KeyError:
            continue
    deriv_required = [c for c in required if c in deriv_cols]
    return any(c not in available for c in deriv_required)


def enrich_derivative_coupling_features(
    df: pd.DataFrame,
    *feature_set_names: str | None,
    deriv_csv: Path | str | None = None,
) -> pd.DataFrame:
    """Left-merge derivative columns when a feature set requires them."""
    if not feature_sets_need_derivatives(*feature_set_names):
        return df
    deriv_cols = list(DERIV_COUPLING_FEATURE_COLUMNS)
    missing = [c for c in deriv_cols if c not in df.columns]
    if not missing:
        return df

    path = Path(deriv_csv) if deriv_csv is not None else _default_deriv_csv()
    if path is None or not path.is_file():
        needed = []
        for name in feature_set_names:
            if not name:
                continue
            try:
                needed.extend(get_feature_set(str(name), available_columns=None))
            except KeyError:
                continue
        deriv_needed = [c for c in needed if c in deriv_cols and c not in df.columns]
        if deriv_needed:
            raise ValueError(
                "Feature set requires derivative columns "
                f"{deriv_needed} but they are missing from the candidate table and "
                f"no deriv CSV was found (set BUDDING_DERIV_FEATURES_CSV)."
            )
        return df

    deriv_df = pd.read_csv(path)
    use_cols = [c for c in _MERGE_KEYS + deriv_cols if c in deriv_df.columns]
    merged = df.merge(deriv_df[use_cols], on=_MERGE_KEYS, how="left", suffixes=("", "_deriv_dup"))
    dup_cols = [c for c in merged.columns if c.endswith("_deriv_dup")]
    if dup_cols:
        merged = merged.drop(columns=dup_cols)
    still_missing = [c for c in deriv_cols if c in missing and c not in merged.columns]
    if still_missing:
        raise ValueError(f"Derivative merge from {path} did not provide columns: {still_missing}")
    return merged
