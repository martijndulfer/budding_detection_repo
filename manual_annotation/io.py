"""Read/write movies and annotation tables (GUI-independent)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile

from .schemas import (
    EARLY_MANUAL_BUDS_COLUMNS,
    BuddingDecision,
    MotherStatus,
    coerce_budding_decision,
    empty_session_frame,
    ensure_session_columns,
    first_existing,
)


def load_movie_stack(
    path: str | Path,
    *,
    channel_index: int = 0,
) -> np.ndarray:
    """Load a TIFF as ``(T, Y, X)`` float32.

    Accepts ``(Y, X)``, ``(T, Y, X)``, or ``(T, C, Y, X)`` / ``(C, T, Y, X)``
    heuristics. Multi-channel stacks keep ``channel_index`` (default 0 =
    brightfield / transmitted light, matching pipeline defaults).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Movie not found: {path}")

    arr = tifffile.imread(str(path))
    arr = np.asarray(arr)
    if arr.ndim == 2:
        stack = arr[np.newaxis, ...]
    elif arr.ndim == 3:
        stack = arr
    elif arr.ndim == 4:
        # Prefer time-first (T, C, Y, X); fall back to channel-first (C, T, Y, X).
        if arr.shape[1] <= 8 and arr.shape[0] > arr.shape[1]:
            stack = arr[:, int(channel_index)]
        elif arr.shape[0] <= 8:
            stack = arr[int(channel_index)]
        else:
            stack = arr[:, int(channel_index)]
    else:
        raise ValueError(f"Unsupported TIFF shape {arr.shape} for {path}")

    if stack.ndim != 3:
        raise ValueError(f"Expected (T, Y, X) after channel select, got {stack.shape}")
    return np.asarray(stack, dtype=np.float32)


def load_candidate_events(path: str | Path, *, movie: str | None = None) -> pd.DataFrame:
    """Load candidate bud events from an early-buds or session-like CSV.

    Returns columns: ``event_id``, ``x``, ``y``, ``t_birth`` (1-based), optional
    ``movie``. Compatible with Fiji ``early_manual_buds.csv``-like tables that
    include a numeric event id (or uses 1-based row order as fallback).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Candidate events CSV not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        return pd.DataFrame(columns=["event_id", "x", "y", "t_birth", "movie"])

    x_col = first_existing(df.columns, ("x", "X"))
    y_col = first_existing(df.columns, ("y", "Y"))
    t_col = first_existing(df.columns, ("t_birth", "t", "frame", "min_frame", "birth_frame"))
    if x_col is None or y_col is None or t_col is None:
        raise ValueError(
            f"{path} missing required columns x, y, and t/frame/t_birth. "
            f"Found: {list(df.columns)}"
        )

    event_col = first_existing(df.columns, ("event_id", "anchor_index", "anchor_id"))
    # Prefer a numeric Event column; categorical "Bud" is not an event id.
    if event_col is None and "Event" in df.columns:
        numeric = pd.to_numeric(df["Event"], errors="coerce")
        if numeric.notna().mean() >= 0.5:
            event_col = "Event"

    work = df.copy()
    if event_col is None:
        work["event_id"] = np.arange(1, len(work) + 1, dtype=int)
        event_col = "event_id"

    # Keep only Bud rows when a categorical Event column is present.
    if "Event" in work.columns and event_col != "Event":
        event_labels = work["Event"].astype(str).str.strip()
        if event_labels.str.lower().eq("bud").any():
            work = work.loc[event_labels.str.lower().eq("bud")].copy()

    out = pd.DataFrame(
        {
            "event_id": pd.to_numeric(work[event_col], errors="coerce"),
            "x": pd.to_numeric(work[x_col], errors="coerce"),
            "y": pd.to_numeric(work[y_col], errors="coerce"),
            "t_birth": pd.to_numeric(work[t_col], errors="coerce"),
        }
    )
    if "movie" in work.columns:
        out["movie"] = work["movie"].astype(str)
    elif movie is not None:
        out["movie"] = str(movie)
    else:
        out["movie"] = "unknown"

    out = out.dropna(subset=["event_id", "x", "y", "t_birth"]).copy()
    out["event_id"] = out["event_id"].astype(int)
    out["t_birth"] = out["t_birth"].round().astype(int)
    return out.reset_index(drop=True)


def load_session_annotations(path: str | Path) -> pd.DataFrame:
    """Load an existing session annotation CSV for resume, or empty table."""
    path = Path(path)
    if not path.exists():
        return empty_session_frame()
    df = pd.read_csv(path)
    return ensure_session_columns(df)


def save_session_annotations(df: pd.DataFrame, path: str | Path) -> Path:
    """Write the session annotation table (autosave target)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = ensure_session_columns(df)
    # Stable column order; keep any extra columns at the end.
    extras = [c for c in out.columns if c not in ensure_session_columns(empty_session_frame()).columns]
    from .schemas import SESSION_COLUMNS

    ordered = list(SESSION_COLUMNS) + extras
    out = out.reindex(columns=ordered)
    out.to_csv(path, index=False)
    return path


def export_early_manual_buds(
    session: pd.DataFrame,
    path: str | Path,
    *,
    only_yes: bool = True,
) -> Path:
    """Export Fiji/pipeline-friendly ``early_manual_buds.csv``.

    Includes a numeric ``event_id`` so ``_load_manual_bud_points`` can consume it
    (unlike a categorical-only ImageJ Results export).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = ensure_session_columns(session)
    if only_yes:
        decisions = df["is_budding"].map(coerce_budding_decision)
        df = df.loc[decisions.map(lambda d: d == BuddingDecision.YES)].copy()

    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        rows.append(
            {
                "event_id": int(row["event_id"]),
                "Event": "Bud",
                "Cell": int(row["event_id"]),
                "x": float(row["x"]),
                "y": float(row["y"]),
                "t": int(row["t_birth"]),
            }
        )
    out = pd.DataFrame(rows, columns=list(EARLY_MANUAL_BUDS_COLUMNS))
    out.to_csv(path, index=False)
    return path


def export_mother_centroid_annotations(
    session: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Export ``mother_centroid_annotations.csv``-compatible rows for YES buds with mothers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = ensure_session_columns(session)
    decisions = df["is_budding"].map(coerce_budding_decision)
    df = df.loc[decisions.map(lambda d: d == BuddingDecision.YES)].copy()

    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        has_mother = pd.notna(row.get("mother_x")) and pd.notna(row.get("mother_y"))
        status = (
            str(row["mother_status"])
            if pd.notna(row.get("mother_status")) and str(row.get("mother_status"))
            else (
                MotherStatus.MOTHER_ANCHORED.value
                if has_mother
                else MotherStatus.SKIPPED.value
            )
        )
        rows.append(
            {
                "event_id": int(row["event_id"]),
                "Event": "Bud",
                "Cell": int(row["event_id"]),
                "x": float(row["x"]),
                "y": float(row["y"]),
                "t": int(row["t_birth"]),
                "anchor_index": int(row["event_id"]),
                "mother_x": row.get("mother_x") if has_mother else "",
                "mother_y": row.get("mother_y") if has_mother else "",
                "mother_frame": int(row["t_birth"]) if has_mother else "",
                "mother_roi_x": row.get("mother_roi_x") if has_mother else "",
                "mother_roi_y": row.get("mother_roi_y") if has_mother else "",
                "mother_roi_w": row.get("mother_roi_w") if has_mother else "",
                "mother_roi_h": row.get("mother_roi_h") if has_mother else "",
                "mother_radius_px": row.get("mother_radius_px") if has_mother else "",
                "mother_status": status,
                "manual_mother_cell_id": row.get("manual_mother_cell_id", ""),
                "is_budding": BuddingDecision.YES.value,
                "notes": row.get("notes", ""),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    return path
