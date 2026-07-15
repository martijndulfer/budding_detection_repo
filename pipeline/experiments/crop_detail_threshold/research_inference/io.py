"""Input loading and column normalization for research inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

FRAME_ALIASES = ("frame", "t", "time", "frame_index")
CELL_ID_ALIASES = ("cell_id", "candidate_cell_id", "label", "track_id", "particle", "trackpy_id")


@dataclass
class RunWarnings:
    messages: list[str] = field(default_factory=list)

    def warn(self, message: str) -> None:
        self.messages.append(message)


def _first_col(columns: set[str] | pd.Index, aliases: tuple[str, ...]) -> str | None:
    colset = set(columns)
    for name in aliases:
        if name in colset:
            return name
    return None


def normalize_cell_regions(df: pd.DataFrame, *, warnings: RunWarnings) -> pd.DataFrame:
    out = df.copy()
    if "movie" not in out.columns:
        out["movie"] = "movie1"
        warnings.warn("cell-regions missing 'movie' column; using movie1 for all rows.")
    id_col = _first_col(out.columns, CELL_ID_ALIASES)
    if id_col is None:
        raise ValueError(f"cell-regions missing cell id column; tried {CELL_ID_ALIASES}")
    if id_col != "cell_id":
        out = out.rename(columns={id_col: "cell_id"})
        warnings.warn(f"cell-regions: renamed {id_col!r} -> cell_id.")
    fcol = _first_col(out.columns, FRAME_ALIASES)
    if fcol is None:
        raise ValueError(f"cell-regions missing frame column; tried {FRAME_ALIASES}")
    if fcol != "frame":
        out = out.rename(columns={fcol: "frame"})
        warnings.warn(f"cell-regions: renamed {fcol!r} -> frame.")
    return out


def normalize_bud_regions(df: pd.DataFrame, *, warnings: RunWarnings) -> pd.DataFrame:
    out = df.copy()
    if "movie" not in out.columns:
        out["movie"] = "movie1"
        warnings.warn("bud-regions missing 'movie' column; using movie1 for all rows.")
    if "event_id" not in out.columns:
        raise ValueError("bud-regions must include event_id.")
    return out


def normalize_candidates(df: pd.DataFrame, *, warnings: RunWarnings, movie_name: str | None) -> pd.DataFrame:
    out = df.copy()
    required = {"event_id", "candidate_cell_id"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"candidate-features missing required columns: {sorted(missing)}")
    if "movie" not in out.columns:
        if movie_name:
            out["movie"] = movie_name
        else:
            out["movie"] = "movie1"
            warnings.warn("candidate-features missing 'movie'; using movie1 for all rows.")
    if "t_birth" not in out.columns:
        warnings.warn("candidate-features missing t_birth; inter-budding intervals may be skipped.")
    return out


def load_existing_features_inputs(
    *,
    candidate_features: Path,
    cell_regions: Path,
    bud_regions: Path,
    movie_name: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, RunWarnings]:
    warnings = RunWarnings()
    candidates = normalize_candidates(
        pd.read_csv(candidate_features, low_memory=False),
        warnings=warnings,
        movie_name=movie_name,
    )
    cells = normalize_cell_regions(pd.read_csv(cell_regions, low_memory=False), warnings=warnings)
    buds = normalize_bud_regions(pd.read_csv(bud_regions, low_memory=False), warnings=warnings)
    return candidates, cells, buds, warnings


def resolve_eval_dir_inputs(
    *,
    crop_run_root: Path,
    approach: str,
    movies: list[str],
    config_dir: Path,
    delta_pattern: str,
    load_candidates_fn: Any,
    strip_manual_fn: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, RunWarnings]:
    """Resolve eval-dir layout into the same tables as existing-features mode."""
    warnings = RunWarnings()
    warnings.warn("Using eval-dir convenience mode (maps to existing-features inputs).")
    candidate_parts: list[pd.DataFrame] = []
    cell_parts: list[pd.DataFrame] = []
    bud_parts: list[pd.DataFrame] = []

    for movie in movies:
        eval_dir = crop_run_root / approach / f"eval_{movie}"
        if not eval_dir.is_dir():
            raise FileNotFoundError(f"Missing eval dir: {eval_dir}")
        cand = strip_manual_fn(
            load_candidates_fn(
                eval_dir=eval_dir,
                config_dir=config_dir,
                delta_pattern=delta_pattern,
                movie=movie,
            )
        )
        cand["movie"] = movie
        candidate_parts.append(cand)

        seg = eval_dir / "segmentation" / "regions.csv"
        if seg.exists():
            sub = normalize_cell_regions(pd.read_csv(seg), warnings=warnings)
            sub["movie"] = movie
            cell_parts.append(sub)
        else:
            warnings.warn(f"Missing cell regions for {movie}: {seg}")

        be = eval_dir / "annotations" / "budding_annotations.csv"
        if be.exists():
            sub = normalize_bud_regions(pd.read_csv(be), warnings=warnings)
            sub["movie"] = movie
            bud_parts.append(sub)
        else:
            ann = eval_dir / "annotations" / "regions.csv"
            if ann.exists():
                sub = normalize_bud_regions(pd.read_csv(ann), warnings=warnings)
                sub["movie"] = movie
                bud_parts.append(sub)
            else:
                warnings.warn(f"Missing bud regions for {movie}")

    if not candidate_parts:
        raise ValueError("No candidate feature tables loaded.")
    candidates = pd.concat(candidate_parts, ignore_index=True)
    cells = pd.concat(cell_parts, ignore_index=True) if cell_parts else pd.DataFrame()
    buds = pd.concat(bud_parts, ignore_index=True) if bud_parts else pd.DataFrame()
    return candidates, cells, buds, warnings
