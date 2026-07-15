"""Geometry-based candidate filters (fair adult-disk shortlist, daughter exclusion)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

DEFAULT_ADULT_AREA_REFERENCE_PX = 700.0
DEFAULT_ADULT_DISK_FRAME_OFFSETS: tuple[int, ...] = (-1, 0, 1)
# Daughter inference: conservative gates for movie-wide search; relaxed for shortlist-only.
DEFAULT_MIN_MEAN_OVERLAP = 0.08
DEFAULT_MIN_MAX_OVERLAP = 0.15
DEFAULT_MIN_MAX_OVERLAP_SHORTLIST = 0.10
DEFAULT_MAX_ADULT_AREA_FRACTION = 0.85
DEFAULT_MAX_ADULT_AREA_FRACTION_SHORTLIST = 1.0
DEFAULT_SHORTLIST_AREA_RANK_PENALTY = 1.5
DEFAULT_MIN_FRAMES_COMPARED_SHORTLIST = 2

# Daughter inference for fair_adult_disk_pm1 exclusion (default matches completed thesis suite).
DAUGHTER_INFERENCE_MIN_FIRST_FRAME = "min_first_frame_cell_id"
DAUGHTER_INFERENCE_SHORTLIST_COLOCALIZATION = "shortlist_colocalization"
DEFAULT_DAUGHTER_INFERENCE = DAUGHTER_INFERENCE_SHORTLIST_COLOCALIZATION
DAUGHTER_INFERENCE_MODES = frozenset(
    {DAUGHTER_INFERENCE_MIN_FIRST_FRAME, DAUGHTER_INFERENCE_SHORTLIST_COLOCALIZATION}
)

FAIR_ADULT_DISK_PM1 = "fair_adult_disk_pm1"
GEOMETRY_FILTER_NAMES = frozenset({FAIR_ADULT_DISK_PM1})


def normalize_daughter_inference(mode: str | None) -> str:
    """Return a validated daughter-inference mode name."""
    name = str(mode or DEFAULT_DAUGHTER_INFERENCE).strip()
    if name not in DAUGHTER_INFERENCE_MODES:
        raise ValueError(
            f"Unknown daughter_inference {mode!r}. "
            f"Choose from: {sorted(DAUGHTER_INFERENCE_MODES)}"
        )
    return name


def requires_geometry_filter(filter_name: str) -> bool:
    return str(filter_name).strip() in GEOMETRY_FILTER_NAMES


def adult_cell_radius_px(area_reference_px: float = DEFAULT_ADULT_AREA_REFERENCE_PX) -> float:
    return float(math.sqrt(float(area_reference_px) / math.pi))


@dataclass(frozen=True)
class CandidateGeometryContext:
    """Precomputed lookups for geometry candidate filters."""

    cell_lookup: pd.DataFrame
    bud_centroids: pd.DataFrame
    daughter_by_event: pd.DataFrame
    area_reference_px: float = DEFAULT_ADULT_AREA_REFERENCE_PX
    frame_offsets: tuple[int, ...] = DEFAULT_ADULT_DISK_FRAME_OFFSETS


def _normalize_cell_regions(cell_regions: pd.DataFrame) -> pd.DataFrame:
    out = cell_regions.copy()
    out["movie"] = out["movie"].astype(str)
    out["frame"] = pd.to_numeric(out["frame"], errors="coerce").astype(int)
    out["cell_id"] = pd.to_numeric(out["cell_id"], errors="coerce").astype(int)
    out["cell_y"] = 0.5 * (pd.to_numeric(out["y0"], errors="coerce") + pd.to_numeric(out["y1"], errors="coerce"))
    out["cell_x"] = 0.5 * (pd.to_numeric(out["x0"], errors="coerce") + pd.to_numeric(out["x1"], errors="coerce"))
    y0 = pd.to_numeric(out["y0"], errors="coerce")
    y1 = pd.to_numeric(out["y1"], errors="coerce")
    x0 = pd.to_numeric(out["x0"], errors="coerce")
    x1 = pd.to_numeric(out["x1"], errors="coerce")
    area = np.maximum(1.0, (y1 - y0) * (x1 - x0))
    out["cell_area"] = area
    out["cell_r"] = np.sqrt(area / math.pi)
    return out


def _bbox_overlap_fraction_of_cell(
    *,
    bud_y0: float,
    bud_y1: float,
    bud_x0: float,
    bud_x1: float,
    cell_y0: float,
    cell_y1: float,
    cell_x0: float,
    cell_x1: float,
) -> float:
    """Fraction of the cell bbox area overlapping the bud bbox."""
    iy0 = max(bud_y0, cell_y0)
    iy1 = min(bud_y1, cell_y1)
    ix0 = max(bud_x0, cell_x0)
    ix1 = min(bud_x1, cell_x1)
    if iy1 <= iy0 or ix1 <= ix0:
        return 0.0
    inter = float((iy1 - iy0) * (ix1 - ix0))
    cell_area = float(max(1.0, (cell_y1 - cell_y0) * (cell_x1 - cell_x0)))
    return inter / cell_area


def shortlist_cell_ids_by_event(candidates_df: pd.DataFrame) -> dict[tuple[str, int], list[int]]:
    """Map each event to pipeline ``candidate_cell_id`` values (never manual label columns)."""
    if "candidate_cell_id" not in candidates_df.columns:
        return {}
    out: dict[tuple[str, int], list[int]] = {}
    grouped = candidates_df.groupby(["movie", "event_id"], sort=False)["candidate_cell_id"]
    for (movie, event_id), series in grouped:
        out[(str(movie), int(event_id))] = sorted(series.astype(int).unique().tolist())
    return out


def _peer_area_rank_fraction(
    cells: pd.DataFrame,
    *,
    movie: str,
    reference_frame: int,
    birth_area: float,
    peer_cell_ids: Sequence[int],
) -> float:
    """Rank of ``birth_area`` among shortlist peer areas at ``reference_frame`` (0=smallest)."""
    peer_areas: list[float] = []
    for cell_id in peer_cell_ids:
        row = cells.loc[
            (cells["movie"] == movie)
            & (cells["cell_id"] == int(cell_id))
            & (cells["frame"] == int(reference_frame))
        ]
        if not row.empty:
            peer_areas.append(float(row.iloc[0]["cell_area"]))
    if not peer_areas:
        return 0.5
    peer_areas = sorted(peer_areas)
    if birth_area in peer_areas:
        return peer_areas.index(birth_area) / max(1, len(peer_areas) - 1)
    return sum(1 for area in peer_areas if area < birth_area) / max(1, len(peer_areas))


def _daughter_lookup_min_first_frame(
    cell_regions: pd.DataFrame,
    event_tbirth: pd.DataFrame,
) -> pd.DataFrame:
    """Pick ``min(cell_id)`` among cells whose tracking birth frame equals ``t_birth``.

    This is the daughter heuristic used by the completed thesis-results suite.
    """
    births = (
        cell_regions.groupby(["movie", "cell_id"], sort=False)["frame"]
        .min()
        .reset_index()
        .rename(columns={"frame": "first_frame"})
    )
    rows: list[dict[str, Any]] = []
    for row in event_tbirth.itertuples():
        sub = births[
            (births["movie"] == row.movie) & (births["first_frame"] == int(row.t_birth))
        ]
        if sub.empty:
            continue
        rows.append(
            {
                "movie": str(row.movie),
                "event_id": int(row.event_id),
                "daughter_cell_id": int(sub["cell_id"].min()),
            }
        )
    return pd.DataFrame(rows)


def _infer_daughter_by_event(
    cell_regions: pd.DataFrame,
    bud_regions: pd.DataFrame,
    event_tbirth: pd.DataFrame,
    *,
    shortlist_by_event: Mapping[tuple[str, int], Sequence[int]] | None = None,
    area_reference_px: float = DEFAULT_ADULT_AREA_REFERENCE_PX,
    max_birth_frame_offset: int = 6,
    lookahead_frames: int = 3,
    min_mean_overlap: float = DEFAULT_MIN_MEAN_OVERLAP,
    min_max_overlap: float = DEFAULT_MIN_MAX_OVERLAP,
    min_max_overlap_shortlist: float = DEFAULT_MIN_MAX_OVERLAP_SHORTLIST,
    max_adult_area_fraction: float = DEFAULT_MAX_ADULT_AREA_FRACTION,
    max_adult_area_fraction_shortlist: float = DEFAULT_MAX_ADULT_AREA_FRACTION_SHORTLIST,
    max_area_ratio_vs_bud: float = 4.0,
    shortlist_area_rank_penalty: float = DEFAULT_SHORTLIST_AREA_RANK_PENALTY,
    min_frames_compared_shortlist: int = DEFAULT_MIN_FRAMES_COMPARED_SHORTLIST,
) -> pd.DataFrame:
    """Pick the budding daughter cell per event using birth timing, bud-like area, and colocalization.

    Heuristic mirrors the lineage daughter stage (young cell near bud with persistent overlap),
    but uses bbox geometry only so it can run on ``cell_regions_all`` without mask NPZs.

    When ``shortlist_by_event`` is provided, search is restricted to pipeline shortlist
    ``candidate_cell_id`` values with slightly relaxed overlap gates and a peer area-rank
    penalty (smaller shortlist cells preferred among bud-overlapping candidates).

    Overlap and area are measured from each candidate's ``first_frame`` (not only ``t_birth``),
    so daughters that segment a few frames after the budding call remain eligible.

    Uses only ``cell_regions``, ``bud_regions``, ``event_tbirth``, and optional shortlist
    cell ids — never manual anchor columns (required for fair pseudo-labelling).
    """
    cells = cell_regions
    buds = bud_regions.copy()
    buds["movie"] = buds["movie"].astype(str)
    buds["event_id"] = pd.to_numeric(buds["event_id"], errors="coerce").astype(int)
    buds["frame"] = pd.to_numeric(buds["frame"], errors="coerce").astype(int)

    births = (
        cells.groupby(["movie", "cell_id"], sort=False)["frame"]
        .min()
        .reset_index()
        .rename(columns={"frame": "first_frame"})
    )
    first_frame_lookup = {
        (str(row["movie"]), int(row["cell_id"])): int(row["first_frame"])
        for _, row in births.iterrows()
    }

    rows: list[dict[str, Any]] = []
    adult_area = float(area_reference_px)

    for row in event_tbirth.itertuples():
        movie = str(row.movie)
        event_id = int(row.event_id)
        t_birth = int(row.t_birth)
        event_key = (movie, event_id)
        shortlist = None if shortlist_by_event is None else shortlist_by_event.get(event_key)
        use_shortlist = bool(shortlist)
        event_min_max_overlap = float(min_max_overlap_shortlist if use_shortlist else min_max_overlap)
        event_max_adult_fraction = float(
            max_adult_area_fraction_shortlist if use_shortlist else max_adult_area_fraction
        )

        bud_event = buds.loc[
            (buds["movie"] == movie) & (buds["event_id"] == event_id) & (buds["frame"] == t_birth)
        ]
        if bud_event.empty:
            continue
        bud_row = bud_event.iloc[0]
        bud_area = max(
            1.0,
            (float(bud_row["y1"]) - float(bud_row["y0"])) * (float(bud_row["x1"]) - float(bud_row["x0"])),
        )

        movie_cells = cells.loc[cells["movie"] == movie]
        if use_shortlist:
            candidate_cell_ids = [int(cell_id) for cell_id in shortlist]
        else:
            movie_births = births.loc[births["movie"] == movie]
            if movie_births.empty:
                continue
            candidate_cell_ids = [int(cell_row.cell_id) for cell_row in movie_births.itertuples()]

        best: tuple[float, int] | None = None
        for cell_id in candidate_cell_ids:
            first_frame = first_frame_lookup.get((movie, cell_id))
            if first_frame is None:
                continue
            birth_offset = first_frame - t_birth
            if birth_offset < -1 or birth_offset > max_birth_frame_offset:
                continue

            cell_at_first = movie_cells.loc[
                (movie_cells["cell_id"] == cell_id) & (movie_cells["frame"] == first_frame)
            ]
            if cell_at_first.empty:
                continue
            birth_area = float(cell_at_first.iloc[0]["cell_area"])

            overlap_fracs: list[float] = []
            centroid_dists: list[float] = []
            for dt in range(lookahead_frames + 1):
                frame = first_frame + dt
                cell_at = movie_cells.loc[
                    (movie_cells["cell_id"] == cell_id) & (movie_cells["frame"] == frame)
                ]
                bud_at = buds.loc[
                    (buds["movie"] == movie)
                    & (buds["event_id"] == event_id)
                    & (buds["frame"] == frame)
                ]
                if cell_at.empty or bud_at.empty:
                    continue
                cr = cell_at.iloc[0]
                br = bud_at.iloc[0]
                overlap_fracs.append(
                    _bbox_overlap_fraction_of_cell(
                        bud_y0=float(br["y0"]),
                        bud_y1=float(br["y1"]),
                        bud_x0=float(br["x0"]),
                        bud_x1=float(br["x1"]),
                        cell_y0=float(cr["y0"]),
                        cell_y1=float(cr["y1"]),
                        cell_x0=float(cr["x0"]),
                        cell_x1=float(cr["x1"]),
                    )
                )
                centroid_dists.append(
                    float(
                        math.hypot(
                            float(cr["cell_y"]) - 0.5 * (float(br["y0"]) + float(br["y1"])),
                            float(cr["cell_x"]) - 0.5 * (float(br["x0"]) + float(br["x1"])),
                        )
                    )
                )

            min_frames_required = int(min_frames_compared_shortlist) if use_shortlist else 1
            if len(overlap_fracs) < min_frames_required:
                continue

            mean_overlap = float(np.mean(overlap_fracs))
            max_overlap = float(np.max(overlap_fracs))
            if mean_overlap < min_mean_overlap or max_overlap < event_min_max_overlap:
                continue

            if birth_area >= adult_area * event_max_adult_fraction:
                continue
            if birth_area > bud_area * max_area_ratio_vs_bud:
                continue

            area_match = 1.0 - min(1.0, abs(math.log(max(birth_area, 1.0) / bud_area)))
            area_rank_frac = (
                _peer_area_rank_fraction(
                    cells,
                    movie=movie,
                    reference_frame=first_frame,
                    birth_area=birth_area,
                    peer_cell_ids=shortlist,
                )
                if use_shortlist and shortlist is not None
                else 0.0
            )
            mean_centroid_dist = float(np.mean(centroid_dists)) if centroid_dists else 999.0
            score = (
                4.0 * mean_overlap
                + 2.0 * max_overlap
                + 2.0 * area_match
                - float(shortlist_area_rank_penalty) * area_rank_frac
                - 0.5 * abs(birth_offset)
                - 0.03 * mean_centroid_dist
            )
            if best is None or score > best[0]:
                best = (score, cell_id)

        if best is not None:
            rows.append(
                {
                    "movie": movie,
                    "event_id": event_id,
                    "daughter_cell_id": int(best[1]),
                }
            )

    return pd.DataFrame(rows)


def infer_daughters_by_event(
    cell_regions: pd.DataFrame,
    bud_regions: pd.DataFrame,
    event_tbirth: pd.DataFrame,
    *,
    daughter_inference: str = DEFAULT_DAUGHTER_INFERENCE,
    shortlist_by_event: Mapping[tuple[str, int], Sequence[int]] | None = None,
    area_reference_px: float = DEFAULT_ADULT_AREA_REFERENCE_PX,
    **colocalization_kwargs: Any,
) -> pd.DataFrame:
    """Dispatch daughter inference for ``fair_adult_disk_pm1`` daughter exclusion."""
    mode = normalize_daughter_inference(daughter_inference)
    if mode == DAUGHTER_INFERENCE_MIN_FIRST_FRAME:
        return _daughter_lookup_min_first_frame(cell_regions, event_tbirth)
    return _infer_daughter_by_event(
        cell_regions,
        bud_regions,
        event_tbirth,
        shortlist_by_event=shortlist_by_event,
        area_reference_px=area_reference_px,
        **colocalization_kwargs,
    )


def _bud_centroids_from_regions(bud_regions: pd.DataFrame, event_tbirth: pd.DataFrame) -> pd.DataFrame:
    buds = bud_regions.copy()
    buds["movie"] = buds["movie"].astype(str)
    buds["event_id"] = pd.to_numeric(buds["event_id"], errors="coerce").astype(int)
    buds["frame"] = pd.to_numeric(buds["frame"], errors="coerce").astype(int)
    merged = event_tbirth.merge(buds, on=["movie", "event_id"], how="left")
    merged = merged[merged["frame"] == merged["t_birth"]]
    rows: list[dict[str, Any]] = []
    for (movie, event_id), grp in merged.groupby(["movie", "event_id"], sort=False):
        rows.append(
            {
                "movie": str(movie),
                "event_id": int(event_id),
                "bud_y": float(((grp["y0"] + grp["y1"]) / 2.0).mean()),
                "bud_x": float(((grp["x0"] + grp["x1"]) / 2.0).mean()),
            }
        )
    return pd.DataFrame(rows)


def load_bud_regions_from_crop_run(
    candidates_df: pd.DataFrame,
    crop_eval_root: Path | str,
) -> pd.DataFrame:
    """Load per-movie bud region tables from ``<crop_eval_root>/eval_<movie>/annotations/regions.csv``."""
    root = Path(crop_eval_root)
    parts: list[pd.DataFrame] = []
    for movie in sorted(candidates_df["movie"].astype(str).unique()):
        path = root / f"eval_{movie}" / "annotations" / "regions.csv"
        if not path.is_file():
            continue
        part = pd.read_csv(path, low_memory=False)
        part["movie"] = str(movie)
        parts.append(part)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def load_bud_regions_from_production_experiment(
    candidates_df: pd.DataFrame,
    production_root: Path | str,
) -> pd.DataFrame:
    """Load bud regions from canonical production eval trees (e.g. delta_1_python_edge)."""
    return load_bud_regions_from_crop_run(candidates_df, production_root)


def build_candidate_geometry_context(
    *,
    cell_regions: pd.DataFrame,
    bud_regions: pd.DataFrame | None = None,
    event_tbirth: pd.DataFrame | None = None,
    shortlist_by_event: Mapping[tuple[str, int], Sequence[int]] | None = None,
    daughter_inference: str = DEFAULT_DAUGHTER_INFERENCE,
    area_reference_px: float = DEFAULT_ADULT_AREA_REFERENCE_PX,
    frame_offsets: Sequence[int] = DEFAULT_ADULT_DISK_FRAME_OFFSETS,
) -> CandidateGeometryContext:
    cells = _normalize_cell_regions(cell_regions)
    if event_tbirth is not None:
        event_tbirth = event_tbirth.copy()
        event_tbirth["movie"] = event_tbirth["movie"].astype(str)
        event_tbirth["event_id"] = pd.to_numeric(event_tbirth["event_id"], errors="coerce").astype(int)
        event_tbirth["t_birth"] = pd.to_numeric(event_tbirth["t_birth"], errors="coerce").astype(int)
    elif "event_id" in cells.columns and "t_birth" in cells.columns:
        event_tbirth = (
            cells.groupby(["movie", "event_id"], as_index=False)["t_birth"]
            .first()
            .assign(movie=lambda df: df["movie"].astype(str), event_id=lambda df: df["event_id"].astype(int))
        )
    else:
        raise ValueError("event_tbirth is required when cell_regions lack event_id/t_birth.")

    inference_mode = normalize_daughter_inference(daughter_inference)
    shortlist = (
        shortlist_by_event
        if inference_mode == DAUGHTER_INFERENCE_SHORTLIST_COLOCALIZATION
        else None
    )

    if bud_regions is None or bud_regions.empty:
        bud_centroids = pd.DataFrame(columns=["movie", "event_id", "bud_y", "bud_x"])
        daughters = pd.DataFrame(columns=["movie", "event_id", "daughter_cell_id"])
    else:
        buds = bud_regions.copy()
        buds["movie"] = buds["movie"].astype(str)
        bud_centroids = _bud_centroids_from_regions(buds, event_tbirth)
        daughters = infer_daughters_by_event(
            cells,
            buds,
            event_tbirth,
            daughter_inference=inference_mode,
            shortlist_by_event=shortlist,
            area_reference_px=float(area_reference_px),
        )

    lookup = cells.set_index(["movie", "frame", "cell_id"])[["cell_y", "cell_x", "cell_r"]]
    if lookup.index.duplicated().any():
        lookup = lookup[~lookup.index.duplicated(keep="last")]
    return CandidateGeometryContext(
        cell_lookup=lookup,
        bud_centroids=bud_centroids,
        daughter_by_event=daughters,
        area_reference_px=float(area_reference_px),
        frame_offsets=tuple(int(x) for x in frame_offsets),
    )


def build_geometry_context_from_movie_data(data: Any) -> CandidateGeometryContext:
    """Build geometry context from a loaded ``MovieData`` instance (single-movie pipeline)."""
    cell_regions = data.cell_regions.copy()
    cell_regions["movie"] = str(data.movie)
    bud_regions = data.bud_regions.copy()
    bud_regions["movie"] = str(data.movie)
    tbirth = (
        data.bud_regions.groupby("event_id")["frame"].min().astype(int).rename("t_birth").reset_index()
    )
    tbirth["movie"] = str(data.movie)
    return build_candidate_geometry_context(
        cell_regions=cell_regions,
        bud_regions=bud_regions,
        event_tbirth=tbirth,
    )


def geometry_filter_kwargs_from_paths(
    candidates_df: pd.DataFrame,
    *,
    cell_regions_csv: Path | str,
    bud_regions_csv: Path | str | None = None,
    crop_run_root: Path | str | None = None,
    crop_detail: str | None = None,
    production_experiment_dir: Path | str | None = None,
    daughter_inference: str = DEFAULT_DAUGHTER_INFERENCE,
    area_reference_px: float = DEFAULT_ADULT_AREA_REFERENCE_PX,
    frame_offsets: Sequence[int] = DEFAULT_ADULT_DISK_FRAME_OFFSETS,
) -> dict[str, Any]:
    """Build geometry context; bud regions prefer crop-detail eval trees (same as candidate build)."""
    cell_regions = pd.read_csv(cell_regions_csv, low_memory=False)
    bud_regions: pd.DataFrame | None = None
    if bud_regions_csv is not None and Path(bud_regions_csv).is_file():
        bud_regions = pd.read_csv(bud_regions_csv, low_memory=False)
    elif crop_run_root is not None and crop_detail:
        eval_root = Path(crop_run_root) / str(crop_detail)
        bud_regions = load_bud_regions_from_crop_run(candidates_df, eval_root)
    elif production_experiment_dir is not None:
        bud_regions = load_bud_regions_from_production_experiment(
            candidates_df, production_experiment_dir
        )
    if bud_regions is None or bud_regions.empty:
        raise ValueError(
            "fair_adult_disk_pm1 requires bud regions via bud_regions_csv or "
            f"{crop_run_root}/{crop_detail}/eval_<movie>/annotations/regions.csv "
            "(crop-detail eval trees, consistent with thesis candidate generation)"
        )
    event_tbirth = (
        candidates_df.groupby(["movie", "event_id"], as_index=False)["t_birth"].first()
    )
    inference_mode = normalize_daughter_inference(daughter_inference)
    shortlist = (
        shortlist_cell_ids_by_event(candidates_df)
        if inference_mode == DAUGHTER_INFERENCE_SHORTLIST_COLOCALIZATION
        else None
    )
    ctx = build_candidate_geometry_context(
        cell_regions=cell_regions,
        bud_regions=bud_regions,
        event_tbirth=event_tbirth,
        shortlist_by_event=shortlist,
        daughter_inference=inference_mode,
        area_reference_px=area_reference_px,
        frame_offsets=frame_offsets,
    )
    return {"geometry_context": ctx}


def _candidate_touches_adult_disk(
    row: pd.Series,
    ctx: CandidateGeometryContext,
) -> bool:
    bc = ctx.bud_centroids[
        (ctx.bud_centroids["movie"] == str(row["movie"]))
        & (ctx.bud_centroids["event_id"] == int(row["event_id"]))
    ]
    if bc.empty:
        return False
    bud_y, bud_x = float(bc.iloc[0]["bud_y"]), float(bc.iloc[0]["bud_x"])
    radius = adult_cell_radius_px(ctx.area_reference_px)
    tb = int(row["t_birth"])
    cid = int(row["candidate_cell_id"])
    for off in ctx.frame_offsets:
        key = (str(row["movie"]), tb + int(off), cid)
        if key not in ctx.cell_lookup.index:
            continue
        cell = ctx.cell_lookup.loc[key]
        if isinstance(cell, pd.DataFrame):
            cell = cell.iloc[0]
        dist = math.hypot(float(cell["cell_y"]) - bud_y, float(cell["cell_x"]) - bud_x)
        if dist <= (radius + float(cell["cell_r"])):
            return True
    return False


def apply_fair_adult_disk_pm1_filter(
    df: pd.DataFrame,
    ctx: CandidateGeometryContext,
) -> pd.DataFrame:
    """Fair shortlist: no manual injection, exclude daughter, adult-cell disk at t_birth±1."""
    out = df.copy()
    if "candidate_was_force_included_manual" in out.columns:
        out = out[out["candidate_was_force_included_manual"].fillna(0).astype(int) == 0]

    if not ctx.daughter_by_event.empty:
        out = out.merge(ctx.daughter_by_event, on=["movie", "event_id"], how="left")
        dcid = pd.to_numeric(out["daughter_cell_id"], errors="coerce")
        ccid = pd.to_numeric(out["candidate_cell_id"], errors="coerce")
        out = out[~(dcid.notna() & ccid.notna() & (ccid == dcid))].drop(columns=["daughter_cell_id"])

    if "t_birth" not in out.columns:
        raise ValueError("Candidate table missing t_birth required for fair_adult_disk_pm1.")

    if out.empty:
        return out

    mask = out.apply(lambda row: _candidate_touches_adult_disk(row, ctx), axis=1)
    out = out.loc[mask].copy()
    out["candidate_filter"] = FAIR_ADULT_DISK_PM1
    return out


def apply_geometry_candidate_filter(
    df: pd.DataFrame,
    filter_name: str,
    ctx: CandidateGeometryContext,
) -> pd.DataFrame:
    name = str(filter_name).strip()
    if name == FAIR_ADULT_DISK_PM1:
        return apply_fair_adult_disk_pm1_filter(df, ctx)
    raise KeyError(f"Unknown geometry filter {filter_name!r}")
