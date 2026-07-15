"""Uncertainty-aware post-hoc repair of fragmented cell tracks.

Repairs propose links from a track end to a later orphan track start. Each link
receives a confidence score from spatial, area, appearance, gap, and ambiguity
terms. Repaired ``regions.csv`` keeps original ``cell_id`` in ``original_cell_id``
and writes merged IDs to ``cell_id`` plus per-row repair metadata.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

try:
    import tifffile
except Exception:  # pragma: no cover
    tifffile = None


EPS = 1e-9


@dataclass
class TrackRepairConfig:
    max_repair_gap: int = 3
    max_link_distance_px: float = 25.0
    max_area_ratio: float = 2.0
    min_area_ratio: float = 0.5
    high_confidence_threshold: float = 0.75
    min_repair_confidence: float = 0.45
    ambiguity_margin: float = 0.15
    velocity_lookback_frames: int = 2
    appearance_pad_px: int = 4
    weight_distance: float = 0.30
    weight_area: float = 0.20
    weight_appearance: float = 0.20
    weight_gap: float = 0.20
    weight_ambiguity: float = 0.10
    suspicious_jump_distance_px: float = 35.0


@dataclass
class RepairProposal:
    original_track_id: int
    continuation_track_id: int
    gap_frames: int
    link_distance_px: float
    area_ratio: float
    appearance_similarity: float
    distance_score: float
    area_score: float
    appearance_score: float
    gap_score: float
    ambiguity_penalty: float
    repair_confidence: float
    repair_reason: str
    end_frame: int
    start_frame: int


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def add(self, x: int) -> None:
        self.parent.setdefault(int(x), int(x))

    def find(self, x: int) -> int:
        x = int(x)
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != x:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        # Stable root: smaller original cell_id.
        if ra < rb:
            self.parent[rb] = ra
            return ra
        self.parent[ra] = rb
        return rb


def _require_columns(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"regions table missing columns {missing}")


def _centroid(row: pd.Series) -> tuple[float, float]:
    if "x" in row.index and "y" in row.index and pd.notna(row["x"]) and pd.notna(row["y"]):
        return float(row["x"]), float(row["y"])
    return float((row["x0"] + row["x1"]) / 2.0), float((row["y0"] + row["y1"]) / 2.0)


def _predict_position(track_rows: pd.DataFrame, cfg: TrackRepairConfig) -> tuple[float, float]:
    rows = track_rows.sort_values("frame")
    if len(rows) == 1:
        return _centroid(rows.iloc[-1])
    lookback = min(int(cfg.velocity_lookback_frames), len(rows) - 1)
    p0 = np.array(_centroid(rows.iloc[-1 - lookback]))
    p1 = np.array(_centroid(rows.iloc[-1]))
    velocity = p1 - p0
    return float(p1[0] + velocity[0]), float(p1[1] + velocity[1])


def _area_ratio(a_end: float, a_start: float, cfg: TrackRepairConfig) -> float:
    if a_end <= 0 or a_start <= 0:
        return 0.0
    ratio = float(a_start / a_end)
    if ratio < float(cfg.min_area_ratio) or ratio > float(cfg.max_area_ratio):
        return 0.0
    return float(min(ratio, 1.0 / ratio))


def _distance_score(dist_px: float, cfg: TrackRepairConfig) -> float:
    sigma = max(EPS, float(cfg.max_link_distance_px) / 2.0)
    if dist_px > float(cfg.max_link_distance_px):
        return 0.0
    return float(math.exp(-0.5 * (dist_px / sigma) ** 2))


def _gap_score(gap_frames: int, cfg: TrackRepairConfig) -> float:
    if gap_frames <= 0 or gap_frames > int(cfg.max_repair_gap):
        return 0.0
    return float(math.exp(-gap_frames / max(EPS, float(cfg.max_repair_gap))))


def _appearance_similarity(
    end_row: pd.Series,
    start_row: pd.Series,
    image_stack: np.ndarray | None,
    cfg: TrackRepairConfig,
) -> float:
    if image_stack is None:
        return 1.0
    pad = int(cfg.appearance_pad_px)

    def crop(row: pd.Series) -> np.ndarray | None:
        y0, y1 = int(row["y0"]), int(row["y1"])
        x0, x1 = int(row["x0"]), int(row["x1"])
        y0 = max(0, y0 - pad)
        x0 = max(0, x0 - pad)
        y1 = min(image_stack.shape[-2], y1 + pad)
        x1 = min(image_stack.shape[-1], x1 + pad)
        frame_idx = int(row["frame"]) - 1
        if frame_idx < 0 or frame_idx >= image_stack.shape[0]:
            return None
        patch = np.asarray(image_stack[frame_idx, y0:y1, x0:x1], dtype=float)
        if patch.size == 0:
            return None
        p1, p99 = np.percentile(patch, [1, 99])
        den = max(EPS, float(p99 - p1))
        return np.clip((patch - p1) / den, 0.0, 1.0)

    a = crop(end_row)
    b = crop(start_row)
    if a is None or b is None:
        return 0.5
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    if h < 3 or w < 3:
        return 0.5
    a = a[:h, :w].ravel()
    b = b[:h, :w].ravel()
    a = a - float(a.mean())
    b = b - float(b.mean())
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    if den <= EPS:
        return 0.5
    corr = float(np.dot(a, b) / den)
    return float(np.clip((corr + 1.0) / 2.0, 0.0, 1.0))


def _combine_scores(
    *,
    distance_score: float,
    area_score: float,
    appearance_score: float,
    gap_score: float,
    ambiguity_penalty: float,
    cfg: TrackRepairConfig,
) -> float:
    if min(distance_score, area_score, gap_score) <= 0.0:
        return 0.0
    weighted = (
        cfg.weight_distance * distance_score
        + cfg.weight_area * area_score
        + cfg.weight_appearance * appearance_score
        + cfg.weight_gap * gap_score
        + cfg.weight_ambiguity * (1.0 - ambiguity_penalty)
    )
    total_w = (
        cfg.weight_distance
        + cfg.weight_area
        + cfg.weight_appearance
        + cfg.weight_gap
        + cfg.weight_ambiguity
    )
    return float(np.clip(weighted / max(EPS, total_w), 0.0, 1.0))


def load_bf_stack(image_movie_tif: str | Path | None, channel_index: int = 0) -> np.ndarray | None:
    if image_movie_tif is None or tifffile is None:
        return None
    path = Path(image_movie_tif)
    if not path.exists():
        return None
    stack = tifffile.imread(str(path))
    if stack.ndim == 2:
        return stack[np.newaxis, ...]
    if stack.ndim == 3:
        return stack
    if stack.ndim == 4:
        return stack[:, channel_index]
    return None


def build_track_summaries(regions: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    _require_columns(regions, ["cell_id", "frame", "x0", "x1", "y0", "y1"])
    work = regions.copy()
    if "area" not in work.columns:
        work["area"] = (work["y1"] - work["y0"]) * (work["x1"] - work["x0"])
    if "x" not in work.columns or "y" not in work.columns:
        work["x"] = (work["x0"] + work["x1"]) / 2.0
        work["y"] = (work["y0"] + work["y1"]) / 2.0

    summary = (
        work.groupby("cell_id", sort=False)
        .agg(
            first_frame=("frame", "min"),
            last_frame=("frame", "max"),
            n_detections=("frame", "count"),
            mean_area=("area", "mean"),
        )
        .reset_index()
    )
    movie_last_frame = int(work["frame"].max())
    return summary, movie_last_frame


def propose_track_repairs(
    regions: pd.DataFrame,
    *,
    cfg: TrackRepairConfig | None = None,
    image_movie_tif: str | Path | None = None,
    channel_index: int = 0,
) -> pd.DataFrame:
    """Return one row per proposed continuation link with confidence scores."""
    cfg = cfg or TrackRepairConfig()
    work = regions.copy()
    _require_columns(work, ["cell_id", "frame", "x0", "x1", "y0", "y1"])
    if "area" not in work.columns:
        work["area"] = (work["y1"] - work["y0"]) * (work["x1"] - work["x0"])

    summary, movie_last_frame = build_track_summaries(work)
    first_rows = work.sort_values("frame").groupby("cell_id", sort=False).first()
    last_rows = work.sort_values("frame").groupby("cell_id", sort=False).last()
    grouped = {int(cid): g.sort_values("frame") for cid, g in work.groupby("cell_id", sort=False)}

    image_stack = load_bf_stack(image_movie_tif, channel_index=channel_index)
    proposals: list[RepairProposal] = []

    for _, tr in summary.iterrows():
        track_id = int(tr["cell_id"])
        end_frame = int(tr["last_frame"])
        if end_frame >= movie_last_frame:
            continue
        end_row = last_rows.loc[track_id]
        pred_x, pred_y = _predict_position(grouped[track_id], cfg)
        end_area = float(end_row.get("area", tr["mean_area"]))

        frame_start = end_frame + 1
        frame_end = min(movie_last_frame, end_frame + int(cfg.max_repair_gap))
        candidates: list[tuple[int, pd.Series, int]] = []
        for cont_id, cont_first in first_rows.iterrows():
            cont_id = int(cont_id)
            if cont_id == track_id:
                continue
            start_frame = int(cont_first["frame"])
            if start_frame < frame_start or start_frame > frame_end:
                continue
            candidates.append((cont_id, cont_first, start_frame - end_frame))

        if not candidates:
            continue

        scored: list[tuple[float, RepairProposal]] = []
        for cont_id, start_row, gap_frames in candidates:
            sx, sy = _centroid(start_row)
            dist = float(math.hypot(sx - pred_x, sy - pred_y))
            area_r = _area_ratio(end_area, float(start_row.get("area", end_area)), cfg)
            dist_s = _distance_score(dist, cfg)
            area_s = area_r if area_r > 0 else 0.0
            app_s = _appearance_similarity(end_row, start_row, image_stack, cfg)
            gap_s = _gap_score(gap_frames, cfg)
            if dist_s <= 0 or area_s <= 0 or gap_s <= 0:
                continue
            proposal = RepairProposal(
                original_track_id=track_id,
                continuation_track_id=cont_id,
                gap_frames=int(gap_frames),
                link_distance_px=dist,
                area_ratio=float(start_row.get("area", end_area) / max(EPS, end_area)),
                appearance_similarity=app_s,
                distance_score=dist_s,
                area_score=area_s,
                appearance_score=app_s,
                gap_score=gap_s,
                ambiguity_penalty=0.0,
                repair_confidence=0.0,
                repair_reason="candidate",
                end_frame=end_frame,
                start_frame=int(start_row["frame"]),
            )
            scored.append((0.0, proposal))

        if not scored:
            continue

        # Ambiguity among candidates for this track end.
        raw_scores = []
        for _, proposal in scored:
            conf = _combine_scores(
                distance_score=proposal.distance_score,
                area_score=proposal.area_score,
                appearance_score=proposal.appearance_score,
                gap_score=proposal.gap_score,
                ambiguity_penalty=0.0,
                cfg=cfg,
            )
            raw_scores.append(conf)
        order = np.argsort(raw_scores)[::-1]
        best_idx = int(order[0])
        best_conf = float(raw_scores[best_idx])
        second_conf = float(raw_scores[int(order[1])]) if len(order) > 1 else 0.0
        ambiguity_penalty = 0.0
        if best_conf > EPS and second_conf > 0:
            rel_margin = (best_conf - second_conf) / best_conf
            if rel_margin < float(cfg.ambiguity_margin):
                ambiguity_penalty = float(1.0 - rel_margin / max(EPS, float(cfg.ambiguity_margin)))

        _, best = scored[best_idx]
        best.ambiguity_penalty = ambiguity_penalty
        best.repair_confidence = _combine_scores(
            distance_score=best.distance_score,
            area_score=best.area_score,
            appearance_score=best.appearance_score,
            gap_score=best.gap_score,
            ambiguity_penalty=ambiguity_penalty,
            cfg=cfg,
        )
        if best.repair_confidence <= 0:
            continue
        if ambiguity_penalty > 0:
            best.repair_reason = "ambiguous_runner_up"
        elif best.gap_frames >= 2:
            best.repair_reason = "multi_frame_gap"
        else:
            best.repair_reason = "accepted"
        proposals.append(best)

    if not proposals:
        return pd.DataFrame(
            columns=[
                "original_track_id",
                "continuation_track_id",
                "repaired_track_id",
                "gap_frames",
                "link_distance_px",
                "area_ratio",
                "appearance_similarity",
                "distance_score",
                "area_score",
                "appearance_score",
                "gap_score",
                "ambiguity_penalty",
                "repair_confidence",
                "repair_reason",
                "repair_status",
                "end_frame",
                "start_frame",
                "n_gap_frames",
            ]
        )

    out = pd.DataFrame([asdict(p) for p in proposals])
    out["n_gap_frames"] = out["gap_frames"]
    out["repair_status"] = "proposed"
    return out.sort_values("repair_confidence", ascending=False).reset_index(drop=True)


def apply_track_repairs(
    regions: pd.DataFrame,
    proposals: pd.DataFrame,
    *,
    min_confidence: float,
    condition_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply accepted proposals and annotate regions with repair metadata."""
    work = regions.copy()
    work["original_cell_id"] = work["cell_id"].astype(int)
    work["repaired_cell_id"] = work["cell_id"].astype(int)
    work["repair_status"] = "unrepaired"
    work["repair_confidence"] = np.nan
    work["repair_reason"] = ""
    work["repair_gap_frames"] = 0
    work["repair_link_distance_px"] = np.nan
    work["repair_area_ratio"] = np.nan
    work["repair_appearance_similarity"] = np.nan

    if proposals.empty:
        return work, proposals.copy()

    accepted = proposals.loc[proposals["repair_confidence"] >= float(min_confidence)].copy()
    accepted = accepted.sort_values("repair_confidence", ascending=False)
    uf = _UnionFind()
    for cid in work["cell_id"].astype(int).unique():
        uf.add(int(cid))

    applied_rows: list[dict[str, Any]] = []
    used_continuations: set[int] = set()
    for _, row in accepted.iterrows():
        a = int(row["original_track_id"])
        b = int(row["continuation_track_id"])
        if uf.find(a) == uf.find(b):
            continue
        if b in used_continuations:
            continue
        root = uf.union(a, b)
        used_continuations.add(b)
        applied = dict(row)
        applied["repaired_track_id"] = int(root)
        applied["repair_status"] = condition_name
        applied_rows.append(applied)

    if not applied_rows:
        return work, pd.DataFrame(applied_rows)

    applied_df = pd.DataFrame(applied_rows)
    id_map = {int(cid): int(uf.find(int(cid))) for cid in work["original_cell_id"].unique()}

    link_meta = applied_df.set_index("continuation_track_id")
    for idx, row in work.iterrows():
        orig = int(row["original_cell_id"])
        repaired = int(id_map.get(orig, orig))
        work.at[idx, "repaired_cell_id"] = repaired
        work.at[idx, "cell_id"] = repaired
        if orig in link_meta.index:
            meta = link_meta.loc[orig]
            if isinstance(meta, pd.DataFrame):
                meta = meta.iloc[0]
            work.at[idx, "repair_status"] = str(meta["repair_status"])
            work.at[idx, "repair_confidence"] = float(meta["repair_confidence"])
            work.at[idx, "repair_reason"] = str(meta["repair_reason"])
            work.at[idx, "repair_gap_frames"] = int(meta["n_gap_frames"])
            work.at[idx, "repair_link_distance_px"] = float(meta["link_distance_px"])
            work.at[idx, "repair_area_ratio"] = float(meta["area_ratio"])
            work.at[idx, "repair_appearance_similarity"] = float(meta["appearance_similarity"])
        elif repaired != orig:
            work.at[idx, "repair_status"] = condition_name
            work.at[idx, "repair_confidence"] = float(
                applied_df.loc[applied_df["repaired_track_id"] == repaired, "repair_confidence"].max()
            )

    applied_df["repaired_track_id"] = applied_df["repaired_track_id"].astype(int)
    return work, applied_df.reset_index(drop=True)


def compute_track_metrics(regions: pd.DataFrame, *, id_col: str = "cell_id") -> dict[str, float]:
    """Compute track-span and track-% diagnostics for one regions table."""
    work = regions.copy()
    movie_last = int(work["frame"].max())
    per = (
        work.groupby(id_col)
        .agg(first_frame=("frame", "min"), last_frame=("frame", "max"))
        .reset_index()
    )
    per["track_span_frames"] = per["last_frame"] - per["first_frame"] + 1
    per["max_possible_span"] = movie_last - per["first_frame"] + 1
    per["track_pct_of_max"] = 100.0 * per["track_span_frames"] / per["max_possible_span"].clip(lower=1)
    return {
        "n_tracks": float(len(per)),
        "mean_track_span_frames": float(per["track_span_frames"].mean()),
        "median_track_span_frames": float(per["track_span_frames"].median()),
        "mean_track_pct_of_max": float(per["track_pct_of_max"].mean()),
        "median_track_pct_of_max": float(per["track_pct_of_max"].median()),
        "fraction_near_complete": float((per["track_pct_of_max"] >= 95.0).mean()),
    }


def repair_regions_table(
    regions: pd.DataFrame,
    *,
    cfg: TrackRepairConfig | None = None,
    image_movie_tif: str | Path | None = None,
    channel_index: int = 0,
    min_confidence: float,
    condition_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Propose, filter, and apply repairs; return regions, applied links, all proposals."""
    cfg = cfg or TrackRepairConfig()
    proposals = propose_track_repairs(
        regions,
        cfg=cfg,
        image_movie_tif=image_movie_tif,
        channel_index=channel_index,
    )
    repaired, applied = apply_track_repairs(
        regions,
        proposals,
        min_confidence=min_confidence,
        condition_name=condition_name,
    )
    if not proposals.empty:
        id_map = (
            repaired.groupby("original_cell_id")["cell_id"].first().astype(int).to_dict()
            if "original_cell_id" in repaired.columns
            else {}
        )
        proposals["repaired_track_id"] = proposals["original_track_id"].map(
            lambda x: int(id_map.get(int(x), int(x)))
        )
    return repaired, applied, proposals


def suspicious_repair_count(links: pd.DataFrame, cfg: TrackRepairConfig | None = None) -> int:
    cfg = cfg or TrackRepairConfig()
    if links.empty:
        return 0
    mask = links["link_distance_px"] > float(cfg.suspicious_jump_distance_px)
    if "area_ratio" in links.columns:
        mask |= (links["area_ratio"] < float(cfg.min_area_ratio)) | (
            links["area_ratio"] > float(cfg.max_area_ratio)
        )
    return int(mask.sum())
