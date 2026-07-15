#!/usr/bin/env python3
"""Compare Fiji ROI anchor distances vs TAP budding site and projected cell tracks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from pipeline.experiments.candidate_generation_sweep.candidates import tap_bud_site_yx
from pipeline.experiments.candidate_generation_sweep.evaluate import build_raw_movies_from_experiment_dir
from pipeline.lineages.mother_assignment.features.interpretable_v2 import (
    build_instances_by_frame_and_id,
    clean_manual_annotations,
    event_bud_instances,
    full_mask_for_instance,
    load_movie_data,
    mask_centroid,
)
from pipeline.compare_annotations_to_tracks import bud_matches_by_anchor
from pipeline.validation_paths import resolve_lineage_candidates_csv
from pipeline.lineages.mother_assignment.features.label_candidates_from_centroid_anchors import (
    _canonicalize_regions,
    _centroid_from_row,
    _load_anchor_sources,
)
from pipeline.mother_centroid_validation import derive_cell_id_at_birth_frame
from pipeline.propagated_roi_anchors import (
    extract_bud_coords_at_frame,
    extract_mother_coords_at_frame,
    lookup_propagated_frame_row,
)


def _cell_centroid_at_frame(
    cell_regions: pd.DataFrame,
    cell_masks: dict,
    *,
    cell_id: int,
    target_frame: int,
) -> Optional[Tuple[float, float]]:
    rows = cell_regions.loc[cell_regions["cell_id"] == int(cell_id)].copy()
    if rows.empty:
        return None
    rows["frame_delta"] = (rows["frame"] - int(target_frame)).abs()
    row = rows.sort_values("frame_delta").iloc[0]
    return _centroid_from_row(
        cell_masks,
        detection_id=int(row["detection_id"]),
        y0=int(row["y0"]),
        x0=int(row["x0"]),
        y1=int(row["y1"]),
        x1=int(row["x1"]),
    )


def analyze_movie(
    movie: str,
    movie_cfg: dict,
    *,
    global_cfg: dict,
    anchor_path: Path,
    bud_match_radius_px: float = 15.0,
    temporal_tolerance: int = 3,
    birth_label_frames: int = 4,
) -> List[Dict[str, Any]]:
    data = load_movie_data(movie, movie_cfg, global_cfg)
    sources = _load_anchor_sources(anchor_path, movie=movie)
    anchors = sources.anchors
    propagated = sources.propagated
    static_by_anchor = sources.static_by_anchor

    cell_regions = _canonicalize_regions(
        pd.read_csv(movie_cfg["cell_regions_csv"]),
        object_col_names=("cell_id", "track_id", "lineage_id", "object_id"),
        default_movie=movie,
    )
    from pipeline.lineages.mother_assignment.features.interpretable_v2 import load_npz

    cell_masks = load_npz(Path(movie_cfg["cell_masks_npz"]))
    candidates_csv = movie_cfg.get("candidates_csv")
    if candidates_csv is None:
        raise ValueError(f"movie_cfg for {movie} must include candidates_csv for canonical bud matching")
    bud_match_by_anchor = bud_matches_by_anchor(
        movie=movie,
        anchors_csv=anchor_path,
        candidates_csv=candidates_csv,
        bud_regions_csv=movie_cfg["bud_regions_csv"],
        bud_masks_npz=movie_cfg["bud_masks_npz"],
        bud_match_radius_px=bud_match_radius_px,
        temporal_tolerance_frames=temporal_tolerance,
    )

    manual_by_event: Dict[int, int] = {}
    manual_csv = movie_cfg.get("manual_csv")
    if manual_csv and Path(manual_csv).exists():
        manual = clean_manual_annotations(data.manual, global_cfg)
        manual_by_event = dict(zip(manual["event_id"], manual["manual_mother_cell_id"]))

    rows: List[Dict[str, Any]] = []
    for anchor in anchors:
        static_row = (
            static_by_anchor.loc[int(anchor.anchor_id)]
            if not static_by_anchor.empty and int(anchor.anchor_id) in static_by_anchor.index
            else None
        )
        bud_assignment = bud_match_by_anchor.get(int(anchor.anchor_id))
        event_id = int(bud_assignment.event_id) if bud_assignment is not None else None
        bud_match_dist = float(bud_assignment.bud_match_distance_px) if bud_assignment is not None else float("nan")
        matched_frame = bud_assignment.matched_frame if bud_assignment is not None else None

        row: Dict[str, Any] = {
            "movie": movie,
            "anchor_id": int(anchor.anchor_id),
            "event_id": int(event_id) if event_id is not None else np.nan,
            "bud_match_distance_px": bud_match_dist,
            "matched_bud_frame": matched_frame,
        }

        if event_id is None:
            row["status"] = "unmatched_anchor"
            rows.append(row)
            continue

        bud_insts = event_bud_instances(data, int(event_id))
        t_birth = min(inst.frame for inst in bud_insts) if bud_insts else int(anchor.bud_frame)
        row["t_birth"] = int(t_birth)

        frame_row = (
            lookup_propagated_frame_row(propagated, anchor_id=int(anchor.anchor_id), target_frame=int(t_birth))
            if propagated is not None
            else None
        )
        fiji_bud = extract_bud_coords_at_frame(frame_row, static_row=static_row)
        mother_coords = extract_mother_coords_at_frame(frame_row, static_row=static_row)

        if fiji_bud is not None:
            bx, by, bf = fiji_bud
            row["fiji_bud_x"] = bx
            row["fiji_bud_y"] = by
            row["fiji_bud_frame"] = bf
        else:
            bx = by = None

        mx = mother_coords.get("mother_x")
        my = mother_coords.get("mother_y")
        row["fiji_mother_x"] = mx
        row["fiji_mother_y"] = my
        row["mother_lookup_frame"] = mother_coords.get("lookup_frame")

        if bx is not None and mx is not None and my is not None:
            row["fiji_bud_to_mother_px"] = float(np.hypot(mx - bx, my - by))

        tap_site = tap_bud_site_yx(data, int(event_id), int(t_birth), birth_label_frames)
        if tap_site is not None:
            row["tap_bud_y"] = tap_site[0]
            row["tap_bud_x"] = tap_site[1]
            if bx is not None and by is not None:
                row["tap_to_fiji_bud_px"] = float(np.hypot(tap_site[1] - bx, tap_site[0] - by))
            if mx is not None and my is not None:
                row["tap_bud_to_fiji_mother_px"] = float(np.hypot(mx - tap_site[1], my - tap_site[0]))

        roi_x = mother_coords.get("mother_roi_x")
        roi_y = mother_coords.get("mother_roi_y")
        roi_w = mother_coords.get("mother_roi_w")
        roi_h = mother_coords.get("mother_roi_h")
        if None not in (roi_x, roi_y, roi_w, roi_h, mx, my):
            derived_id, meta = derive_cell_id_at_birth_frame(
                cell_regions,
                t_birth=int(t_birth),
                mother_roi_x=float(roi_x),
                mother_roi_y=float(roi_y),
                mother_roi_w=float(roi_w),
                mother_roi_h=float(roi_h),
                mother_x=float(mx),
                mother_y=float(my),
                mother_radius_px=mother_coords.get("mother_radius_px"),
            )
            row["derived_mother_cell_id"] = derived_id
            row["derivation_method"] = meta.get("derivation_method")
        else:
            derived_id = None

        if derived_id is not None:
            cent = _cell_centroid_at_frame(cell_regions, cell_masks, cell_id=int(derived_id), target_frame=int(t_birth))
            if cent is not None:
                cy, cx = cent
                row["derived_mother_centroid_y"] = cy
                row["derived_mother_centroid_x"] = cx
                if mx is not None and my is not None:
                    row["derived_cell_to_fiji_mother_px"] = float(np.hypot(cx - mx, cy - my))
                if bx is not None and by is not None:
                    row["derived_cell_to_fiji_bud_px"] = float(np.hypot(cx - bx, cy - by))
                if tap_site is not None:
                    row["derived_cell_to_tap_bud_px"] = float(np.hypot(cx - tap_site[1], cy - tap_site[0]))

        replay_id = manual_by_event.get(int(event_id))
        if replay_id is not None:
            row["replay_manual_mother_cell_id"] = int(replay_id)
            replay_cent = _cell_centroid_at_frame(
                cell_regions, cell_masks, cell_id=int(replay_id), target_frame=int(t_birth)
            )
            if replay_cent is not None and tap_site is not None:
                ry, rx = replay_cent
                row["replay_cell_to_tap_bud_px"] = float(np.hypot(rx - tap_site[1], ry - tap_site[0]))
            if replay_cent is not None and derived_id is not None:
                row["replay_matches_derived_cell"] = int(int(replay_id) == int(derived_id))

        row["status"] = "ok"
        rows.append(row)

    return rows


def _summarize(series: pd.Series) -> Dict[str, float]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return {"n": 0}
    return {
        "n": int(len(s)),
        "median": float(s.median()),
        "mean": float(s.mean()),
        "p25": float(s.quantile(0.25)),
        "p75": float(s.quantile(0.75)),
        "max": float(s.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-dir",
        default="/scratch/p324228/runtime_data/yeast/experiments/delta_1_27206857",
    )
    parser.add_argument(
        "--image-root",
        default="/scratch/p324228/data/yeast",
    )
    parser.add_argument(
        "--out",
        default="/scratch/p324228/runtime_data/yeast/candidate_generation_sweep/anchor_distance_analysis",
    )
    parser.add_argument("--movies", nargs="+", default=[f"mov{i}" for i in range(1, 7)])
    args = parser.parse_args()

    exp = Path(args.experiment_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = build_raw_movies_from_experiment_dir(exp, args.movies, image_root=Path(args.image_root))
    global_cfg = {
        "image_channel_index": 0,
        "manual_event_col": "event_id",
        "manual_mother_col": "manual_mother_cell_id",
        "annotation_status_col": "annotation_status",
        "annotation_status_include": ["accepted_prediction", "candidate_override"],
        "manual_duplicate_keep": "last",
    }

    all_rows: List[Dict[str, Any]] = []
    for movie in args.movies:
        anchor_path = exp / f"eval_{movie}" / "validation" / "bud_mother_rois_propagated_long.csv"
        if not anchor_path.exists():
            continue
        eval_dir = exp / f"eval_{movie}"
        movie_cfg = dict(raw[movie])
        movie_cfg["manual_csv"] = str(eval_dir / "validation" / "manual_budding_event_scores.csv")
        candidates_csv = resolve_lineage_candidates_csv(eval_dir)
        if candidates_csv is None:
            continue
        movie_cfg["candidates_csv"] = str(candidates_csv)
        all_rows.extend(analyze_movie(movie, movie_cfg, global_cfg=global_cfg, anchor_path=anchor_path))

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "anchor_distance_rows.csv", index=False)

    ok = df[df["status"] == "ok"].copy()
    summary = {
        "n_anchors": int(len(df)),
        "n_matched_events": int(len(ok)),
        "n_unmatched": int((df["status"] == "unmatched_anchor").sum()),
        "fiji_bud_to_mother_px": _summarize(ok["fiji_bud_to_mother_px"]),
        "tap_bud_to_fiji_mother_px": _summarize(ok["tap_bud_to_fiji_mother_px"]),
        "tap_to_fiji_bud_px": _summarize(ok["tap_to_fiji_bud_px"]),
        "derived_cell_to_fiji_bud_px": _summarize(ok["derived_cell_to_fiji_bud_px"]),
        "derived_cell_to_tap_bud_px": _summarize(ok["derived_cell_to_tap_bud_px"]),
        "replay_cell_to_tap_bud_px": _summarize(ok["replay_cell_to_tap_bud_px"]),
        "derived_mother_rate": float(ok["derived_mother_cell_id"].notna().mean()) if len(ok) else float("nan"),
        "replay_matches_derived_rate": float(ok["replay_matches_derived_cell"].mean())
        if "replay_matches_derived_cell" in ok.columns and ok["replay_matches_derived_cell"].notna().any()
        else float("nan"),
    }
    for thr in [20, 40, 80, 120]:
        col = "derived_cell_to_fiji_bud_px"
        if col in ok.columns:
            summary[f"frac_{col}_le_{thr}"] = float((ok[col] <= thr).mean())

    (out_dir / "anchor_distance_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"\nWrote {out_dir / 'anchor_distance_rows.csv'}")


if __name__ == "__main__":
    main()
