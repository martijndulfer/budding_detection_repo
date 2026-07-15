"""Align legacy Fiji annotation CSVs to 1-based pipeline frame convention."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

PROPAGATED_NAME = "bud_mother_rois_propagated_long.csv"
EARLY_BUDS_NAME = "early_manual_buds.csv"
MOTHER_CENTROID_NAME = "mother_centroid_annotations.csv"


def _anchor_col(df: pd.DataFrame) -> str:
    if "anchor_index" in df.columns:
        return "anchor_index"
    if "anchor_id" in df.columns:
        return "anchor_id"
    raise ValueError("No anchor_index/anchor_id column found")


def is_legacy_frame_convention(propagated: pd.DataFrame) -> bool:
    """True when rows consistently use annotated_slice = annotated_frame + 1."""
    if "annotated_slice" not in propagated.columns or "annotated_frame" not in propagated.columns:
        return False
    delta = pd.to_numeric(propagated["annotated_slice"], errors="coerce") - pd.to_numeric(
        propagated["annotated_frame"], errors="coerce"
    )
    delta = delta.dropna()
    if delta.empty:
        return False
    return bool((delta == 1).all())


def birth_frames_from_propagated(propagated: pd.DataFrame) -> dict[int, int]:
    """Map anchor id -> 1-based pipeline birth frame (first bud_roi slice)."""
    aid_col = _anchor_col(propagated)
    status = propagated["bud_status"].astype(str).str.strip().str.lower()
    roi_rows = propagated.loc[status == "bud_roi"].copy()
    if roi_rows.empty:
        raise ValueError("No bud_roi rows found in propagated CSV")
    roi_rows["annotated_slice"] = pd.to_numeric(roi_rows["annotated_slice"], errors="coerce")
    birth = (
        roi_rows.groupby(aid_col)["annotated_slice"]
        .min()
        .dropna()
        .astype(int)
        .to_dict()
    )
    return {int(k): int(v) for k, v in birth.items()}


def _backup(path: Path, *, dry_run: bool) -> None:
    bak = path.with_suffix(path.suffix + ".pre_frame_align.bak")
    if dry_run:
        print(f"  would backup {path} -> {bak}")
        return
    if not bak.exists():
        shutil.copy2(path, bak)
        print(f"  backup: {bak}")


def align_propagated_long(
    path: Path,
    birth_by_anchor: dict[int, int],
    *,
    dry_run: bool,
) -> pd.DataFrame:
    df = pd.read_csv(path)
    aid_col = _anchor_col(df)

    out = df.copy()
    out["annotated_frame"] = pd.to_numeric(out["annotated_slice"], errors="coerce")

    if "anchor_t" in out.columns:
        out["anchor_t"] = out[aid_col].map(birth_by_anchor)
    if "t" in out.columns:
        out["t"] = out[aid_col].map(birth_by_anchor)
    if "mother_frame" in out.columns:
        out["mother_frame"] = out[aid_col].map(birth_by_anchor)

    if not dry_run:
        _backup(path, dry_run=False)
        out.to_csv(path, index=False)
    return out


def align_early_manual_buds(
    path: Path,
    birth_by_anchor: dict[int, int],
    *,
    dry_run: bool,
) -> pd.DataFrame:
    df = pd.read_csv(path)
    out = df.copy()
    if "t" not in out.columns:
        return out

    out_t = []
    for i, row in out.iterrows():
        anchor_id = int(i) + 1
        out_t.append(birth_by_anchor.get(anchor_id, row["t"]))
    out["t"] = out_t

    if not dry_run:
        _backup(path, dry_run=False)
        out.to_csv(path, index=False)
    return out


def align_mother_centroid_annotations(
    path: Path,
    birth_by_anchor: dict[int, int],
    *,
    dry_run: bool,
) -> pd.DataFrame:
    df = pd.read_csv(path)
    out = df.copy()
    aid_col = "anchor_index" if "anchor_index" in out.columns else ("anchor_id" if "anchor_id" in out.columns else None)

    if aid_col is not None:
        for col in ("t", "mother_frame"):
            if col in out.columns:
                out[col] = out[aid_col].map(birth_by_anchor)
    else:
        for i, anchor_id in enumerate(sorted(birth_by_anchor), start=1):
            idx = i - 1
            if idx >= len(out):
                break
            if "t" in out.columns:
                out.at[idx, "t"] = birth_by_anchor[anchor_id]
            if "mother_frame" in out.columns:
                out.at[idx, "mother_frame"] = birth_by_anchor[anchor_id]

    if not dry_run:
        _backup(path, dry_run=False)
        out.to_csv(path, index=False)
    return out


def align_movie_validation_dir(validation_dir: Path, *, dry_run: bool = False) -> dict[str, object]:
    """Align all legacy annotation CSVs under one ``eval_*/validation`` folder."""
    propagated_path = validation_dir / PROPAGATED_NAME
    if not propagated_path.exists():
        raise FileNotFoundError(f"Missing {propagated_path}")

    propagated = pd.read_csv(propagated_path)
    if not is_legacy_frame_convention(propagated):
        return {
            "validation_dir": str(validation_dir),
            "status": "skipped",
            "reason": "not legacy convention (annotated_slice - annotated_frame != 1)",
        }

    birth_by_anchor = birth_frames_from_propagated(propagated)
    movie = validation_dir.parent.name.replace("eval_", "")
    print(f"align {movie}: {len(birth_by_anchor)} anchors")

    align_propagated_long(propagated_path, birth_by_anchor, dry_run=dry_run)

    early_path = validation_dir / EARLY_BUDS_NAME
    if early_path.exists():
        align_early_manual_buds(early_path, birth_by_anchor, dry_run=dry_run)
    else:
        print(f"  skip missing {early_path.name}")

    mother_path = validation_dir / MOTHER_CENTROID_NAME
    if mother_path.exists():
        align_mother_centroid_annotations(mother_path, birth_by_anchor, dry_run=dry_run)
    else:
        print(f"  skip missing {mother_path.name}")

    aligned = pd.read_csv(propagated_path) if not dry_run else align_propagated_long(
        propagated_path, birth_by_anchor, dry_run=True
    )
    delta = aligned["annotated_slice"] - aligned["annotated_frame"]
    return {
        "validation_dir": str(validation_dir),
        "status": "aligned" if not dry_run else "dry_run",
        "n_anchors": len(birth_by_anchor),
        "frame_delta_unique": sorted({float(x) for x in delta.dropna().unique()}),
        "birth_frames_sample": dict(list(birth_by_anchor.items())[:3]),
    }
