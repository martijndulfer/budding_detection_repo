#!/usr/bin/env bash
#SBATCH --time=08:00:00
#SBATCH --mem=32gb
#SBATCH --cpus-per-task=4
#SBATCH --job-name=event_feat_movies
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# Build thesis event-feature MP4 clips for mov1 (anchor-only labels)
# ==============================================================================
#
# Renders short annotated budding-event movies via:
#   mother_assignment.visualization.event_feature_movies
#
# Usage:
#   sbatch scripts/slurm_build_event_feature_movies_mov1.sh
#   sbatch scripts/slurm_build_event_feature_movies_mov1.sh \
#     configs/pipeline_config_delta_1_mov1.yaml \
#     event_feature_movies_mov1_delta1
#
# Manual single-event override (skips auto-selection):
#   EVENT_ID=38 \
#   CANDIDATE_CELL_ID=97 \
#   COMPARE_CANDIDATE_CELL_ID=67 \
#   FAMILIES=motion,deformation \
#   sbatch scripts/slurm_build_event_feature_movies_mov1.sh
#
# Reuse an existing labelled candidate table:
#   REUSE_CANDIDATES_CSV=/path/to/interpretable_candidates_anchor_labelled.csv \
#   REUSE_RESOLVED_CFG=/path/to/resolved_config.json \
#   sbatch scripts/slurm_build_event_feature_movies_mov1.sh
#
# Notes:
# - Diagnostic only; does not modify model training/inference artifacts.
# - Default auto-selection produces defence-oriented comparison clips:
#     good_motion_compare, good_deformation_compare,
#     failure_motion, failure_deformation
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "EVENT FEATURE MOVIES (MOV1, ANCHOR-ONLY LABELS)"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Started: $(date)"
echo ""

module load Python/3.13.1-GCCcore-14.2.0
module load GCCcore/10.2.0
module load CUDA/12.6.0

source "/scratch/${USER}/venv/budding_detection/bin/activate"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

PIPELINE_CFG="${1:-$WORK_DIR/configs/pipeline_config_delta_1_mov1.yaml}"
RUN_NAME="${2:-event_feature_movies_mov1_${SLURM_JOB_ID:-local_$$}}"
OUT_ROOT="/scratch/${USER}/runtime_data/yeast/experiments"
RUN_DIR="/scratch/${USER}/runtime_data/yeast/tmp/event_feature_movies_mov1_${SLURM_JOB_ID:-local_$$}"

FPS="${FPS:-4}"
FRAME_PAD_BEFORE="${FRAME_PAD_BEFORE:-4}"
FRAME_PAD_AFTER="${FRAME_PAD_AFTER:-8}"
IMAGE_MODE="${IMAGE_MODE:-auto}"
FAMILIES="${FAMILIES:-motion,deformation,contact,neck}"
AUTO_SELECT="${AUTO_SELECT:-1}"

mkdir -p "$RUN_DIR" "/scratch/${USER}/runtime_data/yeast/slurm_logs"

if [[ ! -f "$PIPELINE_CFG" ]]; then
  echo "ERROR: pipeline config not found: $PIPELINE_CFG"
  exit 1
fi

echo "Using:"
echo "  PIPELINE_CFG       = $PIPELINE_CFG"
echo "  RUN_NAME           = $RUN_NAME"
echo "  OUT_ROOT           = $OUT_ROOT"
echo "  RUN_DIR            = $RUN_DIR"
echo "  FPS                = $FPS"
echo "  FRAME_PAD_BEFORE   = $FRAME_PAD_BEFORE"
echo "  FRAME_PAD_AFTER    = $FRAME_PAD_AFTER"
echo "  IMAGE_MODE         = $IMAGE_MODE"
echo "  FAMILIES           = $FAMILIES"
echo "  AUTO_SELECT        = $AUTO_SELECT"
if [[ -n "${EVENT_ID:-}" ]]; then
  echo "  EVENT_ID           = $EVENT_ID"
  echo "  CANDIDATE_CELL_ID  = ${CANDIDATE_CELL_ID:-}"
  echo "  COMPARE_CANDIDATE_CELL_ID = ${COMPARE_CANDIDATE_CELL_ID:-}"
fi
if [[ -n "${REUSE_CANDIDATES_CSV:-}" ]]; then
  echo "  REUSE_CANDIDATES_CSV = $REUSE_CANDIDATES_CSV"
fi
if [[ -n "${REUSE_RESOLVED_CFG:-}" ]]; then
  echo "  REUSE_RESOLVED_CFG = $REUSE_RESOLVED_CFG"
fi
echo ""

TOTAL_STAGE_COUNT=4
COMPLETED_STAGE_COUNT=0
stage_start() {
  local stage_name="$1"
  local pct=$(( COMPLETED_STAGE_COUNT * 100 / TOTAL_STAGE_COUNT ))
  local remaining=$(( TOTAL_STAGE_COUNT - COMPLETED_STAGE_COUNT ))
  echo "[Progress][Overall] ${pct}% complete (${COMPLETED_STAGE_COUNT}/${TOTAL_STAGE_COUNT} stages done, ${remaining} remaining)"
  echo "[Progress][Stage] START ${stage_name}"
}
stage_finish() {
  local stage_name="$1"
  COMPLETED_STAGE_COUNT=$((COMPLETED_STAGE_COUNT + 1))
  local pct=$(( COMPLETED_STAGE_COUNT * 100 / TOTAL_STAGE_COUNT ))
  local remaining=$(( TOTAL_STAGE_COUNT - COMPLETED_STAGE_COUNT ))
  echo "[Progress][Stage] DONE ${stage_name}"
  echo "[Progress][Overall] ${pct}% complete (${COMPLETED_STAGE_COUNT}/${TOTAL_STAGE_COUNT} stages done, ${remaining} remaining)"
}

RESOLVED_CFG="${REUSE_RESOLVED_CFG:-$RUN_DIR/event_feature_movies_mov1_config.json}"
UNLABELLED_CSV="$RUN_DIR/mov1_interpretable_candidates_unlabelled.csv"
LABELLED_CSV="${REUSE_CANDIDATES_CSV:-$RUN_DIR/mov1_interpretable_candidates_anchor_labelled.csv}"
LABEL_DIAG_DIR="$RUN_DIR/centroid_anchor_labelling"
VIS_OUT="$OUT_ROOT/$RUN_NAME"
MANIFEST_CSV="$VIS_OUT/render_manifest.csv"

if [[ -n "${REUSE_RESOLVED_CFG:-}" && ! -f "$RESOLVED_CFG" ]]; then
  echo "ERROR: REUSE_RESOLVED_CFG not found: $RESOLVED_CFG"
  exit 1
fi
if [[ -n "${REUSE_CANDIDATES_CSV:-}" && ! -f "$LABELLED_CSV" ]]; then
  echo "ERROR: REUSE_CANDIDATES_CSV not found: $LABELLED_CSV"
  exit 1
fi

if [[ -z "${REUSE_RESOLVED_CFG:-}" ]]; then
  stage_start "PHASE 0 - Resolve mov1 inputs + anchor CSV"
  python - <<PY
import json
import os
from pathlib import Path

from pipeline.config import load_pipeline_config

pipeline_cfg = Path(r"$PIPELINE_CFG")
cfg = load_pipeline_config(pipeline_cfg)

if r"${EXPERIMENT_DIR:-}":
    exp_dir = Path(r"${EXPERIMENT_DIR:-}").expanduser()
else:
    if not cfg.tarrow.experiment_dir:
        raise ValueError(
            "No tarrow.experiment_dir in config and no EXPERIMENT_DIR override provided."
        )
    exp_dir = Path(cfg.tarrow.experiment_dir).expanduser()

input_name = Path(cfg.input_data).stem.replace(".", "_")
if input_name != "mov1":
    raise ValueError(
        f"This launcher is mov1-only, but resolved movie stem is {input_name!r} from {cfg.input_data!r}"
    )
eval_dir = exp_dir / f"eval_{input_name}"

bud_regions_csv = eval_dir / "annotations" / "regions.csv"
bud_masks_npz = eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"
cell_regions_csv = eval_dir / "segmentation" / "regions.csv"
cell_masks_npz = eval_dir / "segmentation" / "cell_detection_masks.npz"
image_movie_tif = Path(os.path.expanduser(os.path.expandvars(str(cfg.input_data_segmentation or cfg.input_data))))

anchor_csv = eval_dir / "validation" / "bud_mother_rois_propagated_long.csv"
if not anchor_csv.exists():
    raise FileNotFoundError(
        f"Missing required ROI anchor CSV: {anchor_csv}"
    )

required = [bud_regions_csv, bud_masks_npz, cell_regions_csv, cell_masks_npz, anchor_csv]
missing = [str(p) for p in required if not p.exists()]
if missing:
    raise FileNotFoundError("Missing required mov1 artifacts:\n" + "\n".join(missing))

resolved = {
    "seed": int(cfg.seed),
    "manual_event_col": "event_id",
    "manual_mother_col": "manual_mother_cell_id",
    "annotation_status_col": "annotation_status",
    "annotation_status_include": ["accepted_prediction", "candidate_override"],
    "manual_duplicate_keep": "last",
    "image_channel_index": 0,
    "raw_movies": {
        "mov1": {
            "eval_dir": str(eval_dir),
            "bud_regions_csv": str(bud_regions_csv),
            "bud_masks_npz": str(bud_masks_npz),
            "cell_regions_csv": str(cell_regions_csv),
            "cell_masks_npz": str(cell_masks_npz),
            "image_movie_tif": str(image_movie_tif),
            "manual_csv": str(anchor_csv),
            "max_candidates": int(cfg.lineage.max_final_candidates),
            "min_age_frames": int(cfg.lineage.min_mother_cell_age_frames),
            "mother_birth_frames": int(cfg.lineage.mother_birth_frames),
            "mother_candidate_band_dilation_iters": int(cfg.lineage.mother_candidate_band_dilation_iters),
            "mother_candidate_band_scale_from_bud_equivalent_radius": bool(
                cfg.lineage.mother_candidate_band_scale_from_bud_equivalent_radius
            ),
            "mother_candidate_band_dilation_cap_iters": int(cfg.lineage.mother_candidate_band_dilation_cap_iters),
            "bud_motion_future_frames": int(cfg.lineage.bud_motion_future_frames),
        }
    },
    "candidate_generation": {
        "max_candidates": int(cfg.lineage.max_final_candidates),
        "min_age_frames": int(cfg.lineage.min_mother_cell_age_frames),
        "mother_birth_frames": int(cfg.lineage.mother_birth_frames),
        "mother_candidate_band_dilation_iters": int(cfg.lineage.mother_candidate_band_dilation_iters),
        "mother_candidate_band_scale_from_bud_equivalent_radius": bool(
            cfg.lineage.mother_candidate_band_scale_from_bud_equivalent_radius
        ),
        "mother_candidate_band_dilation_cap_iters": int(cfg.lineage.mother_candidate_band_dilation_cap_iters),
        "bud_motion_future_frames": int(cfg.lineage.bud_motion_future_frames),
    },
    "feature_build": {
        "drop_missing_manual_candidates": False,
        "verbose_candidate_recall": True,
    },
    "interpretable_features": {
        "force_include_manual_mother": False,
    },
    "centroid_anchor_labelling": {
        "enabled": True,
        "shared_anchors_csv": None,
        "bud_match_radius_px": 15.0,
        "mother_match_radius_px": 25.0,
        "temporal_tolerance_frames": 3,
        "segmentation_frame_offset": 0,
        "drop_unmatched_anchors": False,
        "require_mother_within_radius": True,
        "require_all_movies_anchored": True,
    },
}

out = Path(r"$RESOLVED_CFG")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(resolved, indent=2), encoding="utf-8")
print(f"Wrote resolved mov1 config: {out}")
print(f"Using anchor CSV: {anchor_csv}")
PY
  stage_finish "PHASE 0 - Resolve mov1 inputs + anchor CSV"
else
  echo "[Progress][Stage] SKIP PHASE 0 - using REUSE_RESOLVED_CFG=$RESOLVED_CFG"
fi

if [[ -z "${REUSE_CANDIDATES_CSV:-}" ]]; then
  stage_start "PHASE 1 - Build unlabelled mov1 candidates"
  python - <<PY
from pathlib import Path

from mother_assignment.features import interpretable_v2 as iv2

cfg = iv2.load_config(Path(r"$RESOLVED_CFG"))
cfg = dict(cfg)
raw_movies = dict(cfg.get("raw_movies", {}) or {})
movie_cfg = dict(raw_movies.get("mov1", {}) or {})
movie_cfg["manual_csv"] = ""
raw_movies["mov1"] = movie_cfg
cfg["raw_movies"] = raw_movies

df = iv2.build_feature_tables_from_config(cfg, movies=["mov1"])
if df.empty:
    raise RuntimeError("Unlabelled mov1 candidate table is empty.")
out_csv = Path(r"$UNLABELLED_CSV")
out_csv.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out_csv, index=False)
print(f"Wrote unlabelled candidates: {out_csv} rows={len(df)}")
PY
  stage_finish "PHASE 1 - Build unlabelled mov1 candidates"

  stage_start "PHASE 2 - Apply centroid-anchor labels (required)"
  python - <<PY
from pathlib import Path

import pandas as pd

from mother_assignment.features.apply_centroid_anchor_labels_batch import (
    apply_centroid_labels_across_movies,
    merged_centroid_label_params,
)
from mother_assignment.features import interpretable_v2 as iv2

cfg = iv2.load_config(Path(r"$RESOLVED_CFG"))
summary = apply_centroid_labels_across_movies(
    candidates_csv=Path(r"$UNLABELLED_CSV"),
    movies=cfg["raw_movies"],
    out_csv=Path(r"$LABELLED_CSV"),
    label_params=merged_centroid_label_params(cfg),
    shared_anchors_csv=None,
    diagnostics_dir=Path(r"$LABEL_DIAG_DIR"),
)
print("Anchor labelling summary:")
print(summary)

df = pd.read_csv(Path(r"$LABELLED_CSV"))
if df.empty:
    raise RuntimeError("Anchor-labelled mov1 candidate table is empty.")
if "event_has_manual" not in df.columns or "is_manual_mother" not in df.columns:
    raise RuntimeError("Anchor-labelled table missing required label columns.")
labelled_rows = int((pd.to_numeric(df["event_has_manual"], errors="coerce").fillna(0) > 0).sum())
manual_true_rows = int((pd.to_numeric(df["is_manual_mother"], errors="coerce").fillna(0) > 0).sum())
if labelled_rows == 0 or manual_true_rows == 0:
    raise RuntimeError(
        f"Anchor-labelled table has no usable labels (event_has_manual>0 rows={labelled_rows}, "
        f"is_manual_mother>0 rows={manual_true_rows})."
    )
print(f"Anchor-labelled candidates OK: rows={len(df)} event_has_manual_rows={labelled_rows} true_mother_rows={manual_true_rows}")
PY
  stage_finish "PHASE 2 - Apply centroid-anchor labels (required)"
else
  echo "[Progress][Stage] SKIP PHASE 1-2 - using REUSE_CANDIDATES_CSV=$LABELLED_CSV"
fi

stage_start "PHASE 3 - Render event feature MP4 clips"
mkdir -p "$VIS_OUT"
python - <<PY
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mother_assignment.visualization.event_feature_movies import render_event_feature_movie

resolved_cfg = Path(r"$RESOLVED_CFG")
labelled_csv = Path(r"$LABELLED_CSV")
vis_out = Path(r"$VIS_OUT")
manifest_csv = Path(r"$MANIFEST_CSV")

fps = int(os.environ.get("FPS", "4"))
frame_pad_before = int(os.environ.get("FRAME_PAD_BEFORE", "4"))
frame_pad_after = int(os.environ.get("FRAME_PAD_AFTER", "8"))
image_mode = os.environ.get("IMAGE_MODE", "auto")
families = [f.strip() for f in os.environ.get("FAMILIES", "motion,deformation,contact,neck").split(",") if f.strip()]
auto_select = os.environ.get("AUTO_SELECT", "1").strip() not in {"0", "false", "False", "no"}

manual_event = os.environ.get("EVENT_ID", "").strip()
manual_candidate = os.environ.get("CANDIDATE_CELL_ID", "").strip()
manual_compare = os.environ.get("COMPARE_CANDIDATE_CELL_ID", "").strip()

df = pd.read_csv(labelled_csv)
if "movie" in df.columns:
    df = df[df["movie"].astype(str) == "mov1"].copy()
if df.empty:
    raise RuntimeError(f"No mov1 rows in labelled candidates table: {labelled_csv}")

for col in ["event_id", "candidate_cell_id", "is_manual_mother"]:
    if col not in df.columns:
        raise RuntimeError(f"Labelled candidates missing required column: {col}")

df["is_manual_mother"] = pd.to_numeric(df["is_manual_mother"], errors="coerce").fillna(0).astype(int)
true_df = df[df["is_manual_mother"] == 1].copy()
if true_df.empty:
    raise RuntimeError("No true-mother rows found in labelled candidates table.")


def top_competitor(event_id: int, exclude_cell_id: int) -> int | None:
    non = df[(df["event_id"] == int(event_id)) & (df["candidate_cell_id"] != int(exclude_cell_id))].copy()
    if non.empty:
        return None
    if "relative_outward_motion_support" in non.columns:
        non = non.sort_values("relative_outward_motion_support", ascending=False)
    return int(non.iloc[0]["candidate_cell_id"])


def pick_true_by(feature: str, mode: str) -> pd.Series:
    if feature not in true_df.columns:
        raise RuntimeError(f"Feature {feature!r} missing from labelled candidates.")
    vals = pd.to_numeric(true_df[feature], errors="coerce")
    work = true_df.copy()
    work["_score"] = vals
    work = work[np.isfinite(work["_score"])]
    if work.empty:
        raise RuntimeError(f"No finite values for feature {feature!r}.")
    if mode == "max":
        return work.sort_values("_score", ascending=False).iloc[0]
    if mode == "min":
        return work.sort_values("_score", ascending=True).iloc[0]
    if mode == "median":
        med = float(work["_score"].median())
        return work.iloc[(work["_score"] - med).abs().argmin()]
    raise ValueError(f"Unknown mode: {mode!r}")


def render_job(
    *,
    clip_name: str,
    event_id: int,
    candidate_cell_id: int,
    family: str,
    compare_candidate_cell_id: int | None = None,
) -> dict[str, Any]:
    suffix = "_compare" if compare_candidate_cell_id is not None else ""
    out_path = vis_out / f"mov1_event_{clip_name}_{family}{suffix}.mp4"
    out = render_event_feature_movie(
        config_path=resolved_cfg,
        movie="mov1",
        event_id=int(event_id),
        candidate_cell_id=int(candidate_cell_id),
        compare_candidate_cell_id=compare_candidate_cell_id,
        family=family,
        out_path=out_path,
        frame_pad_before=frame_pad_before,
        frame_pad_after=frame_pad_after,
        fps=fps,
        image_mode=image_mode,
    )
    return {
        "clip_name": clip_name,
        "family": family,
        "event_id": int(event_id),
        "candidate_cell_id": int(candidate_cell_id),
        "compare_candidate_cell_id": compare_candidate_cell_id,
        "render_path": str(out),
    }


jobs: list[dict[str, Any]] = []

if manual_event and manual_candidate:
    event_id = int(manual_event)
    candidate_id = int(manual_candidate)
    compare_id = int(manual_compare) if manual_compare else None
    for family in families:
        jobs.append(
            {
                "clip_name": "manual",
                "family": family,
                "event_id": event_id,
                "candidate_cell_id": candidate_id,
                "compare_candidate_cell_id": compare_id,
            }
        )
elif auto_select:
    good_motion = pick_true_by("relative_outward_motion_support", "max")
    good_deform = pick_true_by("deform_local_birth", "max")
    fail_motion = pick_true_by("relative_outward_motion_support", "min")
    fail_deform = pick_true_by("deform_local_birth", "min")

    selections = {
        "good_motion": good_motion,
        "good_deformation": good_deform,
        "failure_motion": fail_motion,
        "failure_deformation": fail_deform,
    }

    for clip_name, row in selections.items():
        event_id = int(row["event_id"])
        true_id = int(row["candidate_cell_id"])
        competitor = top_competitor(event_id, true_id)
        if clip_name.startswith("good_"):
            target_families = families
            compare_id = competitor
        else:
            target_families = [
                f for f in families
                if f in {"motion", "deformation"} and (
                    (clip_name.endswith("motion") and f == "motion")
                    or (clip_name.endswith("deformation") and f == "deformation")
                )
            ]
            compare_id = None
        for family in target_families:
            jobs.append(
                {
                    "clip_name": clip_name,
                    "family": family,
                    "event_id": event_id,
                    "candidate_cell_id": true_id,
                    "compare_candidate_cell_id": compare_id,
                }
            )
else:
    raise RuntimeError("Set EVENT_ID+CANDIDATE_CELL_ID or keep AUTO_SELECT=1.")

manifest_rows: list[dict[str, Any]] = []
for job in jobs:
    print(
        f"Rendering clip={job['clip_name']} family={job['family']} "
        f"event={job['event_id']} cand={job['candidate_cell_id']} "
        f"compare={job.get('compare_candidate_cell_id')}"
    )
    row = render_job(**job)
    manifest_rows.append(row)
    print(f"  -> {row['render_path']}")

manifest = pd.DataFrame(manifest_rows)
manifest.to_csv(manifest_csv, index=False)
print(f"Wrote manifest: {manifest_csv} rows={len(manifest)}")

selection_path = vis_out / "auto_selection_summary.json"
if auto_select and not manual_event:
    summary = {}
    for clip_name in ["good_motion", "good_deformation", "failure_motion", "failure_deformation"]:
        if clip_name == "good_motion":
            row = good_motion
        elif clip_name == "good_deformation":
            row = good_deform
        elif clip_name == "failure_motion":
            row = fail_motion
        else:
            row = fail_deform
        summary[clip_name] = {
            "event_id": int(row["event_id"]),
            "candidate_cell_id": int(row["candidate_cell_id"]),
            "compare_candidate_cell_id": top_competitor(int(row["event_id"]), int(row["candidate_cell_id"])),
            "relative_outward_motion_support": float(row.get("relative_outward_motion_support", float("nan"))),
            "deform_local_birth": float(row.get("deform_local_birth", float("nan"))),
            "contact_support": float(row.get("contact_support", float("nan"))),
        }
    selection_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote auto-selection summary: {selection_path}")
PY
stage_finish "PHASE 3 - Render event feature MP4 clips"

echo ""
echo "================================================================================"
echo "DONE"
echo "Output directory:"
echo "  $VIS_OUT"
echo "Key files:"
echo "  $MANIFEST_CSV"
echo "  $VIS_OUT/auto_selection_summary.json"
echo "  $VIS_OUT/mov1_event_*_motion*.mp4"
echo "  $VIS_OUT/mov1_event_*_deformation*.mp4"
echo "Finished: $(date)"
echo "================================================================================"
