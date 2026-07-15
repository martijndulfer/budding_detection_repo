#!/usr/bin/env bash
#SBATCH --time=12:00:00
#SBATCH --mem=64gb
#SBATCH --cpus-per-task=8
#SBATCH --job-name=stable_v3_focus_mov1
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# Build focused thesis visuals for mov1 (default feature set: thesis_final_13)
# ==============================================================================
#
# Usage:
#   sbatch scripts/slurm_build_stable_v3_focused_visuals_mov1.sh
#   sbatch scripts/slurm_build_stable_v3_focused_visuals_mov1.sh \
#     configs/pipeline_config_delta_1_mov1.yaml \
#     stable_v3_focused_visuals_mov1_delta1
#
# Safety note:
# - The labelling order is intentionally identical to the previously fixed script:
#   1) build unlabelled candidates (manual_csv disabled)
#   2) apply centroid-anchor labels
#   3) render focused visuals
# - This avoids the prior ROI CSV schema mismatch failure.
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "STABLE_V3 FOCUSED VISUAL AUDIT (MOV1, ANCHOR-ONLY LABELS)"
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
RUN_NAME="${2:-stable_v3_focused_visuals_mov1_${SLURM_JOB_ID:-local_$$}}"
OUT_ROOT="/scratch/${USER}/runtime_data/yeast/experiments"
RUN_DIR="/scratch/${USER}/runtime_data/yeast/tmp/stable_v3_focused_visuals_mov1_${SLURM_JOB_ID:-local_$$}"
EXAMPLES_PER_FEATURE="${EXAMPLES_PER_FEATURE:-5}"
mkdir -p "$RUN_DIR" "/scratch/${USER}/runtime_data/yeast/slurm_logs"

if [[ ! -f "$PIPELINE_CFG" ]]; then
  echo "ERROR: pipeline config not found: $PIPELINE_CFG"
  exit 1
fi

echo "Using:"
echo "  PIPELINE_CFG        = $PIPELINE_CFG"
echo "  RUN_NAME            = $RUN_NAME"
echo "  OUT_ROOT            = $OUT_ROOT"
echo "  RUN_DIR             = $RUN_DIR"
echo "  EXAMPLES_PER_FEATURE= $EXAMPLES_PER_FEATURE"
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

RESOLVED_CFG="$RUN_DIR/stable_v3_focus_mov1_config.json"
UNLABELLED_CSV="$RUN_DIR/mov1_interpretable_candidates_unlabelled.csv"
LABELLED_CSV="$RUN_DIR/mov1_interpretable_candidates_anchor_labelled.csv"
LABEL_DIAG_DIR="$RUN_DIR/centroid_anchor_labelling"
VIS_OUT="$OUT_ROOT/$RUN_NAME"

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

FEATURE_SET="${FEATURE_SET:-thesis_final_13}"

stage_start "PHASE 3 - Build focused thesis feature visuals"
python -m mother_assignment.visuals.stable_v3_feature_examples \
  --candidates "$LABELLED_CSV" \
  --config "$RESOLVED_CFG" \
  --feature-set "$FEATURE_SET" \
  --out "$VIS_OUT" \
  --examples-per-feature "$EXAMPLES_PER_FEATURE" \
  --focused-thesis-features
stage_finish "PHASE 3 - Build focused thesis feature visuals"

echo ""
echo "================================================================================"
echo "DONE"
echo "Output directory:"
echo "  $VIS_OUT"
echo "Key focused files:"
echo "  $VIS_OUT/focused_feature_visual_audit.csv"
echo "  $VIS_OUT/focused_selected_examples.csv"
echo "  $VIS_OUT/focused_feature_explanations.csv"
echo "  $VIS_OUT/focused_feature_explanations.md"
echo "  $VIS_OUT/thesis_visual_guide.md"
echo "  $VIS_OUT/thesis_contact_panel.png"
echo "  $VIS_OUT/thesis_motion_panel.png"
echo "  $VIS_OUT/thesis_neck_panel.png"
echo "  $VIS_OUT/thesis_deformation_panel.png"
echo "Finished: $(date)"
echo "================================================================================"

