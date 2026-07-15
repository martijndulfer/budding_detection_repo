#!/bin/bash
#SBATCH --job-name=test_run_s6s8
#SBATCH --time=02:00:00
#SBATCH --mem=16gb
#SBATCH --cpus-per-task=4
#SBATCH --partition=regularshort
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# Test run: fresh nearest-neighbor candidates + unlabelled features, then Steps 6-8
# ==============================================================================
#
# Phase 1 (per movie):
#   - nearest_bud_site candidate generation
#   - unlabelled interpretable feature table (no manual_csv, no injection)
#   - optional anchor-based initial-candidate recall metrics (eval only)
#   - invalidate Step 6 cache so lineage assignment rebuilds from fresh inputs
#
# Phase 2 (per movie):
#   - ``python -m pipeline.main_lineage_assignment`` (Steps 6-8 inference)
#
# Prerequisites:
#   - Steps 1-5 artifacts under tarrow.experiment_dir/eval_mov*
#   - Pretrained mother ranker bundle under experiment root
#
# Usage:
#   sbatch scripts/slurm_test_run_steps6_8_inference.sh
#   sbatch scripts/slurm_test_run_steps6_8_inference.sh delta_1
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "TEST RUN: FRESH CANDIDATES + STEPS 6-8 (INFERENCE) + STEP 8 VALIDATION"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Started: $(date)"
echo ""

module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || true
module load GCCcore/10.2.0 2>/dev/null || true
source "/scratch/${USER}/venv/budding_detection/bin/activate"

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

DELTA_PATTERN="${1:-delta_1}"
MOV_SUFFIX="${2:-}"
TMP_DIR="${WORK_DIR}/.tmp/slurm_test_s6s8_${SLURM_JOB_ID:-local_$$}"
mkdir -p "$TMP_DIR"
trap 'rm -rf "$TMP_DIR"' EXIT

CONFIG_FILES=(
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov1${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov2${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov3${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov4${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov5${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov6${MOV_SUFFIX}.yaml"
)
ACTIVE_PIPELINE_CONFIG_LIST="$TMP_DIR/active_pipeline_configs.txt"
printf '%s\n' "${CONFIG_FILES[@]}" > "$ACTIVE_PIPELINE_CONFIG_LIST"

echo "Delta pattern: $DELTA_PATTERN"
echo "Phase 1:      nearest_bud_site candidates + unlabelled feature table"
echo "Phase 2:      main_lineage_assignment (Steps 6-8 inference)"
echo "GPU:          not used"
echo ""

prepare_lineage_inference_config() {
    local CONFIG_FILE="$1"
    local INFER_CONFIG="$2"
    python - <<PY
from pathlib import Path
import yaml
from pipeline.config import load_yaml_config

src = Path(r"$CONFIG_FILE")
dst = Path(r"$INFER_CONFIG")
cfg = load_yaml_config(src)
cfg["mode"] = "inference"
lineage = dict(cfg.get("lineage", {}) or {})
lineage.setdefault("candidate_generation_mode", "nearest_bud_site")
lineage.setdefault("candidate_frame_pad", 2)
cfg["lineage"] = lineage
with dst.open("w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)
print(f"Wrote lineage inference config: {dst}")
PY
}

build_fresh_candidates_and_features() {
    local CONFIG_FILE="$1"
    python - <<PY
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from pipeline.config import load_pipeline_config
from pipeline.lineages.mother_assignment.features import interpretable_v2 as iv2
from pipeline.lineages.mother_assignment.features.label_candidates_from_centroid_anchors import (
    label_candidates_from_centroid_anchors,
)
from pipeline.validation_paths import resolve_centroid_anchor_training_csv

config_path = Path(r"$CONFIG_FILE")
cfg = load_pipeline_config(config_path)

if not cfg.tarrow.experiment_dir:
    raise ValueError(f"Missing tarrow.experiment_dir in {config_path}")

exp_dir = Path(os.path.expandvars(os.path.expanduser(str(cfg.tarrow.experiment_dir))))
input_name = Path(os.path.expandvars(os.path.expanduser(str(cfg.input_data)))).stem.replace(".", "_")
eval_dir = exp_dir / f"eval_{input_name}"
lineage_dir = eval_dir / "lineages"
lineage_dir.mkdir(parents=True, exist_ok=True)

def _expand(p):
    if p is None:
        return None
    return str(Path(os.path.expandvars(os.path.expanduser(str(p)))))

image_movie = _expand(cfg.input_data_segmentation or cfg.input_data)
movie_cfg = {
    "bud_regions_csv": _expand(eval_dir / "annotations" / "regions.csv"),
    "bud_masks_npz": _expand(eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"),
    "cell_regions_csv": _expand(eval_dir / "segmentation" / "regions.csv"),
    "cell_masks_npz": _expand(eval_dir / "segmentation" / "cell_detection_masks.npz"),
    "image_movie_tif": image_movie,
}

for key, path in movie_cfg.items():
    if key.endswith(("_csv", "_npz", "_tif")) and path and not Path(path).exists():
        raise FileNotFoundError(f"Missing required artifact for {input_name}: {key}={path}")

exp_cfg = {
    "seed": cfg.seed,
    "manual_event_col": "event_id",
    "manual_mother_col": "manual_mother_cell_id",
    "manual_duplicate_keep": "last",
    "image_channel_index": int(cfg.lineage.mother_image_channel_index),
    "raw_movies": {input_name: movie_cfg},
    "candidate_generation": {
        "mode": str(cfg.lineage.candidate_generation_mode),
        "max_candidates": int(cfg.lineage.max_final_candidates),
        "min_age_frames": int(cfg.lineage.min_mother_cell_age_frames),
        "mother_birth_frames": int(cfg.lineage.mother_birth_frames),
        "candidate_frame_pad": int(cfg.lineage.candidate_frame_pad),
        "mother_candidate_band_dilation_iters": int(cfg.lineage.mother_candidate_band_dilation_iters),
        "mother_candidate_band_scale_from_bud_equivalent_radius": bool(
            cfg.lineage.mother_candidate_band_scale_from_bud_equivalent_radius
        ),
        "mother_candidate_band_dilation_cap_iters": int(
            cfg.lineage.mother_candidate_band_dilation_cap_iters
        ),
        "bud_motion_future_frames": int(cfg.lineage.bud_motion_future_frames),
    },
    "feature_build": {
        "drop_missing_manual_candidates": False,
        "verbose_candidate_recall": True,
    },
    "interpretable_features": {
        "force_include_manual_mother": False,
    },
}

features_df = iv2.build_feature_tables_from_config(exp_cfg, movies=[input_name])
if features_df.empty:
    raise RuntimeError(f"Built empty unlabelled candidate table for {input_name}")

unlabelled_path = lineage_dir / "interpretable_candidates_unlabelled.csv"
features_df.to_csv(unlabelled_path, index=False)

recall_summary = {"movie": input_name, "n_rows": int(len(features_df)), "anchor_recall": None}
anchor_csv = resolve_centroid_anchor_training_csv(eval_dir)
if anchor_csv is not None:
    labelled_path = lineage_dir / "interpretable_candidates_anchor_metrics.csv"
    label_summary = label_candidates_from_centroid_anchors(
        anchors_csv=anchor_csv,
        candidates_csv=unlabelled_path,
        bud_regions_csv=movie_cfg["bud_regions_csv"],
        bud_masks_npz=movie_cfg["bud_masks_npz"],
        cell_regions_csv=movie_cfg["cell_regions_csv"],
        cell_masks_npz=movie_cfg["cell_masks_npz"],
        out_csv=labelled_path,
        movie=input_name,
    )
    labelled = pd.read_csv(labelled_path)
    labelled_events = labelled.loc[labelled["event_has_manual"] == 1]
    total = int(labelled_events.groupby(["movie", "event_id"]).ngroups)
    hits = int(labelled_events.groupby(["movie", "event_id"])["is_manual_mother"].max().sum()) if total else 0
    recall_summary["anchor_recall"] = (hits / total) if total else None
    recall_summary["n_labelled_events"] = total
    recall_summary["n_in_initial_shortlist"] = hits
    recall_summary["anchor_label_summary"] = label_summary.get("candidate_recall", {})

# Inference Step 6 uses the unlabelled table written by production; stash our build
# for inspection and invalidate any cached Step 6 outputs from older generators.
features_df.to_csv(lineage_dir / "mother_candidate_features_preflight.csv", index=False)

step6_cache = lineage_dir / "run_config.yaml"
if step6_cache.exists():
    step6_cache.unlink()
    print(f"Invalidated Step 6 cache: {step6_cache}")

metrics_path = lineage_dir / "candidate_generation_preflight_summary.json"
metrics_path.write_text(json.dumps(recall_summary, indent=2, default=str), encoding="utf-8")
print(json.dumps(recall_summary, indent=2))
PY
}

run_one_movie_lineage() {
    local CONFIG_FILE="$1"
    local BASENAME INFER_CONFIG

    BASENAME=$(basename "$CONFIG_FILE")
    INFER_CONFIG="$TMP_DIR/${BASENAME%.yaml}.lineage_inference.yaml"

    echo "--------------------------------------------------------------------------------"
    echo "[$(date +%H:%M:%S)] Phase 1 — fresh candidates/features: $CONFIG_FILE"
    echo "--------------------------------------------------------------------------------"
    build_fresh_candidates_and_features "$CONFIG_FILE"

    echo "[$(date +%H:%M:%S)] Phase 2 — Steps 6-8 inference: $CONFIG_FILE"
    prepare_lineage_inference_config "$CONFIG_FILE" "$INFER_CONFIG"
    echo "Command: python -m pipeline.main_lineage_assignment --config $INFER_CONFIG"
    python -m pipeline.main_lineage_assignment --config "$INFER_CONFIG"
    echo "[$(date +%H:%M:%S)] ✓ Finished: $CONFIG_FILE"
    echo ""
}

TOTAL=${#CONFIG_FILES[@]}
IDX=0
for CONFIG_FILE in "${CONFIG_FILES[@]}"; do
    if [[ ! -f "$CONFIG_FILE" ]]; then
        echo "ERROR: Config not found: $CONFIG_FILE"
        exit 1
    fi
    IDX=$((IDX + 1))
    echo "[Progress][Loop] $((IDX * 100 / TOTAL))% ($IDX/$TOTAL movies)"
    run_one_movie_lineage "$CONFIG_FILE"
done

python "$WORK_DIR/scripts/print_step8_validation_tables.py" "$ACTIVE_PIPELINE_CONFIG_LIST"

echo ""
echo "Finished: $(date)"
echo "Log: /scratch/${USER}/runtime_data/yeast/slurm_logs/${SLURM_JOB_NAME:-test_run_s6s8}_${SLURM_JOB_ID:-local}.log"
echo "================================================================================"
