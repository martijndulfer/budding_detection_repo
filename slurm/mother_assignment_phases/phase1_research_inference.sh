#!/usr/bin/env bash
#SBATCH --job-name=ma_phase1
#SBATCH --partition=regularshort
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/ma_phase1_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/ma_phase1_%j.log
#SBATCH --export=ALL

# ==============================================================================
# Phase 1 — Mother-assignment research inference
# ==============================================================================
#
# Defaults are read from configs/pipeline_config_delta_1_base.yaml
# (mother_assignment.*, bud_extraction.tap_residual_detail_crop_threshold_mode)
# and per-movie configs (movie paths). Optional submit-time overrides:
#   MOVIES, TAP_MODEL_PATH, TAP_TRAIN_MOVIE, BUNDLE_ROOT, OUT_ROOT
#
# Default inference model: pseudo_extra_trees_q50 (self-supervised pseudo Q50 ET)
#
#   sbatch slurm/mother_assignment_phases/phase1_research_inference.sh
#
# See slurm/mother_assignment_phases/README.md
# ==============================================================================

set -euo pipefail
exec 2>&1

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

maphase_prepare_inputs phase1

MOTHER_MODEL="${MOTHER_MODEL:-$MAPHASE_INFERENCE_MODEL}"
OUT_ROOT="${OUT_ROOT:-${SCRATCH_ROOT}/mother_assignment_phases/phase1_inference_${SLURM_JOB_ID:-local}}"
BUNDLE_PATH="${BUNDLE_PATH:-}"
BUNDLE_ROOT="${BUNDLE_ROOT:-}"
SEED="${SEED:-$MAPHASE_SEED}"

echo "================================================================================"
echo "Phase 1 — research inference"
echo "================================================================================"
echo "Job ID:      ${SLURM_JOB_ID:-local}"
echo "Base config: $MAPHASE_BASE_CONFIG_PATH"
echo "MOVIES:      ${MAPHASE_MOVIE_ARR[*]}"
echo "APPROACH:    $MAPHASE_APPROACH"
echo "CROP_RUN:    $MAPHASE_CROP_RUN_ROOT"
echo "MODEL:       $MOTHER_MODEL"
echo "OUT_ROOT:    $OUT_ROOT"
echo "MANIFEST:    $MAPHASE_MANIFEST"
echo ""

CMD=(
  python -m experiments.run_crop_detail_research_inference
  --crop-run-root "$MAPHASE_CROP_RUN_ROOT"
  --approach "$MAPHASE_APPROACH"
  --config-dir "$MAPHASE_CONFIG_DIR"
  --delta-pattern "$MAPHASE_DELTA_PATTERN"
  --movies "${MAPHASE_MOVIE_ARR[@]}"
  --out "$OUT_ROOT"
  --mother-model "$MOTHER_MODEL"
  --seed "$SEED"
)

if [[ -n "${LABELLED_CSV:-}" ]]; then
  CMD+=(--labelled-csv "$LABELLED_CSV")
elif [[ -n "$MAPHASE_LABELLED_CSV" ]]; then
  CMD+=(--labelled-csv "$MAPHASE_LABELLED_CSV")
fi
[[ -n "$BUNDLE_PATH" ]] && CMD+=(--bundle-path "$BUNDLE_PATH")
if [[ -n "$BUNDLE_ROOT" ]]; then
  CMD+=(--bundle-root "$BUNDLE_ROOT")
elif [[ "$MOTHER_MODEL" == "pseudo_extra_trees_q50" || "$MOTHER_MODEL" == "hybrid_extra_trees_q75" || "$MOTHER_MODEL" == "supervised_extra_trees" || "$MOTHER_MODEL" == "bundle" ]]; then
  if [[ -n "${PHASE2_OUT_ROOT:-}" && -d "${PHASE2_OUT_ROOT}/bundles" ]]; then
    CMD+=(--bundle-root "$PHASE2_OUT_ROOT")
  fi
fi
[[ "${SKIP_VALIDATION:-0}" == "1" ]] && CMD+=(--skip-validation)

echo "Command: ${CMD[*]}"
echo ""
"${CMD[@]}"

echo ""
echo "Done. Report: ${OUT_ROOT}/REPORT.md"
echo "Manifest:     ${MAPHASE_MANIFEST}"
