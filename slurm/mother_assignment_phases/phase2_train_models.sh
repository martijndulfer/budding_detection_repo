#!/usr/bin/env bash
#SBATCH --job-name=ma_phase2
#SBATCH --partition=regularshort
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/ma_phase2_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/ma_phase2_%j.log
#SBATCH --export=ALL

# ==============================================================================
# Phase 2 — Mother-assignment model training (LOMO bundles)
# ==============================================================================
#
# Defaults from configs/pipeline_config_delta_1_base.yaml:
#   all movies (mov1–mov6), training_scheme=lomo, models=all,
#   crop_detail_approach=crop_otsu (via bud_extraction TAP detail mode)
#
# Optional submit-time overrides: MOVIES, TAP_MODEL_PATH, TAP_TRAIN_MOVIE, OUT_ROOT
#
#   sbatch slurm/mother_assignment_phases/phase2_train_models.sh
#
# See slurm/mother_assignment_phases/README.md
# ==============================================================================

set -euo pipefail
exec 2>&1

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

maphase_prepare_inputs phase2

MODELS="${MODELS:-$MAPHASE_MODELS}"
TRAINING_SCHEME="${TRAINING_SCHEME:-$MAPHASE_TRAINING_SCHEME}"
SEED="${SEED:-$MAPHASE_SEED}"
FEATURE_SET="${FEATURE_SET:-$MAPHASE_FEATURE_SET}"
NORMALIZED_FEATURE_SET="${NORMALIZED_FEATURE_SET:-$MAPHASE_NORMALIZED_FEATURE_SET}"
OUT_ROOT="${OUT_ROOT:-${SCRATCH_ROOT}/mother_assignment_phases/phase2_models_${SLURM_JOB_ID:-local}}"

EXTRA_ARGS=()
[[ "${OVERWRITE:-0}" == "1" ]] && EXTRA_ARGS+=(--overwrite)
[[ "${SMOKE_TEST:-0}" == "1" ]] && EXTRA_ARGS+=(--smoke-test)

echo "================================================================================"
echo "Phase 2 — mother-assignment model training"
echo "================================================================================"
echo "Job ID:        ${SLURM_JOB_ID:-local}"
echo "Base config:   $MAPHASE_BASE_CONFIG_PATH"
echo "MOVIES:        ${MAPHASE_MOVIE_ARR[*]}"
echo "APPROACH:      $MAPHASE_APPROACH"
echo "LABELLED_CSV:  $MAPHASE_LABELLED_CSV"
echo "MODELS:        $MODELS"
echo "SCHEME:        $TRAINING_SCHEME"
echo "FEATURE_SET:   $FEATURE_SET"
echo "NORMALIZED_FEATURE_SET: $NORMALIZED_FEATURE_SET"
echo "OUT_ROOT:      $OUT_ROOT"
echo "MANIFEST:      $MAPHASE_MANIFEST"
echo ""

CMD=(
  python -m experiments.train_crop_detail_mother_assignment_models
  --labelled-csv "$MAPHASE_LABELLED_CSV"
  --out-root "$OUT_ROOT"
  --approach "$MAPHASE_APPROACH"
  --movies "${MAPHASE_MOVIE_ARR[@]}"
  --models "$MODELS"
  --training-scheme "$TRAINING_SCHEME"
  --feature-set "$FEATURE_SET"
  --normalized-feature-set "$NORMALIZED_FEATURE_SET"
  --seed "$SEED"
  "${EXTRA_ARGS[@]}"
)

echo "Command: ${CMD[*]}"
echo ""
"${CMD[@]}"

echo ""
echo "Done. Report:  ${OUT_ROOT}/REPORT.md"
echo "Bundles:       ${OUT_ROOT}/bundles/"
echo "Manifest:      ${MAPHASE_MANIFEST}"
echo ""
echo "Run Phase 1 inference with trained bundles:"
echo "  PHASE2_OUT_ROOT=${OUT_ROOT} BUNDLE_ROOT=${OUT_ROOT} \\"
echo "    sbatch slurm/mother_assignment_phases/phase1_research_inference.sh"
