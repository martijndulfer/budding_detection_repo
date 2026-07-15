#!/usr/bin/env bash
#SBATCH --job-name=ma_prod_train
#SBATCH --partition=regularshort
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/ma_prod_train_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/ma_prod_train_%j.log
#SBATCH --export=ALL

# ==============================================================================
# Production mother-assignment training (thesis-aligned schedules)
# ==============================================================================
#
# Default: pseudo-label ExtraTrees on ee_teacher_curated6 (pseudo_extra_trees_q50_ee6).
# Publishes bundle to {tarrow.experiment_dir}/{model_id}/model_bundle.joblib.
#
#   sbatch slurm/pipeline/mother_assignment/train_mother_bundles.sh
#
# Optional overrides:
#   TRAINING_REGIME=supervised|pseudo|lomo
#   TRAIN_MODEL=pseudo_extra_trees_q50_ee6|pairwise_logreg|...
#   TAP_MODEL_PATH=/scratch/$USER/.../crop_detail_run
#   OUT_ROOT=/scratch/$USER/.../mother_assignment_train_<jobid>
#   OVERWRITE=1
# ==============================================================================

set -euo pipefail
exec 2>&1

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

JOB_ID="${SLURM_JOB_ID:-local}"
OUT_ROOT="${OUT_ROOT:-${SCRATCH_ROOT}/mother_assignment_train/job_${JOB_ID}}"
TRAINING_REGIME="${TRAINING_REGIME:-}"
TRAIN_MODEL="${TRAIN_MODEL:-}"

ma_verify_config
echo ""

EXTRA_ARGS=()
[[ -n "$TRAINING_REGIME" ]] && EXTRA_ARGS+=(--training-regime "$TRAINING_REGIME")
[[ -n "$TRAIN_MODEL" ]] && EXTRA_ARGS+=(--train-model "$TRAIN_MODEL")
[[ -n "${TAP_MODEL_PATH:-}" ]] && EXTRA_ARGS+=(--tap-model-path "$TAP_MODEL_PATH")
[[ -n "${TAP_TRAIN_MOVIE:-}" ]] && EXTRA_ARGS+=(--tap-train-movie "$TAP_TRAIN_MOVIE")
[[ "${OVERWRITE:-0}" == "1" ]] && EXTRA_ARGS+=(--overwrite)

CMD=(
  python -m pipeline.main_mother_assignment_train
  --config "$BASE_CONFIG"
  --out-root "$OUT_ROOT"
  --scratch-root "$SCRATCH_ROOT"
  --job-id "$JOB_ID"
  "${EXTRA_ARGS[@]}"
)

echo "Command: ${CMD[*]}"
echo ""
"${CMD[@]}"

echo ""
echo "Done."
echo "  Report:   ${OUT_ROOT}/REPORT.json"
echo "  Next:     sbatch slurm/pipeline/mother_assignment/infer_steps6_8.sh"
echo ""
