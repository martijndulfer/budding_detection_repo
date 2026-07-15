#!/usr/bin/env bash
#SBATCH --job-name=tophat_vs_cd
#SBATCH --partition=regularshort
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --export=ALL

# ==============================================================================
# TAP residual + top-hat (step 3) vs crop-detail post-track comparison
# ==============================================================================
#
# Replaces Gaussian blur with white top-hat at extraction time, then compares
# budding recall + mask detail + mother-ranker accuracy to crop_detail run_29497240.
#
#   sbatch slurm/run_tap_residual_tophat_vs_crop_detail.sh
# ==============================================================================

set -euo pipefail
exec 2>&1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"

SCRATCH_ROOT="/scratch/${USER}/runtime_data/yeast"
mkdir -p "${SCRATCH_ROOT}/slurm_logs"

module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || true
module load GCCcore/10.2.0 2>/dev/null || true
source "/scratch/${USER}/venv/budding_detection/bin/activate" 2>/dev/null || true

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

EXPERIMENT_DIR="${EXPERIMENT_DIR:-${SCRATCH_ROOT}/experiments/delta_1_27206857}"
CROP_DETAIL_ROOT="${CROP_DETAIL_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/run_29497240}"
OUT_ROOT="${OUT_ROOT:-${SCRATCH_ROOT}/tap_residual_tophat_vs_crop_detail/run_${SLURM_JOB_ID:-local}}"
TOPHAT_SIZE="${TOPHAT_SIZE:-42}"

CMD=(
  python -m experiments.run_tap_residual_tophat_vs_crop_detail
  --experiment-dir "$EXPERIMENT_DIR"
  --crop-detail-run-root "$CROP_DETAIL_ROOT"
  --out "$OUT_ROOT"
  --tophat-size "$TOPHAT_SIZE"
)

echo "================================================================================"
echo "TAP residual top-hat vs crop-detail"
echo "================================================================================"
echo "Job ID:           ${SLURM_JOB_ID:-local}"
echo "EXPERIMENT_DIR:   $EXPERIMENT_DIR"
echo "CROP_DETAIL_ROOT: $CROP_DETAIL_ROOT"
echo "OUT_ROOT:         $OUT_ROOT"
echo "TOPHAT_SIZE:      $TOPHAT_SIZE"
echo ""
echo "Command: ${CMD[*]}"
echo ""

"${CMD[@]}"

echo ""
echo "================================================================================"
echo "COMPARISON SUMMARY"
echo "================================================================================"
if [[ -f "${OUT_ROOT}/comparison_summary.csv" ]]; then
  column -t -s, "${OUT_ROOT}/comparison_summary.csv" 2>/dev/null || cat "${OUT_ROOT}/comparison_summary.csv"
fi
echo ""
echo "Finished: $(date)"
echo "Output:   ${OUT_ROOT}/comparison_summary.csv"
echo "================================================================================"
