#!/usr/bin/env bash
#SBATCH --job-name=crop_nl_lomo
#SBATCH --partition=regularshort
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --export=ALL

# ==============================================================================
# crop_otsu non-linear LOMO (normalized interpretable features)
# ==============================================================================
#
# Reuses labelled candidates from a prior crop-detail LOMO run (default:
# lomo_stable_v3_29511427/crop_otsu). Compares pairwise_logreg baseline against
# HistGradientBoosting, ExtraTrees, MLP, and SVM with train-fold-only scalers.
#
#   sbatch slurm/experiments/crop_detail/run_crop_detail_nonlinear_lomo.sh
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

LOMO_SOURCE_DIR="${LOMO_SOURCE_DIR:-${SCRATCH_ROOT}/crop_detail_threshold/lomo_stable_v3_29511427}"
OUT_ROOT="${OUT_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/nonlinear_lomo_${SLURM_JOB_ID:-local}}"
APPROACH="${APPROACH:-crop_otsu}"

CMD=(
  python -m experiments.run_crop_detail_nonlinear_lomo
  --lomo-source-dir "$LOMO_SOURCE_DIR"
  --approach "$APPROACH"
  --out "$OUT_ROOT"
)

if [[ "${PRIMARY_ONLY:-0}" == "1" ]]; then
  CMD+=(--primary-only)
fi

echo "================================================================================"
echo "Crop_otsu non-linear LOMO (normalized interpretable features)"
echo "================================================================================"
echo "Job ID:          ${SLURM_JOB_ID:-local}"
echo "LOMO_SOURCE_DIR: $LOMO_SOURCE_DIR"
echo "APPROACH:        $APPROACH"
echo "OUT_ROOT:        $OUT_ROOT"
echo ""
echo "Command: ${CMD[*]}"
echo ""

"${CMD[@]}"

echo ""
echo "================================================================================"
echo "COMPARISON"
echo "================================================================================"
if [[ -f "${OUT_ROOT}/comparison.csv" ]]; then
  column -t -s, "${OUT_ROOT}/comparison.csv" 2>/dev/null || cat "${OUT_ROOT}/comparison.csv"
fi
echo ""
echo "Finished: $(date)"
echo "Output:   ${OUT_ROOT}/comparison.csv"
echo "================================================================================"
