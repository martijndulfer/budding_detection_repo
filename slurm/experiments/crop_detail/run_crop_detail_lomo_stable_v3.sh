#!/usr/bin/env bash
#SBATCH --job-name=crop_lomo
#SBATCH --partition=regularshort
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --export=ALL

# ==============================================================================
# Crop detail approaches → LOMO pairwise_logreg (stable_features_v3)
# ==============================================================================
#
# Leave-one-movie-out with inner C tuning. Includes production_reference
# (original production eval_mov* masks) plus baseline + four threshold modes.
#
#   sbatch slurm/run_crop_detail_lomo_stable_v3.sh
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

CROP_RUN_ROOT="${CROP_RUN_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/run_29497240}"
OUT_ROOT="${OUT_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/lomo_stable_v3_${SLURM_JOB_ID:-local}}"
PRODUCTION_EXPERIMENT_DIR="${PRODUCTION_EXPERIMENT_DIR:-${SCRATCH_ROOT}/experiments/delta_1_27206857}"

CMD=(
  python -m experiments.run_crop_detail_lomo
  --crop-run-root "$CROP_RUN_ROOT"
  --production-experiment-dir "$PRODUCTION_EXPERIMENT_DIR"
  --out "$OUT_ROOT"
  --delta-pattern delta_1
  --feature-set stable_features_v3
)

echo "================================================================================"
echo "Crop detail LOMO (stable_features_v3 pairwise_logreg)"
echo "================================================================================"
echo "Job ID:        ${SLURM_JOB_ID:-local}"
echo "CROP_RUN_ROOT: $CROP_RUN_ROOT"
echo "OUT_ROOT:      $OUT_ROOT"
echo ""
echo "Command: ${CMD[*]}"
echo ""

"${CMD[@]}"

echo ""
echo "================================================================================"
echo "LOMO COMPARISON"
echo "================================================================================"
if [[ -f "${OUT_ROOT}/lomo_comparison.csv" ]]; then
  column -t -s, "${OUT_ROOT}/lomo_comparison.csv" 2>/dev/null || cat "${OUT_ROOT}/lomo_comparison.csv"
fi
echo ""
echo "Finished: $(date)"
echo "Output:   ${OUT_ROOT}/lomo_comparison.csv"
echo "================================================================================"
