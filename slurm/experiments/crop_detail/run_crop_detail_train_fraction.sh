#!/usr/bin/env bash
#SBATCH --job-name=crop_frac
#SBATCH --partition=regularshort
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --export=ALL

# ==============================================================================
# Crop detail approaches → train on 25% and 50% of events (shared 50% test)
# ==============================================================================
#
# pairwise_logreg on raw thesis_final_13 columns with train-fold-normalized training.
# Fixed stratified 50% test holdout; train subsets drawn from the other 50%.
#
#   sbatch slurm/run_crop_detail_train_fraction.sh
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
OUT_ROOT="${OUT_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/train_fraction_${SLURM_JOB_ID:-local}}"
PRODUCTION_EXPERIMENT_DIR="${PRODUCTION_EXPERIMENT_DIR:-${SCRATCH_ROOT}/experiments/delta_1_27206857}"

CMD=(
  python -m experiments.run_crop_detail_train_fraction
  --crop-run-root "$CROP_RUN_ROOT"
  --production-experiment-dir "$PRODUCTION_EXPERIMENT_DIR"
  --out "$OUT_ROOT"
  --delta-pattern delta_1
  --train-fractions 0.25 0.50
  --test-fraction 0.50
  --feature-set thesis_final_13
  --model pairwise_logreg
)

echo "================================================================================"
echo "Crop detail fractional training (normalized pairwise policy)"
echo "================================================================================"
echo "Job ID:        ${SLURM_JOB_ID:-local}"
echo "CROP_RUN_ROOT: $CROP_RUN_ROOT"
echo "OUT_ROOT:      $OUT_ROOT"
echo "Train:         25% and 50% of labelled events"
echo "Test:          fixed 50% holdout (shared across both train sizes)"
echo "Approaches:    baseline + crop_percentile crop_otsu sauvola local_mean"
echo ""
echo "Command: ${CMD[*]}"
echo ""

"${CMD[@]}"

echo ""
echo "================================================================================"
echo "TRAIN FRACTION SWEEP COMPARISON"
echo "================================================================================"
if [[ -f "${OUT_ROOT}/train_fraction_sweep_comparison.csv" ]]; then
  column -t -s, "${OUT_ROOT}/train_fraction_sweep_comparison.csv" 2>/dev/null \
    || cat "${OUT_ROOT}/train_fraction_sweep_comparison.csv"
fi
echo ""
echo "Finished: $(date)"
echo "Output:   ${OUT_ROOT}/train_fraction_sweep_comparison.csv"
echo "================================================================================"
