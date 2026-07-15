#!/usr/bin/env bash
#SBATCH --job-name=crop_bundle13
#SBATCH --partition=regularshort
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --export=ALL

# ==============================================================================
# Crop detail baseline → full-data pairwise_logreg bundle (normalized policy)
# ==============================================================================
#
# Rebuilds labelled candidates from baseline new-bud eval trees (mov1-6),
# runs LOMO sanity check, then trains model_bundle.joblib on all labelled events.
# Raw thesis_final_13 columns are stored in features; training uses
# train-fold-normalized thesis_final_13_normalized policy.
#
#   sbatch slurm/run_crop_detail_baseline_bundle.sh
#
# Use the bundle for Step 6-8 inference:
#   MODEL_BUNDLE=${OUT_ROOT}/pairwise_logreg/model_bundle.joblib \
#     sbatch slurm/run_crop_detail_lineage_infer.sh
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
OUT_ROOT="${OUT_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/thesis13_baseline_bundle_${SLURM_JOB_ID:-local}}"
PRODUCTION_EXPERIMENT_DIR="${PRODUCTION_EXPERIMENT_DIR:-${SCRATCH_ROOT}/experiments/delta_1_27206857}"
FEATURE_SET="${FEATURE_SET:-thesis_final_13}"
NORMALIZED_FEATURE_SET="${NORMALIZED_FEATURE_SET:-thesis_final_13_normalized}"

CMD=(
  python -m experiments.run_crop_detail_baseline_bundle
  --crop-run-root "$CROP_RUN_ROOT"
  --production-experiment-dir "$PRODUCTION_EXPERIMENT_DIR"
  --out "$OUT_ROOT"
  --delta-pattern delta_1
  --approach baseline
  --feature-set "$FEATURE_SET"
  --normalized-feature-set "$NORMALIZED_FEATURE_SET"
  --model pairwise_logreg
)

echo "================================================================================"
echo "Crop detail baseline bundle (pairwise_logreg, normalized policy)"
echo "================================================================================"
echo "Job ID:        ${SLURM_JOB_ID:-local}"
echo "CROP_RUN_ROOT: $CROP_RUN_ROOT"
echo "OUT_ROOT:      $OUT_ROOT"
echo ""
echo "Command: ${CMD[*]}"
echo ""

"${CMD[@]}"

BUNDLE_PATH="${OUT_ROOT}/pairwise_logreg/model_bundle.joblib"
echo ""
echo "================================================================================"
echo "BUNDLE TRAINING COMPLETE"
echo "================================================================================"
if [[ -f "$BUNDLE_PATH" ]]; then
  echo "Model bundle: $BUNDLE_PATH"
  if [[ -f "${OUT_ROOT}/pairwise_logreg/lomo_summary.csv" ]]; then
    echo ""
    echo "LOMO summary (sanity check):"
    column -t -s, "${OUT_ROOT}/pairwise_logreg/lomo_summary.csv" 2>/dev/null \
      || cat "${OUT_ROOT}/pairwise_logreg/lomo_summary.csv"
  fi
else
  echo "ERROR: bundle not found at $BUNDLE_PATH"
  exit 1
fi
echo ""
echo "Finished: $(date)"
echo "================================================================================"
