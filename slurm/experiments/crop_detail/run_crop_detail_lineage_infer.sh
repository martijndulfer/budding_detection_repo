#!/usr/bin/env bash
#SBATCH --job-name=crop_linfer
#SBATCH --partition=regularshort
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --export=ALL

# ==============================================================================
# Crop detail runs → raw thesis_final_13 feature extraction + pretrained bundle (steps 6-8)
# ==============================================================================
#
# FEATURE_SET names the raw interpretable column registry used when rebuilding
# candidates. Bundle inference uses the trained ranker (normalized policy when
# the bundle was trained with thesis_final_13_normalized).
#
#   sbatch slurm/run_crop_detail_lineage_infer.sh
#   CROP_RUN_ROOT=/path/to/run_29497240 sbatch slurm/run_crop_detail_lineage_infer.sh
#   MOVIES="mov1 mov2" RUNS="crop_percentile crop_otsu" sbatch ...
#   (default RUNS skips baseline if resuming after partial completion)
# ==============================================================================

set -euo pipefail
exec 2>&1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"

SCRATCH_ROOT="/scratch/${USER}/runtime_data/yeast"
SCRATCH_SLURM_LOGS="${SCRATCH_ROOT}/slurm_logs"
mkdir -p "$SCRATCH_SLURM_LOGS"

module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || true
module load GCCcore/10.2.0 2>/dev/null || true
module load CUDA/12.6.0 2>/dev/null || true
source "/scratch/${USER}/venv/budding_detection/bin/activate" 2>/dev/null || true

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

PRODUCTION_EXPERIMENT_DIR="${PRODUCTION_EXPERIMENT_DIR:-${SCRATCH_ROOT}/experiments/delta_1_27206857}"
MODEL_BUNDLE="${MODEL_BUNDLE:-${PRODUCTION_EXPERIMENT_DIR}/pairwise_logreg/model_bundle.joblib}"
CROP_RUN_ROOT="${CROP_RUN_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/run_29497240}"
MOVIES="${MOVIES:-mov1 mov2 mov3 mov4 mov5 mov6}"
FEATURE_SET="${FEATURE_SET:-thesis_final_13}"
read -r -a MOVIE_ARR <<< "$MOVIES"

CMD=(
  python -m experiments.run_crop_detail_lineage_infer
  --crop-run-root "$CROP_RUN_ROOT"
  --production-experiment-dir "$PRODUCTION_EXPERIMENT_DIR"
  --model-bundle "$MODEL_BUNDLE"
  --delta-pattern delta_1
  --movies "${MOVIE_ARR[@]}"
  --feature-set "$FEATURE_SET"
)

if [[ -n "${RUNS:-}" ]]; then
  read -r -a RUN_ARR <<< "$RUNS"
else
  read -r -a RUN_ARR <<< "crop_percentile crop_otsu sauvola local_mean"
fi
CMD+=(--runs "${RUN_ARR[@]}")

echo "================================================================================"
echo "Crop detail → lineage inference (raw features + pretrained bundle)"
echo "================================================================================"
echo "Host:                    $(hostname)"
echo "Job ID:                  ${SLURM_JOB_ID:-local}"
echo "Date:                    $(date)"
echo "CROP_RUN_ROOT:           $CROP_RUN_ROOT"
echo "PRODUCTION_EXPERIMENT:   $PRODUCTION_EXPERIMENT_DIR"
echo "MODEL_BUNDLE:            $MODEL_BUNDLE"
echo "FEATURE_SET:             $FEATURE_SET"
echo "MOVIES:                  ${MOVIE_ARR[*]}"
echo "RUNS:                    ${RUN_ARR[*]}"
echo ""
echo "Command: ${CMD[*]}"
echo ""

"${CMD[@]}"

echo ""
echo "================================================================================"
echo "LINEAGE INFERENCE SUMMARY"
echo "================================================================================"
if [[ -f "${CROP_RUN_ROOT}/lineage_infer_summary.csv" ]]; then
  column -t -s, "${CROP_RUN_ROOT}/lineage_infer_summary.csv" 2>/dev/null || cat "${CROP_RUN_ROOT}/lineage_infer_summary.csv"
else
  echo "lineage_infer_summary.csv not found"
fi
echo ""
echo "Finished: $(date)"
echo "Output:   ${CROP_RUN_ROOT}/lineage_infer_summary.csv"
echo "Log:      ${SCRATCH_SLURM_LOGS}/${SLURM_JOB_NAME:-crop_linfer}_${SLURM_JOB_ID:-local}.log"
echo "================================================================================"
