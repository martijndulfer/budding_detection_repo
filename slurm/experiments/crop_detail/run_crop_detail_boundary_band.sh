#!/usr/bin/env bash
#SBATCH --job-name=crop_bnd_band
#SBATCH --partition=regularshort
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --export=ALL

# ==============================================================================
# Crop detail approaches → boundary-band candidates + bundle eval + LOMO
# ==============================================================================
#
# Restricts mother shortlists to cells whose boundary touches a budding annulus
# scaled to one bud equivalent radius. Scores with the frozen thesis13 baseline
# bundle and runs LOMO pairwise_logreg on train-fold-normalized thesis_final_13.
#
#   sbatch slurm/run_crop_detail_boundary_band.sh
#
# Optional overrides:
#   BUNDLE_PATH=.../model_bundle.joblib
#   BAND_WIDTH_RADII=1.0
#   MAX_CANDIDATES=8
#   INFERENCE_ONLY=1   # bundle scoring only, skip LOMO
#   RESCORE_FROM=.../boundary_band_29548449  # re-label + re-score existing unlabelled tables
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
OUT_ROOT="${OUT_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/boundary_band_${SLURM_JOB_ID:-local}}"
PRODUCTION_EXPERIMENT_DIR="${PRODUCTION_EXPERIMENT_DIR:-${SCRATCH_ROOT}/experiments/delta_1_27206857}"
BUNDLE_PATH="${BUNDLE_PATH:-${SCRATCH_ROOT}/crop_detail_threshold/thesis13_baseline_bundle_29511457/pairwise_logreg/model_bundle.joblib}"
BAND_WIDTH_RADII="${BAND_WIDTH_RADII:-1.0}"
MAX_CANDIDATES="${MAX_CANDIDATES:-8}"
INFERENCE_ONLY="${INFERENCE_ONLY:-0}"
RESCORE_FROM="${RESCORE_FROM:-}"
FEATURE_SET="${FEATURE_SET:-thesis_final_13}"
NORMALIZED_FEATURE_SET="${NORMALIZED_FEATURE_SET:-thesis_final_13_normalized}"

CMD=(
  python -m experiments.run_crop_detail_boundary_band
  --crop-run-root "$CROP_RUN_ROOT"
  --production-experiment-dir "$PRODUCTION_EXPERIMENT_DIR"
  --bundle-path "$BUNDLE_PATH"
  --out "$OUT_ROOT"
  --delta-pattern delta_1
  --feature-set "$FEATURE_SET"
  --normalized-feature-set "$NORMALIZED_FEATURE_SET"
  --model pairwise_logreg
  --band-width-radii "$BAND_WIDTH_RADII"
  --max-candidates "$MAX_CANDIDATES"
)
if [[ -n "$RESCORE_FROM" ]]; then
  CMD+=(--rescore-from "$RESCORE_FROM" --inference-only)
elif [[ "$INFERENCE_ONLY" == "1" ]]; then
  CMD+=(--inference-only)
fi

echo "================================================================================"
echo "Crop detail boundary-band experiment (normalized pairwise policy)"
echo "================================================================================"
echo "Job ID:        ${SLURM_JOB_ID:-local}"
echo "CROP_RUN_ROOT: $CROP_RUN_ROOT"
echo "BUNDLE_PATH:   $BUNDLE_PATH"
echo "OUT_ROOT:      $OUT_ROOT"
echo "BAND_WIDTH:    ${BAND_WIDTH_RADII}x bud radius"
echo "MAX_CANDIDATES:$MAX_CANDIDATES"
echo "INFERENCE_ONLY: $INFERENCE_ONLY"
echo "RESCORE_FROM:  ${RESCORE_FROM:-<none>}"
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
