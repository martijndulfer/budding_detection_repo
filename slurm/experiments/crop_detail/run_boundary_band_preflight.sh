#!/usr/bin/env bash
#SBATCH --job-name=bnd_preflt
#SBATCH --partition=regularshort
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --export=ALL

# ==============================================================================
# Boundary-band pre-implementation test matrix
# ==============================================================================
#
#   sbatch slurm/run_boundary_band_preflight.sh
#
# Phases:
#   1. LOMO baseline + local_mean (boundary-band, thesis_final_13)
#   2. Sweep band_width × max_candidates on baseline (inference-only)
#   3. E2E Steps 6-8 on mov2 baseline
#   4. Audit mother-missing + unmatched anchors
#
# Optional:
#   SKIP_PHASES="2 3"   # e.g. run only LOMO + audit
#   E2E_MOVIE=mov5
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
OUT_ROOT="${OUT_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/boundary_band_preflight_${SLURM_JOB_ID:-local}}"
PRODUCTION_EXPERIMENT_DIR="${PRODUCTION_EXPERIMENT_DIR:-${SCRATCH_ROOT}/experiments/delta_1_27206857}"
BUNDLE_PATH="${BUNDLE_PATH:-${SCRATCH_ROOT}/crop_detail_threshold/thesis13_baseline_bundle_29511457/pairwise_logreg/model_bundle.joblib}"
NN_LOMO_REF="${NN_LOMO_REF:-${SCRATCH_ROOT}/crop_detail_threshold/lomo_thesis13_29511456/lomo_comparison.csv}"
E2E_MOVIE="${E2E_MOVIE:-mov2}"
SKIP_PHASES="${SKIP_PHASES:-}"

CMD=(
  python -m experiments.run_crop_detail_boundary_band_preflight
  --crop-run-root "$CROP_RUN_ROOT"
  --production-experiment-dir "$PRODUCTION_EXPERIMENT_DIR"
  --bundle-path "$BUNDLE_PATH"
  --out "$OUT_ROOT"
  --e2e-movie "$E2E_MOVIE"
  --nn-lomo-reference "$NN_LOMO_REF"
)
if [[ -n "$SKIP_PHASES" ]]; then
  CMD+=(--skip-phases $SKIP_PHASES)
fi

echo "================================================================================"
echo "Boundary-band preflight test matrix"
echo "================================================================================"
echo "Job ID:        ${SLURM_JOB_ID:-local}"
echo "OUT_ROOT:      $OUT_ROOT"
echo "CROP_RUN_ROOT: $CROP_RUN_ROOT"
echo "E2E_MOVIE:     $E2E_MOVIE"
echo "SKIP_PHASES:   ${SKIP_PHASES:-<none>}"
echo ""
echo "Command: ${CMD[*]}"
echo ""

"${CMD[@]}"

echo ""
echo "================================================================================"
echo "PREFLIGHT SUMMARY"
echo "================================================================================"
if [[ -f "${OUT_ROOT}/preflight_summary.md" ]]; then
  cat "${OUT_ROOT}/preflight_summary.md"
fi
echo ""
echo "Finished: $(date)"
echo "Output:   ${OUT_ROOT}/preflight_summary.json"
echo "================================================================================"
