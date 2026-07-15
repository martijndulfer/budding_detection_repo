#!/usr/bin/env bash
#SBATCH --job-name=e2e_mov1
#SBATCH --partition=regularshort
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gpus-per-node=1
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/e2e_single_movie_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/e2e_single_movie_%j.log
#SBATCH --export=ALL

# ==============================================================================
# Single-movie end-to-end: TArrow → budseg (steps 1-5) → mother inference
# ==============================================================================
#
# Configs (defaults):
#   E2E_BASE_CONFIG  = configs/pipeline_config_e2e_base.yaml
#   E2E_MOVIE_CONFIG = configs/pipeline_config_e2e_mov1.yaml
#
# Phases (controlled in e2e YAML):
#   1. TArrow training when tarrow.train: true (step 1 inside budseg)
#   2. Steps 1-5 budding + segmentation (fixed TAP sigma/percentile + crop_otsu from base YAML)
#   3. Research inference (pseudo_extra_trees_q50 unless model_bundle_path set)
#   4. Validation metrics when manual ROI files exist
#
# Smoke test (validates inputs + planned outputs, no heavy compute):
#   SMOKE_TEST=1 sbatch slurm/mother_assignment_phases/e2e_single_movie.sh
#
# Full run:
#   sbatch slurm/mother_assignment_phases/e2e_single_movie.sh
#
# Overrides:
#   MODEL_BUNDLE_PATH=/path/to/model_bundle.joblib
#   OUT_ROOT=/scratch/$USER/...
# ==============================================================================

set -euo pipefail
exec 2>&1

MAPHASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${BUDDING_DETECTION_ROOT:-$(cd "${MAPHASE_DIR}/../.." && pwd)}"
cd "$WORK_DIR"

SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/${USER}/runtime_data/yeast}"
mkdir -p "${SCRATCH_ROOT}/slurm_logs"

module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || true
module load GCCcore/10.2.0 2>/dev/null || true
module load CUDA/12.6.0 2>/dev/null || true
source "/scratch/${USER}/venv/budding_detection/bin/activate" 2>/dev/null || true

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="${WORK_DIR}:${WORK_DIR}/pipeline/lineages:${PYTHONPATH:-}"

E2E_BASE_CONFIG="${E2E_BASE_CONFIG:-${WORK_DIR}/configs/pipeline_config_e2e_base.yaml}"
E2E_MOVIE_CONFIG="${E2E_MOVIE_CONFIG:-${WORK_DIR}/configs/pipeline_config_e2e_mov1.yaml}"
OUT_ROOT="${OUT_ROOT:-}"
SMOKE_TEST="${SMOKE_TEST:-0}"
JOB_ID="${SLURM_JOB_ID:-local}"

CMD=(
  python -m experiments.run_e2e_single_movie
  --base-config "$E2E_BASE_CONFIG"
  --movie-config "$E2E_MOVIE_CONFIG"
  --job-id "$JOB_ID"
)
[[ -n "$OUT_ROOT" ]] && CMD+=(--out-root "$OUT_ROOT")
[[ "$SMOKE_TEST" == "1" ]] && CMD+=(--smoke-test)

echo "================================================================================"
echo "E2E single-movie pipeline"
echo "================================================================================"
echo "Job ID:       $JOB_ID"
echo "Base config:  $E2E_BASE_CONFIG"
echo "Movie config: $E2E_MOVIE_CONFIG"
echo "Smoke test:   $SMOKE_TEST"
echo ""

"${CMD[@]}"

echo ""
echo "Done."
