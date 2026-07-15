#!/usr/bin/env bash
#SBATCH --job-name=tap_seed_det
#SBATCH --partition=regularshort
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --export=ALL

# ==============================================================================
# TAP residual seeded-detail sweep (smoke: mov1+mov2 by default)
# ==============================================================================
#
#   sbatch slurm/run_tap_residual_seeded_detail_sweep.sh
#
# Full run:
#   MOVIES="mov1 mov2 mov3 mov4 mov5 mov6" \
#   OUT_ROOT=/scratch/$USER/runtime_data/yeast/tap_residual_seeded_detail_sweep/full \
#   sbatch slurm/run_tap_residual_seeded_detail_sweep.sh
# ==============================================================================

set -euo pipefail
exec 2>&1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"

SCRATCH_SLURM_LOGS="/scratch/${USER}/runtime_data/yeast/slurm_logs"
mkdir -p "$SCRATCH_SLURM_LOGS"

module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || true
module load GCCcore/10.2.0 2>/dev/null || true
source "/scratch/${USER}/venv/budding_detection/bin/activate" 2>/dev/null || true

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$WORK_DIR:${PYTHONPATH:-}"

CONFIG="${CONFIG:-configs/pipeline_config_delta_1_base.yaml}"
MOVIES="${MOVIES:-mov1 mov2}"
OUT_ROOT="${OUT_ROOT:-/scratch/${USER}/runtime_data/yeast/tap_residual_seeded_detail_sweep/smoke_mov1_mov2}"
SAVE_OVERLAYS="${SAVE_OVERLAYS:-1}"
read -r -a MOVIE_ARR <<< "$MOVIES"

echo "================================================================================"
echo "TAP residual seeded-detail sweep"
echo "================================================================================"
echo "Host:     $(hostname)"
echo "Date:     $(date)"
echo "Python:   $(python --version 2>&1)"
echo "Git:      $(git -C \"$WORK_DIR\" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "CONFIG:   $CONFIG"
echo "MOVIES:   ${MOVIE_ARR[*]}"
echo "OUT_ROOT: $OUT_ROOT"
echo ""

mkdir -p "$OUT_ROOT"

OVERLAY_ARGS=()
if [[ "$SAVE_OVERLAYS" == "1" ]]; then
  OVERLAY_ARGS+=(--save-overlays)
fi

CMD=(
  python -m experiments.sweep_tap_residual_seeded_detail
  --config "$CONFIG"
  --movies "${MOVIE_ARR[@]}"
  --out "$OUT_ROOT"
  --trackpy-max-area-ratio 8.0
  --trackpy-max-dist 9
  --max-workers 4
  "${OVERLAY_ARGS[@]}"
)

echo "Command: ${CMD[*]}"
echo ""

"${CMD[@]}"

echo ""
echo "Finished: $(date)"
echo "Summary:  ${OUT_ROOT}/sweep_summary.csv"
echo "Winners:  ${OUT_ROOT}/best_by_role.json"
echo "Log:      ${SCRATCH_SLURM_LOGS}/${SLURM_JOB_NAME:-tap_seed_det}_${SLURM_JOB_ID:-local}.log"
echo "================================================================================"
