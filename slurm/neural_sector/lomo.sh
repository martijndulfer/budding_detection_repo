#!/bin/bash
#SBATCH --job-name=sector_lomo
#SBATCH --partition=gpumedium
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# Full GPU LOMO for mother_assignment.neural_sector (mov1–mov6).
#
# Usage:
#   sbatch scripts/slurm_run_neural_sector_lomo.sh
#   CONFIG=path/to/config.json OUT=/scratch/$USER/my_lomo sbatch scripts/slurm_run_neural_sector_lomo.sh
#   MOVIES="mov1 mov2 mov3" sbatch scripts/slurm_run_neural_sector_lomo.sh

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "NEURAL SECTOR-PHASE LOMO (GPU)"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Started: $(date)"
echo ""

module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || true
module load GCCcore/10.2.0 2>/dev/null || true

if [[ -f "/scratch/${USER}/venv/budding_detection/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "/scratch/${USER}/venv/budding_detection/bin/activate"
fi

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
export PYTHONUNBUFFERED=1

mkdir -p "/scratch/${USER}/runtime_data/yeast/slurm_logs"

CONFIG="${CONFIG:-pipeline/lineages/mother_assignment/neural_sector/sector_lomo_mov1_mov6.json}"
OUT="${OUT:-/scratch/${USER}/runtime_data/yeast/neural_sector_lomo_mov1_6}"
read -r -a MOVIE_ARR <<< "${MOVIES:-mov1 mov2 mov3 mov4 mov5 mov6}"

bash scripts/run_neural_sector_lomo.sh "$CONFIG" "$OUT" "${MOVIE_ARR[@]}"

echo ""
echo "Finished: $(date)"
echo "Log file: /scratch/${USER}/runtime_data/yeast/slurm_logs/${SLURM_JOB_NAME:-sector_lomo}_${SLURM_JOB_ID:-local}.log"
echo "Results:  $OUT"
