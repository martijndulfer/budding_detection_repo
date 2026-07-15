#!/bin/bash
#SBATCH --job-name=sector_smoke_cpu
#SBATCH --partition=regularshort
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# CPU smoke test for mother_assignment.neural_sector (mov1 + mov2 by default).
#
# Usage:
#   sbatch scripts/slurm_run_neural_sector_smoke_cpu.sh
#   CONFIG=path/to/config.json OUT=/scratch/$USER/my_smoke sbatch scripts/slurm_run_neural_sector_smoke_cpu.sh

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "NEURAL SECTOR-PHASE SMOKE TEST (CPU)"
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

CONFIG="${CONFIG:-pipeline/lineages/mother_assignment/neural_sector/sector_smoke_cpu_mov1_mov2.json}"
OUT="${OUT:-/scratch/${USER}/runtime_data/yeast/neural_sector_smoke_cpu}"
read -r -a MOVIE_ARR <<< "${MOVIES:-mov1 mov2}"

bash scripts/run_neural_sector_smoke_cpu.sh "$CONFIG" "$OUT" "${MOVIE_ARR[@]}"

echo ""
echo "Finished: $(date)"
echo "Log file: /scratch/${USER}/runtime_data/yeast/slurm_logs/${SLURM_JOB_NAME:-sector_smoke_cpu}_${SLURM_JOB_ID:-local}.log"
echo "Results:  $OUT"
