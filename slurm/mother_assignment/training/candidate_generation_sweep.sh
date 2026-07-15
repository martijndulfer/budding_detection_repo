#!/bin/bash
#SBATCH --job-name=cand_gen_sweep
#SBATCH --partition=regularshort
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# Grid sweep for nearest budding-site candidate generation (initial recall only).
#
# Usage:
#   sbatch scripts/slurm_candidate_generation_sweep.sh
#   OUT=/scratch/$USER/my_sweep sbatch scripts/slurm_candidate_generation_sweep.sh
#   SMOKE=1 sbatch scripts/slurm_candidate_generation_sweep.sh

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "Candidate generation sweep (nearest budding site, strict recall)"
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
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

PYTHON="${PYTHON:-/scratch/${USER}/venv/budding_detection/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="$(command -v python)"
fi

mkdir -p "/scratch/${USER}/runtime_data/yeast/slurm_logs"

CONFIG="${CONFIG:-pipeline/experiments/candidate_generation_sweep/delta_1_mov16.json}"
OUT="${OUT:-/scratch/${USER}/runtime_data/yeast/candidate_generation_sweep/nearest_v1}"
EXPERIMENT_DIR="${EXPERIMENT_DIR:-/scratch/${USER}/runtime_data/yeast/experiments/delta_1_27206857}"
IMAGE_ROOT="${IMAGE_ROOT:-/scratch/${USER}/data/yeast}"

EXTRA_ARGS=()
if [[ "${SMOKE:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--smoke-test)
fi

echo "CONFIG=$CONFIG"
echo "OUT=$OUT"
echo "EXPERIMENT_DIR=$EXPERIMENT_DIR"
echo "IMAGE_ROOT=$IMAGE_ROOT"
echo ""

"$PYTHON" -u -m pipeline.experiments.candidate_generation_sweep.run_sweep \
  --config "$CONFIG" \
  --experiment-dir "$EXPERIMENT_DIR" \
  --image-root "$IMAGE_ROOT" \
  --out "$OUT" \
  "${EXTRA_ARGS[@]}"

echo ""
echo "Finished: $(date)"
echo "Results: $OUT/trials.csv"
echo "Best:    $OUT/best_params.json"
