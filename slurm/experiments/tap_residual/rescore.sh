#!/usr/bin/env bash
#SBATCH --job-name=tap_rescore
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# ==============================================================================
# Rescore TAP sweep trials with bud-annotation metrics (trial-local geometry)
# ==============================================================================
#
# Usage:
#   sbatch scripts/slurm_tap_residual_rescore.sh
#   SWEEP_ROOT=/scratch/.../v1_refine sbatch scripts/slurm_tap_residual_rescore.sh
#
# Outputs:
#   ${SWEEP_ROOT}/trials_rescored.csv
#   ${SWEEP_ROOT}/best_winners_rescored.json
#   per-trial trial_metrics.json (scoring_mode=bud_annotation_canonical)
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "TAP residual sweep rescore (bud-annotation metrics)"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Started: $(date)"
echo ""

module load Python/3.13.1-GCCcore-14.2.0
module load GCCcore/10.2.0
source "/scratch/${USER}/venv/budding_detection/bin/activate"
which python
python --version
echo ""

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:${PYTHONPATH:-}"

mkdir -p "/scratch/${USER}/runtime_data/yeast/slurm_logs"

SWEEP_ROOT="${SWEEP_ROOT:-${1:-/scratch/${USER}/runtime_data/yeast/tap_residual_sweep/v1}}"
EXPERIMENT_DIR="${EXPERIMENT_DIR:-/scratch/${USER}/runtime_data/yeast/experiments/delta_1_27206857}"
MOVIES_STR="${MOVIES:-mov1 mov2 mov3 mov4 mov5 mov6}"
read -r -a MOVIE_ARR <<< "$MOVIES_STR"

echo "SWEEP_ROOT=$SWEEP_ROOT"
echo "EXPERIMENT_DIR=$EXPERIMENT_DIR"
echo "MOVIES=${MOVIE_ARR[*]}"
echo ""

python -u -m pipeline.experiments.tap_residual_sweep.rescore_sweep \
  --sweep-root "${SWEEP_ROOT}" \
  --base-config configs/pipeline_config_delta_1_base.yaml \
  --experiment-dir "${EXPERIMENT_DIR}" \
  --movies "${MOVIE_ARR[@]}" \
  --verbose

echo ""
echo "================================================================================"
echo "Finished: $(date)"
echo "Rescored CSV: ${SWEEP_ROOT}/trials_rescored.csv"
echo "Winners:      ${SWEEP_ROOT}/best_winners_rescored.json"
echo "================================================================================"
