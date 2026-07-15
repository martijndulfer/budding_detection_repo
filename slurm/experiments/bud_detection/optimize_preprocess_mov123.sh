#!/usr/bin/env bash
#SBATCH --job-name=bud_opt_mov123
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb

# ==============================================================================
# Cross-movie bud preprocess optimization (mov1-3)
# ==============================================================================
#
# What this script does
# ---------------------
# Runs ``scripts/optimize_bud_preprocess_mov123.py`` to tune
# ``feature_preprocess`` parameters against mov1-3 using cached experiment outputs.
#
# Usage
# -----
#   sbatch scripts/slurm_optimize_bud_preprocess_mov123.sh
#
# Environment overrides
# ---------------------
#   EXPERIMENT_DIR=/scratch/$USER/runtime_data/yeast/experiments/delta_1_27206857
#   STUDY_DIR=/scratch/$USER/runtime_data/yeast/bud_preprocess_opt/mov123
#   N_TRIALS=60
#   PARALLEL_WORKERS=4
#   FRESH_STUDY=1
#
# Outputs
# -------
# Study artifacts are written under ``$STUDY_DIR`` and SLURM logs under:
# ``/scratch/$USER/runtime_data/yeast/slurm_logs/``.
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "Cross-movie budding preprocess optimization (mov1-3)"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Started: $(date)"
echo ""

echo "Loading modules..."
module load Python/3.13.1-GCCcore-14.2.0
module load GCCcore/10.2.0
echo ""

echo "Activating virtual environment..."
source "/scratch/${USER}/venv/budding_detection/bin/activate"
which python
python --version
echo ""

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Do not rely on BASH_SOURCE under SLURM (spool copy breaks repo resolution).
WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:${PYTHONPATH:-}"

echo "Working directory: $(pwd)"
echo "PYTHONPATH: $PYTHONPATH"
echo ""

EXPERIMENT_DIR="${EXPERIMENT_DIR:-/scratch/${USER}/runtime_data/yeast/experiments/delta_1_27206857}"
STUDY_DIR="${STUDY_DIR:-/scratch/${USER}/runtime_data/yeast/bud_preprocess_opt/mov123}"
N_TRIALS="${N_TRIALS:-60}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-4}"
FRESH_STUDY="${FRESH_STUDY:-0}"

mkdir -p "/scratch/${USER}/runtime_data/yeast/slurm_logs" "$STUDY_DIR"

TOTAL_STAGE_COUNT=2
COMPLETED_STAGE_COUNT=0
stage_start() {
  local stage_name="$1"
  local pct=$(( COMPLETED_STAGE_COUNT * 100 / TOTAL_STAGE_COUNT ))
  local remaining=$(( TOTAL_STAGE_COUNT - COMPLETED_STAGE_COUNT ))
  echo "[Progress][Overall] ${pct}% complete (${COMPLETED_STAGE_COUNT}/${TOTAL_STAGE_COUNT} stages done, ${remaining} remaining)"
  echo "[Progress][Stage] START ${stage_name}"
}
stage_finish() {
  local stage_name="$1"
  COMPLETED_STAGE_COUNT=$((COMPLETED_STAGE_COUNT + 1))
  local pct=$(( COMPLETED_STAGE_COUNT * 100 / TOTAL_STAGE_COUNT ))
  local remaining=$(( TOTAL_STAGE_COUNT - COMPLETED_STAGE_COUNT ))
  echo "[Progress][Stage] DONE ${stage_name}"
  echo "[Progress][Overall] ${pct}% complete (${COMPLETED_STAGE_COUNT}/${TOTAL_STAGE_COUNT} stages done, ${remaining} remaining)"
}

EXTRA_FLAGS=()
if [[ "$FRESH_STUDY" == "1" ]]; then
  EXTRA_FLAGS+=(--fresh-study)
fi

stage_start "Optimization run"
python scripts/optimize_bud_preprocess_mov123.py \
  --experiment-dir "$EXPERIMENT_DIR" \
  --base-config configs/pipeline_config_delta_1_base.yaml \
  --movie-config configs/pipeline_config_delta_1_mov1.yaml \
  --movie-config configs/pipeline_config_delta_1_mov2.yaml \
  --movie-config configs/pipeline_config_delta_1_mov3.yaml \
  --study-dir "$STUDY_DIR" \
  --n-trials "$N_TRIALS" \
  --parallel-workers "$PARALLEL_WORKERS" \
  "${EXTRA_FLAGS[@]}"
stage_finish "Optimization run"

stage_start "Finalization"

echo ""
echo "Finished: $(date)"
echo "Study outputs: $STUDY_DIR"
stage_finish "Finalization"
