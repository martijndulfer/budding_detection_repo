#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --mem=32gb
#SBATCH --cpus-per-task=4
#SBATCH --partition=regularshort
#SBATCH --job-name=step8_val
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# SLURM job: Step 8 validation only (mov1..mov6)
# ==============================================================================
#
# Re-runs Step 8 mother-ranker, budding-annotation, and daughter-ROI validation
# using existing Step 6 lineage outputs. Does not rebuild candidates, lineage
# assignment, or visualizations.
#
# Prerequisites per movie:
#   eval_<movie>/lineages/bud_parent_assignments.csv
#   eval_<movie>/lineages/mother_assignment_predictions.csv
#   eval_<movie>/validation/bud_mother_rois_propagated_long.csv (or alias)
#
# Usage
# -----
#   sbatch scripts/slurm_run_step8_validation.sh
#   sbatch scripts/slurm_run_step8_validation.sh delta_1
#   FORCE_STEP8=1 sbatch scripts/slurm_run_step8_validation.sh delta_1
#   MOVIE_PARALLEL_JOBS=3 sbatch --cpus-per-task=12 scripts/slurm_run_step8_validation.sh delta_1
#
# Environment overrides
# ---------------------
#   DELTA_PATTERN       (arg1, default delta_1)
#   MOV_SUFFIX          (arg2, default empty)
#   FORCE_STEP8=1       Re-run Step 8 even when cached summaries exist
#   MOVIE_PARALLEL_JOBS Parallel movies (default: max(1, SLURM_CPUS_PER_TASK / 4))
#   BUDDING_DETECTION_ROOT
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "STEP 8 VALIDATION ONLY (mov1..mov6)"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Started: $(date)"
echo ""

module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || true
module load GCCcore/10.2.0 2>/dev/null || true
source "/scratch/${USER}/venv/budding_detection/bin/activate"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

DELTA_PATTERN="${1:-delta_1}"
MOV_SUFFIX="${2:-}"
FORCE_STEP8="${FORCE_STEP8:-0}"
TMP_DIR="${WORK_DIR}/.tmp/slurm_step8_${SLURM_JOB_ID:-local_$$}"
mkdir -p "$TMP_DIR"
trap 'rm -rf "$TMP_DIR"' EXIT

CONFIG_FILES=(
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov1${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov2${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov3${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov4${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov5${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov6${MOV_SUFFIX}.yaml"
)
ACTIVE_PIPELINE_CONFIG_LIST="$TMP_DIR/active_pipeline_configs.txt"
printf '%s\n' "${CONFIG_FILES[@]}" > "$ACTIVE_PIPELINE_CONFIG_LIST"

if [[ -z "${MOVIE_PARALLEL_JOBS:-}" ]]; then
    _cpus="${SLURM_CPUS_PER_TASK:-4}"
    MOVIE_PARALLEL_JOBS=$(( _cpus / 4 ))
    (( MOVIE_PARALLEL_JOBS < 1 )) && MOVIE_PARALLEL_JOBS=1
fi
(( MOVIE_PARALLEL_JOBS > 6 )) && MOVIE_PARALLEL_JOBS=6

echo "Delta pattern:        $DELTA_PATTERN"
echo "MOV_SUFFIX:           ${MOV_SUFFIX:-<none>}"
echo "FORCE_STEP8:          $FORCE_STEP8"
echo "MOVIE_PARALLEL_JOBS:  $MOVIE_PARALLEL_JOBS"
echo ""

FAILURES_FILE="$TMP_DIR/failures.txt"
: > "$FAILURES_FILE"

run_one_movie_step8() {
    local CONFIG_FILE="$1"
    local BASENAME FORCE_ARGS=()
    BASENAME="$(basename "$CONFIG_FILE")"

    if [[ "$FORCE_STEP8" == "1" ]]; then
        FORCE_ARGS=(--force)
    fi

    echo "--------------------------------------------------------------------------------"
    echo "[$(date +%H:%M:%S)] Step 8: $BASENAME"
    echo "--------------------------------------------------------------------------------"
    if python -m pipeline.main_step8_validation --config "$CONFIG_FILE" "${FORCE_ARGS[@]}"; then
        echo "✓ OK: $BASENAME"
    else
        echo "✗ FAILED: $BASENAME" | tee -a "$FAILURES_FILE"
        return 1
    fi
}

export -f run_one_movie_step8
export WORK_DIR FORCE_STEP8 FAILURES_FILE

TOTAL="${#CONFIG_FILES[@]}"
IDX=0

if [[ "$MOVIE_PARALLEL_JOBS" -gt 1 ]]; then
    printf '%s\n' "${CONFIG_FILES[@]}" | xargs -P "$MOVIE_PARALLEL_JOBS" -I {} bash -c 'run_one_movie_step8 "$@"' _ {}
else
    for CONFIG_FILE in "${CONFIG_FILES[@]}"; do
        IDX=$((IDX + 1))
        echo "[Progress][Loop] $((IDX * 100 / TOTAL))% ($IDX/$TOTAL movies)"
        run_one_movie_step8 "$CONFIG_FILE" || true
    done
fi

if [[ -s "$FAILURES_FILE" ]]; then
    echo ""
    echo "✗ FAILED: One or more movies failed Step 8:"
    cat "$FAILURES_FILE"
    exit 1
fi

echo ""
python "$WORK_DIR/scripts/print_step8_validation_tables.py" "$ACTIVE_PIPELINE_CONFIG_LIST"

echo ""
echo "Finished: $(date)"
echo "Log: /scratch/${USER}/runtime_data/yeast/slurm_logs/${SLURM_JOB_NAME:-step8_val}_${SLURM_JOB_ID:-local}.log"
echo "================================================================================"
