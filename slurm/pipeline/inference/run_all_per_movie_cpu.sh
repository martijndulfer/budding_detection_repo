#!/bin/bash
#SBATCH --time=12:00:00
#SBATCH --mem=64gb
#SBATCH --cpus-per-task=4
#SBATCH --job-name=delta_infer_cpu
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#
# ==============================================================================
# CPU wrapper for per-movie inference SLURM run
# ==============================================================================
#
# What this script does
# ---------------------
# Locates and delegates to ``slurm_run_all_per_movie_inference.sh`` without
# requesting GPU resources in SBATCH directives.
#
# Usage
# -----
#   cd ~/budding_detection   # or your clone; SLURM_SUBMIT_DIR must contain scripts/
#   sbatch scripts/slurm_run_all_per_movie_inference_cpu.sh [DELTA_PATTERN] [MOV_SUFFIX]
#
# Inputs
# ------
# Forwards all positional arguments to delegated script unchanged.
#
# Environment overrides
# ---------------------
#   MOVIE_PARALLEL_JOBS=3
#   BUDDING_DETECTION_ROOT=/path/to/repo
#
# Slurm copies this batch file to /var/spool/... so we cannot find the repo via
# the wrapper path alone. Resolution order: sibling of this file (local bash),
# $SLURM_SUBMIT_DIR/scripts/..., $SLURM_SUBMIT_DIR/..., $BUDDING_DETECTION_ROOT/scripts/...,
# $HOME/budding_detection/scripts/...
#
# Examples
# --------
#   sbatch scripts/slurm_run_all_per_movie_inference_cpu.sh delta_1
#   sbatch --time=01:00:00 scripts/slurm_run_all_per_movie_inference_cpu.sh delta_4_8 _edges_found
#
# Outputs
# -------
# - Delegated script writes normal pipeline outputs and Step-8 summary.
# - SLURM log:
#   /scratch/$USER/runtime_data/yeast/slurm_logs/delta_infer_cpu_<jobid>.log
# ==============================================================================
#
# cpus-per-task should be >= MOVIE_PARALLEL_JOBS * stage1_parallel_workers (often 4 per movie).
# See delegated script for detailed behavior and summary outputs.
#
set -u
exec 2>&1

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

stage_start "Resolve delegated script"
TARGET=""
_wrap_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$_wrap_dir/run_all_per_movie.sh" ]; then
    TARGET="$_wrap_dir/run_all_per_movie.sh"
fi
if [ -z "$TARGET" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    for _cand in \
        "$SLURM_SUBMIT_DIR/slurm/pipeline/inference/run_all_per_movie.sh" \
        "$SLURM_SUBMIT_DIR/scripts/slurm_run_all_per_movie_inference.sh"; do
        if [ -f "$_cand" ]; then
            TARGET="$_cand"
            break
        fi
    done
fi
if [ -z "$TARGET" ] && [ -n "${BUDDING_DETECTION_ROOT:-}" ]; then
    for _cand in \
        "$BUDDING_DETECTION_ROOT/slurm/pipeline/inference/run_all_per_movie.sh" \
        "$BUDDING_DETECTION_ROOT/scripts/slurm_run_all_per_movie_inference.sh"; do
        if [ -f "$_cand" ]; then
            TARGET="$_cand"
            break
        fi
    done
fi
if [ -z "$TARGET" ]; then
    _cand="${HOME}/budding_detection/slurm/pipeline/inference/run_all_per_movie.sh"
    if [ -f "$_cand" ]; then
        TARGET="$_cand"
    fi
fi

if [ -z "$TARGET" ] || [ ! -f "$TARGET" ]; then
    echo "ERROR: could not find run_all_per_movie.sh (inference)."
    echo "  sbatch slurm/pipeline/inference/run_all_per_movie_cpu.sh ..."
    echo "  Or set BUDDING_DETECTION_ROOT to the repo root before sbatch."
    echo "  SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-<unset>}"
    exit 1
fi
stage_finish "Resolve delegated script"

stage_start "Delegate inference run"
echo "================================================================================"
echo "CPU WRAPPER: per-movie inference (no Slurm GPU request)"
echo "Delegating to: $TARGET"
echo "Note: Step 8 quick-summary table is printed by delegated script."
echo "Arguments: $*"
echo "================================================================================"
echo ""

exec bash "$TARGET" "$@"
