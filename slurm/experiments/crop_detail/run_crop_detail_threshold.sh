#!/usr/bin/env bash
#SBATCH --job-name=crop_detail
#SBATCH --partition=regularshort
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --export=ALL

# ==============================================================================
# Crop detail threshold comparison (4 approaches × 6 movies)
# ==============================================================================
#
# Baseline: production TAP + TrackPy once per movie.
# Per approach: copy baseline, post-track crop detail only:
#   crop_percentile | crop_otsu | sauvola | local_mean
#
# Each movie writes annotations/budding_visualization.tif after refinement.
#
#   sbatch slurm/run_crop_detail_threshold.sh
#   MOVIES="mov1 mov2" sbatch slurm/run_crop_detail_threshold.sh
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

EXPERIMENT_DIR="${EXPERIMENT_DIR:-/scratch/${USER}/runtime_data/yeast/experiments/delta_1_27206857}"
OUT_ROOT="${OUT_ROOT:-/scratch/${USER}/runtime_data/yeast/crop_detail_threshold/run_${SLURM_JOB_ID:-local}}"
MOVIES="${MOVIES:-mov1 mov2 mov3 mov4 mov5 mov6}"
MAX_DIST="${MAX_DIST:-10.0}"
MAX_DT="${MAX_DT:-10.0}"
read -r -a MOVIE_ARR <<< "$MOVIES"

CMD=(
  python -m experiments.run_crop_detail_threshold
  --experiment-dir "$EXPERIMENT_DIR"
  --out "$OUT_ROOT"
  --delta-pattern delta_1
  --movies "${MOVIE_ARR[@]}"
  --max-dist "$MAX_DIST"
  --max-dt "$MAX_DT"
)

echo "================================================================================"
echo "Crop detail threshold comparison"
echo "================================================================================"
echo "Host:          $(hostname)"
echo "Job ID:        ${SLURM_JOB_ID:-local}"
echo "Date:          $(date)"
echo "EXPERIMENT_DIR: $EXPERIMENT_DIR"
echo "OUT_ROOT:       $OUT_ROOT"
echo "MOVIES:         ${MOVIE_ARR[*]}"
echo "Approaches:     crop_percentile crop_otsu sauvola local_mean"
echo ""
echo "Command: ${CMD[*]}"
echo ""

"${CMD[@]}"

echo ""
echo "================================================================================"
echo "COMPARISON SUMMARY"
echo "================================================================================"
if [[ -f "${OUT_ROOT}/comparison_summary.csv" ]]; then
  column -t -s, "${OUT_ROOT}/comparison_summary.csv" 2>/dev/null || cat "${OUT_ROOT}/comparison_summary.csv"
else
  echo "comparison_summary.csv not found"
fi
echo ""
echo "Finished: $(date)"
echo "Output:   ${OUT_ROOT}/comparison_summary.csv"
echo "Log:      ${SCRATCH_SLURM_LOGS}/${SLURM_JOB_NAME:-crop_detail}_${SLURM_JOB_ID:-local}.log"
echo "================================================================================"
