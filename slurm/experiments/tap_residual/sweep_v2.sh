#!/usr/bin/env bash
#SBATCH --job-name=tap_res_v2
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --export=ALL

# ==============================================================================
# TAP residual v2 sweep: ImageJ-aligned bright threshold (~0.07%) + σ≈5.78
# ==============================================================================
#
# Baseline grid (18 trials):
#   σ ∈ {5.53, 5.78, 6.03} × stack_percentile top {0.05..0.10}%
# Then TrackPy relink + size-aware postfilter on best baseline trial.
#
# Usage:
#   sbatch scripts/slurm_tap_residual_sweep_v2.sh
#   SMOKE=1 sbatch scripts/slurm_tap_residual_sweep_v2.sh
#   PHASE=baseline sbatch scripts/slurm_tap_residual_sweep_v2.sh
#
# TrackPy-only (pass env vars; --export=ALL is set in this script):
#   PHASE=trackpy \
#   TRACKPY_PHASE_DIR=phase_trackpy_joint \
#   ANCHOR_TRIAL_DIR=/scratch/$USER/.../v2/phase_baseline/trial_001 \
#   OUT=/scratch/$USER/.../v2 \
#   sbatch scripts/slurm_tap_residual_sweep_v2.sh
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "TAP residual v2 sweep (bright top ~0.07%, sigma ~5.78)"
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

OUT="${OUT:-/scratch/${USER}/runtime_data/yeast/tap_residual_sweep/v2}"
EXPERIMENT_DIR="${EXPERIMENT_DIR:-/scratch/${USER}/runtime_data/yeast/experiments/delta_1_27206857}"
PHASE="${PHASE:-all}"
MOVIE_PARALLEL_WORKERS="${MOVIE_PARALLEL_WORKERS:-2}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-4}"
SMOKE="${SMOKE:-0}"
MIN_PRECISION_TARGET="${MIN_PRECISION_TARGET:-0.88}"
MIN_RECALL_FLOOR="${MIN_RECALL_FLOOR:-0.55}"

MOVIES_STR="${MOVIES:-mov1 mov2 mov3 mov4 mov5 mov6}"
read -r -a MOVIE_ARR <<< "$MOVIES_STR"

EXTRA_ARGS=(--phase "$PHASE" --export-event-labels)
if [[ "$SMOKE" == "1" ]]; then
  EXTRA_ARGS+=(--smoke-test)
fi
if [[ -n "${ANCHOR_TRIAL_DIR:-}" ]]; then
  EXTRA_ARGS+=(--anchor-trial-dir "$ANCHOR_TRIAL_DIR")
fi
TRACKPY_PHASE_DIR="${TRACKPY_PHASE_DIR:-phase_trackpy}"
if [[ "$PHASE" == "trackpy" || "$PHASE" == "all" ]]; then
  EXTRA_ARGS+=(--trackpy-phase-dir "$TRACKPY_PHASE_DIR")
fi

echo "OUT=$OUT"
echo "EXPERIMENT_DIR=$EXPERIMENT_DIR"
echo "PHASE=$PHASE"
echo "ANCHOR_TRIAL_DIR=${ANCHOR_TRIAL_DIR:-auto}"
echo "TRACKPY_PHASE_DIR=$TRACKPY_PHASE_DIR"
echo "Grid: sigma=[5.53,5.78,6.03] x stack_percentile top [0.05..0.10]%"
echo "MOVIES=${MOVIE_ARR[*]}"
echo ""

python -u -m pipeline.experiments.tap_residual_sweep.run_sweep \
  --base-config configs/pipeline_config_delta_1_base.yaml \
  --experiment-dir "$EXPERIMENT_DIR" \
  --movies "${MOVIE_ARR[@]}" \
  --out "$OUT" \
  --movie-parallel-workers "$MOVIE_PARALLEL_WORKERS" \
  --parallel-workers "$PARALLEL_WORKERS" \
  --keep-trial-artifacts \
  --min-precision-target "$MIN_PRECISION_TARGET" \
  --min-recall-floor "$MIN_RECALL_FLOOR" \
  "${EXTRA_ARGS[@]}"

echo ""
echo "================================================================================"
echo "POST-RUN SUMMARY"
echo "================================================================================"
python -u - <<PY
from pipeline.experiments.tap_residual_sweep.summarize import print_summary_from_out_dir
print_summary_from_out_dir("$OUT", movies="${MOVIE_ARR[*]}".split())
PY

echo ""
echo "Finished: $(date)"
echo "Output: $OUT"
echo "Log:    /scratch/${USER}/runtime_data/yeast/slurm_logs/tap_res_v2_${SLURM_JOB_ID:-local}.log"
echo "================================================================================"
