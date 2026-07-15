#!/usr/bin/env bash
#SBATCH --job-name=tap_res_refine
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb

# ==============================================================================
# TAP residual refine on finished v1 sweep (no Gaussian re-blur)
# ==============================================================================
#
# Reuses best blur sigma from v1 (4.78), then runs:
#   1. threshold grid (mean + percentile modes) on cached blurred stacks
#   2. TrackPy relink on best threshold trial
#   3. size-aware postfilter on best TrackPy trial
#
# Usage:
#   sbatch scripts/slurm_tap_residual_refine_v1.sh
#   SMOKE=1 sbatch scripts/slurm_tap_residual_refine_v1.sh
#
# Environment overrides:
#   PRIOR_SWEEP_DIR   default: .../tap_residual_sweep/v1
#   OUT               default: .../tap_residual_sweep/v1_refine
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "TAP residual refine (threshold + trackpy + postfilter, cached blur)"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Started: $(date)"
echo ""

module load Python/3.13.1-GCCcore-14.2.0
module load GCCcore/10.2.0
source "/scratch/${USER}/venv/budding_detection/bin/activate"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:${PYTHONPATH:-}"

mkdir -p "/scratch/${USER}/runtime_data/yeast/slurm_logs"

PRIOR_SWEEP_DIR="${PRIOR_SWEEP_DIR:-/scratch/${USER}/runtime_data/yeast/tap_residual_sweep/v1}"
OUT="${OUT:-/scratch/${USER}/runtime_data/yeast/tap_residual_sweep/v1_refine}"
EXPERIMENT_DIR="${EXPERIMENT_DIR:-/scratch/${USER}/runtime_data/yeast/experiments/delta_1_27206857}"
SMOKE="${SMOKE:-0}"
MOVIE_PARALLEL_WORKERS="${MOVIE_PARALLEL_WORKERS:-2}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-4}"

MOVIES_STR="${MOVIES:-mov1 mov2 mov3 mov4 mov5 mov6}"
read -r -a MOVIE_ARR <<< "$MOVIES_STR"

PHASE="${PHASE:-refine}"
EXTRA_ARGS=(--phase "$PHASE" --prior-sweep-dir "$PRIOR_SWEEP_DIR" --export-event-labels)
if [[ "$PHASE" == "postfilter" ]]; then
  ANCHOR_TRIAL_DIR="${ANCHOR_TRIAL_DIR:-$OUT/phase_trackpy/trackpy_000}"
  EXTRA_ARGS+=(--anchor-trial-dir "$ANCHOR_TRIAL_DIR")
fi
if [[ "$SMOKE" == "1" ]]; then
  EXTRA_ARGS+=(--smoke-test)
fi

echo "PHASE=$PHASE"
echo "PRIOR_SWEEP_DIR=$PRIOR_SWEEP_DIR"
echo "OUT=$OUT"
echo "EXPERIMENT_DIR=$EXPERIMENT_DIR"
if [[ "$PHASE" == "postfilter" ]]; then
  echo "ANCHOR_TRIAL_DIR=${ANCHOR_TRIAL_DIR:-$OUT/phase_trackpy/trackpy_000}"
fi
echo ""

python -u -m pipeline.experiments.tap_residual_sweep.run_sweep \
  --base-config configs/pipeline_config_delta_1_base.yaml \
  --experiment-dir "$EXPERIMENT_DIR" \
  --movies "${MOVIE_ARR[@]}" \
  --out "$OUT" \
  --movie-parallel-workers "$MOVIE_PARALLEL_WORKERS" \
  --parallel-workers "$PARALLEL_WORKERS" \
  --keep-trial-artifacts \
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
echo "Blur cache:  $OUT/blur_cache_sigma_*"
echo "Threshold:   $OUT/phase_threshold/"
echo "TrackPy:     $OUT/phase_trackpy/"
echo "Postfilter:  $OUT/phase_postfilter/"
echo "Winners:     $OUT/best_winners.json"
echo "================================================================================"
