#!/usr/bin/env bash
#SBATCH --job-name=tap_res_sweep
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --time=36:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb

# ==============================================================================
# TAP residual sweep: baseline masks + TrackPy relink + size-aware postfilter
# ==============================================================================
#
# Phases (PHASE env):
#   all         baseline + trackpy + postfilter (default)
#   baseline    mask sigma/threshold grid only
#   trackpy     re-link from --anchor-trial-dir (or best baseline recall)
#   postfilter  event filters on cached regions.csv + TP size analysis
#
# Usage:
#   sbatch scripts/slurm_tap_residual_sweep.sh
#   PHASE=baseline sbatch scripts/slurm_tap_residual_sweep.sh
#   SMOKE=1 sbatch scripts/slurm_tap_residual_sweep.sh
#
# Environment overrides:
#   OUT, EXPERIMENT_DIR, MOVIES, PHASE
#   ANCHOR_TRIAL_DIR   For trackpy/postfilter-only runs
#   MIN_PRECISION_TARGET  default 0.88 for precision winner selection
#   MIN_RECALL_FLOOR      default 0.55 for joint winner guardrail
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "TAP residual sweep (baseline + trackpy + postfilter)"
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

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

mkdir -p "/scratch/${USER}/runtime_data/yeast/slurm_logs"

OUT="${OUT:-/scratch/${USER}/runtime_data/yeast/tap_residual_sweep/v1}"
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

echo "OUT=$OUT"
echo "EXPERIMENT_DIR=$EXPERIMENT_DIR"
echo "PHASE=$PHASE"
echo "ANCHOR_TRIAL_DIR=${ANCHOR_TRIAL_DIR:-auto}"
echo "MIN_PRECISION_TARGET=$MIN_PRECISION_TARGET"
echo "MIN_RECALL_FLOOR=$MIN_RECALL_FLOOR"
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

movies = "${MOVIE_ARR[*]}".split()
print_summary_from_out_dir("$OUT", movies=movies)
PY

echo ""
echo "Finished: $(date)"
echo "All trials:  $OUT/trials_all_phases.csv"
echo "Winners:     $OUT/best_winners.json"
echo "Baseline:    $OUT/phase_baseline/"
echo "TrackPy:     $OUT/phase_trackpy/"
echo "Postfilter:  $OUT/phase_postfilter/"
echo "================================================================================"
