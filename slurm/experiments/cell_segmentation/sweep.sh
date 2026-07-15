#!/usr/bin/env bash
#SBATCH --job-name=cell_seg_sweep
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --gres=gpu:1

# ==============================================================================
# Cell segmentation sweep with frozen bud anchor (mov1-6)
# ==============================================================================
#
# What this script does
# ---------------------
# 1) Refreshes frozen bud/annotation artifacts (Phase 0).
# 2) Runs Optuna sweep on Step-4 cell segmentation parameters.
# 3) Scores trials with initial candidate recall + mother-frame coverage.
#
# Usage
# -----
#   sbatch scripts/slurm_cell_segmentation_sweep.sh
#
# Inputs
# ------
# - Base config: configs/pipeline_config_delta_1_base.yaml
# - Movie configs: configs/pipeline_config_delta_1_mov{1..6}.yaml
# - Experiment root containing eval_* artifacts.
#
# Environment overrides
# ---------------------
#   OUT=/scratch/$USER/.../cell_seg_mov16_v1
#   EXPERIMENT_DIR=/scratch/$USER/.../delta_1_27206857
#   BUD_ANCHOR_MODE=trackpy_postfilter|rescue_preprocess
#   TRACKPY_CONFIG=path/to/phase_trackpy_mo/best_joint/best_config.json
#   POSTFILTER_JSON=path/to/postfilter_joint/phase_postfilter/best_params.json
#   FROZEN_PREPROCESS_JSON=path/to/phase_rescue/best_params.json  (rescue mode only)
#   N_TRIALS=18
#   OPTUNA_N_JOBS=1
#   SKIP_FROZEN_BUD=1
#   FRESH_STUDY=1
#
# Outputs
# -------
# - Sweep outputs under:
#   $OUT/phase_cell_seg/
# - Best params at:
#   $OUT/best_params.json
# - SLURM log:
#   /scratch/$USER/runtime_data/yeast/slurm_logs/cell_seg_sweep_<jobid>.log
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "Cell segmentation sweep (mov1–6, frozen bud-detection anchor)"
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
# Slurm sets LOGNAME but not always USER; Python expandvars needs USER for /scratch/$USER/... in YAML.
export USER="${USER:-${LOGNAME:-$(id -un)}}"

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:${PYTHONPATH:-}"

echo "Working directory: $(pwd)"
echo ""

OUT="${OUT:-/scratch/${USER}/runtime_data/yeast/cell_segmentation_sweep/mov16_trackpy_postfilter_v1}"
EXPERIMENT_DIR="${EXPERIMENT_DIR:-/scratch/${USER}/runtime_data/yeast/experiments/delta_1_27206857}"
N_TRIALS="${N_TRIALS:-18}"
OPTUNA_N_JOBS="${OPTUNA_N_JOBS:-1}"
MOVIE_PARALLEL_WORKERS="${MOVIE_PARALLEL_WORKERS:-1}"
FRESH_STUDY="${FRESH_STUDY:-0}"
KEEP_TRIAL_ARTIFACTS="${KEEP_TRIAL_ARTIFACTS:-1}"

BUD_ANCHOR_MODE="${BUD_ANCHOR_MODE:-trackpy_postfilter}"
TRACKPY_CONFIG="${TRACKPY_CONFIG:-/scratch/${USER}/runtime_data/yeast/bud_detection_sweep/mov16_v1/phase_trackpy_mo/best_joint/best_config.json}"
POSTFILTER_JSON="${POSTFILTER_JSON:-/scratch/${USER}/runtime_data/yeast/bud_detection_sweep/mov16_v1/postfilter_joint/phase_postfilter/best_params.json}"
FROZEN_PREPROCESS_JSON="${FROZEN_PREPROCESS_JSON:-/scratch/${USER}/runtime_data/yeast/bud_detection_sweep/mov123_v1/phase_rescue/best_params.json}"

MOVIES=(mov1 mov2 mov3 mov4 mov5 mov6)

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

EXTRA_ARGS=()
if [[ "${SKIP_FROZEN_BUD:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--skip-frozen-bud)
fi
if [[ "$FRESH_STUDY" == "1" ]]; then
  EXTRA_ARGS+=(--fresh-study)
fi
if [[ "$KEEP_TRIAL_ARTIFACTS" == "1" ]]; then
  EXTRA_ARGS+=(--keep-trial-artifacts)
fi

echo "OUT=$OUT"
echo "EXPERIMENT_DIR=$EXPERIMENT_DIR"
echo "BUD_ANCHOR_MODE=$BUD_ANCHOR_MODE"
echo "TRACKPY_CONFIG=$TRACKPY_CONFIG"
echo "POSTFILTER_JSON=$POSTFILTER_JSON"
echo "N_TRIALS=$N_TRIALS"
echo ""

stage_start "PHASE 0/1 pipeline.experiments.cell_segmentation_sweep.run_sweep"
python -m pipeline.experiments.cell_segmentation_sweep.run_sweep \
  --base-config configs/pipeline_config_delta_1_base.yaml \
  --experiment-dir "$EXPERIMENT_DIR" \
  --movie-config-dir configs \
  --movies "${MOVIES[@]}" \
  --n-trials "$N_TRIALS" \
  --out "$OUT" \
  --bud-anchor-mode "$BUD_ANCHOR_MODE" \
  --trackpy-config "$TRACKPY_CONFIG" \
  --postfilter-json "$POSTFILTER_JSON" \
  --frozen-preprocess-json "$FROZEN_PREPROCESS_JSON" \
  --optuna-n-jobs "$OPTUNA_N_JOBS" \
  --movie-parallel-workers "$MOVIE_PARALLEL_WORKERS" \
  "${EXTRA_ARGS[@]}"
stage_finish "PHASE 0/1 pipeline.experiments.cell_segmentation_sweep.run_sweep"

stage_start "Finalization"

echo ""
echo "Finished: $(date)"
echo "Results: $OUT/phase_cell_seg/trials.csv"
echo "Best params: $OUT/best_params.json"
stage_finish "Finalization"
