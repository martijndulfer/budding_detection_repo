#!/usr/bin/env bash
#SBATCH --time=08:00:00
#SBATCH --mem=32gb
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --job-name=bud_winner_mov1
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# Option B: single-movie bud sweep winner test (mov1)
# ==============================================================================
#
# Applies the mov16 sweep winners on mov1 only:
#   1) build winner-overlaid YAML
#   2) invalidate cached bud/seg/lineage outputs
#   3) run Steps 1-5
#   4) apply postfilter
#   5) summarize track length / stability metrics
#
# Usage:
#   sbatch scripts/slurm_bud_winner_test_mov1.sh
#   sbatch scripts/slurm_bud_winner_test_mov1.sh configs/pipeline_config_delta_1_mov1.yaml
#   RUN_NAME=bud_winner_mov1_test sbatch scripts/slurm_bud_winner_test_mov1.sh
#
# Environment overrides:
#   SWEEP_ROOT, TRACKPY_CONFIG, POSTFILTER_JSON
#   FORCE_RERUN_BUDSEG=1   (default; set 0 to skip invalidation)
#   RUN_NAME               (default: bud_winner_test_mov1_<jobid>)
#   DELTA_PATTERN          (unused unless you pass only a delta token as arg)
#
# Outputs:
#   /scratch/$USER/runtime_data/yeast/experiments/<RUN_NAME>/
#     winner_configs/pipeline_config_delta_1_mov1.winner.yaml
#     track_quality/
#   eval_mov1 under experiment_dir from the movie YAML
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "BUD SWEEP WINNER TEST (MOV1 ONLY)"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Started: $(date)"
echo ""

module load Python/3.13.1-GCCcore-14.2.0
module load GCCcore/10.2.0
module load CUDA/12.6.0

source "/scratch/${USER}/venv/budding_detection/bin/activate"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

MOVIE_CFG="${1:-$WORK_DIR/configs/pipeline_config_delta_1_mov1.yaml}"
RUN_NAME="${RUN_NAME:-bud_winner_test_mov1_${SLURM_JOB_ID:-local_$$}}"
OUT_ROOT="/scratch/${USER}/runtime_data/yeast/experiments"
RUN_DIR="$OUT_ROOT/$RUN_NAME"
WINNER_DIR="$RUN_DIR/winner_configs"
TRACK_DIR="$RUN_DIR/track_quality"

SCRATCH_ROOT="/scratch/${USER}/runtime_data/yeast"
SWEEP_ROOT="${SWEEP_ROOT:-${SCRATCH_ROOT}/bud_detection_sweep/mov16_v1}"
TRACKPY_CONFIG="${TRACKPY_CONFIG:-${SWEEP_ROOT}/phase_trackpy_mo/best_joint/best_config.json}"
POSTFILTER_JSON="${POSTFILTER_JSON:-${SWEEP_ROOT}/postfilter_joint/phase_postfilter/best_params.json}"
FORCE_RERUN_BUDSEG="${FORCE_RERUN_BUDSEG:-1}"

mkdir -p "$RUN_DIR" "$WINNER_DIR" "$TRACK_DIR" "/scratch/${USER}/runtime_data/yeast/slurm_logs"

if [[ ! -f "$MOVIE_CFG" ]]; then
  echo "ERROR: movie config not found: $MOVIE_CFG"
  exit 1
fi
if [[ ! -f "$TRACKPY_CONFIG" ]]; then
  echo "ERROR: trackpy winner config not found: $TRACKPY_CONFIG"
  exit 1
fi
if [[ ! -f "$POSTFILTER_JSON" ]]; then
  echo "ERROR: postfilter winner JSON not found: $POSTFILTER_JSON"
  exit 1
fi

echo "Using:"
echo "  MOVIE_CFG        = $MOVIE_CFG"
echo "  RUN_DIR          = $RUN_DIR"
echo "  SWEEP_ROOT       = $SWEEP_ROOT"
echo "  TRACKPY_CONFIG   = $TRACKPY_CONFIG"
echo "  POSTFILTER_JSON  = $POSTFILTER_JSON"
echo "  FORCE_RERUN_BUDSEG = $FORCE_RERUN_BUDSEG"
echo ""

TOTAL_STAGE_COUNT=5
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

EVAL_DIR=$(python - <<PY
import os
from pathlib import Path
from pipeline.config import load_yaml_config

cfg = load_yaml_config(Path(r"$MOVIE_CFG"))
input_data = cfg.get("input_data")
experiment_dir = (cfg.get("tarrow") or {}).get("experiment_dir")
if not input_data or not experiment_dir:
    raise SystemExit("Movie config missing input_data or tarrow.experiment_dir")
input_stem = Path(str(input_data)).stem.replace(".", "_")
eval_dir = Path(os.path.expanduser(os.path.expandvars(str(experiment_dir)))) / f"eval_{input_stem}"
print(eval_dir)
PY
)

stage_start "PHASE 0 - Build winner-overlaid mov1 config"
python -m pipeline.experiments.bud_detection_sweep.apply_winner build-configs \
  --movie-config "$MOVIE_CFG" \
  --trackpy-config "$TRACKPY_CONFIG" \
  --out-dir "$WINNER_DIR" > "$RUN_DIR/winner_config_path.txt"
WINNER_CFG="$(cat "$RUN_DIR/winner_config_path.txt")"
echo "Winner config: $WINNER_CFG"
stage_finish "PHASE 0 - Build winner-overlaid mov1 config"

if [[ "$FORCE_RERUN_BUDSEG" == "1" ]]; then
  stage_start "PHASE 1 - Invalidate cached bud/seg/lineage outputs"
  python -m pipeline.experiments.bud_detection_sweep.apply_winner invalidate-budseg \
    --movie-config "$MOVIE_CFG"
  stage_finish "PHASE 1 - Invalidate cached bud/seg/lineage outputs"
else
  echo "[Progress][Stage] SKIP PHASE 1 - FORCE_RERUN_BUDSEG=0"
fi

stage_start "PHASE 2 - Steps 1-5 with sweep winner"
python -m pipeline.main_budding_segmentation --config "$WINNER_CFG"
stage_finish "PHASE 2 - Steps 1-5 with sweep winner"

stage_start "PHASE 3 - Apply postfilter"
python -m pipeline.experiments.bud_detection_sweep.apply_winner apply-postfilter \
  --movie-config "$WINNER_CFG" \
  --trackpy-config "$TRACKPY_CONFIG" \
  --postfilter-json "$POSTFILTER_JSON"
stage_finish "PHASE 3 - Apply postfilter"

stage_start "PHASE 4 - Summarize track length / stability metrics"
python -m pipeline.experiments.bud_detection_sweep.summarize_track_quality \
  --eval-dir "$EVAL_DIR" \
  --out "$TRACK_DIR"
stage_finish "PHASE 4 - Summarize track length / stability metrics"

echo ""
echo "================================================================================"
echo "DONE"
echo "Run directory:"
echo "  $RUN_DIR"
echo "Eval directory:"
echo "  $EVAL_DIR"
echo "Track quality:"
echo "  $TRACK_DIR/track_quality_summary.csv"
echo "  $TRACK_DIR/track_quality_summary.md"
echo "  $TRACK_DIR/track_features_per_event.csv"
echo "Postfilter metadata:"
echo "  $EVAL_DIR/annotations/postfilter_applied.json"
echo "Finished: $(date)"
echo "================================================================================"
