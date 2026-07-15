#!/usr/bin/env bash
#SBATCH --time=48:00:00
#SBATCH --mem=96gb
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --job-name=bud_winner_mov16
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# Option A: apply bud sweep winners on mov1-6 (Steps 1-5 + postfilter + optional infer/LOMO)
# ==============================================================================
#
# Wrapper around scripts/slurm_run_sweep_winner_inference_lomo.sh with defaults for
# the mov16 sweep winners, plus a post-run track quality summary across all movies.
#
# Usage:
#   sbatch scripts/slurm_bud_winner_apply_mov16.sh
#   PHASE=infer sbatch scripts/slurm_bud_winner_apply_mov16.sh delta_1
#   PHASE=all sbatch scripts/slurm_bud_winner_apply_mov16.sh delta_1
#   PHASE=lomo sbatch scripts/slurm_bud_winner_apply_mov16.sh delta_1
#
# Defaults:
#   PHASE=infer            (Steps 1-5 + postfilter + inference 6-8; no LOMO training)
#   FORCE_RERUN_BUDSEG=1
#   SWEEP_ROOT=/scratch/$USER/runtime_data/yeast/bud_detection_sweep/mov16_v1
#   TRACKPY_CONFIG=$SWEEP_ROOT/phase_trackpy_mo/best_joint/best_config.json
#   POSTFILTER_JSON=$SWEEP_ROOT/postfilter_joint/phase_postfilter/best_params.json
#
# Environment overrides:
#   Same as slurm_run_sweep_winner_inference_lomo.sh
#   SKIP_TRACK_SUMMARY=1   skip post-run track metrics export
#   TRACK_SUMMARY_OUT=...  default: /scratch/$USER/runtime_data/yeast/experiments/bud_winner_mov16_<jobid>/track_quality
#
# Outputs:
#   Downstream artifacts from sweep_winner script (eval_mov1..6, optional Step 8 / LOMO)
#   Track quality summary CSV/MD under TRACK_SUMMARY_OUT
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "BUD SWEEP WINNER APPLY (MOV1-6)"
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

DELTA_PATTERN="${1:-delta_1}"
MOV_SUFFIX="${2:-}"
SCRATCH_ROOT="/scratch/${USER}/runtime_data/yeast"
SWEEP_ROOT="${SWEEP_ROOT:-${SCRATCH_ROOT}/bud_detection_sweep/mov16_v1}"
export SWEEP_ROOT
export TRACKPY_CONFIG="${TRACKPY_CONFIG:-${SWEEP_ROOT}/phase_trackpy_mo/best_joint/best_config.json}"
export POSTFILTER_JSON="${POSTFILTER_JSON:-${SWEEP_ROOT}/postfilter_joint/phase_postfilter/best_params.json}"
export PHASE="${PHASE:-infer}"
export FORCE_RERUN_BUDSEG="${FORCE_RERUN_BUDSEG:-1}"

TRACK_SUMMARY_OUT="${TRACK_SUMMARY_OUT:-${SCRATCH_ROOT}/experiments/bud_winner_mov16_${SLURM_JOB_ID:-local_$$}/track_quality}"
SKIP_TRACK_SUMMARY="${SKIP_TRACK_SUMMARY:-0}"

echo "Defaults:"
echo "  DELTA_PATTERN    = $DELTA_PATTERN"
echo "  MOV_SUFFIX       = ${MOV_SUFFIX:-<empty>}"
echo "  SWEEP_ROOT       = $SWEEP_ROOT"
echo "  TRACKPY_CONFIG   = $TRACKPY_CONFIG"
echo "  POSTFILTER_JSON  = $POSTFILTER_JSON"
echo "  PHASE            = $PHASE"
echo "  FORCE_RERUN_BUDSEG = $FORCE_RERUN_BUDSEG"
echo "  TRACK_SUMMARY_OUT = $TRACK_SUMMARY_OUT"
echo ""

bash "$WORK_DIR/slurm/pipeline/end_to_end/sweep_winner_inference_lomo.sh" "$DELTA_PATTERN" "$MOV_SUFFIX"

if [[ "$SKIP_TRACK_SUMMARY" == "1" ]]; then
  echo "SKIP_TRACK_SUMMARY=1; not writing track quality summary."
  exit 0
fi

echo ""
echo "================================================================================"
echo "POST-RUN: TRACK LENGTH / STABILITY SUMMARY (MOV1-6)"
echo "================================================================================"

EVAL_DIRS=()
for mov in mov1 mov2 mov3 mov4 mov5 mov6; do
  cfg="$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_${mov}${MOV_SUFFIX}.yaml"
  if [[ ! -f "$cfg" ]]; then
    echo "  (skip) missing config: $cfg"
    continue
  fi
  eval_dir=$(python - <<PY
import os
from pathlib import Path
from pipeline.config import load_yaml_config

cfg = load_yaml_config(Path(r"$cfg"))
input_data = cfg.get("input_data")
experiment_dir = (cfg.get("tarrow") or {}).get("experiment_dir")
if not input_data or not experiment_dir:
    raise SystemExit(0)
input_stem = Path(str(input_data)).stem.replace(".", "_")
eval_dir = Path(os.path.expanduser(os.path.expandvars(str(experiment_dir)))) / f"eval_{input_stem}"
print(eval_dir if eval_dir.exists() else "")
PY
)
  if [[ -n "$eval_dir" && -f "$eval_dir/annotations/regions.csv" ]]; then
    EVAL_DIRS+=("$eval_dir")
    echo "  + $eval_dir"
  else
    echo "  (skip) no regions.csv under resolved eval dir for $mov"
  fi
done

if [[ ${#EVAL_DIRS[@]} -eq 0 ]]; then
  echo "WARNING: No eval dirs with regions.csv found; track summary skipped."
  exit 0
fi

SUM_ARGS=(--out "$TRACK_SUMMARY_OUT")
for eval_dir in "${EVAL_DIRS[@]}"; do
  SUM_ARGS+=(--eval-dir "$eval_dir")
done
python -m pipeline.experiments.bud_detection_sweep.summarize_track_quality "${SUM_ARGS[@]}"

echo ""
echo "Track quality outputs:"
echo "  $TRACK_SUMMARY_OUT/track_quality_summary.csv"
echo "  $TRACK_SUMMARY_OUT/track_quality_summary.md"
echo "  $TRACK_SUMMARY_OUT/track_features_per_event.csv"
echo "Finished: $(date)"
echo "================================================================================"
