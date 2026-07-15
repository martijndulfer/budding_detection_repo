#!/usr/bin/env bash
#SBATCH --job-name=bud_sweep_all
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --time=96:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb

# ==============================================================================
# Bud detection sweep (mov1-6, layered optimization)
# ==============================================================================
#
# What this script does
# ---------------------
# Executes layered sweep phases:
#   baseline   -> fixed rescue baseline
#   trackpy_mo -> multi-objective (recall vs precision)
#   postfilter -> cheap re-filter anchored to selected trackpy trials
# Optional TP/FP event-label export is enabled via env flag.
#
# Usage
# -----
#   sbatch scripts/slurm_bud_detection_sweep.sh
#
# Inputs
# ------
# - Base config: configs/pipeline_config_delta_1_base.yaml
# - Movie list mov1..mov6 resolved by run_sweep module.
#
# Environment overrides
# ---------------------
#   OUT=/scratch/$USER/.../mov16_v1
#   EXPERIMENT_DIR=/scratch/$USER/.../delta_1_27206857
#   PHASE=baseline|trackpy_mo|postfilter|all
#   RESCUE_BEST_PARAMS=path/to/best_params.json   (default: mov123 rescue trial 000)
#   ANCHOR_TRIAL_DIR=path/to/trackpy trial dir      (for postfilter; auto from MO bests)
#   N_TRIALS_TRACKPY_MO=60  N_TRIALS_POSTFILTER=40
#   OPTUNA_N_JOBS=1
#   FRESH_STUDY=1
#   EXPORT_EVENT_LABELS=1
#
# Outputs
# -------
# - Phase artifacts under:
#   $OUT/phase_baseline, $OUT/phase_trackpy_mo, $OUT/postfilter_*
# - Best configs/params under phase and root best_* folders.
# - SLURM log:
#   /scratch/$USER/runtime_data/yeast/slurm_logs/bud_sweep_all_<jobid>.log
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "Bud detection sweep (mov1–6, 4-layer framework)"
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

echo "Working directory: $(pwd)"
echo ""

OUT="${OUT:-/scratch/${USER}/runtime_data/yeast/bud_detection_sweep/mov16_v1}"
EXPERIMENT_DIR="${EXPERIMENT_DIR:-/scratch/${USER}/runtime_data/yeast/experiments/delta_1_27206857}"
PHASE="${PHASE:-all}"
N_TRIALS_TRACKPY_MO="${N_TRIALS_TRACKPY_MO:-60}"
N_TRIALS_POSTFILTER="${N_TRIALS_POSTFILTER:-40}"
OPTUNA_N_JOBS="${OPTUNA_N_JOBS:-1}"
MOVIE_PARALLEL_WORKERS="${MOVIE_PARALLEL_WORKERS:-}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-}"
FRESH_STUDY="${FRESH_STUDY:-0}"
EXPORT_EVENT_LABELS="${EXPORT_EVENT_LABELS:-1}"

RESCUE_BEST_PARAMS="${RESCUE_BEST_PARAMS:-/scratch/${USER}/runtime_data/yeast/bud_detection_sweep/mov123_v1/phase_rescue/best_params.json}"
FROZEN_PREPROCESS_CONFIG="${FROZEN_PREPROCESS_CONFIG:-}"

MOVIES=(mov1 mov2 mov3 mov4 mov5 mov6)

mkdir -p "/scratch/${USER}/runtime_data/yeast/slurm_logs" "$OUT"

run_sweep() {
  local phase="$1"
  local n_trials="$2"
  shift 2
  local extra_flags=("$@")

  echo ""
  echo "--------------------------------------------------------------------------------"
  echo "Phase: $phase  (n_trials=$n_trials)"
  echo "Output: $OUT/phase_${phase}"
  echo "--------------------------------------------------------------------------------"

  local fresh_flag=()
  if [[ "$FRESH_STUDY" == "1" ]]; then
    fresh_flag=(--fresh-study)
  fi

  local parallel_flags=()
  if [[ -n "$OPTUNA_N_JOBS" ]]; then
    parallel_flags+=(--optuna-n-jobs "$OPTUNA_N_JOBS")
  fi
  if [[ -n "$MOVIE_PARALLEL_WORKERS" ]]; then
    parallel_flags+=(--movie-parallel-workers "$MOVIE_PARALLEL_WORKERS")
  fi
  if [[ -n "$PARALLEL_WORKERS" ]]; then
    parallel_flags+=(--parallel-workers "$PARALLEL_WORKERS")
  fi

  local label_flag=()
  if [[ "$EXPORT_EVENT_LABELS" == "1" ]]; then
    label_flag=(--export-event-labels --keep-trial-artifacts)
  fi

  python -m pipeline.experiments.bud_detection_sweep.run_sweep \
    --base-config configs/pipeline_config_delta_1_base.yaml \
    --experiment-dir "$EXPERIMENT_DIR" \
    --movies "${MOVIES[@]}" \
    --phase "$phase" \
    --n-trials "$n_trials" \
    --study-name "mov16_${phase}_v1" \
    --out "$OUT" \
    "${parallel_flags[@]}" \
    "${fresh_flag[@]}" \
    "${label_flag[@]}" \
    "${extra_flags[@]}"
}

should_run() {
  local target="$1"
  [[ "$PHASE" == "all" || "$PHASE" == "$target" ]]
}

STAGE_NAMES=()
if should_run baseline; then
  STAGE_NAMES+=("baseline")
fi
if should_run trackpy_mo; then
  STAGE_NAMES+=("trackpy_mo")
fi
if should_run postfilter; then
  STAGE_NAMES+=("postfilter")
fi
TOTAL_STAGE_COUNT=${#STAGE_NAMES[@]}
if (( TOTAL_STAGE_COUNT < 1 )); then
  TOTAL_STAGE_COUNT=1
fi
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

resolve_frozen_preprocess() {
  if [[ -n "$FROZEN_PREPROCESS_CONFIG" && -f "$FROZEN_PREPROCESS_CONFIG" ]]; then
    echo "$FROZEN_PREPROCESS_CONFIG"
    return 0
  fi
  if [[ -f "$RESCUE_BEST_PARAMS" ]]; then
    local tmp_cfg="$OUT/rescue_frozen_config.json"
    python - <<PY
import json
from pathlib import Path
from pipeline.experiments.bud_detection_sweep.config import load_base_config, write_trial_config

repo = Path("$WORK_DIR")
base = load_base_config(repo / "configs/pipeline_config_delta_1_base.yaml")
rescue = json.loads(Path("$RESCUE_BEST_PARAMS").read_text())
write_trial_config(base, {"feature_preprocess": rescue.get("feature_preprocess", rescue)}, Path("$tmp_cfg"))
PY
    echo "$tmp_cfg"
    return 0
  fi
  echo ""
}

# --- Layer 0: baseline eval with frozen rescue (trial 000) ---
if should_run baseline; then
  stage_start "baseline"
  frozen_cfg="$(resolve_frozen_preprocess)"
  baseline_extra=()
  if [[ -f "$RESCUE_BEST_PARAMS" ]]; then
    baseline_extra=(--fixed-config-json "$RESCUE_BEST_PARAMS")
  elif [[ -n "$frozen_cfg" && -f "$frozen_cfg" ]]; then
    baseline_extra=(--frozen-preprocess-config "$frozen_cfg")
  else
    echo "WARNING: No rescue params found; baseline uses base config only."
  fi
  run_sweep baseline 1 "${baseline_extra[@]}"
  stage_finish "baseline"
fi

# --- Layer 1: multi-objective TrackPy (recall vs precision) ---
if should_run trackpy_mo; then
  stage_start "trackpy_mo"
  mo_extra=()
  frozen_cfg="$(resolve_frozen_preprocess)"
  if [[ -n "$frozen_cfg" && -f "$frozen_cfg" ]]; then
    mo_extra=(--frozen-preprocess-config "$frozen_cfg")
  else
    echo "WARNING: No frozen preprocess config; trackpy_mo uses base preprocess."
  fi
  run_sweep trackpy_mo "$N_TRIALS_TRACKPY_MO" "${mo_extra[@]}"
  stage_finish "trackpy_mo"
fi

# --- Layer 2: postfilter from MO anchor trials ---
if should_run postfilter; then
  stage_start "postfilter"
  run_postfilter_for_anchor() {
    local role="$1"
    local anchor_dir="$2"
    if [[ ! -d "$anchor_dir" ]]; then
      echo "WARNING: Anchor trial dir missing for $role: $anchor_dir"
      return 0
    fi
    echo ""
    echo "Postfilter anchored on $role: $anchor_dir"
    run_sweep postfilter "$N_TRIALS_POSTFILTER" \
      --anchor-trial-dir "$anchor_dir" \
      --study-name "mov16_postfilter_${role}_v1" \
      --out "$OUT/postfilter_${role}"
  }

  if [[ -n "${ANCHOR_TRIAL_DIR:-}" && -d "$ANCHOR_TRIAL_DIR" ]]; then
    echo "[Progress][Loop] 100% complete (1/1 anchors, 0 remaining)"
    run_postfilter_for_anchor custom "$ANCHOR_TRIAL_DIR"
  else
    role_total=3
    role_idx=0
    for role in recall precision joint; do
      role_idx=$((role_idx + 1))
      role_remaining=$((role_total - role_idx))
      role_pct=$((role_idx * 100 / role_total))
      echo "[Progress][Loop] ${role_pct}% complete (${role_idx}/${role_total} anchors, ${role_remaining} remaining)"
      anchor="$OUT/phase_trackpy_mo/best_${role}/best_metrics.json"
      if [[ -f "$anchor" ]]; then
        trial_dir="$(python - <<PY
import json
print(json.load(open("$anchor")).get("trial_dir", ""))
PY
)"
        run_postfilter_for_anchor "$role" "$trial_dir"
      else
        echo "WARNING: No trackpy_mo best_${role} metrics; skipping postfilter_${role}"
      fi
    done
  fi
  stage_finish "postfilter"
fi

echo ""
echo "Finished: $(date)"
echo "Sweep root: $OUT"
echo "  phase_baseline:    $OUT/phase_baseline/best_config.json"
echo "  phase_trackpy_mo:  $OUT/phase_trackpy_mo/best_{recall,precision,joint}/"
echo "  postfilter_*:      $OUT/postfilter_{recall,precision,joint}/"
echo "================================================================================"
