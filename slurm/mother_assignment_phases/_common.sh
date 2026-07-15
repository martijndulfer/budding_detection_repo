#!/usr/bin/env bash
# Shared setup for mother-assignment phase SLURM scripts.

set -euo pipefail

MAPHASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${BUDDING_DETECTION_ROOT:-$(cd "${MAPHASE_DIR}/../.." && pwd)}"
cd "$WORK_DIR"

SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/${USER}/runtime_data/yeast}"
CONFIG_DIR="${CONFIG_DIR:-${WORK_DIR}/configs}"
DELTA_PATTERN="${DELTA_PATTERN:-delta_1}"

mkdir -p "${SCRATCH_ROOT}/slurm_logs"

module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || true
module load GCCcore/10.2.0 2>/dev/null || true
source "/scratch/${USER}/venv/budding_detection/bin/activate" 2>/dev/null || true

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${WORK_DIR}:${WORK_DIR}/pipeline/lineages:${PYTHONPATH:-}"

maphase_verify_defaults() {
  local prep_args=(
    -m pipeline.experiments.crop_detail_threshold.phase_slurm_prepare
    --phase verify
    --config-dir "$CONFIG_DIR"
    --delta-pattern "$DELTA_PATTERN"
  )
  if [[ -n "${MOVIES:-}" ]]; then
    read -r -a _mov <<< "$MOVIES"
    prep_args+=(--movies "${_mov[@]}")
  fi
  echo "Run settings from ${CONFIG_DIR}/pipeline_config_${DELTA_PATTERN}_base.yaml:"
  python "${prep_args[@]}"
}

maphase_prepare_inputs() {
  local phase="$1"
  local job_id="${SLURM_JOB_ID:-local}"
  local manifest_dir="${SCRATCH_ROOT}/mother_assignment_phases/job_${job_id}"
  mkdir -p "$manifest_dir"
  MAPHASE_MANIFEST="${manifest_dir}/inputs.json"

  local prep_args=(
    -m pipeline.experiments.crop_detail_threshold.phase_slurm_prepare
    --phase "$phase"
    --scratch-root "$SCRATCH_ROOT"
    --job-id "$job_id"
    --config-dir "$CONFIG_DIR"
    --delta-pattern "$DELTA_PATTERN"
    --out-manifest "$MAPHASE_MANIFEST"
  )
  if [[ -n "${MOVIES:-}" ]]; then
    read -r -a MAPHASE_MOVIE_ARR <<< "$MOVIES"
    prep_args+=(--movies "${MAPHASE_MOVIE_ARR[@]}")
  fi
  [[ -n "${TAP_MODEL_PATH:-}" ]] && prep_args+=(--tap-model-path "$TAP_MODEL_PATH")
  [[ -n "${TAP_TRAIN_MOVIE:-}" ]] && prep_args+=(--tap-train-movie "$TAP_TRAIN_MOVIE")
  [[ -n "${LABELLED_OUT_ROOT:-}" ]] && prep_args+=(--labelled-out-root "$LABELLED_OUT_ROOT")
  [[ -n "${CROP_RUN_ROOT:-}" ]] && prep_args+=(--crop-run-root "$CROP_RUN_ROOT")

  maphase_verify_defaults
  echo ""
  echo "Resolving inputs (phase=$phase)..."
  python "${prep_args[@]}"
  maphase_read_manifest
}

maphase_read_manifest() {
  # shellcheck disable=SC1090
  eval "$(MAPHASE_MANIFEST="$MAPHASE_MANIFEST" python - <<'PY'
import json, os, shlex
d = json.load(open(os.environ["MAPHASE_MANIFEST"]))
for key in ("approach", "crop_run_root", "production_experiment_dir", "labelled_csv",
            "seed", "training_scheme", "models", "inference_model", "feature_set",
            "normalized_feature_set",
            "base_config_path", "config_dir", "delta_pattern"):
    val = d.get(key)
    s = "" if val is None else str(val)
    print(f"export MAPHASE_{key.upper()}={shlex.quote(s)}")
movies = d.get("movies") or []
print("export MAPHASE_MOVIES=" + shlex.quote(" ".join(movies)))
print("MAPHASE_MOVIE_ARR=(" + " ".join(shlex.quote(m) for m in movies) + ")")
PY
)"
  export MAPHASE_MANIFEST
  read -r -a MAPHASE_MOVIE_ARR <<< "$MAPHASE_MOVIES"
}
