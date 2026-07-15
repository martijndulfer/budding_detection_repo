#!/usr/bin/env bash
# Shared setup for thesis_results SLURM scripts.

set -euo pipefail

# SLURM copies job scripts to spool; do not rely on BASH_SOURCE for repo resolution.
if [[ -f "$(dirname "${BASH_SOURCE[0]}")/../../slurm/_common.sh" ]]; then
  # shellcheck source=/dev/null
  source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/slurm/_common.sh"
elif [[ -f "${SLURM_SUBMIT_DIR:-}/slurm/_common.sh" ]]; then
  # shellcheck source=/dev/null
  source "${SLURM_SUBMIT_DIR}/slurm/_common.sh"
else
  slurm_resolve_repo_root() {
    printf '%s\n' "${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
  }
fi

WORK_DIR="$(slurm_resolve_repo_root)"
THESIS_SLURM_DIR="${WORK_DIR}/slurm/thesis_results"
cd "$WORK_DIR"

SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/${USER}/runtime_data/yeast}"
mkdir -p "${SCRATCH_ROOT}/slurm_logs" "${SCRATCH_ROOT}/thesis_results"

module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || true
module load GCCcore/10.2.0 2>/dev/null || true
source "${BUDDING_VENV:-/scratch/${USER}/venv/budding_detection_repro}/bin/activate" 2>/dev/null || \
source "/scratch/${USER}/venv/budding_detection/bin/activate" 2>/dev/null || true

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${WORK_DIR}:${WORK_DIR}/pipeline/lineages:${PYTHONPATH:-}"

DEFAULT_SUITE_CONFIG="${WORK_DIR}/pipeline/lineages/mother_assignment/thesis_results/thesis_results_suite.repro.yaml"

thesis_prepare_inputs() {
  local job_id="${SLURM_JOB_ID:-local}"
  local experiment_root="${OUT_ROOT:-${SCRATCH_ROOT}/thesis_results/experiment_${job_id}}"
  local manifest_dir="${SCRATCH_ROOT}/thesis_results/job_${job_id}"
  mkdir -p "$manifest_dir" "$experiment_root"

  SUITE_CONFIG="${SUITE_CONFIG:-$DEFAULT_SUITE_CONFIG}"
  THESIS_MANIFEST="${manifest_dir}/inputs.json"
  THESIS_EXPERIMENT_ROOT="$experiment_root"
  THESIS_SUITE_OUT="${experiment_root}/suite"

  local prep_args=(
    -m mother_assignment.thesis_results.slurm_prepare
    --config "$SUITE_CONFIG"
    --scratch-root "$SCRATCH_ROOT"
    --job-id "$job_id"
    --experiment-root "$experiment_root"
    --out-manifest "$THESIS_MANIFEST"
  )
  [[ -n "${ONLY_CROP_DETAIL:-}" ]] && prep_args+=(--only-crop-detail "$ONLY_CROP_DETAIL")
  [[ -n "${ONLY_TRACK_VERSION:-}" ]] && prep_args+=(--only-track-version "$ONLY_TRACK_VERSION")
  if [[ "${VERIFY_ONLY:-0}" == "1" ]] || [[ -n "${ONLY_CROP_DETAIL:-}" && -n "${ONLY_TRACK_VERSION:-}" ]]; then
    prep_args+=(--verify-only)
  fi

  echo "Resolving thesis_results inputs..."
  python "${prep_args[@]}" --verify
  export THESIS_MANIFEST THESIS_EXPERIMENT_ROOT THESIS_SUITE_OUT SUITE_CONFIG
}

thesis_run_suite() {
  local extra_args=()
  [[ "${DRY_RUN:-0}" == "1" ]] && extra_args+=(--dry-run)
  [[ "${REUSE:-0}" == "1" ]] && extra_args+=(--reuse)
  [[ "${OVERWRITE:-0}" == "1" ]] && extra_args+=(--overwrite)
  [[ "${REBUILD_UPSTREAM:-0}" == "1" || "${OVERWRITE:-0}" == "1" ]] && extra_args+=(--rebuild-upstream)
  [[ "${OVERWRITE:-0}" == "1" ]] && extra_args+=(--build-candidates-if-missing)
  [[ -n "${MAX_COMBINATIONS:-}" ]] && extra_args+=(--max-combinations "$MAX_COMBINATIONS")
  [[ -n "${ONLY_CROP_DETAIL:-}" ]] && extra_args+=(--only-crop-detail "$ONLY_CROP_DETAIL")
  [[ -n "${ONLY_TRACK_VERSION:-}" ]] && extra_args+=(--only-track-version "$ONLY_TRACK_VERSION")
  [[ -n "${ONLY_MODEL_FAMILY:-}" ]] && extra_args+=(--only-model-family "$ONLY_MODEL_FAMILY")

  local config_path="${THESIS_EXPERIMENT_ROOT}/inputs/config_resolved.yaml"
  if [[ ! -f "$config_path" ]]; then
    config_path="$SUITE_CONFIG"
  fi

  CMD=(
    python -m mother_assignment.thesis_results.cli
    --config "$config_path"
    --out "$THESIS_SUITE_OUT"
    --experiment-root "$THESIS_EXPERIMENT_ROOT"
    "${extra_args[@]}"
  )

  echo "Command: ${CMD[*]}"
  "${CMD[@]}"
}
