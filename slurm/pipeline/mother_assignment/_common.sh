#!/usr/bin/env bash
# Shared setup for production mother-assignment SLURM scripts (main pipeline).

set -euo pipefail

MA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${BUDDING_DETECTION_ROOT:-$(cd "${MA_DIR}/../../.." && pwd)}"
cd "$WORK_DIR"

SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/${USER}/runtime_data/yeast}"
CONFIG_DIR="${CONFIG_DIR:-${WORK_DIR}/configs}"
DELTA_PATTERN="${DELTA_PATTERN:-delta_1}"
BASE_CONFIG="${BASE_CONFIG:-${CONFIG_DIR}/pipeline_config_${DELTA_PATTERN}_base.yaml}"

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

ma_verify_config() {
  echo "Mother-assignment settings from ${BASE_CONFIG}:"
  python - <<PY
from pathlib import Path
from pipeline.config import load_pipeline_config

cfg = load_pipeline_config(Path(r"${BASE_CONFIG}"))
ma = cfg.mother_assignment
lg = cfg.lineage
print(f"  training_regime:     {ma.training_regime}")
print(f"  train_model:         {ma.effective_train_model}")
print(f"  inference_model:     {ma.inference_model}")
print(f"  feature_set:         {ma.feature_set}")
print(f"  normalized_feature_set: {ma.normalized_feature_set}")
print(f"  lineage.mother_model_type: {lg.mother_model_type}")
print(f"  lineage.feature_set: {lg.feature_set}")
print(f"  lineage.pretrained_bundles_dir: {lg.pretrained_bundles_dir}")
PY
}

ma_movie_configs() {
  local suffix="${MOV_SUFFIX:-}"
  MA_MOVIE_CONFIGS=()
  if [[ -n "${MOVIES:-}" ]]; then
    read -r -a _mov <<< "$MOVIES"
    for m in "${_mov[@]}"; do
      MA_MOVIE_CONFIGS+=("${CONFIG_DIR}/pipeline_config_${DELTA_PATTERN}_${m}${suffix}.yaml")
    done
  else
  for i in 1 2 3 4 5 6; do
      MA_MOVIE_CONFIGS+=("${CONFIG_DIR}/pipeline_config_${DELTA_PATTERN}_mov${i}${suffix}.yaml")
    done
  fi
}
