#!/usr/bin/env bash
#SBATCH --job-name=py_edge_thesis
#SBATCH --partition=gpumedium
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gpus-per-node=1
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/py_edge_thesis_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/py_edge_thesis_%j.log
#SBATCH --export=ALL

# ==============================================================================
# Bootstrap mov1–6 with Python Phase-0 edge preprocessing, then thesis suite
# ==============================================================================
#
# Phase 1: steps 1–5 per movie (Phase 0 CLAHE → Cellpose → bud tracks)
# Phase 2: thesis_results suite (symlinks new segmentation, rebuilds candidates)
#
#   sbatch slurm/thesis_results/run_python_edge_bootstrap_and_suite.sh
#
# Optional:
#   SKIP_BUDSEG=1              # skip phase 1 (production dir must already exist)
#   PRODUCTION_EXPERIMENT_DIR=/scratch/$USER/.../delta_1_python_edge
#   OUT_ROOT=/scratch/$USER/.../thesis_results/experiment_<id>  # reuse prior experiment dir
#   REBUILD_UPSTREAM=1         # default; rebuild candidate tables on new segmentation
#   OVERWRITE=1                # retrain thesis models from scratch
#   SMOKE_TEST=1               # forwarded: max 2 combinatorial splits (not recommended here)
#
# Pass env vars through SLURM explicitly, e.g.:
#   sbatch --export=ALL,SKIP_BUDSEG=1,PRODUCTION_EXPERIMENT_DIR=...,OUT_ROOT=...,REBUILD_UPSTREAM=1,OVERWRITE=1 \
#     slurm/thesis_results/run_python_edge_bootstrap_and_suite.sh
#
# Outputs:
#   Production: ${PRODUCTION_EXPERIMENT_DIR}/eval_movN/
#   Thesis:     ${SCRATCH_ROOT}/thesis_results/experiment_<jobid>/suite/
# ==============================================================================

set -euo pipefail
exec 2>&1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
source "${WORK_DIR}/slurm/thesis_results/_common.sh"

module load CUDA/12.6.0 2>/dev/null || true

JOB_ID="${SLURM_JOB_ID:-local}"
SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/${USER}/runtime_data/yeast}"
PRODUCTION_EXPERIMENT_DIR="${PRODUCTION_EXPERIMENT_DIR:-${SCRATCH_ROOT}/experiments/delta_1_python_edge_${JOB_ID}}"
TARROW_MODEL_EXPERIMENT_DIR="${TARROW_MODEL_EXPERIMENT_DIR:-${SCRATCH_ROOT}/experiments/repro_tarrow}"
TARROW_TRAIN_MOVIE="${TARROW_TRAIN_MOVIE:-mov1}"
SKIP_TARROW_TRAIN="${SKIP_TARROW_TRAIN:-0}"
SKIP_BUDSEG="${SKIP_BUDSEG:-0}"
REBUILD_UPSTREAM="${REBUILD_UPSTREAM:-1}"
DELTA_PATTERN="${DELTA_PATTERN:-repro}"

mkdir -p "${SCRATCH_ROOT}/slurm_logs"

echo "================================================================================"
echo "Python edge bootstrap + thesis results suite"
echo "================================================================================"
echo "Job ID:                 $JOB_ID"
echo "Production experiment:  $PRODUCTION_EXPERIMENT_DIR"
echo "TArrow model source:    $TARROW_MODEL_EXPERIMENT_DIR"
echo "SKIP_BUDSEG:            $SKIP_BUDSEG"
echo "REBUILD_UPSTREAM:       $REBUILD_UPSTREAM"
echo ""

if [[ "$SKIP_TARROW_TRAIN" != "1" ]]; then
  echo "--------------------------------------------------------------------------------"
  echo "Phase 0: ensure TArrow checkpoint (train on ${TARROW_TRAIN_MOVIE} if missing)"
  echo "--------------------------------------------------------------------------------"
  python "${WORK_DIR}/scripts/ensure_tarrow_model.py" \
    --tarrow-dir "$TARROW_MODEL_EXPERIMENT_DIR" \
    --data-root "${BUDDING_DATA_ROOT:-/scratch/${USER}/data/yeast}" \
    --train-movie "$TARROW_TRAIN_MOVIE"
  echo ""
fi

run_budseg_movie() {
  local mov_num="$1"
  local src_cfg="${WORK_DIR}/configs/pipeline_config_${DELTA_PATTERN}_mov${mov_num}.yaml"

  if [[ ! -f "$src_cfg" ]]; then
    echo "ERROR: missing config $src_cfg"
    return 1
  fi

  python - <<PY
from pathlib import Path

from pipeline.config import load_pipeline_config
from pipeline.main_budding_segmentation import run_budding_segmentation_pipeline
from pipeline.paths import expand_path

src = Path(r"${src_cfg}")
experiment_dir = Path(r"${PRODUCTION_EXPERIMENT_DIR}")
tarrow_src = Path(r"${TARROW_MODEL_EXPERIMENT_DIR}")
config = load_pipeline_config(src)
experiment_dir.mkdir(parents=True, exist_ok=True)
print(f"Running steps 1–5 for mov${mov_num} -> {experiment_dir}")
print(f"TArrow model source: {tarrow_src}")
run_budding_segmentation_pipeline(
    input_data=config.input_data,
    experiment_dir=experiment_dir,
    config=config,
    tarrow_experiment_dir=tarrow_src,
    cellpose_model_path=config.cellpose.model_path,
    input_data_segmentation=config.input_data_segmentation,
    train_tarrow=config.tarrow.train,
    source_config_path=src,
)
PY
}

verify_production_evals() {
  local missing=0
  for mov in 1 2 3 4 5 6; do
    local eval_dir="${PRODUCTION_EXPERIMENT_DIR}/eval_mov${mov}"
    local seg="${eval_dir}/segmentation/regions.csv"
    local pre="${PRODUCTION_EXPERIMENT_DIR}/preprocessed/mov${mov}_edge_2.tif"
    if [[ ! -f "$seg" ]]; then
      echo "ERROR: missing segmentation for mov${mov}: $seg"
      missing=$((missing + 1))
    elif [[ ! -f "$pre" ]]; then
      echo "WARNING: missing Python edge movie for mov${mov}: $pre"
    else
      echo "  OK mov${mov}: $pre -> $seg"
    fi
  done
  if [[ "$missing" -gt 0 ]]; then
    exit 1
  fi
}

if [[ "$SKIP_BUDSEG" != "1" ]]; then
  echo "--------------------------------------------------------------------------------"
  echo "Phase 1: budding + segmentation (Python edge preprocessing)"
  echo "--------------------------------------------------------------------------------"
  mkdir -p "$PRODUCTION_EXPERIMENT_DIR"
  for mov in 1 2 3 4 5 6; do
    echo ""
    echo "[$(date +%H:%M:%S)] mov${mov}"
    run_budseg_movie "$mov"
  done
  echo ""
  verify_production_evals
else
  echo "SKIP_BUDSEG=1 — using existing production tree"
  verify_production_evals
fi

# Symlink canonical path for configs that reference delta_1_python_edge without job suffix.
CANONICAL_DIR="${SCRATCH_ROOT}/experiments/delta_1_python_edge"
if [[ "$PRODUCTION_EXPERIMENT_DIR" != "$CANONICAL_DIR" ]]; then
  rm -f "$CANONICAL_DIR"
  ln -sfn "$(readlink -f "$PRODUCTION_EXPERIMENT_DIR")" "$CANONICAL_DIR"
  echo "Linked $CANONICAL_DIR -> $PRODUCTION_EXPERIMENT_DIR"
fi

export PRODUCTION_EXPERIMENT_DIR
export REBUILD_UPSTREAM
export OVERWRITE="${OVERWRITE:-0}"

echo ""
echo "--------------------------------------------------------------------------------"
echo "Phase 2: thesis results suite"
echo "--------------------------------------------------------------------------------"
thesis_prepare_inputs
thesis_run_suite

echo ""
echo "Done."
echo "  Production: $PRODUCTION_EXPERIMENT_DIR"
echo "  Canonical:  $CANONICAL_DIR"
echo "  Thesis:     ${THESIS_SUITE_OUT}"
echo "  Reproduce:  ${THESIS_EXPERIMENT_ROOT}/reproduce.sh --reuse"
echo ""
